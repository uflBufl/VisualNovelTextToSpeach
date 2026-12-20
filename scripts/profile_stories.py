"""Measure selected Stories generation on this computer.

Run 'uv run --no-project python -m scripts.profile_stories --compare --send'
to compare both modes automatically on a private copy of a saved English Fish
story. Close VNTTS first. Use --compare --retry to resend the saved comparison.
For manual sessions the profiler forces a sequential single-line Fish baseline
even on Windows. Add --overlap to render during English speech checks.
In Stories, generate audio for unfinished lines, wait for the results
and quit VNTTS from the tray. The normal generation saves recordings as usual.
Only aggregate counts and microseconds are exported. Total time includes all
phases. With --overlap, fish-prefetch-render measures the whole background render.
Only the remaining wait (fish-prefetch-wait) blocks the next step.
"""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from scripts.build import ROOT, build
from scripts.stories_report import read_comparison
from vntts.generation_profile import (
    FISH_SCALAR_PREFETCH,
    PROFILE_DIRECTORY,
    read_metrics,
)


def collect(directory: Path) -> dict[str, int]:
    totals: Counter[str] = Counter()
    for path in directory.glob("*.json"):
        totals.update(read_metrics(path))
    if not totals["selected_batches"] or not (
        totals["sqlite-open-read_count"] or totals["sqlite-open-write_count"]
    ):
        raise ValueError(
            "No SQLite measurements. Generate audio for unfinished lines in Stories."
        )
    return dict(totals)


def measure(*, overlap: bool = False) -> dict[str, int]:
    build()
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            "-m",
            "unittest",
            "tests.test_generation_database.GenerationDatabaseTest.test_native_session_detects_replaced_cancellation",
        ],
        cwd=ROOT,
        check=True,
    )
    print(
        (
            "Single-line Fish overlap requested."
            if overlap
            else "Single-line Fish runs sequentially. Use --overlap to test background synthesis."
        ),
        "In Stories, generate unfinished lines. Wait for results, then Quit VNTTS from the tray.",
        flush=True,
    )
    with TemporaryDirectory() as directory:
        subprocess.run(
            ["uv", "run", "--no-sync", "vntts-app"],
            cwd=ROOT,
            check=True,
            env={
                **os.environ,
                PROFILE_DIRECTORY: directory,
                FISH_SCALAR_PREFETCH: "1" if overlap else "0",
                # Keep Windows comparisons independent of the optional GGUF pair.
                "VNTTS_FISH_GGUF_BATCH_SIZE": "1",
            },
        )
        metrics = collect(Path(directory))
        if overlap:
            if not metrics.get("fish-scalar-overlap_count"):
                print("No single-line Fish session used overlap.", file=sys.stderr)
            elif not metrics.get("fish-prefetch-hit_count"):
                print(
                    "Overlap was enabled but no background result was used.",
                    file=sys.stderr,
                )
            else:
                print(f"Background results used: {metrics['fish-prefetch-hit_count']}")
        return metrics


def _git(*args: str, payload: bytes = b"") -> str:
    return (
        subprocess.run(
            ["git", *args],
            input=payload,
            stdout=subprocess.PIPE,
            cwd=ROOT,
            check=True,
        )
        .stdout.decode("ascii")
        .strip()
    )


def publish(report: Path, *, comparison: bool = False) -> str:
    """Create a root commit from canonical numbers only, without using the index."""
    if comparison:
        data: object = {"comparison_version": 1, "trials": read_comparison(report)}
    else:
        metrics = read_metrics(report)
        if not metrics["selected_batches"] or not (
            metrics["sqlite-open-read_count"] or metrics["sqlite-open-write_count"]
        ):
            raise ValueError("Empty Stories report")
        data = metrics
    payload = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode("ascii")
    blob = _git("hash-object", "-w", "--stdin", payload=payload)
    tree = _git(
        "mktree", payload=f"100644 blob {blob}\tmeasurements.json\n".encode("ascii")
    )
    # Fixed identities and UTC timestamps, independent of the user's Git configuration.
    identity = "Stories profiler <profile@example.invalid> 946684800 +0000"
    commit = _git(
        "hash-object",
        "-t",
        "commit",
        "-w",
        "--stdin",
        payload=(
            f"tree {tree}\nauthor {identity}\ncommitter {identity}\n\n"
            "Record selected Stories generation timings [skip ci]\n"
        ).encode("ascii"),
    )
    branch = f"stories-measurements-{uuid4().hex[:12]}"
    ref = f"refs/heads/{branch}"
    _git(
        "-c",
        "remote.origin.mirror=false",
        "push",
        "--no-follow-tags",
        "--no-signed",
        "--recurse-submodules=no",
        f"--force-with-lease={ref}:",
        "origin",
        f"{commit}:{ref}",
    )
    return branch


def _compare(pending: Path, partial: Path) -> None:
    # Running modules from the checkout avoids compiling the desktop crash
    # extension. Leave other installed tools and the user's application intact.
    subprocess.run(
        ["uv", "sync", "--frozen", "--no-install-project", "--inexact"],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            "-u",
            "-m",
            "scripts.compare_stories",
            str(pending),
            str(partial),
        ],
        cwd=ROOT,
        check=True,
        env={
            **os.environ,
            "VNTTS_FISH_GGUF_BATCH_SIZE": "1",
            "VNTTS_SPEECH_LOCAL_ASSETS_ONLY": "1",
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        },
    )
    read_comparison(pending)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--send",
        action="store_true",
        help="Push only the new report to a new branch on origin.",
    )
    modes.add_argument(
        "--retry",
        action="store_true",
        help="Send the saved report to origin without running VNTTS again.",
    )
    runs = parser.add_mutually_exclusive_group()
    runs.add_argument(
        "--compare",
        action="store_true",
        help="Run both Fish modes in isolation on the same saved dialogue without opening VNTTS.",
    )
    runs.add_argument(
        "--overlap",
        action="store_true",
        help="Let single-line Fish render the next line during English speech checks.",
    )
    args = parser.parse_args(argv)
    if args.retry and args.overlap:
        parser.error("--overlap requires a new run")
    name = "stories-comparison.json" if args.compare else "stories-measurements.json"
    report = ROOT / "logs" / name
    try:
        if not args.retry:
            report.parent.mkdir(exist_ok=True)
            with TemporaryDirectory(dir=report.parent) as scratch:
                pending = Path(scratch) / name
                if args.compare:
                    if args.send:
                        _git("ls-remote", "--exit-code", "origin", "HEAD")
                    _compare(pending, report.with_suffix(".partial.json"))
                else:
                    metrics = measure(overlap=args.overlap)
                    pending.write_text(
                        json.dumps(metrics, sort_keys=True, indent=2) + "\n",
                        encoding="ascii",
                    )
                pending.replace(report)
            print(f"Saved logs/{name}")
        if args.send or args.retry:
            try:
                branch = (
                    publish(report, comparison=True)
                    if args.compare
                    else publish(report)
                )
            except subprocess.CalledProcessError:
                flags = "--compare --retry" if args.compare else "--retry"
                print(
                    f"Retry the saved report with uv run --no-project python -m scripts.profile_stories {flags}",
                    file=sys.stderr,
                )
                raise
            print(f"Sent to origin/{branch}")
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Stories profiling failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
