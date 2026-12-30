"""Check WGC with a synthetic window, or recheck its saved media on any OS.

Run `check.cmd wgc` on an interactive Windows desktop with audio output.
Run `uv run python -m scripts.windows_capture_check --replay DIR` on the
result directory to check the MP4, process CAF and journals again.
"""

import argparse
import json
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from scripts.wgc.replay import verify_recording
from vntts.subprocess_utils import finish_captured_process
from vntts.windows_recording_process import RecorderJob


def _capture(directory: Path) -> dict[str, Any]:
    # Qt, device initialization and native teardown can block outside Python.
    # Bound the entire owned process tree, including a stuck audio callback.
    process = subprocess.Popen(
        [sys.executable, "-m", "scripts.wgc.live"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    try:
        with closing(RecorderJob()) as job:
            job.assign(process)
            stdout, _ = process.communicate(
                json.dumps(str(directory)).encode() + b"\n", timeout=120
            )
    finally:
        finish_captured_process(process)
    if not stdout:
        raise RuntimeError(
            f"Fixture exited without evidence (code {process.returncode})"
        )
    result: dict[str, Any] = json.loads(stdout)
    if process.returncode:
        raise RuntimeError(result["error"])
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--live",
        action="store_true",
        help="Record only this test's window and quiet tones",
    )
    mode.add_argument(
        "--replay", type=Path, help="Recheck saved media without starting capture"
    )
    parser.add_argument(
        "--output", type=Path, help="New live recording directory (default under logs/)"
    )
    args = parser.parse_args(argv)
    if args.live and sys.platform != "win32":
        parser.error("--live requires an interactive Windows desktop")
    if args.replay and args.output:
        parser.error("--output requires --live")

    report: dict[str, Any] = {"check": "wgc" if args.live else "recorded-media"}
    destination = None
    try:
        if args.live:
            if args.output is None:
                root = Path(__file__).resolve().parents[1] / "logs"
                root.mkdir(exist_ok=True)
                directory = Path(mkdtemp(prefix="wgc-", dir=root))
            else:
                directory = args.output.resolve()
                directory.mkdir(parents=True, exist_ok=False)
            destination = directory / "report.json"
            print(
                f"Testing one synthetic window with quiet tones. Results in {directory}",
                flush=True,
            )
            stimulus = _capture(directory)
            report["polling"] = stimulus.pop("polling")
            (directory / "stimulus.json").write_text(
                json.dumps(stimulus, indent=2), encoding="utf-8"
            )
        else:
            directory = args.replay
        report["recording"] = verify_recording(directory)
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
    summary = json.dumps(report, indent=2, allow_nan=False)
    print(summary)
    if destination is not None:
        destination.write_text(summary + "\n", encoding="utf-8")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
