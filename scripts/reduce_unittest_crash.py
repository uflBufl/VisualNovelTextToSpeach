"""Reduce a trusted macOS unittest failure bundle in fresh processes.

Run python -m scripts.reduce_unittest_crash logs/unittest-failures/<bundle>
on the failing revision. Replay the resulting test-ids.json with
python -X faulthandler -m scripts.run_ci_unittests --exact-test-ids-file <file>.
"""

import argparse
import json
import re
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

from scripts.run_ci_unittests import is_test_module
from vntts.path_safety import read_regular_text


def _signature(log: str) -> tuple[str, str, str] | None:
    before, fatal, trace = log.rpartition("Fatal Python error: Segmentation fault")
    if not fatal:
        return None
    tests = re.findall(r"^test_\w+ \((tests\.[\w.]+)\)", before, re.MULTILINE)
    # A worker may have a different Python stack on each run. Match the first
    # native calls below Darwin's signal trampoline, ignoring ASLR addresses.
    native = trace.partition("Current thread's C stack trace")[2]
    frames = re.findall(r"^  Binary file .+?, at (\S+) \[", native, re.MULTILINE)
    for index, frame in enumerate(frames):
        if frame.startswith("_sigtramp+") and len(frames) >= index + 3 and tests:
            return tests[-1], frames[index + 1], frames[index + 2]
    return None


def _valid_id(name: str) -> bool:
    parts = name.rsplit(".", 2)
    return (
        len(parts) == 3
        and is_test_module(parts[0])
        and parts[1].isidentifier()
        and parts[2].isidentifier()
        and parts[2].startswith("test_")
    )


def _reduce(
    order: list[str], target: str, reproduces: Callable[[list[str]], bool]
) -> list[str] | None:
    # The runner imports the entire inventory before executing the first test.
    # Preserve later imports if replaying just the executed prefix is insufficient.
    best = order[: order.index(target) + 1]
    if not reproduces(best):
        if best == order or not reproduces(order):
            return None
        best = order
    if len(best) == 1 or reproduces([target]):
        return [target]
    width = (len(best) + 1) // 2
    while width:
        start = 0
        while start < len(best):
            chunk = best[start : start + width]
            if target not in chunk:
                candidate = best[:start] + best[start + width :]
                if reproduces(candidate):
                    best = candidate
                    continue
            start += width
        width //= 2
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument(
        "--max-runs", type=int, default=30, help="total child process budget"
    )
    parser.add_argument("--attempts", type=int, default=2, help="tries per candidate")
    parser.add_argument("--timeout", type=int, default=180, help="seconds per child")
    args = parser.parse_args(argv)
    if min(args.max_runs, args.attempts, args.timeout) < 1:
        parser.error("limits must be positive")
    try:
        order = json.loads(
            read_regular_text(args.bundle / "test-ids.json", encoding="utf-8")
        )
        signature = _signature(
            read_regular_text(args.bundle / "unittest.log", encoding="utf-8")
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not (
        isinstance(order, list)
        and all(isinstance(item, str) and _valid_id(item) for item in order)
        and len(set(order)) == len(order)
    ):
        parser.error("expected a unique ordered list of repository unittest IDs")
    if signature is None or signature[0] not in order:
        parser.error(
            "expected a Darwin SIGSEGV log with an active test and native frames"
        )

    runs = 0
    best: list[str] | None = None
    best_log = ""
    with tempfile.TemporaryDirectory() as directory:
        inventory = Path(directory) / "test-ids.json"

        def reproduces(ids: list[str]) -> bool:
            nonlocal runs, best, best_log
            inventory.write_text(json.dumps(ids), encoding="utf-8")
            for _ in range(args.attempts):
                if runs >= args.max_runs:
                    raise StopIteration
                runs += 1
                print(
                    f"Replay {runs}/{args.max_runs} with {len(ids)} tests", flush=True
                )
                try:
                    result = subprocess.run(
                        [
                            sys.executable,
                            "-X",
                            "faulthandler",
                            "-u",
                            "-m",
                            "scripts.run_ci_unittests",
                            "--exact-test-ids-file",
                            str(inventory),
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        errors="replace",
                        timeout=args.timeout,
                    )
                except subprocess.TimeoutExpired:
                    print("Replay timed out", file=sys.stderr)
                    continue
                if (
                    result.returncode == -signal.SIGSEGV
                    and _signature(result.stdout) == signature
                ):
                    best = ids
                    best_log = result.stdout
                    return True
                if result.returncode == 2:
                    parser.error(
                        "cannot load test inventory, check the failing revision"
                    )
            return False

        try:
            _reduce(order, signature[0], reproduces)
        except StopIteration:
            print("Replay budget exhausted", file=sys.stderr)

    if best is None:
        print("No matching SIGSEGV reproduced", file=sys.stderr)
        return 1
    output = Path(tempfile.mkdtemp(prefix="reduced-", dir=args.bundle))
    (output / "test-ids.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    (output / "unittest.log").write_text(best_log, encoding="utf-8")
    print(f"Shortest matching replay found ({len(best)} tests) in {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
