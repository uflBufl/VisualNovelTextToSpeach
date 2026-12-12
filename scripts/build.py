"""Prepare Python dependencies and native workers for running from source."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from subprocess import run as run_process

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vntts.path_safety import copy_regular_file  # noqa: E402


def _run(command: list[str]) -> None:
    print(f"Running: {subprocess.list2cmdline(command)}", flush=True)
    run_process(command, cwd=ROOT, check=True)


def _host_target() -> str:
    result = run_process(
        ["rustc", "-vV"], cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True
    )
    for line in result.stdout.splitlines():
        if line.startswith("host: "):
            return line.removeprefix("host: ")
    raise RuntimeError("Rust did not report its host target. Check the Rust toolchain.")


def build() -> None:
    if sys.platform not in {"darwin", "win32"} and not sys.platform.startswith("linux"):
        raise RuntimeError(f"Unsupported source-build platform: {sys.platform}")
    capture_tool = "xcrun" if sys.platform == "darwin" else "powershell"
    tools = ["uv", "cargo", "rustc"]
    if not sys.platform.startswith("linux"):
        tools.append(capture_tool)
    missing = [tool for tool in tools if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(
            f"Missing build tools: {', '.join(missing)}. See Developer setup in README.md."
        )

    audio = ROOT / "native" / "audio-worker"
    host = _host_target()
    _run(["uv", "sync", "--frozen"])
    _run(["uv", "run", "--no-sync", "python", "-m", "scripts.sync_speech_runtimes"])
    _run(["uv", "run", "--frozen", "python", "-m", "vntts.ocr_assets"])
    _run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            str(audio / "Cargo.toml"),
            "--target-dir",
            str(audio / "target"),
            "--target",
            host,
        ]
    )
    name = "vntts-audio-worker" + (".exe" if sys.platform == "win32" else "")
    destination = audio / "target" / "release" / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    copy_regular_file(
        audio / "target" / host / "release" / name, destination, preserve_metadata=True
    )
    if sys.platform == "darwin":
        _run(["bash", str(ROOT / "scripts" / "build-macos-capture.sh")])
    elif sys.platform == "win32":
        _run(
            [
                "powershell",
                "-NoProfile",
                "-File",
                str(ROOT / "scripts" / "build-windows-capture.ps1"),
            ]
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="store_true", help="Start VNTTS after a successful build."
    )
    args = parser.parse_args()
    try:
        build()
    except subprocess.CalledProcessError as error:
        print(f"Source build failed: {error}", file=sys.stderr)
        return error.returncode
    except (OSError, RuntimeError) as error:
        print(f"Source build failed: {error}", file=sys.stderr)
        return 1
    if not args.run:
        print("Source build complete. Start the application with: uv run vntts-app")
        return 0
    print("Source build complete. Starting VNTTS...", flush=True)
    try:
        return run_process(["uv", "run", "--no-sync", "vntts-app"], cwd=ROOT).returncode
    except OSError as error:
        print(f"Failed to start VNTTS: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
