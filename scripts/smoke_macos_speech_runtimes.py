"""Check isolated speech environments on one hosted Apple Silicon runner."""

import os
import subprocess
from pathlib import Path

from vntts.speech.runtime.platform import runtime_project_name, runtime_python_version

BACKENDS = ("pocket-tts", "moss-tts", "fish-s2-pro", "zonos3-mini", "chatterbox-nano")


def _check(backend: str) -> None:
    project = f"backends/{runtime_project_name(backend)}"
    environment = ["--project", project, "--python", runtime_python_version(backend)]
    subprocess.run(
        ["uv", "sync", *environment, "--locked", "--no-dev"], check=True, timeout=300
    )
    reports = Path(os.environ.get("RUNNER_TEMP", ".")) / "runtime-smoke"
    command = [
        "uv",
        "run",
        *environment,
        "--no-sync",
        "python",
        "-m",
        "scripts.smoke_speech_runtime",
        backend,
        "--output",
        str(reports / f"{backend}.json"),
    ]
    if backend != "pocket-tts":
        command.append("--allow-unavailable-metal")
    subprocess.run(
        command,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        check=True,
        timeout=300,
    )


def main() -> int:
    failed = []
    for backend in BACKENDS:
        print(f"::group::{backend}", flush=True)
        try:
            _check(backend)
        except (OSError, subprocess.SubprocessError) as error:
            print(f"{backend}: {error}", flush=True)
            failed.append(backend)
        finally:
            print("::endgroup::", flush=True)
    if failed:
        print(f"Failed macOS speech runtime checks: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
