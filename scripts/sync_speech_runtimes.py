"""Refresh installed speech dependencies from the current checkout's locks."""

import os
import subprocess
import sys
from pathlib import Path

from scripts.dependency_report import RUNTIME_PLATFORMS
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.runtime.installation import (
    ensure_speech_runtime,
    runtime_installation_available,
)
from vntts.speech.runtime.paths import (
    managed_runtime_needs_update,
    source_runtime_is_linked,
    source_runtime_project,
)
from vntts.speech.runtime.platform import (
    RUNTIME_ENVIRONMENT_VARIABLES,
    runtime_python_version,
)


def _sync_source_runtime(backend: str, project: Path) -> None:
    runtime = project / ".venv"
    print(f"Updating backends/{project.name}/.venv ...", flush=True)
    environment = dict(os.environ)
    environment.pop("VIRTUAL_ENV", None)
    environment["UV_PROJECT_ENVIRONMENT"] = str(runtime)
    subprocess.run(
        [
            "uv",
            "sync",
            "--project",
            str(project),
            "--locked",
            "--inexact",
            "--python",
            runtime_python_version(backend),
        ],
        env=environment,
        check=True,
    )


def sync_installed_runtimes() -> None:
    for backend, variable in RUNTIME_ENVIRONMENT_VARIABLES.items():
        project = source_runtime_project(backend)
        if project is None or sys.platform not in RUNTIME_PLATFORMS.get(
            project.name, (sys.platform,)
        ):
            continue
        if os.environ.get(variable):
            print(
                f"Skipping {backend}. Update the environment set by {variable} separately.",
                flush=True,
            )
        elif source_runtime_is_linked(project):
            print(
                f"Skipping linked {backend} environment. Update it separately.",
                flush=True,
            )
        elif (project / ".venv").exists():
            _sync_source_runtime(backend, project)
        elif runtime_installation_available(backend) and managed_runtime_needs_update(
            backend
        ):
            print(f"Updating managed {backend} ...", flush=True)
            ensure_speech_runtime(
                backend, progress=lambda message: print(message, flush=True)
            )


def main() -> int:
    try:
        sync_installed_runtimes()
    except subprocess.CalledProcessError as error:
        return error.returncode
    except (OSError, TTSConfigurationError) as error:
        print(f"Speech runtime update failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
