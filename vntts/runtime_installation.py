"""Provision only qualified source runtimes; portable builds use bundled ones."""

from __future__ import annotations

import logging
import os
import platform
import re
import shutil
import sys
from pathlib import Path
from typing import Literal, TypeAlias

from durable_file import atomic_write_json

from vntts.authoring.advisory_lock import (
    AdvisoryLockBusyError,
    exclusive_advisory_lock,
)
from vntts.runtime_layout import (
    create_generation,
    generation_environment,
    runtime_storage_location,
)
from vntts.runtime_ownership import (
    OWNER_SCHEMA,
    RuntimeUse,
    cleanup_managed_runtimes,
    owned_generation,
    remove_inactive_generation,
)
from vntts.runtime_paths import (
    RUNTIME_ENVIRONMENT_VARIABLES,
    get_bundle_root,
    managed_runtime_location,
    source_runtime_project,
)
from vntts.runtime_platform import (
    is_windows_x64,
    runtime_python_version,
    uses_chatterbox_mlx,
)
from vntts.runtime_preparation import (
    Cancellation,
    ProgressCallback,
    check_runtime_cancelled,
    run_runtime_command,
)
from vntts.services.tts_engine import TTSConfigurationError

PathInput: TypeAlias = str | Path
RuntimePaths: TypeAlias = tuple[Path, Path, Path]


def _runtime_install_progress(line: str, report: ProgressCallback) -> None:
    """Use uv's actual activity without exposing paths or estimating transferred bytes."""
    package = re.fullmatch(
        r"(Downloading|Downloaded|Building|Built) ([A-Za-z0-9][A-Za-z0-9_.-]*)"
        r"(?: \((\d+(?:\.\d+)?\s*[KMGT]?i?B)\))?",
        line,
    )
    if package:
        action, name, size = package.groups()
        report(f"{action} speech dependency: {name}" + (f" ({size})" if size else ""))
        return
    stage = re.fullmatch(
        r"(Resolved|Prepared|Installed|Uninstalled) (\d+) packages? in .+", line
    )
    if stage:
        action, count = stage.groups()
        report(f"{action} {count} speech runtime packages")
    elif line.startswith("Using CPython "):
        report("Preparing Python for the speech runtime...")
    elif line.startswith("Creating virtual environment"):
        report("Creating the speech runtime environment...")


def runtime_installation_available(backend: str) -> bool:
    """Never upgrade explicit/source environments or install experimental stacks."""
    variable = RUNTIME_ENVIRONMENT_VARIABLES.get(backend)
    if variable is None or os.environ.get(variable) or get_bundle_root() is not None:
        return False
    machine = platform.machine().casefold()
    pocket_host = (
        sys.platform == "darwin"
        and machine in {"arm64", "aarch64"}
        or sys.platform in {"win32", "linux"}
        and machine in {"amd64", "x86_64"}
    )
    qualified = (
        backend == "chatterbox-nano"
        and uses_chatterbox_mlx()
        or backend == "pocket-tts"
        and pocket_host
        or (
            backend in {"moss-tts", "fish-s2-pro", "zonos3-mini"}
            and sys.platform == "darwin"
            and machine in {"arm64", "aarch64"}
        )
        or backend in {"qwen-tts", "fish-s2-pro"}
        and is_windows_x64()
    )
    project = source_runtime_project(backend)
    return bool(
        qualified
        and project is not None
        and not (project / ".venv").exists()
        and shutil.which("uv")
    )


def _nvidia_driver_status(
    cancellation: Cancellation,
) -> Literal["not-applicable", "unknown", "detected", "not-detected"]:
    """Driver discovery is informational, never authority to install CUDA."""
    if sys.platform not in {"win32", "linux"}:
        return "not-applicable"
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return "unknown"
    try:
        output = run_runtime_command(
            [executable, "--query-gpu=driver_version", "--format=csv,noheader"],
            cancellation=cancellation,
            timeout=5,
        )
    except OSError, TTSConfigurationError:
        return "unknown"
    return "detected" if output.strip() else "not-detected"


def ensure_speech_runtime(
    backend: str,
    *,
    runtime_directory: PathInput | None = None,
    cancellation: Cancellation = None,
    progress: ProgressCallback | None = None,
) -> RuntimePaths:
    try:
        paths = _ensure_speech_runtime(
            backend,
            runtime_directory=runtime_directory,
            cancellation=cancellation,
            progress=progress,
        )
    except AdvisoryLockBusyError as error:
        raise TTSConfigurationError(str(error)) from error
    try:
        cleanup_managed_runtimes(backend, paths[0])
    except (OSError, AdvisoryLockBusyError) as error:
        logging.getLogger(__name__).info("Unused runtime cleanup deferred: %s", error)
    return paths


def _ensure_speech_runtime(
    backend: str,
    *,
    runtime_directory: PathInput | None = None,
    cancellation: Cancellation = None,
    progress: ProgressCallback | None = None,
) -> RuntimePaths:
    """Return a usable runtime, installing only when no user runtime is present."""
    from vntts.speech_worker import probe_speech_runtime, resolve_speech_runtime_paths

    report: ProgressCallback = progress or (lambda _message: None)
    check_runtime_cancelled(cancellation)
    try:
        paths = resolve_speech_runtime_paths(backend, runtime_directory)
        if owned_generation(backend, paths[0]) is not None or (
            backend == "fish-s2-pro" and is_windows_x64()
        ):
            report("Checking installed speech runtime...")
            probe_speech_runtime(backend, paths, cancellation=cancellation)
        return paths
    except TTSConfigurationError, OSError, EOFError:
        if runtime_directory or not runtime_installation_available(backend):
            raise
    location = managed_runtime_location(backend)
    project = source_runtime_project(backend)
    uv = shutil.which("uv")
    if location is None or project is None or uv is None:
        raise TTSConfigurationError(
            "Speech runtime preparation is unavailable. Retry when ready."
        )
    return _install_runtime_generation(
        backend, location, project, uv, cancellation=cancellation, report=report
    )


def _install_runtime_generation(
    backend: str,
    recipe: Path,
    project: Path,
    uv: str,
    *,
    cancellation: Cancellation,
    report: ProgressCallback,
) -> RuntimePaths:
    """Install and publish one verified generation under the recipe lock."""
    from vntts.speech_worker import probe_speech_runtime, resolve_speech_runtime_paths

    location = runtime_storage_location(recipe)
    try:
        with exclusive_advisory_lock(location / "installation.lock"):
            check_runtime_cancelled(cancellation)
            report("Checking hardware before preparing the speech runtime...")
            hardware = {
                "platform": sys.platform,
                "machine": platform.machine(),
                "nvidia_driver": _nvidia_driver_status(cancellation),
            }
            fish_cuda = backend == "fish-s2-pro" and is_windows_x64()
            if fish_cuda and hardware["nvidia_driver"] == "unknown":
                from vntts.fish_cuda import has_nvidia_driver

                hardware["nvidia_driver"] = (
                    "detected" if has_nvidia_driver() else "not-detected"
                )
            device = {
                "pocket-tts": "CPU",
                "moss-tts": "Apple Silicon",
                "fish-s2-pro": "NVIDIA CUDA" if fish_cuda else "Apple Silicon",
                "zonos3-mini": "Apple Silicon",
                "chatterbox-nano": "Apple Silicon",
                "qwen-tts": "NVIDIA CUDA",
            }[backend]
            label = {
                "pocket-tts": "Pocket TTS",
                "moss-tts": "MOSS-TTS",
                "fish-s2-pro": "Fish S2 Pro",
                "zonos3-mini": "ZONOS3-Mini",
                "chatterbox-nano": "Chatterbox Nano",
                "qwen-tts": "Qwen3-TTS",
            }[backend]
            if (backend == "qwen-tts" or fish_cuda) and hardware[
                "nvidia_driver"
            ] == "not-detected":
                raise TTSConfigurationError(
                    f"{label} requires a working NVIDIA driver on Windows"
                )
            action = (
                "Repairing" if (location / "verified.json").exists() else "Preparing"
            )
            logging.getLogger(__name__).info(
                f"{action} {label} runtime for {device} in a separate copy. Downloading locked dependencies; this may take several minutes..."
                + (
                    " NVIDIA detected; Pocket TTS currently uses the CPU runtime."
                    if backend == "pocket-tts"
                    and hardware["nvidia_driver"] == "detected"
                    else ""
                )
            )
            report("Downloading speech runtime. This may take a few minutes.")
            environment = dict(os.environ)
            environment.pop("VIRTUAL_ENV", None)
            generation = create_generation(location)
            runtime = generation_environment(generation)
            atomic_write_json(
                generation / "owner.json",
                {
                    "schema": OWNER_SCHEMA,
                    "backend": backend,
                    "recipe": location.name,
                    "generation": generation.name,
                },
            )
            use = RuntimeUse(generation)
            published = False
            environment["UV_PROJECT_ENVIRONMENT"] = str(runtime)
            try:
                run_runtime_command(
                    [
                        uv,
                        "sync",
                        "--project",
                        str(project),
                        "--locked",
                        "--python",
                        runtime_python_version(backend),
                        "--no-dev",
                        "--no-install-project",
                        "--color",
                        "never",
                    ],
                    cancellation=cancellation,
                    environment=environment,
                    runtime_use=use,
                    stderr_progress=lambda line: _runtime_install_progress(
                        line, report
                    ),
                )
                report(f"Checking {label} runtime...")
                paths = resolve_speech_runtime_paths(backend, runtime)
                health = probe_speech_runtime(
                    backend, paths, cancellation=cancellation, runtime_use=use
                )
                check_runtime_cancelled(cancellation)
                if managed_runtime_location(backend) != recipe:
                    raise TTSConfigurationError(
                        "Runtime recipe changed during installation. Retry to use the new version."
                    )
                atomic_write_json(
                    location / "verified.json",
                    {
                        "schema": "vntts.speech-runtime-installation-v2",
                        "backend": backend,
                        "recipe": recipe.name,
                        "generation": generation.name,
                        "health": health,
                        "hardware": hardware,
                    },
                )
                published = True
            finally:
                use.close()
                if not published:
                    try:
                        remove_inactive_generation(backend, generation)
                    except OSError as error:
                        logging.getLogger(__name__).warning(
                            "Incomplete runtime cleanup deferred: %s", error
                        )
            report(f"{label} runtime dependencies are verified.")
            return paths
    except AdvisoryLockBusyError as error:
        raise TTSConfigurationError(
            "Another window or VNTTS process is preparing this speech runtime. "
            "Wait for it to finish, then retry."
        ) from error
