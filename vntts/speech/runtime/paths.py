"""Locate speech environments without loading desktop or installer dependencies."""

import hashlib
import os
import platform
import sys
from pathlib import Path
from typing import TypeAlias

from vntts.application_bundle import get_bundle_root, is_bundled_path, source_root
from vntts.path_safety import read_regular_bytes
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.runtime.layout import (
    generation_environment,
    managed_runtime_root,
    runtime_storage_location,
    valid_generation_name,
    valid_recipe_directory,
)
from vntts.speech.runtime.platform import (
    RUNTIME_ENVIRONMENT_VARIABLES,
    runtime_project_name,
    runtime_python_version,
)

PathInput: TypeAlias = str | Path
RuntimePaths: TypeAlias = tuple[Path, Path, Path]


def source_runtime_project(backend: str) -> Path | None:
    if backend not in RUNTIME_ENVIRONMENT_VARIABLES or get_bundle_root() is not None:
        return None
    project = source_root() / "backends" / runtime_project_name(backend)
    return (
        project
        if all((project / name).is_file() for name in ("pyproject.toml", "uv.lock"))
        else None
    )


def source_runtime_is_linked(project: Path) -> bool:
    return any(
        path.is_symlink() or path.is_junction()
        for path in (project.parent, project, project / ".venv")
    )


def managed_runtime_location(backend: str) -> Path | None:
    """Bind app-owned environments to the shipped dependency recipe and host."""
    project = source_runtime_project(backend)
    if project is None:
        return None
    digest = hashlib.sha256()
    for name in ("pyproject.toml", "uv.lock"):
        digest.update(name.encode() + b"\0")
        digest.update(read_regular_bytes(project / name))
    digest.update(
        f"{runtime_python_version(backend)}:{sys.platform}:{platform.machine()}".encode()
    )
    return managed_runtime_root(backend) / digest.hexdigest()


def find_managed_speech_runtime(backend: str) -> Path | None:
    recipe = managed_runtime_location(backend)
    if recipe is None:
        return None
    location = runtime_storage_location(recipe)
    runtime = _verified_runtime(backend, location, recipe.name)
    if runtime is None and location != recipe:
        return _verified_runtime(backend, recipe, recipe.name)
    return runtime


def managed_runtime_needs_update(backend: str) -> bool:
    """Look for a previous installation without selecting it for playback."""
    root = managed_runtime_root(backend)
    if not root.is_dir() or find_managed_speech_runtime(backend) is not None:
        return False
    for location in root.iterdir():
        if (
            valid_recipe_directory(location.name)
            and not location.is_symlink()
            and not location.is_junction()
        ):
            previous = _verified_runtime(backend, location, None)
            if previous is not None and previous.is_dir():
                return True
    return False


def _verified_runtime(backend: str, location: Path, digest: str | None) -> Path | None:
    from vntts.speech.runtime.ownership import owned_generation, read_record

    report = read_record(location / "verified.json")
    if digest is None:
        # Windows can store a full recipe digest in a shortened directory.
        recorded = report.get("recipe")
        if (
            not isinstance(recorded, str)
            or len(recorded) != 64
            or not valid_recipe_directory(recorded)
            or not recorded.startswith(location.name)
        ):
            return None
        digest = recorded
    if (
        report.get("schema")
        in {
            "vntts.speech-runtime-installation-v1",
            "vntts.speech-runtime-installation-v2",
        }
        and report.get("backend") == backend
        and report.get("recipe") == digest
    ):
        if report["schema"] == "vntts.speech-runtime-installation-v1":
            runtime = location / "environment"
            return (
                runtime
                if runtime.is_dir()
                and all(
                    not path.is_symlink() and not path.is_junction()
                    for path in (
                        location.parent.parent,
                        location.parent,
                        location,
                        runtime,
                    )
                )
                else None
            )
        generation = report.get("generation")
        if not isinstance(generation, str) or not valid_generation_name(generation):
            return None
        runtime = generation_environment(location / "generations" / generation)
        if owned_generation(backend, runtime) is not None:
            return runtime
    return None


def default_source_speech_runtime(backend: str) -> Path:
    source = source_root() / "backends" / runtime_project_name(backend) / ".venv"
    if source.exists():
        return source
    return find_managed_speech_runtime(backend) or source


def resolve_speech_runtime_root(
    backend: str, configured: PathInput | None
) -> tuple[Path, Path | None]:
    """Select an explicit, bundled or source runtime before inspecting its layout."""
    if backend == "fish-s2-pro" and sys.platform == "win32":
        raise TTSConfigurationError("Fish S2 Pro on Windows requires a GGUF model.")
    bundle_root = get_bundle_root() if not configured else None
    if configured:
        selected = Path(configured)
    elif bundle_root is not None:
        selected = find_bundled_speech_runtime(backend, bundle_root) or (
            bundle_root / "speech-runtimes" / backend
        )
    else:
        selected = default_source_speech_runtime(backend)
    runtime = selected.expanduser().resolve()
    if bundle_root is not None and not is_bundled_path(runtime, bundle_root):
        raise TTSConfigurationError(
            f"{backend} runtime is outside the application package. "
            "Reinstall the application from a complete release package."
        )
    return runtime, bundle_root


def find_bundled_speech_runtime(
    backend: str, bundle_root: PathInput | None = None
) -> Path | None:
    if backend not in RUNTIME_ENVIRONMENT_VARIABLES:
        return None
    bundle_root = get_bundle_root() if bundle_root is None else Path(bundle_root)
    if bundle_root is None:
        return None
    bundle_root = bundle_root.resolve()
    runtime_root = (bundle_root / "speech-runtimes" / backend).resolve()
    return (
        runtime_root
        if is_bundled_path(runtime_root, bundle_root) and runtime_root.is_dir()
        else None
    )


def resolve_speech_runtime_paths(
    backend: str, runtime_directory: str | Path | None = None
) -> RuntimePaths:
    """Resolve one isolated backend runtime without starting its worker."""
    if backend not in RUNTIME_ENVIRONMENT_VARIABLES:
        raise TTSConfigurationError(f"Unsupported isolated backend: {backend!r}")
    configured = RUNTIME_ENVIRONMENT_VARIABLES[backend]
    folder = runtime_project_name(backend)
    configured_root = runtime_directory or os.environ.get(configured, "")
    root, bundle_root = resolve_speech_runtime_root(backend, configured_root)
    if sys.platform == "win32":
        interpreter = next(
            (
                candidate
                for candidate in (root / "python.exe", root / "Scripts/python.exe")
                if candidate.is_file()
            ),
            root / "python.exe",
        )
        site_packages_candidates = (root / "Lib/site-packages",)
    else:
        interpreter = root / "bin/python"
        site_packages_candidates = tuple(
            sorted((root / "lib").glob("python*/site-packages"))
        )
    site_packages = next(
        (candidate for candidate in site_packages_candidates if candidate.is_dir()),
        None,
    )
    if (
        not interpreter.is_file()
        or site_packages is None
        or (
            folder == "chatterbox-nano-mlx"
            and site_packages.parent.name != "python3.12"
        )
        or sum(candidate.is_dir() for candidate in site_packages_candidates) != 1
    ):
        if bundle_root is not None:
            remediation = "Reinstall the application from a complete release package."
        else:
            remediation = (
                f"Run `uv sync --project backends/{folder}`, then restart the app."
            )
        raise TTSConfigurationError(
            f"{backend} isolated runtime is unavailable at {root}. {remediation}"
        )
    if bundle_root is not None and not all(
        is_bundled_path(path, bundle_root) for path in (interpreter, site_packages)
    ):
        raise TTSConfigurationError(
            f"{backend} bundled runtime path leaves its owning directory"
        )
    return root, interpreter, site_packages.resolve()
