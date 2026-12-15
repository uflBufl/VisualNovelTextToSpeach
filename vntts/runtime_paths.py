import hashlib
import os
import platform
import sys
from pathlib import Path
from typing import TypeAlias

from vntts.path_safety import read_regular_bytes
from vntts.runtime_layout import (
    generation_environment,
    runtime_storage_location,
    valid_generation_name,
    valid_recipe_directory,
)
from vntts.runtime_platform import (
    RUNTIME_ENVIRONMENT_VARIABLES as RUNTIME_ENVIRONMENT_VARIABLES,
)
from vntts.runtime_platform import (
    runtime_project_name,
    runtime_python_version,
)
from vntts.speech.errors import TTSConfigurationError

PathInput: TypeAlias = str | Path


def source_root() -> Path:
    """Root containing the application package and source backend projects."""
    return Path(__file__).resolve().parents[1]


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


def _managed_runtime_root(backend: str) -> Path:
    from vntts.application_directories import get_local_data_directory

    return get_local_data_directory() / "speech-runtimes" / backend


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
    return _managed_runtime_root(backend) / digest.hexdigest()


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
    root = _managed_runtime_root(backend)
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
    from vntts.runtime_ownership import owned_generation, read_record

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


def get_bundle_root() -> Path | None:
    if not getattr(sys, "frozen", False):
        return None
    bundle_root = getattr(sys, "_MEIPASS", None)
    return Path(bundle_root).resolve() if bundle_root else None


def is_bundled_path(path: Path, bundle_root: Path) -> bool:
    root = bundle_root.resolve()
    target = path.resolve()
    if target.is_relative_to(root):
        return True
    # PyInstaller cross-links bundled data from Frameworks to Resources on macOS.
    return (
        sys.platform == "darwin"
        and root.parts[-2:] == ("Contents", "Frameworks")
        and root.parent.parent.suffix == ".app"
        and target.is_relative_to(root.parent / "Resources")
    )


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


def find_bundled_espeak(
    bundle_root: PathInput | None = None,
) -> tuple[Path, Path] | None:
    bundle_root = get_bundle_root() if bundle_root is None else Path(bundle_root)
    if bundle_root is None:
        return None
    bundle_root = bundle_root.absolute()
    espeak_root = bundle_root / "espeak-ng"
    executables = [
        executable
        for name in ("espeak-ng.exe", "espeak-ng")
        for executable in espeak_root.rglob(name)
        if executable.is_file() and is_bundled_path(executable, bundle_root)
    ]
    data_directories = [
        directory
        for directory in espeak_root.rglob("espeak-ng-data")
        if directory.is_dir() and is_bundled_path(directory, bundle_root)
    ]
    if not executables or not data_directories:
        return None
    return executables[0], data_directories[0]


def configure_bundled_dependencies(bundle_root: PathInput | None = None) -> Path | None:
    bundle_root = get_bundle_root() if bundle_root is None else Path(bundle_root)
    if bundle_root is None:
        return None
    bundle_root = bundle_root.absolute()

    bundled_espeak = find_bundled_espeak(bundle_root)
    if bundled_espeak is not None:
        espeak_executable, espeak_data = bundled_espeak
        current_path = os.environ.get("PATH", "")
        path_entries = [str(espeak_executable.parent)]
        if current_path:
            path_entries.append(current_path)
        os.environ["PATH"] = os.pathsep.join(path_entries)
        os.environ["ESPEAK_DATA_PATH"] = str(espeak_data)

    tesseract_directory = bundle_root / "tesseract"
    tesseract_executable = next(
        (
            candidate
            for name in ("tesseract.exe", "tesseract")
            if (candidate := tesseract_directory / name).is_file()
            and is_bundled_path(candidate, bundle_root)
        ),
        None,
    )
    tessdata_directory = tesseract_directory / "tessdata"
    if tesseract_executable is None:
        return None
    language_data = tessdata_directory / "eng.traineddata"
    if not (language_data.is_file() and is_bundled_path(language_data, bundle_root)):
        return None

    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = str(tesseract_executable)
    os.environ["TESSDATA_PREFIX"] = str(tessdata_directory)
    return tesseract_executable
