"""Pinned, resumable Windows MOSS downloads for ordinary app startup."""

import hashlib
import logging
import os
import platform
import shutil
import stat
import sys
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from time import monotonic
from typing import TypeAlias
from urllib.request import urlopen
from zipfile import ZipFile

from vntts.application_directories import get_local_data_directory
from vntts.authoring.advisory_lock import AdvisoryLockBusyError, exclusive_advisory_lock
from vntts.huggingface_assets import AssetProgress
from vntts.model_assets import model_download_request
from vntts.path_safety import open_regular_binary
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.runtime.preparation import (
    Cancellation,
    check_runtime_cancelled,
    run_runtime_command,
)

RELEASE = "v0.3.0-vntts-timing-2"
ARCHIVE = (
    "https://github.com/AlexRedby/openmoss/releases/download/v0.3.0-vntts-timing-2/moss-native-timing-adaptive-windows-x64.zip",
    "e2abda985a00bf2883207ce70a6de436365ee9567327b287ae0a823685dd6076",
    17390235,
)
MODEL_REVISION = "9bfc4d52c9b2e8ee61c12384cbe606212bc743f7"
MODEL_NAME = "moss-tts-local-1.5-q8_0.gguf"
MODELS = (
    (
        MODEL_NAME,
        "71d19fe18e443749b72cdb1ab0575797676017393d37eaef6898eb791bba4069",
        4645051104,
    ),
    (
        "moss-tts-local-1.5-q8_0.extras.gguf",
        "687fec93e8e3a2bcc4c973444cbec41f88387bd1f297678dde093324e03090e6",
        4462667968,
    ),
)
DOWNLOAD_HEADROOM_BYTES = 128 * 1024 * 1024

PathInput: TypeAlias = str | Path
ProgressCallback: TypeAlias = Callable[[str], object]


class MossCppInstallRequired(TTSConfigurationError):
    def __init__(
        self, download_bytes: int, required_bytes: int, free_bytes: int
    ) -> None:
        self.download_space = (download_bytes, required_bytes, free_bytes)
        super().__init__(
            "OpenMOSS files are not installed. Return to setup and choose "
            "Install OpenMOSS."
        )


def installation_root() -> Path:
    return Path(get_local_data_directory()) / "models" / "moss-cpp"


def configured_paths(
    model_name: PathInput | None = None, *, root: PathInput | None = None
) -> tuple[Path, Path, Path]:
    root = Path(root or installation_root())
    server = Path(
        os.environ.get("VNTTS_MOSS_CPP_EXECUTABLE")
        or root / RELEASE / "moss-tts-server.exe"
    ).expanduser()
    model = (
        model_name
        if str(model_name or "").lower().endswith(".gguf")
        else os.environ.get("VNTTS_MOSS_GGUF")
    )
    model = Path(model or root / MODEL_REVISION / MODEL_NAME).expanduser()
    return server, model, model.with_suffix(".extras.gguf")


def moss_cpp_requested(model_name: object | None = None) -> bool:
    return bool(
        sys.platform != "darwin"
        or platform.machine().casefold() != "arm64"
        or os.environ.get("VNTTS_MOSS_CPP_EXECUTABLE")
        or os.environ.get("VNTTS_MOSS_GGUF")
        or str(model_name or "").lower().endswith(".gguf")
    )


def moss_cpp_paths(model_name: PathInput | None = None) -> tuple[Path, Path, Path]:
    executable, model, sidecar = configured_paths(model_name)
    problems = []
    if not executable.is_file():
        problems.append(f"Native server executable is missing: {executable}")
    if not model.is_file():
        problems.append(f"Model GGUF is missing: {model}")
    if model.suffix.lower() != ".gguf":
        problems.append(f"Model must be a .gguf file, not a model directory: {model}")
    if not sidecar.is_file():
        problems.append(f"Audio sidecar is missing: {sidecar}")
    if problems:
        raise TTSConfigurationError(
            "MOSS C++/GGUF file check failed:\n"
            + "\n".join(problems)
            + "\nCheck the server path and existing Local v1.5 GGUF pair. "
            "For the native comparison, use --model PATH if weights are stored "
            "outside the configured location."
        )
    return executable.resolve(), model.resolve(), sidecar.resolve()


def _remaining_download_bytes(output: Path, size: int) -> int:
    if not output.is_symlink() and output.is_file() and output.stat().st_size == size:
        return 0
    partial = output.with_suffix(output.suffix + ".part")
    received = (
        partial.stat().st_size if not partial.is_symlink() and partial.is_file() else 0
    )
    return size - received if 0 <= received <= size else size


def managed_download_space(
    model_name: PathInput | None = None, *, root: PathInput | None = None
) -> tuple[int, int, int]:
    """Return remaining download, required free, and available bytes."""
    root = Path(root or installation_root())
    paths = configured_paths(model_name, root=root)
    targets = []
    archive = root / "runtime.zip"
    if not os.environ.get("VNTTS_MOSS_CPP_EXECUTABLE") and (
        archive.exists() or archive.is_symlink() or not paths[0].is_file()
    ):
        targets.append((archive, ARCHIVE[2]))
    if not (
        os.environ.get("VNTTS_MOSS_GGUF")
        or str(model_name or "").lower().endswith(".gguf")
    ):
        targets.extend((paths[1].parent / name, size) for name, _digest, size in MODELS)
    remaining = sum(_remaining_download_bytes(output, size) for output, size in targets)
    parent = root
    while not parent.exists():
        parent = parent.parent
    required = remaining + DOWNLOAD_HEADROOM_BYTES if remaining else 0
    return remaining, required, shutil.disk_usage(parent).free


def _hash(path: Path, cancellation: Cancellation) -> str:
    digest = hashlib.sha256()
    with open_regular_binary(path) as source:
        while chunk := source.read(1024 * 1024):
            check_runtime_cancelled(cancellation)
            digest.update(chunk)
    return digest.hexdigest()


def _download(
    url: str,
    expected: str,
    size: int,
    output: Path,
    progress: ProgressCallback,
    cancellation: Cancellation,
    *,
    allow_download: bool = False,
    asset_progress: Callable[[AssetProgress], None] | None = None,
) -> None:
    runtime = output.suffix == ".zip"

    def report(phase: str, done: int | None = None) -> None:
        logging.getLogger(__name__).info(
            "%s %s: %s / %s bytes", phase, output.name, done, size
        )
        title = "speech runtime" if runtime else "model files"
        if asset_progress is not None:
            asset_progress(
                AssetProgress(
                    "runtime" if runtime and phase == "downloading" else phase,
                    f"Downloading {title}..."
                    if phase == "downloading"
                    else "Verifying downloaded files...",
                    completed_bytes=done,
                    total_bytes=size if done is not None else None,
                )
            )
        else:
            progress(
                f"Downloading {title}..."
                if phase == "downloading"
                else "Verifying downloaded files..."
            )

    check_runtime_cancelled(cancellation)
    if output.is_symlink():
        raise TTSConfigurationError(f"Unsafe MOSS download path: {output}")
    if output.is_file() and output.stat().st_size == size:
        report("verifying")
        if _hash(output, cancellation) == expected:
            return
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".part")
    if partial.is_symlink():
        raise TTSConfigurationError(f"Unsafe MOSS partial download: {partial}")
    received = partial.stat().st_size if partial.is_file() else 0
    if received > size:
        partial.unlink()
        received = 0
    if received == size:
        if _hash(partial, cancellation) == expected:
            partial.replace(output)
            return
        partial.unlink()
        received = 0
    required = size - received + DOWNLOAD_HEADROOM_BYTES
    free = shutil.disk_usage(output.parent).free
    if not allow_download:
        raise MossCppInstallRequired(size - received, required, free)
    if free < required:
        raise TTSConfigurationError(
            "Not enough free disk space for MOSS. Its model files require about 9.1 GB."
        )
    headers = {"User-Agent": "VNTTS"}
    if received:
        headers["Range"] = f"bytes={received}-"
    report("downloading", received)
    with urlopen(model_download_request(url, headers=headers), timeout=15) as response:
        resume = received > 0 and response.status == 206
        if (
            resume
            and response.headers.get("Content-Range")
            != f"bytes {received}-{size - 1}/{size}"
        ):
            raise TTSConfigurationError(
                "MOSS download returned an invalid resume range. Retry setup."
            )
        if not resume:
            received = 0
        report("downloading", received)
        last_progress = monotonic()
        with partial.open("ab" if resume else "wb") as target:
            while True:
                check_runtime_cancelled(cancellation)
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                received += len(chunk)
                if received > size:
                    raise TTSConfigurationError(
                        "MOSS download exceeded its pinned size"
                    )
                target.write(chunk)
                if monotonic() - last_progress >= 1:
                    report("downloading", received)
                    last_progress = monotonic()
    check_runtime_cancelled(cancellation)
    if received != size:
        raise TTSConfigurationError(
            "MOSS download was interrupted; restart setup to resume it."
        )
    report("downloading", received)
    report("verifying")
    if _hash(partial, cancellation) != expected:
        partial.unlink()
        raise TTSConfigurationError("MOSS download checksum failed; retry setup.")
    partial.replace(output)


def _extract_runtime(
    archive: Path, destination: Path, cancellation: Cancellation
) -> None:
    with open_regular_binary(archive) as stream, ZipFile(stream) as source:
        entries = source.infolist()
        for entry in entries:
            path = PurePosixPath(entry.filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in entry.filename
                or ":" in entry.filename
                or stat.S_ISLNK(entry.external_attr >> 16)
            ):
                raise TTSConfigurationError("Unsafe MOSS runtime archive")
        if sum(entry.file_size for entry in entries) > 128 * 1024 * 1024:
            raise TTSConfigurationError("MOSS runtime archive is too large")
        destination.mkdir(parents=True, exist_ok=True)
        for entry in entries:
            check_runtime_cancelled(cancellation)
            if entry.is_dir():
                continue
            target = destination / entry.filename
            target.resolve().relative_to(destination.resolve())
            if target.is_symlink():
                raise TTSConfigurationError("Unsafe installed MOSS runtime file")
            data = source.read(entry)
            expected = hashlib.sha256(data).hexdigest()
            if target.is_file() and _hash(target, cancellation) == expected:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(target.suffix + ".tmp")
            if partial.is_symlink():
                raise TTSConfigurationError("Unsafe MOSS runtime staging file")
            partial.write_bytes(data)
            partial.replace(target)


def _install_runtime_archive(
    archive: Path,
    destination: Path,
    report: ProgressCallback,
    cancellation: Cancellation,
    *,
    allow_download: bool,
    asset_progress: Callable[[AssetProgress], None] | None = None,
) -> None:
    _download(
        *ARCHIVE,
        archive,
        report,
        cancellation,
        allow_download=allow_download,
        asset_progress=asset_progress,
    )
    _extract_runtime(archive, destination, cancellation)


def _download_runtime_if_needed(
    root: Path,
    paths: tuple[Path, Path, Path],
    report: ProgressCallback,
    cancellation: Cancellation,
    *,
    explicit_server: bool,
    allow_download: bool,
    asset_progress: Callable[[AssetProgress], None] | None = None,
) -> None:
    if not explicit_server and (
        (root / "runtime.zip").exists()
        or (root / "runtime.zip").is_symlink()
        or not paths[0].is_file()
    ):
        archive = root / "runtime.zip"
        _install_runtime_archive(
            archive,
            paths[0].parent,
            report,
            cancellation,
            allow_download=allow_download,
            asset_progress=asset_progress,
        )


def _repair_runtime_probe(
    root: Path,
    paths: tuple[Path, Path, Path],
    report: ProgressCallback,
    cancellation: Cancellation,
    error: TTSConfigurationError,
    *,
    explicit_server: bool,
    allow_download: bool,
    asset_progress: Callable[[AssetProgress], None] | None = None,
) -> TTSConfigurationError | None:
    archive = root / "runtime.zip"
    if explicit_server or archive.is_file():
        return error
    remaining = _remaining_download_bytes(archive, ARCHIVE[2])
    required = remaining + DOWNLOAD_HEADROOM_BYTES
    free = shutil.disk_usage(root).free
    if not allow_download:
        raise MossCppInstallRequired(remaining, required, free) from error
    _install_runtime_archive(
        archive,
        paths[0].parent,
        report,
        cancellation,
        allow_download=True,
        asset_progress=asset_progress,
    )
    try:
        run_runtime_command(
            [str(paths[0]), "--help"], cancellation=cancellation, timeout=30
        )
    except TTSConfigurationError as repaired_error:
        return repaired_error
    return None


def _check_runtime(
    root: Path,
    paths: tuple[Path, Path, Path],
    report: ProgressCallback,
    cancellation: Cancellation,
    *,
    explicit_server: bool,
    allow_download: bool,
    asset_progress: Callable[[AssetProgress], None] | None = None,
) -> None:
    report("Checking MOSS native runtime...")
    try:
        run_runtime_command(
            [str(paths[0]), "--help"], cancellation=cancellation, timeout=30
        )
    except TTSConfigurationError as error:
        repair_error = _repair_runtime_probe(
            root,
            paths,
            report,
            cancellation,
            error,
            explicit_server=explicit_server,
            allow_download=allow_download,
            asset_progress=asset_progress,
        )
        if repair_error is not None:
            raise TTSConfigurationError(
                "MOSS native runtime check failed. "
                f"Model downloads have not started. {repair_error}"
            ) from repair_error


def ensure_moss_cpp(
    model_name: PathInput | None = None,
    *,
    cancellation: Cancellation = None,
    progress: ProgressCallback | None = None,
    root: PathInput | None = None,
    allow_download: bool = False,
    asset_progress: Callable[[AssetProgress], None] | None = None,
) -> tuple[Path, Path, Path]:
    report = progress or (lambda _message: None)
    root = Path(root or installation_root())
    paths = configured_paths(model_name, root=root)
    explicit_server = bool(os.environ.get("VNTTS_MOSS_CPP_EXECUTABLE"))
    explicit_model = bool(
        os.environ.get("VNTTS_MOSS_GGUF")
        or str(model_name or "").lower().endswith(".gguf")
    )
    if explicit_server and explicit_model:
        return paths  # Explicit installations are validated by the backend, never repaired here.
    if root.is_symlink() or root.is_junction():
        raise TTSConfigurationError("Managed OpenMOSS directory must not be an alias")
    if sys.platform != "win32" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise TTSConfigurationError(
            "Automatic MOSS C++ setup currently supports Windows x64. Configure a native server and GGUF model on this platform."
        )
    remaining, required, free = managed_download_space(model_name, root=root)
    if remaining and not allow_download:
        raise MossCppInstallRequired(remaining, required, free)
    if free < required:
        raise TTSConfigurationError(
            "Not enough free disk space for OpenMOSS: "
            f"{required / 1e9:.1f} GB required including working space, "
            f"{free / 1e9:.1f} GB available."
        )
    try:
        with exclusive_advisory_lock(root / "setup.lock"):
            check_runtime_cancelled(cancellation)
            _download_runtime_if_needed(
                root,
                paths,
                report,
                cancellation,
                explicit_server=explicit_server,
                allow_download=allow_download,
                asset_progress=asset_progress,
            )
            _check_runtime(
                root,
                paths,
                report,
                cancellation,
                explicit_server=explicit_server,
                allow_download=allow_download,
                asset_progress=asset_progress,
            )
            if not explicit_model:
                for name, digest, size in MODELS:
                    _download(
                        f"https://huggingface.co/ilintar/moss-tts-local-gguf/resolve/{MODEL_REVISION}/{name}",
                        digest,
                        size,
                        paths[1].parent / name,
                        report,
                        cancellation,
                        allow_download=allow_download,
                        asset_progress=asset_progress,
                    )
            report("MOSS C++ runtime and model files are ready.")
            return paths
    except AdvisoryLockBusyError as error:
        raise TTSConfigurationError(
            "MOSS setup is already running in another window. Wait for it to finish, then retry."
        ) from error
    except OSError as error:
        raise TTSConfigurationError(
            f"MOSS setup failed: {error}. Retry to resume downloaded files."
        ) from error
