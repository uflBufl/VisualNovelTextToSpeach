"""Pinned ZONOS3-Mini GGUF assets, shared with existing Hugging Face caches."""

from collections.abc import Callable
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from sys import platform
from threading import Event

from vntts.huggingface_assets import (
    AssetProgress,
    SnapshotSize,
    with_model_download_progress,
)
from vntts.pocket_model import asset_path, cache_roots
from vntts.runtime_preparation import Cancellation, check_runtime_cancelled
from vntts.services.tts_engine import TTSConfigurationError

MODEL_REPO = "Zyphra/ZONOS3-Mini"
MODEL_REVISION = "2921b8821772b0bd10a04456863d21abf9d2f283"
# Official GGUF files at the pinned revision: filename, SHA-256, byte size.
MODEL_FILES = (
    (
        "gguf/backbone-ptq.gguf",
        "66fceb6d73a8c30bde80249e4112bb308380ab7f3384fa11c8e4048115e4ceec",
        663150624,
    ),
    (
        "gguf/spk-encoder.gguf",
        "9539f340b70be246005403b9c254732e180e85e0b3c57fb1973f0d6bc6c59bdc",
        45385728,
    ),
    (
        "gguf/zac-keep2.gguf",
        "834e5b70b88294afc3c702a478487e0664dcc6b574c16fc6167d72444aabeafd",
        452325440,
    ),
)


def _read_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=24)
def _digest_for_identity(path: Path, identity: tuple[int, ...]) -> str:
    return _read_digest(path)


def _digest(path: Path, identity: tuple[int, ...]) -> str:
    # Windows reports creation time as ctime, so writes can leave this key unchanged.
    if platform == "win32":
        return _read_digest(path)
    return _digest_for_identity(path, identity)


def _identity(path: Path) -> tuple[int, ...]:
    info = path.stat()
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _cached_files(
    *,
    recorded: dict[str, object] | None = None,
    verified: dict[str, object] | None = None,
) -> dict[str, Path]:
    files = {}
    roots = cache_roots()
    for name, digest, size in MODEL_FILES:
        for cache in roots:
            path = asset_path(cache, (MODEL_REPO, MODEL_REVISION, name))
            try:
                identity = _identity(path)
                if identity[2] != size or not path.is_file():
                    continue
                if recorded is not None:
                    if recorded.get(digest) != list(identity):
                        continue
                elif _digest(path, identity) != digest or _identity(path) != identity:
                    continue
            except OSError:
                continue
            if verified is not None:
                verified[digest] = list(identity)
            files[Path(name).name] = path
            break
    return files


def zonos_files_match_record(record: object) -> bool:
    """Check unchanged, previously verified files without reading weights on the UI thread."""
    if platform == "win32":
        return False
    return isinstance(record, dict) and len(_cached_files(recorded=record)) == len(
        MODEL_FILES
    )


def zonos_assets_size() -> SnapshotSize:
    files = _cached_files()
    total = sum(size for _name, _digest, size in MODEL_FILES)
    cached = sum(
        size for name, _digest, size in MODEL_FILES if Path(name).name in files
    )
    return SnapshotSize(
        MODEL_REVISION, total, cached, total - cached, len(MODEL_FILES), len(files)
    )


def zonos_model_files(
    *,
    allow_download: bool = False,
    progress: Callable[[AssetProgress], None] | None = None,
    cancellation: Cancellation = None,
    verified: dict[str, object] | None = None,
) -> dict[str, Path]:
    """Admit checksum-verified local weights; download only on explicit setup."""
    check_runtime_cancelled(cancellation)
    files = _cached_files(verified=verified)
    check_runtime_cancelled(cancellation)
    if len(files) == len(MODEL_FILES):
        return files
    if not allow_download:
        raise TTSConfigurationError(
            "ZONOS3-Mini model files are missing or damaged. "
            "Download ZONOS3-Mini in Settings > Models."
        )
    from vntts.model_download_worker import download_model_snapshot

    missing = [
        name for name, _digest, _size in MODEL_FILES if Path(name).name not in files
    ]
    total = sum(size for _name, _digest, size in MODEL_FILES)
    cached = sum(
        size for name, _digest, size in MODEL_FILES if Path(name).name in files
    )

    def report(event: AssetProgress) -> None:
        check_runtime_cancelled(cancellation)
        if progress is not None:
            progress(
                with_model_download_progress(
                    event, complete_bytes=cached, model_total_bytes=total
                )
            )

    class Cancelled(Event):
        def is_set(self) -> bool:
            check_runtime_cancelled(cancellation)
            return False

    target = cache_roots()[0]
    damaged = {
        name
        for name in missing
        if asset_path(target, (MODEL_REPO, MODEL_REVISION, name)).is_file()
    }
    for force in (False, True):
        names = [name for name in missing if (name in damaged) == force]
        if not names:
            continue
        download_model_snapshot(
            MODEL_REPO,
            revision=MODEL_REVISION,
            cache_dir=target,
            cancelled=cancellation if isinstance(cancellation, Event) else Cancelled(),
            progress=report,
            allow_patterns=names,
            # Repair corrupt complete blobs; preserve ordinary incomplete transfers.
            force_download=force,
            asset="ZONOS3-Mini model",
        )
        cached += sum(size for name, _digest, size in MODEL_FILES if name in names)
    check_runtime_cancelled(cancellation)
    files = _cached_files(verified=verified)
    check_runtime_cancelled(cancellation)
    if len(files) != len(MODEL_FILES):
        raise TTSConfigurationError(
            "ZONOS3-Mini model verification failed. Retry Download in Settings > Models."
        )
    return files
