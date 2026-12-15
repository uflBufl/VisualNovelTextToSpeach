"""Offline Qwen readiness using the same runtime selection as model loading."""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from vntts.huggingface_assets import SnapshotSize, inspect_snapshot
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.runtime.platform import RUNTIME_ENVIRONMENT_VARIABLES
from vntts.speech.runtime.preparation import Cancellation, ProgressCallback

QWEN_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
QWEN_REVISION = "e7dd0585652209fa0d7783659aad4e8a324de11c"
QWEN_CUDA_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
QWEN_CUDA_REVISION = "5d83992436eae1d760afd27aff78a71d676296fc"


def _runtime_selection(
    runtime_directory: str | Path | None,
) -> tuple[str, str | Path | None]:
    explicit = runtime_directory or os.environ.get(
        RUNTIME_ENVIRONMENT_VARIABLES["qwen-tts"]
    )
    if explicit:
        return "qwen-tts", explicit
    return ("moss-tts" if sys.platform == "darwin" else "qwen-tts"), None


def resolve_qwen_runtime_paths(
    runtime_directory: str | Path | None = None,
) -> tuple[Path, Path, Path]:
    from vntts.speech.runtime.paths import resolve_speech_runtime_paths

    backend, directory = _runtime_selection(runtime_directory)
    return resolve_speech_runtime_paths(backend, directory)


def ensure_qwen_runtime(
    *,
    runtime_directory: str | Path | None = None,
    cancellation: Cancellation = None,
    progress: ProgressCallback | None = None,
) -> tuple[Path, Path, Path]:
    from vntts.speech.runtime.installation import ensure_speech_runtime

    backend, directory = _runtime_selection(runtime_directory)
    return ensure_speech_runtime(
        backend,
        runtime_directory=directory,
        cancellation=cancellation,
        progress=progress,
    )


@dataclass(frozen=True)
class QwenAssetsStatus:
    ready: bool
    reason: str
    snapshot: SnapshotSize | None = None


def qwen_assets_status(
    *,
    cache_dir: str | Path,
    metadata_cache_dir: str | Path | None = None,
    runtime_directory: str | Path | None = None,
) -> QwenAssetsStatus:
    """Recheck pinned files and runtime layout without network or installation.

    Snapshot metadata alone is not admission: inspect_snapshot rechecks every
    cached file, so removing a weight invalidates a previously ready model.
    """
    if sys.platform not in {"darwin", "win32"}:
        return QwenAssetsStatus(
            False, "Qwen3-TTS requires Apple Silicon or Windows CUDA"
        )
    try:
        resolve_qwen_runtime_paths(runtime_directory)
    except OSError, TTSConfigurationError:
        return QwenAssetsStatus(False, "Qwen3-TTS runtime is not prepared")
    source, revision = (
        (QWEN_CUDA_MODEL, QWEN_CUDA_REVISION)
        if sys.platform == "win32"
        else (QWEN_MODEL, QWEN_REVISION)
    )
    try:
        snapshot = inspect_snapshot(
            source,
            revision=revision,
            cache_dir=cache_dir,
            metadata_cache_dir=metadata_cache_dir,
            token=False,
            local_files_only=True,
        )
    except OSError, ValueError:
        return QwenAssetsStatus(False, "Qwen3-TTS cached model metadata is unavailable")
    if not snapshot.cached_files == snapshot.total_files > 0:
        return QwenAssetsStatus(
            False, "Qwen3-TTS model files are not prepared", snapshot
        )
    return QwenAssetsStatus(True, "Qwen3-TTS is ready", snapshot)
