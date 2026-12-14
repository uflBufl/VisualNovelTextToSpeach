"""Isolated speech-model workers with typed framed PCM streaming."""

from __future__ import annotations

import errno
import importlib
import json
import logging
import math
import os
import platform
import queue
import subprocess
import sys
import threading
import traceback
import uuid
from collections import deque
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass, field
from io import BytesIO
from itertools import chain
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypeGuard, cast

import numpy as np
from numpy.typing import NDArray

from vntts.audio_output import (
    AudioOutput,
    StreamingAudioStream,
    playback_cancelled,
    playback_error_status,
    resolve_audio_output,
    sanitize_playback_audio,
    stream_underflowed,
)
from vntts.cleanup import attempt_cleanup, cleanup_on_exit
from vntts.fish_backend import (
    FISH_NARRATOR,
    FishTTSVoiceRouterBackend,
    load_fish_cuda,
)
from vntts.fish_batch import FISH_MAX_BATCH_SIZE
from vntts.fish_context import validate_fish_instruction
from vntts.fish_cuda_memory import fish_cuda_memory_metrics
from vntts.fish_model import (
    fish_gguf_requested,
    fish_model_bits,
    fish_model_identity,
    fish_model_source,
)
from vntts.huggingface_assets import AssetProgress
from vntts.json_types import is_json_object
from vntts.model_activity import ModelActivity, begin_model_activity
from vntts.moss_delay_backend import MossTTSDelayVoiceRouterBackend
from vntts.playback import (
    PlaybackOutcome,
    PlaybackStatus,
    PreparedPlayback,
    ReplayAudioCapture,
    announcement_chunks,
    outcome_for_prepared,
)
from vntts.playback_observer import playback_preparation_context
from vntts.qwen_backend import QWEN_CUDA_MODEL, QWEN_MODEL, QwenTTSVoiceRouterBackend
from vntts.runtime_paths import (
    RUNTIME_ENVIRONMENT_VARIABLES,
    get_bundle_root,
    is_bundled_path,
    resolve_speech_runtime_root,
)
from vntts.runtime_platform import (
    is_windows_x64,
    runtime_project_name,
    uses_chatterbox_mlx,
)
from vntts.runtime_preparation import Cancellation, check_runtime_cancelled
from vntts.services.tts_engine import SpeechRuntimeError
from vntts.speech_backend import (
    ChatterboxNanoVoiceRouterBackend,
    MossTTSVoiceRouterBackend,
    PocketTTSVoiceRouterBackend,
    TTSConfigurationError,
    TTSSynthesisError,
    pocket_voice_reference_identifier,
    resolve_pocket_voice_source,
    validate_speed,
    validate_volume,
)
from vntts.speech_backend_contract import SpeechBackendCapabilities
from vntts.speech_worker_bootstrap import (
    FRAME_LENGTH,
    WritableBinaryStream,
    cancellable_commands,
    report_failure,
)
from vntts.speech_worker_bootstrap import (
    write_frame as _write_frame,
)
from vntts.speech_worker_messages import (
    FrameDocument,
    RegistryDocument,
    RemotePreparedSpeech,
    SynthesisDiagnosticsDocument,
    SynthesisLimitsDocument,
    SynthesisResultDocument,
    SynthesisTimingDocument,
    VoiceDocument,
)
from vntts.synthesis import (
    SynthesisCachePolicy,
    SynthesisChunk,
    SynthesisChunkStream,
    SynthesisCompletion,
    SynthesisDiagnostics,
    SynthesisLimits,
    SynthesisRequest,
    SynthesisResult,
    SynthesisTiming,
)
from vntts.voices import (
    ZONOS_AUTO_SPEAKER,
    CharacterVoice,
    CharacterVoiceRegistry,
    normalize_character_name,
)
from vntts.zonos_backend import (
    ZONOS_ANNOUNCEMENT_PROFILE,
    ZONOS_MODEL_IDENTITY,
    ZonosTTSVoiceRouterBackend,
)

if TYPE_CHECKING:
    from vntts import chatterbox_mlx_host
    from vntts.fish_gguf_backend import FishGgufVoiceRouterBackend
    from vntts.moss_cpp_backend import MossCppVoiceRouterBackend
    from vntts.runtime_ownership import RuntimeUse
    from vntts.speech_backend_contract import SpeechBackend


def _worker_bootstrap(backend: str) -> str:
    module = (
        "vntts.chatterbox_mlx_worker"
        if backend == "chatterbox-nano" and uses_chatterbox_mlx()
        else "vntts.speech_worker_bootstrap"
    )
    return (
        "import sys;"
        "source=sys.argv.pop(1);"
        "source and sys.path.insert(0,source);"
        f"from {module} import main;"
        "raise SystemExit(main())"
    )


_COMMON_REQUIRED_MODULES = (
    "numpy",
    "scipy",
    "platformdirs",
    "vntts_artifacts",
    "durable_file",
)
_REQUIRED_MODULES = {
    "pocket-tts": _COMMON_REQUIRED_MODULES
    + ("pocket_tts", "torch", "safetensors", "tokenizers"),
    "chatterbox-nano": _COMMON_REQUIRED_MODULES
    + (
        "chatterbox",
        "torch",
        "torchaudio",
        "transformers",
        "tokenizers",
        "safetensors",
    ),
    "moss-tts": _COMMON_REQUIRED_MODULES
    + (
        "mlx.core",
        "mlx_audio",
        "transformers",
        "tokenizers",
        "safetensors",
    ),
    "qwen-tts": _COMMON_REQUIRED_MODULES
    + (
        ("soundfile", "qwen_tts", "torch", "torchaudio")
        if sys.platform == "win32"
        else ("mlx.core", "mlx_audio", "transformers", "tokenizers", "safetensors")
    ),
    "fish-s2-pro": _COMMON_REQUIRED_MODULES
    + (
        "mlx.core",
        "mlx_audio.tts.models.fish_qwen3_omni",
        "transformers",
        "tokenizers",
        "safetensors",
    ),
    "zonos3-mini": _COMMON_REQUIRED_MODULES
    + (
        "mlx.core",
        "torch",
        "zonos3",
        "zonos3_mlx",
        "gguf",
        "zyphra_textnorm",
        "soundfile",
    ),
    "moss-tts-delay": _COMMON_REQUIRED_MODULES
    + ("torch", "transformers", "tokenizers", "safetensors"),
}
_BACKEND_CLASSES: dict[
    str, type[SpeechBackend] | type[MossTTSDelayVoiceRouterBackend]
] = {
    "pocket-tts": PocketTTSVoiceRouterBackend,
    "chatterbox-nano": ChatterboxNanoVoiceRouterBackend,
    "moss-tts": MossTTSVoiceRouterBackend,
    "qwen-tts": QwenTTSVoiceRouterBackend,
    "fish-s2-pro": FishTTSVoiceRouterBackend,
    "zonos3-mini": ZonosTTSVoiceRouterBackend,
    "moss-tts-delay": MossTTSDelayVoiceRouterBackend,
}
_CAPABILITIES = {
    name: backend.capabilities for name, backend in _BACKEND_CLASSES.items()
}

WorkerFrame: TypeAlias = tuple[FrameDocument, bytes]


WorkerOptions: TypeAlias = dict[str, object]
RuntimePaths: TypeAlias = tuple[Path, Path, Path]
ProcessFactory: TypeAlias = Callable[..., object]
PlaybackGuard: TypeAlias = Callable[[], bool] | None
WarmupProgress: TypeAlias = Callable[[int, int, str], None]
StartupProgress: TypeAlias = Callable[[str], None] | None


class FatalSpeechWorkerError(TTSSynthesisError):
    """The worker cannot safely accept another synthesis request."""


def _fatal_cuda_error(error: Exception) -> bool:
    message = str(error).lower()
    return (
        isinstance(error, RuntimeError)
        and "cuda" in message
        and any(
            marker in message
            for marker in (
                "device-side assert",
                "illegal memory access",
                "misaligned address",
                "launch failure",
                "context is destroyed",
            )
        )
    )


class _ReadableBinaryStream(Protocol):
    def read(self, size: int = -1) -> bytes: ...


class _LineReadableBinaryStream(Protocol):
    def readline(self, size: int = -1) -> bytes: ...


class _ProcessControls(Protocol):
    def poll(self) -> int | None: ...

    def wait(self, timeout: float | None = None) -> int: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...


class WorkerProcess(_ProcessControls, Protocol):
    stdin: WritableBinaryStream | None
    stdout: _ReadableBinaryStream | None
    stderr: _LineReadableBinaryStream | None


WorkerMessage: TypeAlias = tuple[WorkerProcess, FrameDocument, bytes]


class _RetainedBackend(Protocol):
    @property
    def process(self) -> _ProcessControls | None: ...

    registry: CharacterVoiceRegistry
    narrator_reference: str | Path | None
    startup_cancellation: Cancellation
    startup_progress: StartupProgress

    def shutdown(self) -> None: ...

    def set_volume(self, volume: object) -> None: ...


class _WorkerBackend(Protocol):
    registry: CharacterVoiceRegistry
    narrator_reference: str | Path | None
    sample_rate: int

    def render(self, request: SynthesisRequest) -> SynthesisChunkStream: ...

    def prime(self, voice: str) -> bool: ...

    def set_live_mode_active(self, active: bool) -> bool: ...


WorkerBackendFactory: TypeAlias = Callable[..., object]


def _is_document(value: object) -> TypeGuard[FrameDocument]:
    return is_json_object(value)


def _required_text(document: Mapping[str, object], field: str) -> str:
    value = document[field]
    if not isinstance(value, str):
        raise TTSConfigurationError(f"Speech worker {field} must be text")
    return value


def _fish_instruction(backend: str, value: object) -> str | None:
    if value is not None and backend != "fish-s2-pro":
        raise TTSConfigurationError("Scene instructions require Fish S2 Pro")
    try:
        return validate_fish_instruction(value)
    except ValueError as error:
        raise TTSConfigurationError(str(error)) from error


_ASSET_COUNTS = (
    "completed_bytes",
    "total_bytes",
    "completed_files",
    "total_files",
    "reconstructed_bytes",
    "percent",
)


def _asset_progress_document(event: AssetProgress) -> FrameDocument:
    return {
        "type": "asset_transfer",
        "phase": event.phase,
        "asset": event.asset,
        **{name: getattr(event, name) for name in _ASSET_COUNTS},
        "model_bytes": list(event.model_bytes)
        if event.model_bytes is not None
        else None,
    }


def _asset_progress_value(document: Mapping[str, object]) -> AssetProgress:
    counts: list[int | None] = []
    for name in _ASSET_COUNTS:
        value = document.get(name)
        if value is not None and (type(value) is not int or value < 0):
            raise TTSConfigurationError(f"Speech worker {name} must be nonnegative")
        counts.append(value)
    model_bytes = document.get("model_bytes")
    if model_bytes is not None and (
        not isinstance(model_bytes, list)
        or len(model_bytes) != 2
        or any(type(value) is not int or value < 0 for value in model_bytes)
    ):
        raise TTSConfigurationError("Speech worker model_bytes is malformed")
    return AssetProgress(
        phase=_required_text(document, "phase"),
        asset=_required_text(document, "asset"),
        completed_bytes=counts[0],
        total_bytes=counts[1],
        completed_files=counts[2],
        total_files=counts[3],
        reconstructed_bytes=counts[4],
        percent=counts[5],
        model_bytes=(model_bytes[0], model_bytes[1])
        if model_bytes is not None
        else None,
    )


def _required_integer(document: Mapping[str, object], field: str) -> int:
    value = document[field]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TTSConfigurationError(f"Speech worker {field} must be an integer")
    return value


def _optional_seed(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _is_cancellation(value: object) -> TypeGuard[Cancellation]:
    return value is None or callable(value) or callable(getattr(value, "is_set", None))


def _is_startup_progress(value: object) -> TypeGuard[StartupProgress]:
    return value is None or callable(value)


def _required_float(document: Mapping[str, object], field: str) -> float:
    value = document[field]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TTSConfigurationError(f"Speech worker {field} must be a number")
    return float(value)


def _chunk_shape(document: Mapping[str, object]) -> tuple[int, ...]:
    value = document["shape"]
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise TTSConfigurationError("Speech worker chunk shape is malformed")
    return tuple(value)


def _document_value(value: object, label: str) -> FrameDocument:
    if not _is_document(value):
        raise TTSConfigurationError(f"Speech worker {label} is malformed")
    return value


def _voice_document(value: object) -> VoiceDocument:
    document = _document_value(value, "voice registry")
    aliases = document.get("aliases", ())
    references = document.get("references", ())
    reference_root = document.get("reference_root")
    if (
        not isinstance(aliases, list)
        or not all(isinstance(item, str) for item in aliases)
        or not isinstance(references, list)
        or not all(isinstance(item, str) for item in references)
        or reference_root is not None
        and not isinstance(reference_root, str)
    ):
        raise TTSConfigurationError("Speech worker voice registry is malformed")
    return {
        "character": _required_text(document, "character"),
        "speaker": _required_text(document, "speaker"),
        "aliases": aliases,
        "references": references,
        "reference_root": reference_root,
        "reference_transcript": (
            _required_text(document, "reference_transcript")
            if document.get("reference_transcript") is not None
            else None
        ),
    }


def _registry_document(value: object) -> RegistryDocument:
    document = _document_value(value, "voice registry")
    voices = document.get("voices", ())
    assignments = document.get("assignments", {})
    if not isinstance(voices, list) or not _is_document(assignments):
        raise TTSConfigurationError("Speech worker voice registry is malformed")
    return {
        "voices": [_voice_document(item) for item in voices],
        "assignments": {
            character: None if item is None else _voice_document(item)
            for character, item in assignments.items()
        },
    }


def _worker_options(value: object) -> WorkerOptions:
    if value is None:
        return {}
    document = _document_value(value, "options")
    return dict(document)


def _result_document_value(value: object) -> SynthesisResultDocument:
    document = _document_value(value, "render result")
    limits = _document_value(document.get("limits"), "render result limits")
    timing = _document_value(document.get("timing"), "render result timing")
    diagnostics = _document_value(
        document.get("diagnostics"), "render result diagnostics"
    )
    max_tokens = limits.get("max_tokens")
    max_audio_seconds = limits.get("max_audio_seconds")
    first_chunk_ms = timing.get("first_chunk_ms")
    seed = diagnostics.get("seed")
    if (
        max_tokens is not None
        and (not isinstance(max_tokens, int) or isinstance(max_tokens, bool))
        or max_audio_seconds is not None
        and not isinstance(max_audio_seconds, float)
        or first_chunk_ms is not None
        and not isinstance(first_chunk_ms, float)
        or not isinstance(timing.get("total_ms"), float)
        or seed is not None
        and (not isinstance(seed, int) or isinstance(seed, bool))
    ):
        raise TTSConfigurationError("Speech worker render result is malformed")
    try:
        sample_rate = _required_integer(document, "sample_rate")
        completion = _required_text(document, "completion")
        total_ms = _required_float(timing, "total_ms")
        backend = _required_text(diagnostics, "backend")
        cache_source = _required_text(diagnostics, "cache_source")
        generation_profile = _required_text(diagnostics, "generation_profile")
        chunk_count = _required_integer(diagnostics, "chunk_count")
        sample_count = _required_integer(diagnostics, "sample_count")
    except KeyError as error:
        raise TTSConfigurationError(
            "Speech worker render result is malformed"
        ) from error
    return {
        "sample_rate": sample_rate,
        "completion": completion,
        "limits": {
            "max_tokens": max_tokens,
            "max_audio_seconds": max_audio_seconds,
        },
        "timing": {"first_chunk_ms": first_chunk_ms, "total_ms": total_ms},
        "diagnostics": {
            "backend": backend,
            "cache_source": cache_source,
            "generation_profile": generation_profile,
            "seed": seed,
            "chunk_count": chunk_count,
            "sample_count": sample_count,
        },
    }


def _backend_factory(value: object) -> WorkerBackendFactory:
    if not callable(value):
        raise TTSConfigurationError("Speech worker backend factory is malformed")
    return value


def _is_worker_backend(value: object) -> TypeGuard[_WorkerBackend]:
    return (
        hasattr(value, "registry")
        and hasattr(value, "narrator_reference")
        and isinstance(sample_rate := getattr(value, "sample_rate", None), int)
        and not isinstance(sample_rate, bool)
        and callable(getattr(value, "render", None))
        and callable(getattr(value, "prime", None))
        and callable(getattr(value, "set_live_mode_active", None))
    )


def _has_process_controls(value: object) -> TypeGuard[_ProcessControls]:
    return all(
        callable(getattr(value, name, None))
        for name in ("poll", "wait", "terminate", "kill")
    )


def _is_worker_process(value: object) -> TypeGuard[WorkerProcess]:
    if not _has_process_controls(value):
        return False
    for name, methods in (
        ("stdin", ("write", "flush")),
        ("stdout", ("read",)),
        ("stderr", ("readline",)),
    ):
        if not hasattr(value, name):
            return False
        stream = getattr(value, name)
        if stream is not None and not all(
            callable(getattr(stream, method, None)) for method in methods
        ):
            return False
    return True


def _read_exact(stream: _ReadableBinaryStream, size: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_frame(stream: _ReadableBinaryStream) -> WorkerFrame | None:
    prefix = _read_exact(stream, FRAME_LENGTH.size)
    if prefix is None:
        return None
    header_size = FRAME_LENGTH.unpack(prefix)[0]
    if not 0 < header_size <= 1_000_000:
        raise ValueError("Speech worker emitted an invalid frame header")
    header_bytes = _read_exact(stream, header_size)
    if header_bytes is None:
        raise EOFError("Speech worker frame header was truncated")
    document = json.loads(header_bytes.decode("utf-8"))
    if not _is_document(document):
        raise ValueError("Speech worker emitted an invalid frame header")
    payload_size = document.pop("payload_bytes", 0)
    if (
        not isinstance(payload_size, int)
        or isinstance(payload_size, bool)
        or not 0 <= payload_size <= 512_000_000
    ):
        raise ValueError("Speech worker emitted an invalid payload size")
    payload = _read_exact(stream, payload_size)
    if payload is None:
        raise EOFError("Speech worker frame payload was truncated")
    return document, payload


def _runtime_paths(
    backend: str, runtime_directory: str | Path | None = None
) -> RuntimePaths:
    if backend not in _BACKEND_CLASSES:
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


def resolve_speech_runtime_paths(
    backend: str, runtime_directory: str | Path | None = None
) -> RuntimePaths:
    """Resolve one isolated backend runtime without starting its worker."""
    return _runtime_paths(backend, runtime_directory)


def probe_speech_runtime(
    backend: str,
    paths: RuntimePaths,
    *,
    cancellation: Cancellation = None,
    runtime_use: RuntimeUse | None = None,
) -> FrameDocument:
    """Use the real worker import/provenance gate without loading model weights."""
    from vntts.runtime_ownership import claim_runtime
    from vntts.runtime_preparation import run_runtime_command

    root, interpreter, site = paths
    request = BytesIO()
    _write_frame(
        request,
        {
            "type": "runtime_probe",
            "backend": backend,
            "runtime_site": str(site),
        },
    )
    bundle_root = get_bundle_root()
    use: RuntimeUse | None = runtime_use or claim_runtime(backend, root)
    try:
        # Cache the imports during Models preparation for later playback.
        # Bundled and externally managed runtimes must stay read-only.
        bytecode_flags = [] if use is not None and bundle_root is None else ["-B"]
        output = run_runtime_command(
            [
                str(interpreter),
                "-I",
                *bytecode_flags,
                "-u",
                "-c",
                _worker_bootstrap(backend),
                "" if bundle_root else str(Path(__file__).resolve().parents[1]),
            ],
            cancellation=cancellation,
            input_bytes=request.getvalue(),
            timeout=120,
            runtime_use=use,
        )
    finally:
        if runtime_use is None and use is not None:
            use.close()
    frame = _read_frame(BytesIO(output))
    health: FrameDocument = frame[0] if frame else {}
    if health.get("type") != "runtime_health":
        raise TTSConfigurationError(
            "Speech runtime verification failed; installation was not accepted."
        )
    _validate_worker_runtime(health, backend, paths)
    return health


def _validate_worker_runtime(
    health: FrameDocument, backend: str, paths: RuntimePaths
) -> None:
    if health.get("backend") != backend:
        raise SpeechRuntimeError(
            "Speech runtime verification failed: unexpected backend."
        )
    root, interpreter, site = paths
    for key, expected in (
        ("interpreter", interpreter),
        ("prefix", root),
        ("runtime_site", site),
    ):
        reported = health.get(key)
        if (
            not isinstance(reported, str)
            or not reported
            or Path(reported).resolve() != expected.resolve()
        ):
            raise SpeechRuntimeError(
                f"Speech runtime verification failed: unexpected {key}."
            )


def _serialize_voice(voice: CharacterVoice) -> VoiceDocument:
    return {
        "character": voice.character,
        "speaker": voice.speaker,
        "aliases": list(voice.aliases),
        "references": [str(value) for value in voice.references],
        "reference_transcript": voice.reference_transcript,
        "reference_root": (
            None if voice.reference_root is None else str(voice.reference_root)
        ),
    }


def _serialize_registry(registry: CharacterVoiceRegistry) -> RegistryDocument:
    return {
        "voices": [_serialize_voice(voice) for voice in registry.unique_voices()],
        "assignments": {
            character: None if voice is None else _serialize_voice(voice)
            for character, voice in registry.assignments.items()
        },
    }


def _voice_from_document(value: VoiceDocument) -> CharacterVoice:
    references = tuple(
        Path(item).expanduser().resolve() for item in value["references"]
    )
    reference_root = value["reference_root"]
    return CharacterVoice(
        character=value["character"],
        speaker=value["speaker"],
        aliases=tuple(value["aliases"]),
        references=references,
        reference_transcript=value["reference_transcript"],
        reference_root=(
            None
            if reference_root is None
            else Path(reference_root).expanduser().resolve()
        ),
    )


def _registry_from_document(document: RegistryDocument) -> CharacterVoiceRegistry:
    registry = CharacterVoiceRegistry(
        [_voice_from_document(value) for value in document["voices"]]
    )
    registry.assignments = {
        character: None if value is None else _voice_from_document(value)
        for character, value in document["assignments"].items()
    }
    return registry


def _result_document(result: SynthesisResult) -> SynthesisResultDocument:
    return {
        "sample_rate": result.sample_rate,
        "completion": result.completion.value,
        "limits": SynthesisLimitsDocument(
            max_tokens=result.limits.max_tokens,
            max_audio_seconds=result.limits.max_audio_seconds,
        ),
        "timing": SynthesisTimingDocument(
            first_chunk_ms=result.timing.first_chunk_ms,
            total_ms=result.timing.total_ms,
        ),
        "diagnostics": SynthesisDiagnosticsDocument(
            backend=result.diagnostics.backend,
            cache_source=result.diagnostics.cache_source,
            generation_profile=result.diagnostics.generation_profile,
            seed=result.diagnostics.seed,
            chunk_count=result.diagnostics.chunk_count,
            sample_count=result.diagnostics.sample_count,
        ),
    }


def _synthesis_request_from_document(
    document: FrameDocument, backend: str, cancellation: threading.Event | None = None
) -> SynthesisRequest:
    return SynthesisRequest(
        voice=_required_text(document, "voice"),
        text=_required_text(document, "text"),
        seed=_optional_seed(document.get("seed")),
        cancellation=cancellation,
        generation_profile=_required_text(document, "generation_profile"),
        cache_policy=SynthesisCachePolicy(_required_text(document, "cache_policy")),
        instruction=_fish_instruction(backend, document.get("instruction")),
    )


def _result_from_document(
    document: SynthesisResultDocument, chunks: Sequence[NDArray[np.float32]]
) -> SynthesisResult:
    pcm = (
        np.concatenate(chunks, axis=0) if chunks else np.empty((0, 1), dtype=np.float32)
    )
    return SynthesisResult(
        pcm=pcm,
        sample_rate=document["sample_rate"],
        completion=SynthesisCompletion(document["completion"]),
        limits=SynthesisLimits(**document["limits"]),
        timing=SynthesisTiming(**document["timing"]),
        diagnostics=SynthesisDiagnostics(**document["diagnostics"]),
    )


def _module_health(
    runtime_site: str | Path, names: Sequence[str]
) -> dict[str, dict[str, str]]:
    runtime_site = Path(runtime_site).resolve()
    modules = {}
    for name in names:
        module = importlib.import_module(name)
        module_file = getattr(module, "__file__", None)
        if not isinstance(module_file, str):
            raise TTSConfigurationError(
                f"Isolated runtime loaded {name} without an import origin"
            )
        origin = Path(module_file).resolve()
        try:
            origin.relative_to(runtime_site)
        except ValueError as error:
            raise TTSConfigurationError(
                f"Isolated runtime loaded {name} from outside its environment: {origin}"
            ) from error
        module_version = str(getattr(module, "__version__", "unknown"))
        if name == "pocket_tts":
            from vntts.pocket_model import verify_pocket_runtime_version

            module_version = verify_pocket_runtime_version()
        modules[name] = {"origin": str(origin), "version": module_version}
    return modules


def clear_voice_memory_caches(backend: object) -> None:
    """Invalidate local voice state without stopping an active speech worker."""
    for name in ("audio_cache", "voice_states", "prompt_audio_codes", "conditionals"):
        clear = getattr(getattr(backend, name, None), "clear", None)
        if callable(clear):
            clear()


def _backend_runtime_metadata(backend: object) -> FrameDocument:
    device = str(getattr(backend, "device", "unknown"))
    metadata: FrameDocument = {
        "device": device,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    mlx_module = getattr(backend, "_mlx", None)
    if mlx_module is not None:
        # Inspect the loaded worker's selection, not just GPU availability.
        try:
            selected = mlx_module.default_device()
            if selected.type == mlx_module.cpu:
                metadata["device"] = "cpu"
                return metadata
            if selected.type != mlx_module.gpu:
                return metadata
            metadata["device"] = "gpu"
            if device == "cuda":
                metadata["device"] = "cuda"
            elif mlx_module.metal.is_available():
                metadata["device"] = "metal"
        except AttributeError, OSError, RuntimeError, TypeError, ValueError:
            return metadata
        try:
            info = mlx_module.device_info(selected)
            name = info.get("device_name") if isinstance(info, dict) else None
            if isinstance(name, str) and name.strip():
                metadata["accelerator"] = {"name": name.strip()}
        except AttributeError, OSError, RuntimeError, TypeError, ValueError:
            pass
        return metadata
    torch_module = getattr(backend, "torch", None)
    if device != "cuda" or torch_module is None:
        return metadata
    accelerator: FrameDocument = {
        "runtime": str(getattr(getattr(torch_module, "version", None), "cuda", None)),
    }
    try:
        index = int(torch_module.cuda.current_device())
        properties = torch_module.cuda.get_device_properties(index)
        accelerator.update(
            {
                "device_index": index,
                "name": str(properties.name),
                "total_memory_bytes": int(properties.total_memory),
                "capability": list(torch_module.cuda.get_device_capability(index)),
            }
        )
    except AttributeError, RuntimeError, TypeError, ValueError:
        accelerator["inspection"] = "unavailable"
    metadata["accelerator"] = accelerator
    return metadata


@contextmanager
def _observe_worker_preparation(
    command: FrameDocument, output: WritableBinaryStream
) -> Generator[None, None, None]:
    if command.get("observe_preparation") is not True:
        yield
        return

    def report(phase: str) -> None:
        if phase not in {"preparing-voice", "generating-first-chunk"}:
            return
        _write_frame(
            output,
            {
                "type": "preparation-phase",
                "request_id": command.get("request_id"),
                "phase": phase,
            },
        )

    token = playback_preparation_context.set(report)
    try:
        yield
    finally:
        playback_preparation_context.reset(token)


def _worker_commands(
    stream: _ReadableBinaryStream, backend: str
) -> Iterator[tuple[FrameDocument, threading.Event | None]]:
    def read_command() -> FrameDocument | None:
        frame = _read_frame(stream)
        return frame[0] if frame is not None else None

    if backend == "fish-s2-pro":
        yield from cancellable_commands(read_command)
    else:
        while (command := read_command()) is not None:
            yield command, None


def worker_main(
    *,
    input_stream: _ReadableBinaryStream | None = None,
    output_stream: WritableBinaryStream | None = None,
    backend_classes: Mapping[str, object] | None = None,
    required_modules: Mapping[str, Sequence[str]] | None = None,
) -> int:
    protocol_out = output_stream or sys.stdout.buffer
    protocol_in = input_stream or sys.stdin.buffer
    backend_classes = backend_classes or _BACKEND_CLASSES
    required_modules = required_modules or _REQUIRED_MODULES
    checking_runtime = False
    try:
        initialized = _read_frame(protocol_in)
        if initialized is None:
            return 2
        document, _payload = initialized
        if document.get("type") not in {"initialize", "runtime_probe"}:
            raise TTSConfigurationError("Speech worker expected initialization")
        backend_name = _required_text(document, "backend")
        runtime_site = Path(_required_text(document, "runtime_site")).resolve()
        trace_fish = (
            backend_name == "fish-s2-pro" and document.get("fish_startup_trace") is True
        )

        def report_stage(stage: str) -> None:
            _write_frame(
                protocol_out,
                {
                    "type": "fish-startup",
                    "stage": stage,
                    "memory": fish_cuda_memory_metrics(),
                },
            )

        if trace_fish:
            report_stage("launch")
        checking_runtime = True
        with redirect_stdout(sys.stderr):
            names = required_modules[backend_name]
            if (
                backend_name == "fish-s2-pro"
                and is_windows_x64()
                and "mlx.core" in names
            ):
                load_fish_cuda()
                if trace_fish:
                    report_stage("cuda")
                if document["type"] == "runtime_probe":
                    from vntts.fish_cuda import probe_fish_cuda_kernel

                    probe_fish_cuda_kernel()
            modules = _module_health(runtime_site, names)
            if trace_fish:
                report_stage("imports")
        checking_runtime = False
        if document["type"] == "runtime_probe":
            _write_frame(
                protocol_out,
                {
                    "type": "runtime_health",
                    "backend": backend_name,
                    "interpreter": str(Path(sys.executable).resolve()),
                    "prefix": str(Path(sys.prefix).resolve()),
                    "runtime_site": str(runtime_site),
                    "modules": modules,
                },
            )
            return 0
        registry_document = _registry_document(document["registry"])
        registry = _registry_from_document(registry_document)
        options = _worker_options(document.get("options"))
        if trace_fish:
            options["startup_stage"] = report_stage
        asset_progress_lock = threading.Lock()
        for key, value in tuple(options.items()):
            if key.endswith("_directory") and value is not None:
                if not isinstance(value, (str, Path)):
                    raise TTSConfigurationError(
                        f"Speech worker option {key} must be a path"
                    )
                options[key] = Path(value).expanduser().resolve()
        if (
            backend_name in {"moss-tts", "qwen-tts", "zonos3-mini", "fish-s2-pro"}
            and document.get("asset_progress") is True
        ):

            def report_asset(message: str) -> None:
                with asset_progress_lock:
                    _write_frame(
                        protocol_out, {"type": "asset_progress", "message": message}
                    )

            options["asset_progress"] = report_asset
        if (
            backend_name in {"qwen-tts", "zonos3-mini"}
            and document.get("model_progress") is True
        ):

            def report_model(event: AssetProgress) -> None:
                with asset_progress_lock:
                    _write_frame(protocol_out, _asset_progress_document(event))

            options["model_progress"] = report_model
        with redirect_stdout(sys.stderr):
            candidate = _backend_factory(backend_classes[backend_name])(
                registry, **options
            )
        if not _is_worker_backend(candidate):
            raise TTSConfigurationError("Speech worker backend is malformed")
        backend = candidate
        fish_cuda = (
            backend_name == "fish-s2-pro" and getattr(backend, "device", None) == "cuda"
        )
        _write_frame(
            protocol_out,
            {
                "type": "health",
                "backend": backend_name,
                "interpreter": str(Path(sys.executable).resolve()),
                "prefix": str(Path(sys.prefix).resolve()),
                "runtime_site": str(runtime_site),
                "sample_rate": backend.sample_rate,
                "modules": modules,
                **_backend_runtime_metadata(backend),
            },
        )
        for command, cancelled in _worker_commands(protocol_in, backend_name):
            command_type = command.get("type")
            if command_type == "shutdown":
                return 0
            request_id = command.get("request_id")
            try:
                next_registry = _registry_document(command["registry"])
                backend.registry = _registry_from_document(next_registry)
                narrator_reference = command.get("narrator_reference")
                if narrator_reference is not None and not isinstance(
                    narrator_reference, (str, Path)
                ):
                    raise TTSConfigurationError(
                        "Speech worker narrator_reference must be text or a path"
                    )
                if (
                    next_registry != registry_document
                    or narrator_reference != backend.narrator_reference
                ):
                    clear_voice_memory_caches(backend)
                registry_document = next_registry
                backend.narrator_reference = narrator_reference
                if fish_cuda and command_type in {"render", "render-batch"}:
                    # Preserve a baseline even if synthesis never emits a chunk.
                    _write_frame(
                        protocol_out,
                        {
                            "type": "fish-memory",
                            "request_id": request_id,
                            "memory": fish_cuda_memory_metrics(),
                        },
                    )
                if command_type in {"render", "synthesis-key"}:
                    request = _synthesis_request_from_document(
                        command, backend_name, cancelled
                    )
                    if command_type == "synthesis-key":
                        identity = getattr(backend, "synthesis_key", None)
                        with redirect_stdout(sys.stderr):
                            value = identity(request) if callable(identity) else None
                        _write_frame(
                            protocol_out,
                            {
                                "type": "synthesis-key",
                                "request_id": request_id,
                                "value": value,
                            },
                        )
                        continue
                    with (
                        redirect_stdout(sys.stderr),
                        _observe_worker_preparation(command, protocol_out),
                    ):
                        source = command.get("pocket_voice_source")
                        prepare_started = monotonic() if fish_cuda else 0.0
                        if source is None:
                            rendered = backend.render(request)
                        else:
                            if backend_name != "pocket-tts":
                                raise TTSConfigurationError(
                                    "Only Pocket TTS accepts a resolved voice source"
                                )
                            source_document = _document_value(
                                source, "Pocket voice source"
                            )
                            voice_key = _required_text(source_document, "voice_key")
                            reference = _required_text(source_document, "source")
                            if not voice_key or not reference:
                                raise TTSConfigurationError(
                                    "Pocket voice source is empty"
                                )
                            render = getattr(backend, "render_with_voice_source")
                            rendered = render(request, (voice_key, reference))
                        if fish_cuda:
                            _write_frame(
                                protocol_out,
                                {
                                    "type": "fish-request-prepared",
                                    "request_id": request_id,
                                    "reference_audio_ms": getattr(
                                        backend, "last_reference_audio_ms", None
                                    ),
                                    "elapsed_ms": (monotonic() - prepare_started)
                                    * 1000,
                                    "memory": fish_cuda_memory_metrics(),
                                },
                            )
                        for chunk in rendered:
                            pcm = np.asarray(chunk.pcm, dtype=np.float32, order="C")
                            _write_frame(
                                protocol_out,
                                {
                                    "type": "chunk",
                                    "request_id": request_id,
                                    "sample_rate": chunk.sample_rate,
                                    "index": chunk.index,
                                    "elapsed_ms": chunk.elapsed_ms,
                                    "shape": list(pcm.shape),
                                    **(
                                        {"memory": fish_cuda_memory_metrics()}
                                        if fish_cuda and chunk.index == 0
                                        else {}
                                    ),
                                },
                                pcm.tobytes(order="C"),
                            )
                    _write_frame(
                        protocol_out,
                        {
                            "type": "result",
                            "request_id": request_id,
                            "result": _result_document(rendered.result),
                            **(
                                {"memory": fish_cuda_memory_metrics()}
                                if fish_cuda
                                else {}
                            ),
                        },
                    )
                elif command_type == "render-batch":
                    lanes = command.get("requests")
                    if (
                        backend_name != "fish-s2-pro"
                        or not isinstance(lanes, list)
                        or not 1 <= len(lanes) <= FISH_MAX_BATCH_SIZE
                    ):
                        raise TTSConfigurationError(
                            "Only Fish S2 Pro accepts batches of 1 to "
                            f"{FISH_MAX_BATCH_SIZE} requests"
                        )
                    requests = [
                        _synthesis_request_from_document(
                            _document_value(lane, "batch request"), backend_name
                        )
                        for lane in lanes
                    ]
                    with redirect_stdout(sys.stderr):
                        results = getattr(backend, "render_batch")(requests)
                    memory = {"memory": fish_cuda_memory_metrics()} if fish_cuda else {}
                    for lane, result in enumerate(results):
                        pcm = np.asarray(result.pcm, dtype=np.float32, order="C")
                        _write_frame(
                            protocol_out,
                            {
                                "type": "batch-lane",
                                "request_id": request_id,
                                "lane": lane,
                                "shape": list(pcm.shape),
                                "result": _result_document(result),
                                **memory,
                            },
                            pcm.tobytes(order="C"),
                        )
                    _write_frame(
                        protocol_out, {"type": "result", "request_id": request_id}
                    )
                elif (
                    command_type == "fish-story-cache" and backend_name == "fish-s2-pro"
                ):
                    # The preview and story use different disk stores and policies.
                    # Run this on the model thread after any cancelled preview.
                    clear_voice_memory_caches(backend)
                    cast(FishTTSVoiceRouterBackend, backend).configure_audio_cache(
                        _required_text(command, "directory"),
                        _required_integer(command, "max_entries")
                        if command.get("max_entries") is not None
                        else None,
                    )
                    _write_frame(
                        protocol_out,
                        {
                            "type": "fish-story-ready",
                            "request_id": request_id,
                            "value": True,
                        },
                    )
                elif command_type == "prime":
                    with redirect_stdout(sys.stderr):
                        primed = backend.prime(_required_text(command, "voice"))
                    _write_frame(
                        protocol_out,
                        {"type": "primed", "request_id": request_id, "value": primed},
                    )
                elif command_type == "set-live-mode":
                    active = command["active"]
                    if not isinstance(active, bool):
                        raise TTSConfigurationError(
                            "Speech worker active must be boolean"
                        )
                    value = backend.set_live_mode_active(active)
                    _write_frame(
                        protocol_out,
                        {"type": "live-mode", "request_id": request_id, "value": value},
                    )
                else:
                    raise TTSConfigurationError(
                        f"Unsupported speech worker command: {command_type!r}"
                    )
            except Exception as error:
                fatal = _fatal_cuda_error(error)
                _write_frame(
                    protocol_out,
                    {
                        "type": "fatal" if fatal else "error",
                        "request_id": request_id,
                        "error": str(error).splitlines()[0] if fatal else str(error),
                        "error_type": type(error).__name__,
                        "traceback": "".join(traceback.format_exception(error)),
                        **(
                            {"memory": fish_cuda_memory_metrics()}
                            if fish_cuda and not fatal
                            else {}
                        ),
                    },
                )
                if fatal:
                    return 1
        return 0
    except Exception as error:
        return report_failure(protocol_out, error, checking_runtime=checking_runtime)


def _worker_timeout_seconds(value: float, name: str) -> float:
    message = f"Speech worker {name} timeout must be positive and finite"
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise TTSConfigurationError(message) from error
    if not math.isfinite(seconds) or seconds <= 0:
        raise TTSConfigurationError(message)
    return seconds


@dataclass
class _WorkerStartup:
    future: Future[None] = field(default_factory=Future)
    cancelled: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)


def _fish_memory_details(document: FrameDocument) -> dict[str, int]:
    # The isolated runtime does not ship the desktop support dependencies.
    from vntts.support import fish_memory_fields

    memory = document.get("memory")
    if not isinstance(memory, dict):
        return {}
    return {
        key: value
        for key in fish_memory_fields
        if type(value := memory.get(key)) is int and 0 <= value < 2**64
    }


@dataclass
class _FishStartupTrace:
    model_bits: int
    operation_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    last_stage: float = field(default_factory=monotonic)

    def record(self, process: WorkerProcess, document: FrameDocument) -> None:
        from vntts.support import record_background_operation

        stage = document.get("stage")
        if stage not in (
            "launch",
            "cuda",
            "imports",
            "verify-weights",
            "stage-files",
            "load-model",
            "ready",
        ):
            return
        now = monotonic()
        record_background_operation(
            f"fish-startup-{stage}",
            (now - self.last_stage) * 1000,
            "complete",
            operation_id=self.operation_id,
            worker_pid=getattr(process, "pid", None),
            fish_model_bits=self.model_bits,
            **_fish_memory_details(document),
        )
        self.last_stage = now


@dataclass
class _FishRenderTrace:
    process: WorkerProcess
    request_id: str
    requests: Sequence[SynthesisRequest]
    model_bits: int
    started: float = field(default_factory=monotonic)

    def record(
        self,
        document: FrameDocument,
        result: SynthesisResult | None = None,
        *,
        lane: int = 0,
    ) -> None:
        """Keep only host-owned identifiers, numeric counters and render timings."""
        from vntts.support import record_background_operation

        details: FrameDocument = {
            "operation_id": self.request_id,
            "worker_pid": getattr(self.process, "pid", None),
            "fish_model_bits": self.model_bits,
            "batch_size": len(self.requests),
            **_fish_memory_details(document),
        }
        if len(self.requests) == 1 or result is not None:
            details["lane"] = lane
            details["queue_id_sha256"] = self.requests[lane].queue_id_sha256
        kind = document.get("type")
        elapsed_ms = (monotonic() - self.started) * 1000
        if result is not None:
            elapsed_ms = result.timing.total_ms
            audio_ms = (
                len(result.pcm) * 1000 / result.sample_rate if result.sample_rate else 0
            )
            fresh = result.diagnostics.cache_source == "fresh-generation"
            details.update(
                first_chunk_ms=result.timing.first_chunk_ms,
                chunk_count=result.diagnostics.chunk_count,
                audio_ms=round(audio_ms, 3),
                cache_state="miss" if fresh else "hit",
            )
            if fresh and audio_ms > 0:
                details["real_time_factor"] = round(elapsed_ms / audio_ms, 5)
            operation, outcome = "fish-synthesis", result.completion.value
        elif kind == "fish-memory":
            operation, outcome = "fish-synthesis-start", "started"
        elif kind == "fish-request-prepared":
            operation, outcome = "fish-request-prepare", "complete"
            elapsed_ms = _required_float(document, "elapsed_ms")
            duration = document.get("reference_audio_ms")
            if type(duration) is int and 0 <= duration < 2**64:
                details["reference_audio_ms"] = duration
        elif kind == "chunk":
            operation, outcome = "fish-first-chunk", "complete"
            details["first_chunk_ready_at_ms"] = round(elapsed_ms, 3)
            elapsed_ms = _required_float(document, "elapsed_ms")
        else:
            operation, outcome = "fish-synthesis", str(kind)
            error = str(document.get("error", "")).lower()
            if "out of memory" in error or "out_of_memory" in error:
                details["reason"] = (
                    "cuda-out-of-memory" if "cuda" in error else "out-of-memory"
                )
        record_background_operation(operation, elapsed_ms, outcome, **details)


class IsolatedSpeechBackend:
    """Parent-side audio owner for a model loaded in its locked interpreter."""

    def __init__(
        self,
        backend: str,
        registry: CharacterVoiceRegistry,
        *,
        narrator_reference: str | Path | None = None,
        volume: object = 1.0,
        audio_output: AudioOutput | None = None,
        clock: Callable[[], float] = monotonic,
        runtime_directory: str | Path | None = None,
        process_factory: ProcessFactory = subprocess.Popen,
        startup_timeout: float = 1800.0,
        request_timeout: float = 120.0,
        startup_cancellation: Cancellation = None,
        startup_progress: StartupProgress = None,
        playback_latency: str | None = None,
        generation_profile: str | None = None,
        allow_download: bool = True,
        defer_startup: bool = False,
        **worker_options: object,
    ) -> None:
        self.name = backend
        self.registry = registry
        self.narrator_reference = (
            narrator_reference or "alba"
            if backend == "pocket-tts"
            else narrator_reference
        )
        self.narrator_speaker = {
            "pocket-tts": "Pocket TTS default",
            "chatterbox-nano": "Chatterbox default",
            "moss-tts": "MOSS reference voice",
            "qwen-tts": "Qwen reference voice",
            "fish-s2-pro": FISH_NARRATOR,
            "zonos3-mini": ZONOS_AUTO_SPEAKER,
            "moss-tts-delay": "MOSS Delay reference voice",
        }[backend]
        self._mlx_cache: chatterbox_mlx_host.ChatterboxAudioCache | None = None
        self.capabilities = _CAPABILITIES[backend]
        if backend == "chatterbox-nano" and uses_chatterbox_mlx():
            from vntts import chatterbox_mlx_host

            self._mlx_cache = chatterbox_mlx_host.ChatterboxAudioCache(worker_options)
            self.capabilities = SpeechBackendCapabilities(
                voice_cloning=True, streaming=True, concurrent_prepare_and_play=True
            )
            self.model_identity = chatterbox_mlx_host.MODEL_IDENTITY
            self.sample_rate = chatterbox_mlx_host.SAMPLE_RATE
        self.generation_profile = generation_profile or (
            "expressive"
            if backend == "moss-tts-delay"
            else "stable"
            if backend in {"moss-tts", "qwen-tts", "zonos3-mini", "fish-s2-pro"}
            else "default"
        )
        if backend == "pocket-tts":
            self.generation_profile = "default"
        elif backend in {"zonos3-mini", "fish-s2-pro"}:
            self.generation_profile = "stable"
        self.model_name = str(worker_options.get("model_name") or backend)
        if backend == "zonos3-mini":
            self.model_identity = ZONOS_MODEL_IDENTITY
        elif backend == "fish-s2-pro":
            self.model_identity = fish_model_identity(
                cast(str | None, worker_options.get("model_name"))
            )
        if backend == "pocket-tts":
            from vntts.pocket_model import (
                POCKET_DEFAULT_MODEL,
                normalize_pocket_model_name,
            )

            selected_model = normalize_pocket_model_name(
                worker_options.get("model_name")
            )
            self.model_name = (
                backend if selected_model == POCKET_DEFAULT_MODEL else selected_model
            )
        self.audio_output: AudioOutput | None = audio_output
        self.clock = clock
        self.process_factory = process_factory
        self.startup_timeout = _worker_timeout_seconds(startup_timeout, "startup")
        self.request_timeout = _worker_timeout_seconds(request_timeout, "request")
        self.startup_cancellation = startup_cancellation
        self.startup_progress = startup_progress
        self.playback_latency = playback_latency or (
            "high" if backend == "chatterbox-nano" else "low"
        )
        self.allow_download = allow_download
        self.worker_options: WorkerOptions = worker_options
        validate_volume(volume)
        if not isinstance(allow_download, bool):
            raise TTSConfigurationError("Speech worker allow_download must be boolean")
        if not isinstance(defer_startup, bool):
            raise TTSConfigurationError("Speech worker defer_startup must be boolean")
        self.deferred_startup = defer_startup
        self._runtime_directory = runtime_directory
        self._runtime_prepared = False
        self.project_root = Path(__file__).resolve().parents[1]
        self.bundle_root = get_bundle_root()
        self.worker_source_root = None if self.bundle_root else self.project_root
        self.worker_working_directory = self.bundle_root or self.project_root
        self._initialize_worker_state()
        self.set_volume(volume)
        self.set_speed(1.0)
        if not defer_startup:
            self._prepare_runtime(startup_cancellation)
            self._start_worker()

    def _initialize_worker_state(self) -> None:
        self.process: WorkerProcess | None = None
        self.health: FrameDocument | None = None
        self._messages: queue.Queue[WorkerMessage] = queue.Queue()
        self._send_lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._active_request: tuple[WorkerProcess, str] | None = None
        self._mlx_render_request: tuple[WorkerProcess, str] | None = None
        self._completed_render_request: tuple[WorkerProcess, str] | None = None
        self._consumed_render_request: tuple[WorkerProcess, str] | None = None
        self._playback_lock = threading.Lock()
        self._stop_requested = threading.Event()
        self._active_stream: StreamingAudioStream | None = None
        self._stderr: deque[str] = deque(maxlen=40)
        self.last_synthesis_ms: float | None = None
        self.last_first_audio_ms: float | None = None
        self.last_playback_ms: float | None = None
        self.last_playback_underrun = False
        self.last_generation_limited = False
        self.last_audio_source: str | None = None
        self._closed = False
        self._startup_lock = threading.Lock()
        self._startup: _WorkerStartup | None = None
        self._live_mode_active: bool | None = None
        self._worker_live_mode: bool | None = None
        self._runtime_use: RuntimeUse | None = None

    def _prepare_runtime(self, cancellation: Cancellation) -> None:
        if self._runtime_prepared:
            return
        from vntts.runtime_installation import ensure_speech_runtime

        check_runtime_cancelled(cancellation)
        if self.name == "qwen-tts" and self.startup_progress is not None:
            self.startup_progress("Checking Qwen3-TTS runtime...")
        directory = self._runtime_directory
        if self.name == "qwen-tts":
            from vntts.qwen_model import ensure_qwen_runtime, resolve_qwen_runtime_paths

            paths = (
                ensure_qwen_runtime(
                    runtime_directory=directory,
                    cancellation=cancellation,
                    progress=self.startup_progress,
                )
                if self.allow_download
                else resolve_qwen_runtime_paths(directory)
            )
        elif self.allow_download:
            paths = ensure_speech_runtime(
                self.name,
                runtime_directory=directory,
                cancellation=cancellation,
                progress=self.startup_progress,
            )
        else:
            # The playback worker verifies imports itself before loading weights.
            try:
                paths = resolve_speech_runtime_paths(self.name, directory)
            except (OSError, TTSConfigurationError) as error:
                raise SpeechRuntimeError(str(error)) from error
        self.runtime_root, self.interpreter, self.runtime_site = paths
        self._runtime_prepared = True

    def load_in_background(
        self, *, warm_up: bool = False, progress: WarmupProgress | None = None
    ) -> Future[None]:
        return self._begin_startup(warm_up=warm_up, progress=progress).future

    def _begin_startup(
        self, *, warm_up: bool = False, progress: WarmupProgress | None = None
    ) -> _WorkerStartup:
        with self._startup_lock:
            if self._closed or self._startup_cancelled():
                raise TTSSynthesisError(
                    f"{self.name} isolated worker startup was cancelled"
                )
            startup = self._startup
            if (
                startup is not None
                and not startup.future.done()
                and not startup.cancelled.is_set()
            ):
                return startup
            previous = startup
            pending_previous = previous is not None and not previous.future.done()
            if (
                not pending_previous
                and self.health is not None
                and self.process is not None
                and self.process.poll() is None
            ):
                if startup is None:
                    startup = self._startup = _WorkerStartup()
                    startup.future.set_result(None)
                    startup.finished.set()
                return startup
            startup = self._startup = _WorkerStartup()

            def launch(_previous: Future[None] | None = None) -> None:
                try:
                    threading.Thread(
                        target=self._load_background,
                        args=(startup, warm_up, progress),
                        name=f"vntts-{self.name}-startup",
                        daemon=True,
                    ).start()
                except BaseException as error:
                    startup.future.set_exception(error)
                    startup.finished.set()

            if pending_previous:
                assert previous is not None
                previous.future.add_done_callback(launch)
            else:
                launch()
            return startup

    def _load_background(
        self, startup: _WorkerStartup, warm_up: bool, progress: WarmupProgress | None
    ) -> None:
        def cancelled() -> bool:
            return (
                self._closed or startup.cancelled.is_set() or self._startup_cancelled()
            )

        try:
            if cancelled():
                raise TTSSynthesisError(
                    f"{self.name} isolated worker startup was cancelled"
                )
            self._prepare_runtime(cancelled)
            if cancelled():
                raise TTSSynthesisError(
                    f"{self.name} isolated worker startup was cancelled"
                )
            self._start_worker(cancellation=cancelled)
        except BaseException as error:
            startup.future.set_exception(error)
            if not cancelled():
                logging.getLogger(__name__).exception(
                    "Fallback speech model failed to load"
                )
                if self.startup_progress is not None:
                    self.startup_progress(
                        "Fallback speech model failed to load; retry on demand"
                    )
        else:
            startup.future.set_result(None)
            if not cancelled() and self.startup_progress is not None:
                self.startup_progress(
                    "Fallback speech model is ready; warming voices in the background"
                    if warm_up
                    else "Fallback speech model is ready"
                )
            if warm_up:
                self._warm_background_voices(progress, cancelled)
        finally:
            startup.finished.set()

    def _warm_background_voices(
        self, progress: WarmupProgress | None, cancelled: Callable[[], bool]
    ) -> None:
        try:
            self.warm_up(progress=progress, cancellation=cancelled)
        except Exception:
            if not cancelled():
                logging.getLogger(__name__).exception("Voice warm-up was incomplete")
                if self.startup_progress is not None:
                    self.startup_progress(
                        "Voice warm-up was incomplete; voices will load on demand"
                    )

    def load(self) -> None:
        self._ensure_worker()

    def _start_worker(self, *, cancellation: Callable[[], bool] | None = None) -> None:
        from vntts.runtime_ownership import claim_runtime

        if self._runtime_use is None:
            self._runtime_use = claim_runtime(self.name, self.runtime_root)
            if self._runtime_use is None and (
                self.name == "qwen-tts" and sys.platform == "darwin"
            ):
                self._runtime_use = claim_runtime("moss-tts", self.runtime_root)
        activity = (
            begin_model_activity(
                self.name,
                AssetProgress(
                    "resolving",
                    "ZONOS3-Mini model"
                    if self.name == "zonos3-mini"
                    else "Qwen3-TTS model",
                ),
            )
            if self.name in {"qwen-tts", "zonos3-mini"}
            else None
        )
        try:
            self._launch_worker(cancellation=cancellation, model_activity=activity)
            if self.deferred_startup:
                if self._closed or (cancellation is not None and cancellation()):
                    raise TTSSynthesisError(
                        f"{self.name} isolated worker startup was cancelled"
                    )
                assert self.process is not None
                self._synchronize_live_mode(self.process, cancellation=cancellation)
        except BaseException as error:
            attempt_cleanup(
                lambda: self._terminate_process(self.process),
                description="Speech worker termination",
                primary_error=error,
            )
            if self._runtime_use is not None:
                try:
                    attempt_cleanup(
                        self._runtime_use.close,
                        description="Speech runtime claim cleanup",
                        primary_error=error,
                    )
                finally:
                    self._runtime_use = None
            raise
        finally:
            if activity is not None:
                activity.close()

    def _report_loading_assets(self, environment: Mapping[str, str]) -> None:
        cache = (
            environment.get("HF_HUB_CACHE")
            or environment.get("HUGGINGFACE_HUB_CACHE")
            or str(Path(environment["HF_HOME"]) / "hub")
        )
        logging.getLogger(__name__).info(
            "Loading %s speech model assets from cache: %s", self.name, cache
        )
        if self.startup_progress is not None:
            self.startup_progress(
                "Starting Qwen3-TTS model worker..."
                if self.name == "qwen-tts"
                else "Loading speech model assets..."
            )

    def _launch_worker(
        self,
        *,
        cancellation: Callable[[], bool] | None = None,
        model_activity: ModelActivity | None = None,
    ) -> None:
        if self._closed:
            raise TTSSynthesisError(f"{self.name} isolated worker is shut down")
        from vntts.model_assets import ModelAssetManager

        self.health = None
        self._worker_live_mode = None
        command = [
            str(self.interpreter),
            "-I",
            "-B",
            "-u",
            "-c",
            _worker_bootstrap(self.name),
            "" if self.worker_source_root is None else str(self.worker_source_root),
        ]
        environment = ModelAssetManager().huggingface_environment()
        environment["PYTHONNOUSERSITE"] = "1"
        if self.name == "pocket-tts":
            from vntts.pocket_model import configure_pocket_playback_environment

            configure_pocket_playback_environment(
                environment,
                packaged=self.bundle_root is not None,
                model_name=self.model_name,
            )
        options = self._json_worker_options()
        self._report_loading_assets(environment)
        if self._runtime_use is not None:
            self._runtime_use.begin_launch()
        startup_trace = (
            _FishStartupTrace(fish_model_bits(self.model_identity))
            if self.name == "fish-s2-pro"
            else None
        )
        process = self._create_worker_process(command, environment)
        self.process = process
        if self._runtime_use is not None:
            self._runtime_use.launched(process)
        threading.Thread(
            target=self._read_messages,
            args=(process,),
            name=f"vntts-{self.name}-worker-reader",
            daemon=True,
        ).start()
        threading.Thread(
            target=self._read_stderr,
            args=(process,),
            name=f"vntts-{self.name}-worker-stderr",
            daemon=True,
        ).start()
        self._send(
            process,
            {
                "type": "initialize",
                "backend": self.name,
                "runtime_site": str(self.runtime_site),
                "registry": _serialize_registry(self.registry),
                "options": options,
                "asset_progress": self.name
                in {"moss-tts", "qwen-tts", "zonos3-mini", "fish-s2-pro"}
                and self.startup_progress is not None,
                "model_progress": self.name in {"qwen-tts", "zonos3-mini"},
                "fish_startup_trace": startup_trace is not None,
            },
        )
        deadline = monotonic() + self.startup_timeout
        cancelled = cancellation or self._startup_cancelled
        while True:
            if cancelled():
                raise TTSSynthesisError(
                    f"{self.name} isolated worker startup was cancelled"
                )
            remaining = deadline - monotonic()
            if remaining <= 0:
                details = "\n".join(self._stderr)
                raise TTSConfigurationError(
                    f"{self.name} isolated worker health check timed out after "
                    f"{self.startup_timeout:g} seconds"
                    + (f": {details}" if details else "")
                )
            try:
                message, _payload = self._next_frame(
                    process, timeout=min(0.1, remaining)
                )
            except queue.Empty:
                continue
            if message.get("type") == "fish-startup" and startup_trace is not None:
                startup_trace.record(process, message)
                continue
            if message.get("type") == "asset_progress":
                if self.startup_progress is not None:
                    self.startup_progress(_required_text(message, "message"))
                continue
            if message.get("type") == "asset_transfer":
                event = _asset_progress_value(message)
                if model_activity is not None:
                    model_activity.report(event)
                continue
            break
        if message.get("type") != "health":
            details = "\n".join(self._stderr)
            reason = message.get("error") or details or str(message)
            message_text = f"{self.name} isolated worker failed health check: {reason}"
            if message.get("runtime_error") is True:
                raise SpeechRuntimeError(message_text)
            raise TTSConfigurationError(message_text)
        _validate_worker_runtime(
            message, self.name, (self.runtime_root, self.interpreter, self.runtime_site)
        )
        self.health = message
        self.sample_rate = _required_integer(message, "sample_rate")
        if startup_trace is not None:
            startup_trace.record(process, {"stage": "ready"})

    def _create_worker_process(
        self, command: list[str], environment: dict[str, str]
    ) -> WorkerProcess:
        """Validate a factory result before handing it to the startup owner."""
        if not self.allow_download:
            environment["HF_HUB_OFFLINE"] = "1"
            environment["TRANSFORMERS_OFFLINE"] = "1"
            if self.name == "pocket-tts":
                environment["VNTTS_POCKET_TTS_LOCAL_ASSETS_ONLY"] = "1"
        try:
            candidate = self.process_factory(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(self.worker_working_directory),
                env=environment,
                bufsize=0,
            )
        except Exception as error:
            runtime_use = self._runtime_use
            if runtime_use is not None:
                attempt_cleanup(
                    lambda: runtime_use.launched(None),
                    description="Speech runtime launch reset",
                    primary_error=error,
                )
            if isinstance(error, OSError) and error.errno in {
                errno.ENOENT,
                errno.EACCES,
                errno.EPERM,
                errno.ENOEXEC,
            }:
                raise SpeechRuntimeError(
                    f"Cannot start the {self.name} interpreter: {error}"
                ) from error
            raise
        if not _is_worker_process(candidate):
            configuration_error = TTSConfigurationError(
                "Speech worker process factory is malformed"
            )
            if _has_process_controls(candidate):
                try:
                    self._terminate_process(candidate)
                    if self._runtime_use is not None and candidate.poll() is not None:
                        self._runtime_use.launched(None)
                except BaseException as cleanup_error:
                    configuration_error.add_note(
                        f"Malformed speech worker cleanup failed: {cleanup_error}"
                    )
            raise configuration_error
        return candidate

    def _startup_cancelled(self) -> bool:
        cancellation = self.startup_cancellation
        if cancellation is None:
            return False
        is_set = getattr(cancellation, "is_set", None)
        if callable(is_set):
            return bool(is_set())
        if callable(cancellation):
            return bool(cancellation())
        raise TTSConfigurationError(
            "Speech worker startup cancellation must be callable or Event-like"
        )

    def _json_worker_options(self) -> WorkerOptions:
        values: WorkerOptions = {}
        if self._mlx_cache is not None:
            from vntts.speech_catalog import cached_chatterbox_model

            path = cached_chatterbox_model()
            if path is None:
                raise TTSConfigurationError(
                    "Download Chatterbox Nano in Settings > Models."
                )
            return {"model_path": str(path.resolve())}
        for key, value in self.worker_options.items():
            values[key] = str(value) if isinstance(value, Path) else value
        if self.name in {
            "moss-tts",
            "moss-tts-delay",
            "qwen-tts",
            "zonos3-mini",
            "fish-s2-pro",
        }:
            values["generation_profile"] = self.generation_profile
        if self.name == "zonos3-mini":
            # Runtime setup does not authorize downloading model weights.
            values["allow_download"] = False
        if self.name != "moss-tts-delay":
            values["runtime_directory"] = str(self.runtime_root)
        values["narrator_reference"] = (
            str(self.narrator_reference)
            if isinstance(self.narrator_reference, Path)
            else self.narrator_reference
        )
        return values

    def _read_messages(self, process: WorkerProcess) -> None:
        try:
            if process.stdout is None:
                raise TTSSynthesisError("Speech worker stdout is unavailable")
            while True:
                frame = _read_frame(process.stdout)
                if frame is None:
                    break
                document, payload = frame
                active_request = self._active_request
                self._messages.put((process, document, payload))
                if document.get("type") == "result" and active_request == (
                    process,
                    document.get("request_id"),
                ):
                    self._completed_render_request = active_request
        except Exception as error:
            self._messages.put(
                (process, {"type": "reader-error", "error": str(error)}, b"")
            )
        finally:
            self._messages.put((process, {"type": "eof"}, b""))

    def _read_stderr(self, process: WorkerProcess) -> None:
        if process.stderr is None:
            return
        for line in iter(process.stderr.readline, b""):
            self._stderr.append(line.decode("utf-8", errors="replace").rstrip())

    def _send(self, process: WorkerProcess, document: Mapping[str, object]) -> None:
        if process is not self.process or process.poll() is not None:
            raise TTSSynthesisError(f"{self.name} isolated worker is not running")
        if process.stdin is None:
            raise TTSSynthesisError(f"{self.name} isolated worker stdin is unavailable")
        with self._send_lock:
            request_id = document.get("request_id")
            if isinstance(request_id, str) and document.get("type") != "cancel":
                if self._mlx_cache is not None and document.get("type") == "render":
                    self._mlx_render_request = (process, request_id)
                self._active_request = (process, request_id)
            _write_frame(process.stdin, document)

    def _next_frame(
        self, process: WorkerProcess, *, timeout: float = 0.1
    ) -> WorkerFrame:
        while True:
            try:
                owner, document, payload = self._messages.get(timeout=timeout)
            except queue.Empty as error:
                if process.poll() is not None:
                    details = "\n".join(self._stderr)
                    raise TTSSynthesisError(
                        f"{self.name} isolated worker exited unexpectedly"
                        + (f": {details}" if details else "")
                    ) from error
                raise
            if owner is process:
                return document, payload

    def _ensure_worker(
        self, *, cancellation: Callable[[], bool] | None = None
    ) -> WorkerProcess:
        report_preparation = playback_preparation_context.get()
        loading = (
            report_preparation is not None
            and self.name == "pocket-tts"
            and (
                self.process is None
                or self.process.poll() is not None
                or (self._startup is not None and not self._startup.future.done())
            )
        )
        if loading and report_preparation is not None:
            report_preparation("loading-model")
        if self.deferred_startup:
            if (
                self._closed
                or self._startup_cancelled()
                or (cancellation is not None and cancellation())
            ):
                raise TTSSynthesisError(
                    f"{self.name} isolated worker startup was cancelled"
                )
            startup = self._begin_startup()
            while True:
                if (
                    self._closed
                    or self._startup_cancelled()
                    or (cancellation is not None and cancellation())
                ):
                    raise TTSSynthesisError(
                        f"{self.name} isolated worker startup was cancelled"
                    )
                try:
                    startup.future.result(timeout=0.05)
                except FutureTimeout:
                    if not startup.future.done():
                        continue
                    startup.future.result()
                break
        if self.process is None or self.process.poll() is not None:
            self._start_worker(cancellation=cancellation)
        if self.process is None:
            raise TTSSynthesisError(f"{self.name} isolated worker is not running")
        if loading and report_preparation is not None:
            report_preparation("worker-ready")
        return self.process

    def render(self, request: SynthesisRequest) -> SynthesisChunkStream:
        if not isinstance(request, SynthesisRequest):
            raise TTSConfigurationError("Isolated backend received an invalid request")
        if self._mlx_cache is not None and not self._request_lock.locked():
            self._stop_requested.clear()
        return SynthesisChunkStream(self._render_chunks(request))

    def render_batch(
        self, requests: Sequence[SynthesisRequest]
    ) -> list[SynthesisResult]:
        """Render independent Fish lanes on the existing worker, bypassing caches."""
        if self.name != "fish-s2-pro" or not 1 <= len(requests) <= FISH_MAX_BATCH_SIZE:
            raise TTSConfigurationError(
                "Only Fish S2 Pro accepts batches of 1 to "
                f"{FISH_MAX_BATCH_SIZE} requests"
            )
        if any(not isinstance(request, SynthesisRequest) for request in requests):
            raise TTSConfigurationError("Isolated backend received an invalid request")
        with (
            self._request_lock,
            cleanup_on_exit(
                self._discard_finished_render_frames,
                description="Abandoned batch render frames",
            ),
        ):
            return self._render_batch_frames(requests)

    def _render_batch_frames(
        self, requests: Sequence[SynthesisRequest]
    ) -> list[SynthesisResult]:
        def cancelled() -> bool:
            return self._stop_requested.is_set() or all(
                request.cancellation_requested() for request in requests
            )

        if cancelled():
            return [self._cancelled_result(request, []) for request in requests]
        process = self._ensure_worker(cancellation=cancelled)
        self._synchronize_live_mode(process, cancellation=cancelled)
        request_id = uuid.uuid4().hex
        self._send(
            process,
            {
                "type": "render-batch",
                "request_id": request_id,
                "registry": _serialize_registry(self.registry),
                "narrator_reference": (
                    str(self.narrator_reference)
                    if isinstance(self.narrator_reference, Path)
                    else self.narrator_reference
                ),
                "requests": [
                    {
                        "voice": request.voice,
                        "text": request.text,
                        "seed": request.seed,
                        "generation_profile": request.generation_profile,
                        "cache_policy": SynthesisCachePolicy.BYPASS.value,
                        "instruction": request.instruction,
                    }
                    for request in requests
                ],
            },
        )
        results: dict[int, SynthesisResult] = {}
        trace = _FishRenderTrace(
            process, request_id, requests, fish_model_bits(self.model_identity)
        )
        deadline = monotonic() + self.request_timeout
        try:
            while not cancelled():
                remaining = deadline - monotonic()
                if remaining <= 0:
                    trace.record({"type": "timeout"})
                    raise TTSSynthesisError(
                        f"{self.name} isolated worker did not answer 'render-batch' "
                        f"within {self.request_timeout:g} seconds"
                    )
                try:
                    document, payload = self._next_frame(
                        process, timeout=min(0.05, remaining)
                    )
                except queue.Empty:
                    continue
                except TTSSynthesisError:
                    if cancelled():
                        break
                    trace.record({"type": "worker-exited"})
                    raise
                if document.get("request_id") not in {None, request_id}:
                    continue
                kind = document.get("type")
                if kind in {"result", "error"}:
                    self._consumed_render_request = (process, request_id)
                if kind == "fish-memory":
                    trace.record(document)
                elif kind == "batch-lane":
                    lane = _required_integer(document, "lane")
                    if not 0 <= lane < len(requests) or lane in results:
                        raise TTSConfigurationError(
                            "Speech worker batch lane is malformed"
                        )
                    pcm = (
                        np.frombuffer(payload, dtype=np.float32)
                        .copy()
                        .reshape(_chunk_shape(document))
                    )
                    results[lane] = _result_from_document(
                        _result_document_value(document["result"]), [pcm]
                    )
                    trace.record(document, results[lane], lane=lane)
                elif kind == "result":
                    if len(results) != len(requests):
                        raise TTSConfigurationError(
                            "Speech worker batch result is incomplete"
                        )
                    break
                elif kind in {"error", "fatal", "reader-error", "eof"}:
                    trace.record(document)
                    self._raise_worker_error(process, document, "render-batch")
            else:
                trace.record({"type": "cancelled"})
        finally:
            if self._consumed_render_request != (process, request_id):
                self._terminate_unfinished_request(process)
        ordered = [
            self._cancelled_result(request, [])
            if self._stop_requested.is_set() or request.cancellation_requested()
            else results[index]
            for index, request in enumerate(requests)
        ]
        for result in ordered:
            self._apply_result_metrics(result)
        return ordered

    def synthesis_key(self, request: SynthesisRequest) -> str | None:
        if not isinstance(request, SynthesisRequest):
            raise TTSConfigurationError("Isolated backend received an invalid request")
        if self._mlx_cache is not None:
            return self._mlx_cache.key(
                request, self._chatterbox_reference(request.voice)
            )
        value = self._request_value(
            "synthesis-key",
            voice=request.voice,
            text=request.text,
            seed=request.seed,
            generation_profile=request.generation_profile,
            cache_policy=SynthesisCachePolicy(request.cache_policy).value,
            instruction=request.instruction,
            cancellation=lambda: (
                self._stop_requested.is_set() or request.cancellation_requested()
            ),
        )
        if value is not None and (not isinstance(value, str) or not value):
            raise TTSConfigurationError("Speech worker synthesis key is malformed")
        return value

    def _chatterbox_reference(self, voice: str) -> str | None:
        from vntts.chatterbox_mlx_host import voice_reference

        return voice_reference(self.registry, voice, self.narrator_reference)

    def _render_chunks(
        self,
        request: SynthesisRequest,
        *,
        voice_source: tuple[str, str | Path] | None = None,
    ) -> Generator[SynthesisChunk, None, SynthesisResult]:
        report_preparation = playback_preparation_context.get()
        waiting = report_preparation is not None and self._request_lock.locked()
        if waiting and report_preparation is not None:
            report_preparation("waiting-for-worker")
        with (
            self._request_lock,
            cleanup_on_exit(
                self._discard_finished_render_frames,
                description="Abandoned render frames",
            ),
        ):
            if (
                waiting
                and report_preparation is not None
                and self.process is not None
                and self.process.poll() is None
                and (self._startup is None or self._startup.future.done())
            ):
                report_preparation("worker-ready")
            if self._mlx_cache is not None:
                return (yield from self._render_chatterbox(request, self._mlx_cache))
            voice_options = {
                "registry": _serialize_registry(self.registry),
                "pocket_voice_source": (
                    None
                    if voice_source is None
                    else {
                        "voice_key": voice_source[0],
                        "source": str(voice_source[1]),
                    }
                ),
                "narrator_reference": (
                    str(self.narrator_reference)
                    if isinstance(self.narrator_reference, Path)
                    else self.narrator_reference
                ),
            }
            return (yield from self._render_frames(request, voice_options))

    def _render_chatterbox(
        self, request: SynthesisRequest, cache: chatterbox_mlx_host.ChatterboxAudioCache
    ) -> Generator[SynthesisChunk, None, SynthesisResult]:
        if self._stop_requested.is_set() or request.cancellation_requested():
            return self._cancelled_result(request, [])
        reference = self._chatterbox_reference(request.voice)
        key = cache.key(request, reference)
        policy = SynthesisCachePolicy(request.cache_policy)
        started = self.clock()
        audio, source = cache.read(key, policy)
        if audio is not None:
            pcm = audio.reshape(-1, 1)
            elapsed_ms = (self.clock() - started) * 1000
            yield SynthesisChunk(pcm, self.sample_rate, 0, elapsed_ms)
            if self._stop_requested.is_set() or request.cancellation_requested():
                return self._cancelled_result(request, [pcm])
            result = SynthesisResult(
                pcm,
                self.sample_rate,
                SynthesisCompletion.COMPLETE,
                SynthesisLimits(None, None),
                SynthesisTiming(0.0, elapsed_ms),
                SynthesisDiagnostics(
                    self.name,
                    source,
                    request.generation_profile,
                    request.seed,
                    1,
                    len(pcm),
                ),
            )
            self._apply_result_metrics(result)
            return result
        result = yield from self._render_frames(
            request, {"chatterbox_reference": reference}
        )
        if (
            policy is not SynthesisCachePolicy.BYPASS
            and result.completion is SynthesisCompletion.COMPLETE
            and result.pcm.size
        ):
            cache.store(key, result.pcm)
        return result

    def _render_frames(
        self, request: SynthesisRequest, voice_options: Mapping[str, object]
    ) -> Generator[SynthesisChunk, None, SynthesisResult]:
        report_preparation = playback_preparation_context.get()
        process = self._ensure_worker(
            cancellation=lambda: (
                self._stop_requested.is_set() or request.cancellation_requested()
            )
        )
        self._synchronize_live_mode(
            process,
            cancellation=lambda: (
                self._stop_requested.is_set() or request.cancellation_requested()
            ),
        )
        request_id = uuid.uuid4().hex
        self._send(
            process,
            {
                "type": "render",
                "request_id": request_id,
                **voice_options,
                **(
                    {"observe_preparation": True}
                    if report_preparation is not None
                    else {}
                ),
                "voice": request.voice,
                "text": request.text,
                "seed": request.seed,
                "generation_profile": request.generation_profile,
                "cache_policy": SynthesisCachePolicy(request.cache_policy).value,
                **(
                    {"instruction": request.instruction}
                    if request.instruction is not None
                    else {}
                ),
            },
        )
        chunks: list[NDArray[np.float32]] = []
        trace = (
            _FishRenderTrace(
                process, request_id, (request,), fish_model_bits(self.model_identity)
            )
            if self.name == "fish-s2-pro"
            else None
        )
        deadline = monotonic() + self.request_timeout
        while True:
            if self._stop_requested.is_set() or request.cancellation_requested():
                break
            remaining = deadline - monotonic()
            if remaining <= 0:
                if trace is not None:
                    trace.record({"type": "timeout"})
                self._terminate_process(process)
                raise TTSSynthesisError(
                    f"{self.name} isolated worker did not answer 'render' "
                    f"within {self.request_timeout:g} seconds"
                )
            try:
                document, payload = self._next_frame(
                    process, timeout=min(0.05, remaining)
                )
                if (
                    document.get("type") in {"result", "error"}
                    and document.get("request_id") == request_id
                ):
                    self._consumed_render_request = (process, request_id)
            except queue.Empty:
                continue
            except TTSSynthesisError:
                if not (
                    self._stop_requested.is_set() or request.cancellation_requested()
                ):
                    if trace is not None:
                        trace.record({"type": "worker-exited"})
                    raise
                break
            if self._stop_requested.is_set() or request.cancellation_requested():
                break
            if document.get("request_id") not in {None, request_id}:
                continue
            message_type = document.get("type")
            if (
                message_type in {"fish-memory", "fish-request-prepared"}
                and trace is not None
            ):
                trace.record(document)
            elif message_type == "preparation-phase":
                phase = document.get("phase")
                if (
                    report_preparation is not None
                    and not chunks
                    and document.get("request_id") == request_id
                    and isinstance(phase, str)
                    and phase in {"preparing-voice", "generating-first-chunk"}
                ):
                    report_preparation(phase)
            elif message_type == "chunk":
                pcm: NDArray[np.float32] = (
                    np.frombuffer(payload, dtype=np.float32)
                    .copy()
                    .reshape(_chunk_shape(document))
                )
                if (
                    not chunks
                    and report_preparation is not None
                    and (self.name == "pocket-tts" or self._mlx_cache is not None)
                ):
                    report_preparation("first-chunk-ready")
                if trace is not None and not chunks:
                    trace.record(document)
                chunks.append(pcm)
                yield SynthesisChunk(
                    pcm=pcm,
                    sample_rate=_required_integer(document, "sample_rate"),
                    index=_required_integer(document, "index"),
                    elapsed_ms=_required_float(document, "elapsed_ms"),
                )
                # Consumer backpressure, including Pause, is not worker silence.
                deadline = monotonic() + self.request_timeout
            elif message_type == "result":
                result = _result_from_document(
                    _result_document_value(document["result"]), chunks
                )
                if trace is not None:
                    trace.record(document, result)
                self._apply_result_metrics(result)
                return result
            elif message_type in {"error", "fatal", "reader-error", "eof"}:
                if trace is not None:
                    trace.record(document)
                self._raise_worker_error(process, document, "render")
        if trace is not None:
            trace.record({"type": "cancelled"})
            if request.preview and not self._stop_requested.is_set():
                # The worker closes the stream on its inference thread. A queued
                # handoff or render runs only after that stream has unwound.
                try:
                    self._send(process, {"type": "cancel", "request_id": request_id})
                except OSError, TTSSynthesisError:
                    self._terminate_process(process)
                return self._cancelled_result(request, chunks)
        self._terminate_unfinished_request(process)
        return self._cancelled_result(request, chunks)

    def _cancelled_result(
        self, request: SynthesisRequest, chunks: Sequence[NDArray[np.float32]]
    ) -> SynthesisResult:
        pcm = (
            np.concatenate(chunks, axis=0)
            if chunks
            else np.empty((0, 1), dtype=np.float32)
        )
        return SynthesisResult(
            pcm=pcm,
            sample_rate=getattr(self, "sample_rate", 0),
            completion=SynthesisCompletion.CANCELLED,
            limits=SynthesisLimits(None, None),
            timing=SynthesisTiming(None, 0.0),
            diagnostics=SynthesisDiagnostics(
                self.name,
                "cancelled",
                request.generation_profile,
                request.seed,
                len(chunks),
                len(pcm),
            ),
        )

    def _apply_result_metrics(self, result: SynthesisResult) -> None:
        self.last_synthesis_ms = result.timing.first_chunk_ms
        self.last_audio_source = f"{self.name}:{result.diagnostics.cache_source}"
        self.last_generation_limited = result.completion is SynthesisCompletion.LIMITED

    def prepare_playback(
        self, character: str, text: str, *, instruction: str | None = None
    ) -> PreparedPlayback:
        return self._prepare_playback(
            character, text, instruction=_fish_instruction(self.name, instruction)
        )

    def prepare_speaker_announcement(self, text: str) -> PreparedPlayback:
        return self._prepare_playback(
            "Narrator", text, generation_profile=ZONOS_ANNOUNCEMENT_PROFILE
        )

    def prepare_playback_with_voice(
        self, character: str, text: str, voice: CharacterVoice
    ) -> PreparedPlayback:
        if self.name != "pocket-tts":
            raise TTSConfigurationError("Scoped voice preparation requires Pocket TTS")
        return self._prepare_playback(character, text, voice_override=voice)

    def _prepare_playback(
        self,
        character: str,
        text: str,
        *,
        voice_override: CharacterVoice | None = None,
        instruction: str | None = None,
        generation_profile: str | None = None,
    ) -> PreparedPlayback:
        voice_key = normalize_character_name(character) or "narrator"
        voice_reference_id = None
        voice_source = None
        if self.name == "pocket-tts":
            voice_key, source = resolve_pocket_voice_source(
                self.registry,
                self.narrator_reference or "alba",
                character,
                voice=voice_override,
            )
            voice_source = voice_key, source
            voice_reference_id = pocket_voice_reference_identifier(voice_key, source)
        payload = RemotePreparedSpeech(
            voice=character,
            voice_key=voice_key,
            text=" ".join(str(text).split()),
            generation_profile=generation_profile or self.generation_profile,
            cache_policy=SynthesisCachePolicy.USE,
            voice_reference_id=voice_reference_id,
            voice_source=voice_source,
            instruction=instruction,
        )
        return PreparedPlayback(payload, None, None, None, f"live:{self.name}")

    def prepare(self, character: str, text: str) -> RemotePreparedSpeech:
        payload = self.prepare_playback(character, text).payload
        if not isinstance(payload, RemotePreparedSpeech):
            raise TTSConfigurationError("Isolated backend produced invalid playback")
        return payload

    def synthesize(self, character: str, text: str) -> NDArray[np.float32]:
        request = SynthesisRequest(
            character, text, generation_profile=self.generation_profile
        )
        return np.asarray(self.render(request).collect().pcm)

    def speak(
        self, character: str, text: str, *, playback_guard: PlaybackGuard = None
    ) -> bool:
        return bool(
            self.play_prepared(
                self.prepare_playback(character, text), playback_guard=playback_guard
            ).successful
        )

    def play_prepared(
        self, prepared: object, *, playback_guard: PlaybackGuard = None
    ) -> PlaybackOutcome:
        if not isinstance(prepared, PreparedPlayback) or not isinstance(
            prepared.payload, RemotePreparedSpeech
        ):
            raise TTSConfigurationError("Isolated backend received invalid playback")
        with self._playback_lock:
            if playback_guard is not None and not playback_guard():
                return outcome_for_prepared(prepared, PlaybackStatus.INTERRUPTED, None)
            self._stop_requested.clear()
            started = self.clock()
            request = SynthesisRequest(
                voice=prepared.payload.voice,
                text=prepared.payload.text,
                generation_profile=prepared.payload.generation_profile,
                cancellation=lambda: (
                    self._stop_requested.is_set()
                    or (playback_guard is not None and not playback_guard())
                ),
                cache_policy=prepared.payload.cache_policy,
                instruction=prepared.payload.instruction,
            )
            rendered = (
                self.render(request)
                if prepared.payload.voice_source is None and self._mlx_cache is None
                else SynthesisChunkStream(
                    self._render_chunks(
                        request, voice_source=prepared.payload.voice_source
                    )
                )
            )
            underflowed = False
            first_audio_ms: float | None = None
            first_audio_at: float | None = None
            interrupted = False
            replay: ReplayAudioCapture | None = None
            try:
                try:
                    chunks = (
                        announcement_chunks(rendered)
                        if prepared.speaker_announcement
                        else rendered
                    )
                    first = next(chunks)
                except StopIteration:
                    result = rendered.result
                    return outcome_for_prepared(
                        prepared,
                        PlaybackStatus.INTERRUPTED,
                        (self.clock() - started) * 1000,
                        generation_limited=result.completion
                        is SynthesisCompletion.LIMITED,
                    )
                replay = ReplayAudioCapture(first.sample_rate)
                audio_output = self._resolve_audio_output()
                with audio_output.OutputStream(
                    samplerate=first.sample_rate,
                    channels=first.pcm.shape[1],
                    dtype="float32",
                    latency=self.playback_latency,
                ) as stream:
                    self._active_stream = stream
                    for chunk in chain((first,), chunks):
                        if playback_cancelled(self._stop_requested, playback_guard):
                            interrupted = True
                            self._terminate_unfinished_request(self.process)
                            break
                        underflowed = (
                            bool(stream.write(self._prepare_audio(chunk.pcm)))
                            or underflowed
                        )
                        replay.append(chunk.pcm)
                        if first_audio_at is None:
                            first_audio_at = self.clock()
                            first_audio_ms = (first_audio_at - started) * 1000
                            from vntts.audio_lifecycle import record_audio_lifecycle

                            record_audio_lifecycle(
                                "first-pcm",
                                occurred_at=first_audio_at,
                                timing_provenance="measured",
                                reason="first-pcm-write-returned",
                            )
                underflowed = underflowed or stream_underflowed(stream)
                if interrupted:
                    return outcome_for_prepared(
                        prepared,
                        PlaybackStatus.INTERRUPTED,
                        (self.clock() - started) * 1000,
                        underflowed=underflowed,
                        first_audio_ms=first_audio_ms,
                        first_audio_at=first_audio_at,
                        replay_audio=replay.finish(False),
                    )
                result = rendered.result
                completed = result.completion is not SynthesisCompletion.CANCELLED
                resolved = PreparedPlayback(
                    prepared.payload,
                    result.timing.first_chunk_ms,
                    first_audio_ms,
                    result.diagnostics.cache_source,
                    f"{self.name}:{result.diagnostics.cache_source}",
                )
                self.last_first_audio_ms = first_audio_ms
                self.last_playback_ms = (self.clock() - started) * 1000
                self.last_playback_underrun = underflowed
                return outcome_for_prepared(
                    resolved,
                    PlaybackStatus.COMPLETED
                    if completed
                    else PlaybackStatus.INTERRUPTED,
                    self.last_playback_ms,
                    underflowed=underflowed,
                    generation_limited=result.completion is SynthesisCompletion.LIMITED,
                    first_audio_ms=first_audio_ms,
                    first_audio_at=first_audio_at,
                    replay_audio=replay.finish(
                        result.completion is SynthesisCompletion.COMPLETE, result.pcm
                    ),
                )
            except Exception as error:
                cancelled = playback_cancelled(self._stop_requested, playback_guard)
                return outcome_for_prepared(
                    prepared,
                    (
                        PlaybackStatus.INTERRUPTED
                        if cancelled
                        else playback_error_status(error)
                    ),
                    (self.clock() - started) * 1000,
                    underflowed=underflowed,
                    first_audio_ms=first_audio_ms,
                    first_audio_at=first_audio_at,
                    error=None if cancelled else str(error),
                    error_type=None if cancelled else type(error),
                    replay_audio=None if replay is None else replay.finish(False),
                )
            finally:
                rendered.close()
                self._active_stream = None

    def prime(
        self, character: str, *, cancellation: Callable[[], bool] | None = None
    ) -> bool:
        return bool(
            self._request_value(
                "prime",
                voice=character,
                cancellation=cancellation,
                **(
                    {"chatterbox_reference": self._chatterbox_reference(character)}
                    if self._mlx_cache is not None
                    else {}
                ),
            )
        )

    def warm_up(
        self,
        *,
        progress: WarmupProgress | None = None,
        text: str = "Voice ready.",
        cancellation: Callable[[], bool] | None = None,
    ) -> int:
        del text
        if self._mlx_cache is not None:
            if cancellation is not None and cancellation():
                return 0
            if progress is not None:
                progress(1, 1, "Narrator")
            return int(
                bool(
                    self._request_value(
                        "warm-up",
                        chatterbox_reference=self._chatterbox_reference("Narrator"),
                        cancellation=cancellation,
                    )
                )
            )
        progress = progress or (lambda _current, _total, _character: None)
        voices = sorted(
            self.registry.unique_voices(), key=lambda value: value.character.casefold()
        )
        characters = ["Narrator", *(value.character for value in voices)]
        for current, character in enumerate(characters, start=1):
            if cancellation is not None and cancellation():
                break
            progress(current, len(characters), character)
            if cancellation is None:
                self.prime(character)
            else:
                self.prime(character, cancellation=cancellation)
        return len(characters)

    def _request_value(
        self,
        command_type: str,
        *,
        cancellation: Callable[[], bool] | None = None,
        **values: object,
    ) -> object:
        with self._request_lock:
            if cancellation is not None and cancellation():
                raise TTSSynthesisError(
                    f"{self.name} isolated worker request was cancelled"
                )
            self._stop_requested.clear()
            process = self._ensure_worker(cancellation=cancellation)
            self._synchronize_live_mode(process, cancellation=cancellation)
            return self._exchange_value(
                process, command_type, cancellation=cancellation, **values
            )

    def prepare_fish_story(
        self,
        registry: CharacterVoiceRegistry,
        cache_root: Path,
        options: Mapping[str, object],
    ) -> bool:
        """Bind an idle preview process to a retained Stories run without reloading."""
        process = self.process
        if (
            self.name != "fish-s2-pro"
            or self._closed
            or self._stop_requested.is_set()
            or self.startup_pending
            or self.startup_cancelled
            or process is None
            or process.poll() is not None
            or self.model_name
            != fish_model_source(cast(str | None, options.get("model_name")))
            or (self.runtime_root, self.interpreter, self.runtime_site)
            != resolve_speech_runtime_paths(self.name)
        ):
            return False
        # RetainedWorkerRuntime validates the per-call options before invoking
        # its factory. The preview session's cancellation is no longer relevant.
        with self._request_lock:
            self.registry = registry
            self.narrator_reference = cast(
                str | Path | None, options.get("narrator_reference")
            )
            self.startup_cancellation = cast(
                Cancellation, options.get("startup_cancellation")
            )
            self.startup_progress = cast(
                StartupProgress, options.get("startup_progress")
            )
            directory = cache_root / "audio"
            max_entries = options.get("persistent_audio_cache_max_entries")
            self.worker_options.update(
                persistent_audio_cache_directory=directory,
                persistent_audio_cache_max_entries=max_entries,
            )
            return (
                self._exchange_value(
                    process,
                    "fish-story-cache",
                    directory=str(directory),
                    max_entries=max_entries,
                    cancellation=self._startup_cancelled,
                )
                is True
            )

    def _synchronize_live_mode(
        self, process: WorkerProcess, *, cancellation: Callable[[], bool] | None = None
    ) -> None:
        while (
            self._live_mode_active is not None
            and self._worker_live_mode != self._live_mode_active
        ):
            active = self._live_mode_active
            self._exchange_value(
                process, "set-live-mode", active=active, cancellation=cancellation
            )
            self._worker_live_mode = active

    def _exchange_value(
        self,
        process: WorkerProcess,
        command_type: str,
        *,
        cancellation: Callable[[], bool] | None = None,
        **values: object,
    ) -> object:
        request_id = uuid.uuid4().hex
        self._send(
            process,
            {
                "type": command_type,
                "request_id": request_id,
                "registry": _serialize_registry(self.registry),
                "narrator_reference": (
                    str(self.narrator_reference)
                    if isinstance(self.narrator_reference, Path)
                    else self.narrator_reference
                ),
                **values,
            },
        )
        deadline = monotonic() + self.request_timeout
        while True:
            if self._closed or (
                cancellation()
                if cancellation is not None
                else self._stop_requested.is_set()
            ):
                self._terminate_process(process)
                raise TTSSynthesisError(
                    f"{self.name} isolated worker request was cancelled"
                )
            remaining = deadline - monotonic()
            if remaining <= 0:
                self._terminate_process(process)
                raise TTSSynthesisError(
                    f"{self.name} isolated worker did not answer {command_type!r} "
                    f"within {self.request_timeout:g} seconds"
                )
            try:
                document, _payload = self._next_frame(
                    process,
                    timeout=min(0.1, remaining),
                )
            except queue.Empty:
                continue
            if document.get("request_id") != request_id and not (
                document.get("request_id") is None
                and document.get("type") in {"fatal", "reader-error", "eof"}
            ):
                continue
            if document.get("type") in {"error", "fatal", "reader-error", "eof"}:
                self._raise_worker_error(process, document, command_type)
            return document.get("value")

    def _raise_worker_error(
        self, process: WorkerProcess, document: FrameDocument, command_type: str
    ) -> None:
        fatal = document.get("type") != "error"
        error_type = (
            FatalSpeechWorkerError
            if fatal
            else TTSConfigurationError
            if document.get("error_type") == "TTSConfigurationError"
            else TTSSynthesisError
        )
        error = error_type(
            document.get("error")
            or f"{self.name} isolated worker stopped during {command_type}"
        )
        remote_traceback = document.get("traceback")
        if isinstance(remote_traceback, str) and remote_traceback:
            error.add_note(f"Speech worker traceback:\n{remote_traceback}")
        if fatal:
            # A background preview can fail before any UI caller is waiting for it.
            logging.getLogger(__name__).error(
                "%s speech worker failed during %s",
                self.name,
                command_type,
                exc_info=error,
            )
            attempt_cleanup(
                lambda: self._terminate_process(process),
                description="Failed speech worker cleanup",
                primary_error=error,
            )
        raise error

    def set_volume(self, volume: object) -> None:
        self.volume = validate_volume(volume)

    def set_speed(self, speed: object) -> None:
        self.speed = validate_speed(speed)

    def set_generation_profile(self, profile: object) -> bool:
        if self.name in {"zonos3-mini", "fish-s2-pro"}:
            profile = "stable"
        profile = (
            str(profile).strip().casefold()
            if self.name
            in {"moss-tts", "moss-tts-delay", "qwen-tts", "zonos3-mini", "fish-s2-pro"}
            else "default"
        )
        changed = profile != self.generation_profile
        self.generation_profile = profile
        return changed

    def set_live_mode_active(self, active: bool) -> bool:
        # The worker applies the requested mode before its next speech operation.
        self._live_mode_active = bool(active)
        if self.deferred_startup:
            if active:
                self.load_in_background()
            else:
                self.cancel_startup()
        return bool(active)

    @property
    def startup_pending(self) -> bool:
        return self._startup is not None and not self._startup.finished.is_set()

    @property
    def startup_cancelled(self) -> bool:
        return self._startup is not None and self._startup.cancelled.is_set()

    def cancel_startup(self) -> bool:
        startup = self._startup
        if startup is None:
            return False
        startup.cancelled.set()
        return not startup.finished.is_set()

    def set_narrator_voice(
        self, voice: CharacterVoice | None, fallback: str | Path | None = None
    ) -> None:
        self.narrator_reference = (
            voice.references[0]
            if voice is not None and voice.references
            else voice.speaker
            if voice is not None and self.name == "pocket-tts"
            else fallback or "alba"
            if self.name == "pocket-tts"
            else fallback
        )

    def clear_runtime_cache(self) -> None:
        if self._mlx_cache is not None:
            self._mlx_cache.memory.clear()
        self._terminate_process(self.process)

    def stop(self) -> bool:
        was_active = (
            self._active_stream is not None
            or self._request_lock.locked()
            or self.startup_pending
        )
        self._stop_requested.set()
        stream = self._active_stream
        if stream is not None:
            stream.abort()
        self.cancel_startup()
        if self._request_lock.locked():
            self._terminate_unfinished_request(self.process)
        return was_active

    def _terminate_unfinished_request(self, process: WorkerProcess | None) -> None:
        if self._mlx_cache is not None:
            request = self._mlx_render_request
            if (
                request is not None
                and request[0] is process
                and process is self.process
                and request != self._consumed_render_request
            ):
                try:
                    self._send(request[0], {"type": "cancel", "request_id": request[1]})
                except OSError, TTSSynthesisError:
                    self._terminate_process(process)
            return
        # Buffered PCM can still be playing after the worker finished synthesis.
        if (
            self._active_request is not None
            and self._active_request[0] is process
            and self._completed_render_request == self._active_request
        ):
            return
        self._terminate_process(process)

    def _discard_finished_render_frames(self) -> None:
        if self._mlx_cache is not None:
            request, self._mlx_render_request = self._mlx_render_request, None
            if (
                request is not None
                and request[0] is self.process
                and request != self._consumed_render_request
            ):
                self._drain_cancelled_render(*request)
            return
        request = self._active_request
        if (
            request is None
            or request != self._completed_render_request
            or request == self._consumed_render_request
        ):
            return
        while True:
            try:
                frame = self._messages.get_nowait()
            except queue.Empty:
                return
            process, document, _payload = frame
            if (
                process is not request[0]
                or document.get("request_id") != request[1]
                or document.get("type")
                not in {
                    "chunk",
                    "batch-lane",
                    "preparation-phase",
                    "fish-memory",
                    "fish-request-prepared",
                    "result",
                }
            ):
                self._messages.put(frame)
                return
            if document.get("type") == "result":
                self._consumed_render_request = request
                return

    def _drain_cancelled_render(self, process: WorkerProcess, request_id: str) -> None:
        # Only the render owner reads replies. Wait for the SDK iterator to close
        # on its inference thread before allowing the next command to use the model.
        try:
            self._send(process, {"type": "cancel", "request_id": request_id})
            deadline = monotonic() + min(self.request_timeout, 3.0)
            while (remaining := deadline - monotonic()) > 0:
                document, _ = self._next_frame(process, timeout=remaining)
                kind = document.get("type")
                if document.get("request_id") == request_id and kind in {
                    "result",
                    "error",
                }:
                    self._consumed_render_request = (process, request_id)
                    return
                if kind in {"fatal", "eof", "reader-error"}:
                    break
        except OSError, queue.Empty, TTSSynthesisError:
            pass
        self._terminate_process(process)

    def shutdown(self) -> None:
        self._closed = True
        self._stop_requested.set()
        if self._startup is not None:
            self._startup.cancelled.set()
        process = self.process
        if process is None:
            if self._runtime_use is not None:
                self._runtime_use.close()
                self._runtime_use = None
            return
        try:
            self._send(process, {"type": "shutdown"})
            process.wait(timeout=2.0)
        except Exception:
            self._terminate_process(process)
        finally:
            if self.process is process:
                self.process = None
            if self._runtime_use is not None:
                self._runtime_use.close()
                self._runtime_use = None

    def _terminate_process(self, process: _ProcessControls | None) -> None:
        if process is None:
            return
        current_process = self.process is process
        if current_process:
            self.process = None
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass  # Kill is final; do not turn shutdown into another hang.

    def _resolve_audio_output(self) -> AudioOutput:
        audio_output = resolve_audio_output(self.audio_output)
        self.audio_output = audio_output
        return audio_output

    def _prepare_audio(self, audio: object) -> NDArray[np.float32]:
        prepared = np.asarray(audio, dtype=np.float32).copy()
        sanitize_playback_audio(prepared, self.volume)
        return prepared


@dataclass
class FishWorkerHandoff:
    """Own a detached preview until Stories accepts it or starts a replacement."""

    worker: IsolatedSpeechBackend | FishGgufVoiceRouterBackend | None

    def claim(
        self,
        registry: CharacterVoiceRegistry,
        cache_root: Path,
        options: Mapping[str, object],
    ) -> IsolatedSpeechBackend | FishGgufVoiceRouterBackend | None:
        worker = self.worker
        if worker is not None and worker.prepare_fish_story(
            registry, cache_root, options
        ):
            self.worker = None
            return worker
        self.close()
        return None

    def close(self) -> None:
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.shutdown()


class _RetainedWorkerLease:
    def __init__(self, backend: _RetainedBackend) -> None:
        self._backend = backend

    def shutdown(self) -> None:
        return None

    def __getattr__(self, name: str) -> object:
        return getattr(self._backend, name)


_isolated_backend_constructor: Callable[..., IsolatedSpeechBackend] = (
    IsolatedSpeechBackend
)


def _retained_isolated_factory(
    backend: str,
) -> Callable[..., _RetainedBackend]:
    def create(registry: CharacterVoiceRegistry, **options: object) -> _RetainedBackend:
        if backend == "fish-s2-pro":
            return create_fish_worker_backend(registry, **options)
        return _isolated_backend_constructor(backend, registry, **options)

    return create


class RetainedWorkerRuntime:
    """Keep one unchanged isolated worker alive across controller restarts."""

    supports_startup_cancellation = True
    supports_startup_progress = True
    supports_deferred_startup = True

    def __init__(
        self,
        backend: str,
        *,
        backend_factory: Callable[..., _RetainedBackend] | None = None,
    ) -> None:
        self.backend = backend
        self.backend_factory: Callable[..., _RetainedBackend] = (
            backend_factory or _retained_isolated_factory(backend)
        )
        self._lock = threading.Lock()
        self._instance: _RetainedBackend | None = None
        self._identity: str | None = None

    def __call__(
        self, registry: CharacterVoiceRegistry, **options: object
    ) -> _RetainedWorkerLease:
        validate_volume(options.get("volume", 1.0))
        narrator_reference = options.get("narrator_reference")
        if narrator_reference is not None and not isinstance(
            narrator_reference, (str, Path)
        ):
            raise TTSConfigurationError(
                "Speech worker narrator_reference must be text or a path"
            )
        startup_cancellation = options.get("startup_cancellation")
        if not _is_cancellation(startup_cancellation):
            raise TTSConfigurationError(
                "Speech worker startup cancellation must be callable or Event-like"
            )
        startup_progress = options.get("startup_progress")
        if not _is_startup_progress(startup_progress):
            raise TTSConfigurationError("Speech worker startup progress is invalid")
        identity = self._configuration_identity(registry, options)
        with self._lock:
            instance = self._instance
            process = None if instance is None else instance.process
            dead = instance is not None and (
                (
                    process is None
                    and getattr(instance, "deferred_startup", False) is not True
                    and getattr(instance, "starts_on_demand", False) is not True
                )
                or (process is not None and process.poll() is not None)
                or getattr(instance, "_closed", False) is True
                or (
                    getattr(instance, "startup_pending", False) is True
                    and getattr(instance, "startup_cancelled", False) is True
                )
            )
            if instance is not None and (identity != self._identity or dead):
                instance.shutdown()
                instance = None
            if instance is None:
                instance = self.backend_factory(registry, **options)
                self._instance = instance
                self._identity = identity
            else:
                instance.registry = registry
                if self.backend == "fish-s2-pro" or "narrator_reference" in options:
                    instance.narrator_reference = narrator_reference
                instance.startup_cancellation = startup_cancellation
                instance.startup_progress = startup_progress
                if "volume" in options:
                    instance.set_volume(options["volume"])
        return _RetainedWorkerLease(instance)

    def shutdown(self) -> None:
        with self._lock:
            instance, self._instance = self._instance, None
            self._identity = None
        if instance is not None:
            instance.shutdown()

    def _configuration_identity(
        self, registry: CharacterVoiceRegistry, options: Mapping[str, object]
    ) -> str:
        stable_options = {
            key: _worker_option_identity(value)
            for key, value in options.items()
            if key
            not in {
                "startup_cancellation",
                "startup_progress",
                "volume",
                "defer_startup",
            }
        }
        if self.backend == "fish-s2-pro":
            # Each request carries the current voices. Changing a transcript
            # invalidates voice caches in the worker, not the model weights.
            stable_options.pop("narrator_reference", None)
            stable_options["model_name"] = fish_model_source(
                cast(str | None, options.get("model_name"))
            )
            return json.dumps(stable_options, sort_keys=True, separators=(",", ":"))
        model_cache = None
        if self.backend == "pocket-tts":
            from vntts.pocket_model import (
                normalize_pocket_model_name,
                pocket_model_cache,
                pocket_public_model_cache,
            )

            model_name = normalize_pocket_model_name(options.get("model_name"))
            cloning_cache = pocket_model_cache(model_name)
            cache = cloning_cache or pocket_public_model_cache(model_name)
            if cache is not None:
                model_cache = (str(cache), cloning_cache is not None)
        return json.dumps(
            [_serialize_registry(registry), stable_options, model_cache],
            sort_keys=True,
            separators=(",", ":"),
        )


def _worker_option_identity(value: object) -> object:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value.expanduser().resolve())
    return {"object_id": id(value)}


def create_pocket_worker_backend(
    registry: CharacterVoiceRegistry, **options: object
) -> IsolatedSpeechBackend:
    return _isolated_backend_constructor("pocket-tts", registry, **options)


def create_chatterbox_worker_backend(
    registry: CharacterVoiceRegistry, **options: object
) -> IsolatedSpeechBackend:
    return _isolated_backend_constructor("chatterbox-nano", registry, **options)


def create_moss_worker_backend(
    registry: CharacterVoiceRegistry, **options: object
) -> MossCppVoiceRouterBackend | IsolatedSpeechBackend:
    from vntts.moss_cpp_backend import MossCppVoiceRouterBackend, moss_cpp_requested

    if moss_cpp_requested(options.get("model_name")):
        return MossCppVoiceRouterBackend(registry, **options)
    return _isolated_backend_constructor("moss-tts", registry, **options)


def create_qwen_worker_backend(
    registry: CharacterVoiceRegistry, **options: object
) -> IsolatedSpeechBackend:
    options["model_name"] = QWEN_CUDA_MODEL if sys.platform == "win32" else QWEN_MODEL
    cancellation = options.get("startup_cancellation")
    if not _is_cancellation(cancellation):
        raise TTSConfigurationError(
            "Speech worker startup cancellation must be callable or Event-like"
        )
    progress = options.get("startup_progress")
    if not _is_startup_progress(progress):
        raise TTSConfigurationError("Speech worker startup progress is invalid")
    validate_volume(options.get("volume", 1.0))
    if "runtime_directory" not in options and options.get("defer_startup") is not True:
        from vntts.qwen_model import ensure_qwen_runtime, resolve_qwen_runtime_paths

        if progress is not None:
            progress("Preparing Qwen3-TTS runtime...")
        paths = (
            ensure_qwen_runtime(cancellation=cancellation, progress=progress)
            if options.get("allow_download", True)
            else resolve_qwen_runtime_paths()
        )
        options["runtime_directory"] = paths[0]
    return _isolated_backend_constructor("qwen-tts", registry, **options)


def create_zonos_worker_backend(
    registry: CharacterVoiceRegistry, **options: object
) -> IsolatedSpeechBackend:
    return _isolated_backend_constructor("zonos3-mini", registry, **options)


def create_fish_worker_backend(
    registry: CharacterVoiceRegistry, **options: object
) -> IsolatedSpeechBackend | FishGgufVoiceRouterBackend:
    if fish_gguf_requested(options.get("model_name")):
        from vntts.fish_gguf_backend import FishGgufVoiceRouterBackend

        return FishGgufVoiceRouterBackend(registry, **options)
    options["model_name"] = fish_model_source(
        cast(str | None, options.get("model_name"))
    )
    return _isolated_backend_constructor("fish-s2-pro", registry, **options)


def create_moss_delay_worker_backend(
    registry: CharacterVoiceRegistry, **options: object
) -> IsolatedSpeechBackend:
    return _isolated_backend_constructor("moss-tts-delay", registry, **options)


for _factory in (
    create_pocket_worker_backend,
    create_chatterbox_worker_backend,
    create_moss_worker_backend,
    create_qwen_worker_backend,
    create_fish_worker_backend,
    create_zonos_worker_backend,
    create_moss_delay_worker_backend,
):
    setattr(_factory, "supports_startup_cancellation", True)
    setattr(_factory, "supports_startup_progress", True)

for _factory in (
    create_pocket_worker_backend,
    create_chatterbox_worker_backend,
    create_qwen_worker_backend,
    create_fish_worker_backend,
    create_zonos_worker_backend,
    create_moss_delay_worker_backend,
):
    setattr(_factory, "supports_deferred_startup", True)
