"""Encode and decode speech requests, PCM frames and synthesis results."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeAlias, TypeGuard

import numpy as np
from numpy.typing import NDArray

from vntts.huggingface_assets import AssetProgress
from vntts.json_types import is_json_object
from vntts.speaker_announcements import MOSS_ANNOUNCEMENT_INSTRUCTION
from vntts.speech.backends.fish.context import validate_fish_instruction
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.synthesis import (
    SynthesisCachePolicy,
    SynthesisCompletion,
    SynthesisDiagnostics,
    SynthesisLimits,
    SynthesisRequest,
    SynthesisResult,
    SynthesisTiming,
)
from vntts.speech.worker.bootstrap import FRAME_LENGTH
from vntts.speech.worker.messages import (
    FrameDocument,
    RegistryDocument,
    SynthesisDiagnosticsDocument,
    SynthesisLimitsDocument,
    SynthesisResultDocument,
    SynthesisTimingDocument,
    VoiceDocument,
)
from vntts.voices import CharacterVoice, CharacterVoiceRegistry

WorkerFrame: TypeAlias = tuple[FrameDocument, bytes]


WorkerOptions: TypeAlias = dict[str, object]


class _ReadableBinaryStream(Protocol):
    def read(self, size: int = -1) -> bytes: ...


def _is_document(value: object) -> TypeGuard[FrameDocument]:
    return is_json_object(value)


def _required_text(document: Mapping[str, object], field: str) -> str:
    value = document[field]
    if not isinstance(value, str):
        raise TTSConfigurationError(f"Speech worker {field} must be text")
    return value


def _speech_instruction(backend: str, value: object) -> str | None:
    if backend == "moss-tts" and value == MOSS_ANNOUNCEMENT_INSTRUCTION:
        return MOSS_ANNOUNCEMENT_INSTRUCTION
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
    voice: VoiceDocument = {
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
    if document.get("automatic_transcript") is True:
        voice["automatic_transcript"] = True
    return voice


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


@dataclass(frozen=True)
class _RegistrySnapshot:
    voices: tuple[CharacterVoice, ...]
    assignments: dict[str, CharacterVoice | None]
    document: RegistryDocument

    def matches(
        self,
        voices: tuple[CharacterVoice, ...],
        assignments: dict[str, CharacterVoice | None],
    ) -> bool:
        # Bindings are frozen, but recognition can fill a cached transcript
        # without replacing the binding. Voice equality ignores pending subtitles.
        if (
            len(voices) != len(self.voices)
            or self.assignments.keys() != assignments.keys()
        ):
            return False

        def unchanged(
            voice: CharacterVoice | None,
            previous: CharacterVoice | None,
            sent: VoiceDocument | None,
        ) -> bool:
            return voice is previous and (
                voice is None
                or voice.pending_subtitles is None
                or (
                    sent is not None
                    and voice.known_transcript == sent["reference_transcript"]
                )
            )

        return all(
            unchanged(voice, old, sent)
            for voice, old, sent in zip(
                voices, self.voices, self.document["voices"], strict=True
            )
        ) and all(
            unchanged(voice, self.assignments[name], self.document["assignments"][name])
            for name, voice in assignments.items()
        )


def _serialize_registry(
    registry: CharacterVoiceRegistry,
    active_characters: tuple[str, ...] = (),
    *,
    include_recognized: bool = True,
) -> RegistryDocument:
    return _registry_snapshot(
        registry, active_characters, None, include_recognized=include_recognized
    ).document


def _registry_snapshot(
    registry: CharacterVoiceRegistry,
    active_characters: tuple[str, ...],
    previous: _RegistrySnapshot | None,
    *,
    include_recognized: bool = True,
) -> _RegistrySnapshot:
    # Only requested voices may start recognition, even on a cache hit.
    for character in active_characters:
        registry.prepare_transcript(character)
    voices = registry.unique_voices()
    assignments = registry.assignments.copy()
    if previous is not None and previous.matches(voices, assignments):
        return previous

    def serialize(voice: CharacterVoice) -> VoiceDocument:
        document: VoiceDocument = {
            "character": voice.character,
            "speaker": voice.speaker,
            "aliases": list(voice.aliases),
            "references": [str(value) for value in voice.references],
            "reference_transcript": voice.reference_transcript,
            "reference_root": (
                None if voice.reference_root is None else str(voice.reference_root)
            ),
        }
        if (
            include_recognized
            and voice.pending_subtitles is not None
            and voice.reference_transcript is None
        ):
            document["automatic_transcript"] = True
            document["reference_transcript"] = voice.known_transcript
        return document

    document: RegistryDocument = {
        "voices": [serialize(voice) for voice in voices],
        "assignments": {
            character: None if voice is None else serialize(voice)
            for character, voice in assignments.items()
        },
    }

    return _RegistrySnapshot(voices, assignments, document)


def _voice_from_document(value: VoiceDocument) -> CharacterVoice:
    # Keep the original paths for the lifetime of the registry. Resolving links
    # here would pin their old targets and hide them from ownership checks.
    references = tuple(
        Path(item).expanduser().absolute() for item in value["references"]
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
            else Path(reference_root).expanduser().absolute()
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
        instruction=_speech_instruction(backend, document.get("instruction")),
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
