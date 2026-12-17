"""Leaf validation and projection for generated-audio manifests."""

from __future__ import annotations

import copy
import hashlib
import io
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO, Protocol, TypeAlias, TypedDict, TypeGuard, cast

from vntts_artifacts.audio import (
    PCM16_MONO_WAV_FORMAT,
    Pcm16MonoWavError,
    read_pcm16_mono_wav,
)
from vntts_artifacts.voice_manifest import (
    VoiceManifestEntry,
    VoiceManifestError,
    normalize_character_name,
    validate_voice_manifest,
)

from vntts.anecdote_speech import ANECDOTE_SPEECH_FIELD
from vntts.authoring.authority import AuthoritySnapshot
from vntts.authoring.generation_lease import (
    BulkGenerationError,
    BulkGenerationSourceChangedError,
)
from vntts.authoring.missing_voice_policy import generation_voice_configured
from vntts.authoring.speech_quality import (
    LEGACY_SPEECH_QUALITY_ANALYSIS_VERSION,
    SPEECH_QUALITY_ANALYSIS_VERSION,
    SpeechQuality,
    measure_generated_speech_samples,
)
from vntts.bounded_cache import BoundedCache
from vntts.content_revision import SourceSignature, reusable_file_signature
from vntts.document_identity import canonical_document_sha256, sha256_file
from vntts.json_types import decode_json
from vntts.path_safety import read_regular_bytes
from vntts.voices import validate_voice_reference_paths


class GeneratedAudioUnavailableError(BulkGenerationError):
    """Saved audio is absent or its bytes no longer represent the saved WAV."""


@dataclass(frozen=True)
class AudioQuality:
    duration_seconds: float
    sample_rate: int
    channels: int
    sample_count: int
    peak: float


# Consecutive audits walk a whole story in the same order. Keep room for
# long stories so the first recordings don't evict the last ones on every
# pass. Only scalar measurements are retained, never WAV bytes or samples.
_QUALITY_CACHE_ENTRIES = 2048
_audio_quality_cache = BoundedCache[tuple[str, bool], AudioQuality](
    _QUALITY_CACHE_ENTRIES
)
_speech_quality_cache = BoundedCache[tuple[str, bool, int], SpeechQuality](
    _QUALITY_CACHE_ENTRIES
)


class GenerationControlSnapshot(TypedDict):
    role: str
    kind: str
    path: Path
    sha256: str


class RecordedVoice(TypedDict):
    source_character: str
    speaker: str
    reference_sha256s: list[str]


_JsonObject: TypeAlias = dict[str, object]
_GenerationResult: TypeAlias = _JsonObject
_GenerationState: TypeAlias = _JsonObject


class _Pcm16MonoWavInfo(Protocol):
    duration_seconds: float
    peak: float
    sample_count: int
    sample_rate: int


def _is_generation_items(value: object) -> TypeGuard[dict[str, _GenerationResult]]:
    return isinstance(value, dict) and all(
        isinstance(queue_id, str) and isinstance(result, dict)
        for queue_id, result in value.items()
    )


def _generation_items(state: _GenerationState) -> dict[str, _GenerationResult]:
    items = state["items"]
    if not _is_generation_items(items):
        raise BulkGenerationError("Generation state items are malformed")
    return items


class RetainedVoiceReferences:
    """Pin one worker session to its reference WAVs, without retaining audio."""

    def __init__(self) -> None:
        self._admitted: dict[Path, str] | None = None
        self._verified: dict[Path, tuple[SourceSignature, str]] = {}

    def bind(self, checksums: dict[Path, str]) -> None:
        if self._admitted is None:
            self._admitted = checksums
        elif checksums != self._admitted:
            raise BulkGenerationSourceChangedError(
                "Voice references changed during generation"
            )

    def backend_started(self) -> None:
        # A new worker or a handoff can run external code. Read the files
        # independently after startup, even on a reliable filesystem.
        self._verified.clear()

    def digest(self, path: Path) -> str:
        try:
            before = reusable_file_signature(path)
            cached = self._verified.get(path)
            if cached is not None and cached[0] == before:
                return cached[1]
            digest = sha256_file(path)
            if before is not None:
                if reusable_file_signature(path) != before:
                    raise BulkGenerationSourceChangedError(
                        f"Voice reference changed while reading: {path}"
                    )
                self._verified[path] = before, digest
            return digest
        except OSError as error:
            raise BulkGenerationError(
                f"Unable to read voice reference {path}: {error}"
            ) from error


@dataclass(frozen=True)
class GenerationVoiceManifest:
    """A single parse of the bytes identified by a generation control."""

    path: Path
    sha256: str
    document: dict[str, object]
    entries: tuple[VoiceManifestEntry, ...]

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        expected_sha256: str | None = None,
        strict_utf8: bool = False,
        allow_legacy: bool = True,
    ) -> GenerationVoiceManifest:
        payload = read_regular_bytes(path)
        digest = hashlib.sha256(payload).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise BulkGenerationSourceChangedError(
                "Recorded voice manifest changed during capture"
            )
        return cls.from_snapshot(
            path, payload, digest, strict_utf8=strict_utf8, allow_legacy=allow_legacy
        )

    @classmethod
    def from_snapshot(
        cls,
        path: Path,
        payload: bytes,
        digest: str,
        *,
        strict_utf8: bool,
        allow_legacy: bool = True,
    ) -> GenerationVoiceManifest:
        # Legacy recording attribution accepts the JSON decoder's byte encodings.
        try:
            document = decode_json(payload.decode("utf-8") if strict_utf8 else payload)
        except ValueError as error:
            raise VoiceManifestError(
                f"Unable to read voice manifest {path}: {error}"
            ) from error
        entries = validate_voice_manifest(document, allow_legacy=allow_legacy)
        return cls(path, digest, cast(_JsonObject, document), entries)


def generation_voice_manifest(
    controls: Sequence[GenerationControlSnapshot],
    captured: GenerationVoiceManifest | bytes | None,
    *,
    require_fallback: bool = False,
) -> GenerationVoiceManifest | None:
    """Bind the pre-startup parse to the current controls, or load a direct caller's manifest."""
    control = next(
        (value for value in controls if value["role"] == "voice_manifest"), None
    )
    if control is None or control["kind"] != "file" or captured is None:
        if require_fallback:
            raise BulkGenerationError(
                "Narrator fallback requires a bound voice_manifest control"
            )
        return None
    check_paths = require_fallback or isinstance(captured, GenerationVoiceManifest)
    try:
        if isinstance(captured, bytes):
            captured = GenerationVoiceManifest.from_snapshot(
                control["path"],
                captured,
                control["sha256"],
                strict_utf8=require_fallback,
            )
        elif (captured.path, captured.sha256) != (control["path"], control["sha256"]):
            raise BulkGenerationSourceChangedError(
                "Voice manifest changed before the run started"
            )
        if check_paths:
            # Paths can become links during backend startup even with identical bytes.
            validate_voice_reference_paths(captured.entries, captured.path)
        return captured
    except (OSError, ValueError) as error:
        if check_paths:
            raise BulkGenerationError(str(error)) from error
        # Legacy/custom producers may bind a different control format.
        return None


def snapshot_recorded_voices(
    controls: Sequence[GenerationControlSnapshot],
    manifest: GenerationVoiceManifest | None,
    *,
    narrator_character: str | None = None,
    backend: str,
    model_name: str,
) -> dict[str, RecordedVoice]:
    """Keep display identities from the same immutable inputs used for synthesis."""
    if manifest is None:
        return {}
    try:
        references = {
            control["path"]: control["sha256"]
            for control in controls
            if control["kind"] == "file"
            and control["role"].startswith(("voice_reference:", "narrator_selection:"))
        }
        result: dict[str, RecordedVoice] = {}
        reference_paths: dict[str, tuple[Path, ...]] = {}
        raw_voices = cast(list[_JsonObject], manifest.document["voices"])
        for raw, voice in zip(raw_voices, manifest.entries, strict=True):
            # All current cloning backends use the first reference, not the pool.
            paths: tuple[Path, ...] = tuple(
                (manifest.path.parent / value).resolve() for value in voice.references
            )
            reference: Path | None = paths[0] if paths else None
            digest = references.get(reference) if reference is not None else None
            if reference is not None and digest is None:
                continue
            if not generation_voice_configured(
                backend, voice.speaker, voice.references, model_name=model_name
            ):
                continue
            source = raw.get("vntts.source_character", voice.character)
            if not isinstance(source, str) or not source.strip():
                continue
            identity: RecordedVoice = {
                "source_character": source.strip(),
                "speaker": voice.speaker,
                "reference_sha256s": [digest] if digest else [],
            }
            for name in (voice.character, *voice.aliases):
                result[normalize_character_name(name)] = identity
                reference_paths[normalize_character_name(name)] = paths
        narrator_controls = [
            control
            for control in controls
            if control["role"].startswith("narrator_selection:")
        ]
        if len(narrator_controls) == 1:
            narrator_character = narrator_controls[0]["role"].removeprefix(
                "narrator_selection:"
            )
        selected = result.get(normalize_character_name(narrator_character or ""))
        if selected is not None and len(narrator_controls) == 1:
            control = narrator_controls[0]
            if control["path"] not in reference_paths.get(
                normalize_character_name(narrator_character or ""), ()
            ):
                selected = None
            else:
                selected = {
                    "source_character": selected["source_character"],
                    "speaker": selected["speaker"],
                    "reference_sha256s": [control["sha256"]],
                }
        # Without an explicit narrator selection, the backend may use another default.
        result.pop("narrator", None)
        if selected is not None:
            result["narrator"] = selected
        return result
    except OSError, ValueError:
        # Legacy/custom producers may bind a different control format.
        return {}


def inspect_generated_wav(
    path: Path | str | BinaryIO, *, allow_short_audio_event: bool = False
) -> AudioQuality:
    """Validate the normalized generated-audio WAV contract."""
    quality, _samples = inspect_generated_wav_with_samples(
        path, allow_short_audio_event=allow_short_audio_event
    )
    return quality


def inspect_generated_wav_with_samples(
    path: Path | str | BinaryIO, *, allow_short_audio_event: bool = False
) -> tuple[AudioQuality, Sequence[int]]:
    """Validate one generated WAV and retain its decoded PCM16 samples."""
    try:
        samples, info = read_pcm16_mono_wav(path)
    except (OSError, Pcm16MonoWavError) as error:
        raise BulkGenerationError(
            f"Generated output is not a readable PCM16 mono WAV: {error}"
        ) from error
    return (
        _audio_quality(info, allow_short_audio_event=allow_short_audio_event),
        samples,
    )


def _audio_quality(
    info: _Pcm16MonoWavInfo, *, allow_short_audio_event: bool = False
) -> AudioQuality:
    if info.sample_rate < 16_000:
        raise BulkGenerationError("Generated WAV sample rate must be at least 16 kHz")
    minimum_duration = 0.02 if allow_short_audio_event else 0.1
    if info.duration_seconds < minimum_duration or info.duration_seconds > 180:
        raise BulkGenerationError(
            f"Generated WAV duration is implausible: {info.duration_seconds:.2f}s"
        )
    if info.peak < 0.001:
        raise BulkGenerationError("Generated WAV is effectively silent")
    if info.peak >= 1.0:
        raise BulkGenerationError("Generated WAV is clipped")
    return AudioQuality(
        duration_seconds=round(info.duration_seconds, 4),
        sample_rate=info.sample_rate,
        channels=1,
        sample_count=info.sample_count,
        peak=round(info.peak, 6),
    )


def approved_manifest_entries(
    state: _GenerationState,
    output_directory: Path | str,
    *,
    validate_files: bool = True,
) -> list[dict[str, object]]:
    """Project approved state items into stable generated-audio entries."""
    return _manifest_entries(
        state,
        output_directory,
        statuses={("approved", "approved")},
        validate_files=validate_files,
    )


def runtime_progress_manifest_entries(
    state: _GenerationState,
    output_directory: Path | str,
    *,
    validate_files: bool = True,
) -> list[dict[str, object]]:
    """Project complete validated WAVs for temporary playback during generation."""
    return _manifest_entries(
        state,
        output_directory,
        statuses={
            ("generated", "pending_review"),
            ("approved", "approved"),
        },
        validate_files=validate_files,
    )


def runtime_progress_live_fallback_entries(
    state: _GenerationState,
) -> list[dict[str, object]]:
    """Project terminal fallback decisions needed by partial playback."""
    entries = []
    for result in _generation_items(state).values():
        decision = result.get("live_fallback")
        if not isinstance(decision, dict):
            continue
        entries.append(
            {
                **copy.deepcopy(decision),
                "decision_sha256": canonical_document_sha256(decision),
            }
        )
    entries.sort(key=lambda entry: (entry["line_id"], entry["text_sha256"]))
    return entries


def _manifest_entries(
    state: _GenerationState,
    output_directory: Path | str,
    *,
    statuses: set[tuple[str, str]],
    validate_files: bool,
) -> list[dict[str, object]]:
    entries = []
    for queue_id, result in _generation_items(state).items():
        status = result.get("status"), result.get("review_status")
        if status not in statuses:
            continue
        relative = safe_generation_relative_path(
            result.get("path"), f"State item {queue_id!r} path"
        )
        if validate_files:
            audio = contained_generation_path(
                output_directory, relative, "Generated WAV"
            )
            quality = validate_success_file(queue_id, result, audio)
            sample_rate = quality.sample_rate
            sample_count = quality.sample_count
        else:
            stored_quality = result.get("quality")
            if not isinstance(stored_quality, dict):
                raise BulkGenerationError(
                    f"Generated WAV quality is missing for {queue_id!r}"
                )
            sample_rate = _nonnegative_int(
                stored_quality.get("sample_rate"),
                f"State item {queue_id!r} sample_rate",
            )
            sample_count = _nonnegative_int(
                stored_quality.get("sample_count"),
                f"State item {queue_id!r} sample_count",
            )
        entry = {
            "queue_id": queue_id,
            "line_id": result["line_id"],
            "text_sha256": result["text_sha256"],
            "audio": relative.as_posix(),
            "audio_format": PCM16_MONO_WAV_FORMAT,
            "audio_sha256": result["file_sha256"],
            "sample_rate": sample_rate,
            "sample_count": sample_count,
            "provider": result["provider"],
            "model": result["model"],
            "prompt_sha256": result["prompt_sha256"],
            "seed": result["seed"],
            "review_status": status[1],
        }
        for field in (
            "updated_at",
            "generation_profile",
            "prompt_applied",
            "queue_annotations_sha256",
            "synthesis_provenance_sha256",
            "synthesis_configuration",
            "synthesis_text_sha256",
            "text_transform",
            "speaker",
            "requested_voice_character",
            "voice_character",
            "synthesis_fallback",
            "narrator_character",
            "speech_quality",
            "carry_forward",
            "failure_repair",
            "attempts",
            "attempts_by_provider",
            "cohort_review",
            "outcome_merge",
            "terminal_conflict_resolution",
            "seed_applied",
            "audio_event_composition",
            "vntts.recorded_voice",
            ANECDOTE_SPEECH_FIELD,
        ):
            if field in result:
                entry[field] = result.get(field)
        entries.append(entry)
    entries.sort(key=lambda entry: (entry["line_id"], entry["text_sha256"]))
    return entries


def audio_event_omission_entries(state: _GenerationState) -> list[dict[str, object]]:
    """Project the same validated terminal decisions into every playback manifest."""
    entries = []
    for item in _generation_items(state).values():
        if item.get("status") != "omitted":
            continue
        decision = item.get("audio_event_omission")
        if not isinstance(decision, dict):
            raise BulkGenerationError("Audio-event omission decision is malformed")
        entries.append(
            {
                **copy.deepcopy(decision),
                "decision_sha256": canonical_document_sha256(decision),
            }
        )
    return sorted(entries, key=lambda entry: (entry["line_id"], entry["text_sha256"]))


def validate_success_file(
    queue_id: str, result: _GenerationResult, audio: Path | AuthoritySnapshot
) -> AudioQuality:
    """Validate the checksum and technical quality of captured or live bytes."""
    quality, _speech = _validated_success_analysis(queue_id, result, audio)
    return quality


def validate_success_file_with_speech_quality(
    queue_id: str,
    result: _GenerationResult,
    audio: Path | AuthoritySnapshot,
    *,
    analysis_version: int,
) -> tuple[AudioQuality, SpeechQuality]:
    """Reuse only immutable measurements of these exact verified WAV bytes."""
    if type(analysis_version) is not int or analysis_version not in {
        LEGACY_SPEECH_QUALITY_ANALYSIS_VERSION,
        SPEECH_QUALITY_ANALYSIS_VERSION,
    }:
        raise BulkGenerationError("Generated speech analysis version is invalid")
    quality, speech = _validated_success_analysis(
        queue_id, result, audio, analysis_version=analysis_version
    )
    assert speech is not None
    return quality, speech


def _validated_success_analysis(
    queue_id: str,
    result: _GenerationResult,
    audio: Path | AuthoritySnapshot,
    *,
    analysis_version: int | None = None,
) -> tuple[AudioQuality, SpeechQuality | None]:
    payload, checksum = _verified_success_payload(queue_id, result, audio)
    allow_short = result.get("provider") == "original-game-audio-event"
    key = checksum, allow_short
    quality = _audio_quality_cache.get(key)
    speech = None
    if analysis_version is not None:
        speech = _speech_quality_cache.get((checksum, allow_short, analysis_version))
    if quality is None or analysis_version is not None and speech is None:
        try:
            quality, samples = inspect_generated_wav_with_samples(
                io.BytesIO(payload), allow_short_audio_event=allow_short
            )
        except BulkGenerationError as error:
            raise GeneratedAudioUnavailableError(str(error)) from error
        _audio_quality_cache.put(key, quality)
        if analysis_version is not None:
            speech = measure_generated_speech_samples(
                samples,
                sample_rate=quality.sample_rate,
                duration_seconds=quality.duration_seconds,
                analysis_version=analysis_version,
            )
            _speech_quality_cache.put((checksum, allow_short, analysis_version), speech)
    _validate_stored_quality(queue_id, result, quality)
    return quality, speech


def validate_success_file_with_samples(
    queue_id: str, result: _GenerationResult, audio: Path
) -> tuple[AudioQuality, Sequence[int]]:
    """Validate one WAV and retain its already-read samples for deeper checks."""
    payload, checksum = _verified_success_payload(queue_id, result, audio)
    allow_short = result.get("provider") == "original-game-audio-event"
    quality, samples = inspect_generated_wav_with_samples(
        io.BytesIO(payload), allow_short_audio_event=allow_short
    )
    _audio_quality_cache.put((checksum, allow_short), quality)
    _validate_stored_quality(queue_id, result, quality)
    return quality, samples


def capture_generated_wav(queue_id: str, audio: Path) -> AuthoritySnapshot:
    """Capture one WAV for all rows that refer to it in this operation."""
    try:
        payload = read_regular_bytes(audio)
    except FileNotFoundError as error:
        raise GeneratedAudioUnavailableError(
            f"Generated WAV is missing for {queue_id!r}: {audio}"
        ) from error
    except OSError as error:
        raise BulkGenerationError(
            f"Generated output is not a readable PCM16 mono WAV: {error}"
        ) from error
    return AuthoritySnapshot(audio, payload, hashlib.sha256(payload).hexdigest())


def _verified_success_payload(
    queue_id: str, result: _GenerationResult, audio: Path | AuthoritySnapshot
) -> tuple[bytes, str]:
    captured = (
        audio
        if isinstance(audio, AuthoritySnapshot)
        else capture_generated_wav(queue_id, audio)
    )
    if captured.sha256 != result.get("file_sha256"):
        raise GeneratedAudioUnavailableError(
            f"Generated WAV checksum mismatch for {queue_id!r}"
        )
    return captured.payload, captured.sha256


def _validate_stored_quality(
    queue_id: str, result: _GenerationResult, quality: AudioQuality
) -> None:
    stored = result.get("quality")
    if not isinstance(stored, dict):
        raise BulkGenerationError(f"Generated WAV quality is missing for {queue_id!r}")
    for field, value in asdict(quality).items():
        stored_value = stored.get(field)
        if isinstance(stored_value, bool) or stored_value != value:
            raise BulkGenerationError(
                f"Generated WAV quality {field} mismatch for {queue_id!r}"
            )


def safe_generation_relative_path(value: object, label: str) -> Path:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise BulkGenerationError(f"{label} must be a relative POSIX path")
    if "\\" in value:
        raise BulkGenerationError(f"{label} must use POSIX separators")
    path = Path(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise BulkGenerationError(f"{label} must stay within generation output")
    return path


def contained_generation_path(root: Path | str, relative: Path, label: str) -> Path:
    root = Path(root).resolve()
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise BulkGenerationError(
            f"{label} must stay within generation output"
        ) from error
    return candidate


class RecordingPaths:
    """Resolve each parent once within a single inspection of one output."""

    def __init__(self, output: Path) -> None:
        self.output = output
        self._parents: dict[Path, Path] = {}

    def resolve(self, relative: Path, label: str) -> Path:
        # Windows paths can contain reparse points and drive-relative names.
        if os.name == "nt" or relative.name == "..":
            return contained_generation_path(self.output, relative, label)
        parent = relative.parent
        if parent not in self._parents:
            self._parents[parent] = contained_generation_path(
                self.output, parent, label
            )
        candidate = self._parents[parent] / relative.name
        if candidate.is_symlink():
            return contained_generation_path(self.output, relative, label)
        return candidate


def _integer(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise BulkGenerationError(f"{label} must be an integer")
    return value


def _nonnegative_int(value: object, label: str) -> int:
    value = _integer(value, label)
    if value < 0:
        raise BulkGenerationError(f"{label} must be nonnegative")
    return value


__all__ = [
    "AudioQuality",
    "RecordingPaths",
    "approved_manifest_entries",
    "audio_event_omission_entries",
    "capture_generated_wav",
    "contained_generation_path",
    "inspect_generated_wav",
    "inspect_generated_wav_with_samples",
    "runtime_progress_manifest_entries",
    "runtime_progress_live_fallback_entries",
    "safe_generation_relative_path",
    "validate_success_file",
    "validate_success_file_with_speech_quality",
]
