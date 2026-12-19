"""Leaf validation and projection for generated-audio manifests."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO, Protocol, TypeAlias, TypedDict, cast

from vntts_artifacts.audio import (
    Pcm16MonoWavError,
    read_pcm16_mono_wav,
)
from vntts_artifacts.voice_manifest import (
    VoiceManifestEntry,
    VoiceManifestError,
    normalize_character_name,
    validate_voice_manifest,
)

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
from vntts.document_identity import sha256_file
from vntts.json_types import decode_json
from vntts.path_safety import ContainedPaths, read_regular_bytes
from vntts.prepared_audio.projection import (
    GenerationProjectionError,
    project_manifest_entries,
)
from vntts.prepared_audio.projection import (
    RecordedVoice as RecordedVoice,
)
from vntts.prepared_audio.projection import (
    audio_event_omission_entries as project_audio_event_omission_entries,
)
from vntts.prepared_audio.projection import (
    safe_generation_relative_path as projection_relative_path,
)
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


_JsonObject: TypeAlias = dict[str, object]
_GenerationResult: TypeAlias = _JsonObject
_GenerationState: TypeAlias = _JsonObject


class _Pcm16MonoWavInfo(Protocol):
    duration_seconds: float
    peak: float
    sample_count: int
    sample_rate: int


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
    locations = RecordingPaths(Path(output_directory)) if validate_files else None

    def measure(
        queue_id: str, result: _GenerationResult, relative: Path
    ) -> tuple[int, int]:
        assert locations is not None
        audio = locations.resolve(relative, "Generated WAV")
        quality = validate_success_file(queue_id, result, audio)
        return quality.sample_rate, quality.sample_count

    try:
        return project_manifest_entries(
            state,
            statuses={("approved", "approved")},
            measure=measure if locations is not None else None,
        )
    except GenerationProjectionError as error:
        raise BulkGenerationError(str(error)) from error


def audio_event_omission_entries(state: _GenerationState) -> list[dict[str, object]]:
    """Project validated terminal omissions for a published pack."""
    try:
        return project_audio_event_omission_entries(state)
    except GenerationProjectionError as error:
        raise BulkGenerationError(str(error)) from error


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
    try:
        return projection_relative_path(value, label)
    except GenerationProjectionError as error:
        raise BulkGenerationError(str(error)) from error


def contained_generation_path(root: Path | str, relative: Path, label: str) -> Path:
    return RecordingPaths(Path(root)).resolve(relative, label)


class RecordingPaths:
    """Keep containment errors specific to generation output."""

    def __init__(self, output: Path) -> None:
        self.output = output
        self._paths = ContainedPaths(output)

    def resolve(self, relative: Path, label: str) -> Path:
        try:
            return self._paths.resolve(relative, label)
        except ValueError as error:
            raise BulkGenerationError(
                f"{label} must stay within generation output"
            ) from error


__all__ = [
    "AudioQuality",
    "RecordingPaths",
    "approved_manifest_entries",
    "audio_event_omission_entries",
    "capture_generated_wav",
    "contained_generation_path",
    "inspect_generated_wav",
    "inspect_generated_wav_with_samples",
    "safe_generation_relative_path",
    "validate_success_file",
    "validate_success_file_with_speech_quality",
]
