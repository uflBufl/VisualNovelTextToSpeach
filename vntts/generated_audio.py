"""Load prepared recordings, runtime progress and authorized fallback decisions."""

from __future__ import annotations

import hashlib
import io
import logging
import wave
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import TypeAlias, cast

import numpy as np
from numpy.typing import NDArray
from vntts_artifacts.audio import Pcm16MonoWavError
from vntts_artifacts.generated_audio import (
    GeneratedAudioDocument,
    GeneratedAudioEntry,
    GeneratedAudioIndex,
    GeneratedAudioManifestError,
    GeneratedAudioRecord,
    load_generated_audio_document,
    parse_generated_audio_document,
)

from vntts import generation_database
from vntts.audio.events import FISH_AUDIO_EVENTS_TRANSFORMS, stale_fish_text
from vntts.audio.pcm import decode_pcm16
from vntts.bounded_cache import BoundedCache
from vntts.document_identity import canonical_document_sha256, is_lowercase_sha256
from vntts.json_types import has_schema_version
from vntts.path_safety import read_regular_bytes
from vntts.prepared_audio.live_fallback import (
    LIVE_FALLBACK_AUDIO_EVENT_PROJECTION_VERSION,
    LIVE_FALLBACK_AUTOMATIC_RECOVERY_VERSION,
    LIVE_FALLBACK_EVIDENCE_REASONS,
    LIVE_FALLBACK_HYPOTHESES_EXHAUSTED,
    LIVE_FALLBACK_KNOWN_ROLE_EVIDENCE_VERSION,
    LIVE_FALLBACK_MISSING_VOICE_EVIDENCE_VERSION,
    LIVE_FALLBACK_REVIEWED_REJECTION_VERSION,
    LIVE_FALLBACK_SCHEMA,
    LIVE_FALLBACK_VERSION,
    has_supported_live_fallback_policy,
    is_live_fallback_version,
    live_fallback_decision_fields,
    validate_audio_event_projection_evidence,
    validate_automatic_recovery_evidence,
    validate_hypotheses_evidence,
    validate_known_role_evidence,
    validate_missing_voice_evidence,
    validate_reviewed_rejection_evidence,
)
from vntts.prepared_audio.projection import (
    RecordedVoice,
    audio_event_omission_entries,
    runtime_progress_live_fallback_entries,
    runtime_progress_manifest_entries,
)
from vntts.voices import is_unattributed_speaker


@dataclass(frozen=True)
class PreparedGeneratedAudio:
    line_id: str
    text_sha256: str
    samples: NDArray[np.float32]
    sample_rate: int
    narrator_fallback_role: str | None = None
    provider: str | None = None
    model: str | None = None
    voice_character: str | None = None
    recorded_voice: RecordedVoice | None = None
    audio_path: Path | None = None
    audio_sha256: str | None = None
    audio_events_rendered: bool = False
    text_transform: str | None = None


@dataclass(frozen=True)
class GeneratedAudioReference:
    """A selected recording; accepted history must not retain decoded PCM."""

    entry: GeneratedAudioEntryLike
    manifest_root: Path

    @property
    def line_id(self) -> str:
        return cast(str, self.entry.line_id)

    def load(self) -> tuple[PreparedGeneratedAudio | None, str]:
        return _prepare_generated_audio(self.entry, self.manifest_root)


@dataclass(frozen=True)
class LiveFallbackDecision:
    schema: str
    schema_version: int
    reason: str
    provider: str
    model: str
    generation_profile: str
    queue_id: str
    line_id: str
    text_sha256: str
    speaker: str
    requested_voice_character: str
    previous_result_sha256: str | None
    decided_at: str
    decision_sha256: str
    evidence: dict[str, object] | None = None


@dataclass(frozen=True)
class AudioEventOmissionDecision:
    schema: str
    schema_version: int
    reason: str
    queue_id: str
    line_id: str
    text_sha256: str
    speaker: str
    plan_sha256: str
    spoken_text_sha256: str
    decided_at: str
    authority: dict[str, object]
    decision_sha256: str


GeneratedAudioEntryLike: TypeAlias = GeneratedAudioEntry | GeneratedAudioRecord
GeneratedAudioSource: TypeAlias = GeneratedAudioDocument | GeneratedAudioIndex


def recorded_voice_identity(
    entry: GeneratedAudioEntryLike,
) -> RecordedVoice | None:
    """Read historical identity only when it is bound to this recording and route."""
    document = getattr(entry, "document", entry)
    if not isinstance(document, dict):
        return None
    identity = document.get("vntts.recorded_voice")
    if not isinstance(identity, dict) or not has_schema_version(identity, 1):
        return None
    for field in ("audio_sha256", "synthesis_provenance_sha256"):
        if not is_lowercase_sha256(identity.get(field)) or identity[
            field
        ] != document.get(field):
            return None
    for field in ("provider", "model", "voice_character"):
        if (
            not isinstance(identity.get(field), str)
            or not identity[field].strip()
            or identity[field] != document.get(field)
        ):
            return None
    if any(
        not isinstance(identity.get(field), str) or not identity[field].strip()
        for field in ("source_character", "speaker")
    ):
        return None
    references = identity.get("reference_sha256s")
    if not isinstance(references, list) or any(
        not is_lowercase_sha256(value) for value in references
    ):
        return None
    return cast("RecordedVoice", {**identity, "reference_sha256s": list(references)})


def _validate_generated_audio_paths(index: GeneratedAudioSource) -> None:
    manifest_path = getattr(index, "manifest_path", None) or getattr(index, "path")
    root = manifest_path.parent.resolve()
    for entry in index.entries:
        _validate_generated_audio_path(entry.audio, root)


def _validate_generated_audio_path(audio: Path, root: Path) -> None:
    try:
        audio.resolve().relative_to(root)
        relative = audio.absolute().relative_to(root)
        current = root
        for part in relative.parts:
            current /= part
            if current.is_symlink():
                raise ValueError("symlink")
    except (OSError, ValueError) as error:
        raise GeneratedAudioManifestError(
            "Generated audio must stay within the manifest directory without symlinks"
        ) from error


def load_generated_audio_source(path: str | Path) -> GeneratedAudioDocument:
    """Load a package index or project committed SQLite results for playback."""
    path = Path(path).expanduser()
    if path.suffix != ".sqlite3":
        return load_generated_audio_document(path)
    try:
        state = generation_database.read_state(path)
        schema_matches = state.get("schema") == generation_database.STATE_SCHEMA
        if not schema_matches or not has_schema_version(
            state, generation_database.STATE_VERSION
        ):
            raise ValueError("Unsupported generation working-state schema")
        entries = runtime_progress_manifest_entries(state)
        return parse_generated_audio_document(
            path,
            {
                "schema": "vntts.generated-audio",
                "schema_version": 1,
                **{
                    field: state[field]
                    for field in ("game", "language")
                    if state.get(field) is not None
                },
                "source_queue_sha256": state["queue_sha256"],
                "vntts.runtime.progress": True,
                "vntts.speaker_announcements": state.get("speaker_announcements", {}),
                "vntts.authoring.live_fallback": {
                    "schema_version": 1,
                    "mode": "explicit",
                    "entries": runtime_progress_live_fallback_entries(state),
                },
                "vntts.authoring.audio_event_omission": {
                    "schema_version": 1,
                    "mode": "explicit",
                    "entries": audio_event_omission_entries(state),
                },
                "entry_count": len(entries),
                "entries": entries,
            },
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise GeneratedAudioManifestError(
            f"Unable to load generation playback state {path}: {error}"
        ) from error


def speaker_recordings(
    manifest_path: Path, names: object, *, warn: Callable[[str], object] | None = None
) -> dict[str, GeneratedAudioRecord]:
    # Names have no story line IDs. Keep this optional index out of the
    # dialogue matcher, progress counts and story coverage checks.
    if not isinstance(names, dict) or not names:
        return {}
    try:
        announcements = parse_generated_audio_document(
            manifest_path,
            {
                "schema": "vntts.generated-audio",
                "schema_version": 1,
                "entry_count": len(names),
                "entries": list(names.values()),
            },
        )
    except GeneratedAudioManifestError as error:
        if warn:
            warn(f"Unable to read speaker announcements: {error}")
        return {}
    return {
        entry.line_id: entry
        for entry in announcements.records
        if entry.voice_character == "Narrator"
        and entry.document.get("speaker") == "Narrator"
    }


class PlaybackLibrary(ABC):
    """What Reading can ask of either a single manifest or a scoped archive."""

    runtime_progress = False

    @abstractmethod
    def declared_entry(
        self, line_id: str, text_sha256: str
    ) -> GeneratedAudioEntryLike | None:
        """Return the preferred admitted declaration without polling or decoding."""

    @abstractmethod
    def iter_entries(
        self, include: Callable[[GeneratedAudioEntryLike], bool] | None = None
    ) -> Iterator[GeneratedAudioEntryLike]:
        """Yield preferred declarations that pass a metadata-only predicate."""

    def has_entry(self, line_id: str, text_sha256: str) -> bool:
        return self.declared_entry(line_id, text_sha256) is not None

    @abstractmethod
    def has_rendered_audio_events(self, line_id: str, text_sha256: str) -> bool: ...

    @abstractmethod
    def reserve(
        self, line_id: str, text_sha256: str
    ) -> GeneratedAudioReference | None: ...

    @abstractmethod
    def find_with_preflight(
        self, line_id: str, text_sha256: str
    ) -> tuple[PreparedGeneratedAudio | None, str]: ...

    @abstractmethod
    def find_audio_event_omission(
        self, line_id: str, text_sha256: str
    ) -> AudioEventOmissionDecision | None: ...

    # Only an active generation job can request waiting or an authorized fallback.
    def find_live_fallback(
        self, line_id: str, text_sha256: str
    ) -> LiveFallbackDecision | None:
        return None

    def progress_description(self, line_id: str, text_sha256: str) -> str | None:
        return None

    @abstractmethod
    def _speaker_recordings(
        self, line_id: str, text_sha256: str, label: str
    ) -> list[tuple[GeneratedAudioEntryLike, GeneratedAudioLibrary]]: ...

    def find(self, line_id: str, text_sha256: str) -> PreparedGeneratedAudio | None:
        prepared, _state = self.find_with_preflight(line_id, text_sha256)
        return prepared

    def has_speaker_announcement(
        self, line_id: str, text_sha256: str, label: str
    ) -> bool:
        return bool(self._speaker_recordings(line_id, text_sha256, label))

    def find_speaker_announcement(
        self, line_id: str, text_sha256: str, label: str
    ) -> PreparedGeneratedAudio | None:
        for entry, library in self._speaker_recordings(line_id, text_sha256, label):
            prepared, _ = _prepare_generated_audio(
                entry,
                library.manifest_path.parent,
                cache=library.cache,
                warn=library._warn_once,
                verify_digest=True,
            )
            if prepared is not None:
                return prepared
        return None


class GeneratedAudioLibrary(PlaybackLibrary):
    def __init__(
        self,
        index: GeneratedAudioSource | Path,
        *,
        warn: Callable[[str], object] | None = None,
        cache_size: int = 32,
        follow_updates: bool = True,
    ) -> None:
        if isinstance(index, Path):
            # The artifact parser already checks containment and symlinks for
            # every entry in both packaged manifests and runtime progress.
            index = load_generated_audio_source(index)
        else:
            _validate_generated_audio_paths(index)
        self.warn = warn or (lambda _message: None)
        self.follow_updates = follow_updates
        self.cache: BoundedCache[
            tuple[str, str, str], tuple[NDArray[np.float32], int]
        ] = BoundedCache(cache_size)
        self.warned_entries: set[tuple[str, str]] = set()
        self.reload_lock = Lock()
        self.failed_reload_signature: tuple[int, int, int] | None = None
        self.manifest_path = (
            getattr(index, "manifest_path", None) or getattr(index, "path")
        ).resolve()
        self.manifest_signature = _manifest_signature(self.manifest_path)
        self.progress_state_signature: tuple[int, int, int] | None = None
        self.progress_active: dict[str, object] | None = None
        self._apply_index(index)

    def _apply_index(self, index: GeneratedAudioDocument | GeneratedAudioIndex) -> None:
        live_fallbacks = _live_fallback_index(index.metadata)
        audio_event_omissions = _audio_event_omission_index(index.metadata)
        entries_by_identity = {
            (entry.line_id, entry.text_sha256): entry for entry in index.entries
        }
        if entries_by_identity.keys() & audio_event_omissions.keys():
            raise GeneratedAudioManifestError(
                "Generated audio conflicts with an audio-event omission"
            )
        for entry in index.entries:
            _narrator_fallback_role(entry)
        self.index = index
        self._entries_by_identity = entries_by_identity
        self.speaker_announcements = speaker_recordings(
            self.manifest_path,
            index.metadata.get("vntts.speaker_announcements"),
            warn=self.warn,
        )
        self.runtime_progress = index.metadata.get("vntts.runtime.progress") is True
        self.live_fallbacks = live_fallbacks
        self.audio_event_omissions = audio_event_omissions

    def _reload_if_changed(self) -> None:
        if not self.follow_updates:
            return
        signature = _manifest_signature(self.manifest_path)
        if signature in {
            None,
            self.manifest_signature,
            self.failed_reload_signature,
        }:
            return
        with self.reload_lock:
            signature = _manifest_signature(self.manifest_path)
            if signature in {
                None,
                self.manifest_signature,
                self.failed_reload_signature,
            }:
                return
            try:
                index = load_generated_audio_source(self.manifest_path)
                if (
                    self.manifest_path.suffix != ".sqlite3"
                    and _manifest_signature(self.manifest_path) != signature
                ):
                    return
                self._apply_index(index)
            except (GeneratedAudioManifestError, OSError, ValueError) as error:
                self.failed_reload_signature = signature
                self.warn(f"Generated audio update ignored: {error}")
                return
            self.manifest_signature = signature
            self.failed_reload_signature = None
            self.warned_entries.clear()

    @classmethod
    def load_optional(
        cls,
        path: str | Path | None,
        *,
        warn: Callable[[str], object] | None = None,
        cache_size: int = 32,
        follow_updates: bool = True,
    ) -> GeneratedAudioLibrary | None:
        if not path:
            return None
        try:
            signature = _manifest_signature(Path(path).expanduser())
            library = cls(
                Path(path),
                warn=warn,
                cache_size=cache_size,
                follow_updates=follow_updates,
            )
            library.manifest_signature = signature
            return library
        except (GeneratedAudioManifestError, ValueError) as error:
            if warn is not None:
                warn(f"Generated audio disabled: {error}")
            return None

    def iter_entries(
        self, include: Callable[[GeneratedAudioEntryLike], bool] | None = None
    ) -> Iterator[GeneratedAudioEntryLike]:
        for entry in self.index.entries:
            if include is None or include(entry):
                yield entry

    def has_entry(self, line_id: str, text_sha256: str) -> bool:
        """Check manifest membership without admitting the audio file for playback."""
        self._reload_if_changed()
        with self.reload_lock:
            return self.declared_entry(line_id, text_sha256) is not None

    def has_rendered_audio_events(self, line_id: str, text_sha256: str) -> bool:
        """Distinguish cue-inclusive Fish recordings from older speech projections."""
        self._reload_if_changed()
        with self.reload_lock:
            entry = self.declared_entry(line_id, text_sha256)
        return entry_renders_audio_events(entry)

    def declared_entry(
        self, line_id: str, text_sha256: str
    ) -> GeneratedAudioEntryLike | None:
        if not isinstance(line_id, str) or not isinstance(text_sha256, str):
            return None
        return self._entries_by_identity.get((line_id.strip(), text_sha256.strip()))

    def _speaker_recordings(
        self, line_id: str, text_sha256: str, label: str
    ) -> list[tuple[GeneratedAudioEntryLike, GeneratedAudioLibrary]]:
        self._reload_if_changed()
        with self.reload_lock:
            entry = self.speaker_announcements.get(label)
            if entry is None or self.declared_entry(line_id, text_sha256) is None:
                return []
            return [(entry, self)]

    def find_with_preflight(
        self, line_id: str, text_sha256: str
    ) -> tuple[PreparedGeneratedAudio | None, str]:
        self._reload_if_changed()
        with self.reload_lock:
            entry = self.declared_entry(line_id, text_sha256)
        if entry is None:
            return None, "generated-audio-entry-not-found"
        return _prepare_generated_audio(
            entry, self.manifest_path.parent, cache=self.cache, warn=self._warn_once
        )

    def reserve(self, line_id: str, text_sha256: str) -> GeneratedAudioReference | None:
        self._reload_if_changed()
        with self.reload_lock:
            entry = self.declared_entry(line_id, text_sha256)
        return (
            GeneratedAudioReference(entry, self.manifest_path.parent)
            if entry is not None
            else None
        )

    def find_live_fallback(
        self, line_id: str, text_sha256: str
    ) -> LiveFallbackDecision | None:
        self._reload_if_changed()
        return self.live_fallbacks.get((line_id, text_sha256))

    def find_audio_event_omission(
        self, line_id: str, text_sha256: str
    ) -> AudioEventOmissionDecision | None:
        self._reload_if_changed()
        return self.audio_event_omissions.get((line_id, text_sha256))

    def progress_description(self, line_id: str, text_sha256: str) -> str | None:
        if not self.runtime_progress:
            return None
        state_path = generation_database.state_path(self.manifest_path.parent)
        signature = _manifest_signature(state_path)
        if signature != self.progress_state_signature:
            try:
                active: object
                active = generation_database.active_attempt(state_path)
            except OSError, UnicodeError, ValueError:
                return None
            self.progress_state_signature = signature
            self.progress_active = active if isinstance(active, dict) else None
        active = self.progress_active
        if not isinstance(active, dict):
            return "Preparing this line - choosing the next safe attempt."
        if (active.get("line_id"), active.get("text_sha256")) != (
            line_id,
            text_sha256,
        ):
            return "Preparing this line next; finishing the active dialogue first."
        attempt, limit = active.get("attempt"), active.get("attempt_limit")
        if all(type(value) is int and value > 0 for value in (attempt, limit)):
            return f"Preparing this line - attempt {attempt} of {limit}."
        return "Preparing this line now."

    def _warn_once(self, entry: GeneratedAudioEntryLike, message: str) -> None:
        identity = entry.line_id, entry.text_sha256
        if identity in self.warned_entries:
            return
        self.warned_entries.add(identity)
        self.warn(message)


def _warn_generated_audio(_entry: GeneratedAudioEntryLike, message: str) -> None:
    logging.getLogger(__name__).warning(message)


def entry_renders_audio_events(entry: GeneratedAudioEntryLike | None) -> bool:
    document = getattr(entry, "document", None)
    return (
        isinstance(document, dict)
        and document.get("provider") == "fish-s2-pro"
        and document.get("text_transform") in FISH_AUDIO_EVENTS_TRANSFORMS
    )


def entry_has_stale_fish_text(entry: GeneratedAudioEntryLike, text: str) -> bool:
    return isinstance(entry, GeneratedAudioRecord) and stale_fish_text(
        text, entry.provider, entry.document.get("text_transform")
    )


def _prepare_generated_audio(
    entry: GeneratedAudioEntryLike,
    manifest_root: Path,
    *,
    cache: BoundedCache[tuple[str, str, str], tuple[NDArray[np.float32], int]]
    | None = None,
    warn: Callable[[GeneratedAudioEntryLike, str], object] | None = None,
    verify_digest: bool = False,
) -> tuple[PreparedGeneratedAudio | None, str]:
    warn = warn or _warn_generated_audio
    narrator_fallback_role = _narrator_fallback_role(entry)
    cache_key = (
        entry.line_id,
        entry.text_sha256,
        entry.audio_sha256,
    )
    cached = cache.get(cache_key) if cache is not None else None
    if cached is None:
        try:
            _validate_generated_audio_path(entry.audio, manifest_root)
            payload = read_regular_bytes(entry.audio)
            if (
                verify_digest
                and hashlib.sha256(payload).hexdigest() != entry.audio_sha256
            ):
                warn(entry, f"Speaker announcement changed: {entry.audio}")
                return None, "speaker-announcement-changed"
        except GeneratedAudioManifestError, OSError:
            warn(entry, f"Generated audio is missing or unreadable: {entry.audio}")
            return None, "generated-audio-entry-missing"
        try:
            samples, sample_rate = _read_pcm16_mono_wav_bytes(payload)
        except Pcm16MonoWavError as error:
            warn(entry, f"Generated audio is invalid: {entry.audio}: {error}")
            return None, "generated-audio-invalid-wav"
        if cache is not None:
            cache.put(cache_key, (samples, sample_rate))
    else:
        samples, sample_rate = cached
    prepared = PreparedGeneratedAudio(
        line_id=entry.line_id,
        text_sha256=entry.text_sha256,
        samples=samples.copy() if cache is not None else samples,
        sample_rate=sample_rate,
        narrator_fallback_role=narrator_fallback_role,
        provider=getattr(entry, "provider", None),
        model=getattr(entry, "model", None),
        voice_character=getattr(entry, "voice_character", None),
        recorded_voice=recorded_voice_identity(entry),
        audio_path=entry.audio,
        audio_sha256=entry.audio_sha256,
        audio_events_rendered=entry_renders_audio_events(entry),
        text_transform=getattr(entry, "document", {}).get("text_transform"),
    )
    return prepared, "generated-audio-entry-ready"


def _manifest_signature(path: Path) -> tuple[int, int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size


def _has_schema_version(value: object, version: int) -> bool:
    return type(value) is int and value == version


def _narrator_fallback_role(entry: GeneratedAudioEntryLike) -> str | None:
    document = getattr(entry, "document", None)
    if not isinstance(document, dict):
        return None
    speaker = document.get("speaker")
    requested = document.get("requested_voice_character")
    effective = document.get("voice_character")
    fallback = document.get("synthesis_fallback")
    if is_unattributed_speaker(speaker):
        if requested == "Narrator" and effective == "Narrator" and fallback is None:
            return "Unknown"
        raise GeneratedAudioManifestError(
            "Unattributed generated audio has inconsistent Narrator provenance"
        )
    if fallback is None:
        return None
    expected_fields = {
        "schema_version",
        "kind",
        "policy",
        "source_voice_character",
        "synthesis_voice_character",
        "narrator_character",
    }
    if not isinstance(fallback, dict) or set(fallback) != expected_fields:
        raise GeneratedAudioManifestError(
            "Generated audio Narrator fallback provenance is malformed"
        )
    source = fallback.get("source_voice_character")
    policy = fallback.get("policy")
    if (
        not _has_schema_version(fallback.get("schema_version"), 1)
        or fallback.get("kind") != "missing_voice_to_narrator"
        or not isinstance(source, str)
        or not source.strip()
        or requested != source
        or fallback.get("synthesis_voice_character") != "Narrator"
        or effective != "Narrator"
        or not isinstance(fallback.get("narrator_character"), str)
        or not fallback["narrator_character"].strip()
        or not isinstance(policy, dict)
        or not _has_schema_version(policy.get("schema_version"), 1)
        or policy.get("mode") != "narrator_roles"
        or not isinstance(policy.get("roles"), list)
        or source not in policy["roles"]
    ):
        raise GeneratedAudioManifestError(
            "Generated audio Narrator fallback provenance is inconsistent"
        )
    return source.strip()


def _live_fallback_index(
    metadata: dict[str, object],
) -> dict[tuple[str, str], LiveFallbackDecision]:
    value = metadata.get("vntts.authoring.live_fallback")
    if value is None:
        return {}
    if (
        not isinstance(value, dict)
        or set(value) != {"schema_version", "mode", "entries"}
        or not _has_schema_version(value.get("schema_version"), 1)
        or value.get("mode") != "explicit"
        or not isinstance(value.get("entries"), list)
    ):
        raise ValueError("Generated-audio live fallback ledger is malformed")
    indexed: dict[tuple[str, str], LiveFallbackDecision] = {}
    for raw in value["entries"]:
        version = raw.get("schema_version") if isinstance(raw, dict) else None
        fields = live_fallback_decision_fields(version) | {"decision_sha256"}
        if not isinstance(raw, dict) or set(raw) != fields:
            raise ValueError("Generated-audio live fallback entry is malformed")
        for field in fields - {
            "schema_version",
            "text_sha256",
            "previous_result_sha256",
            "decision_sha256",
            "evidence",
        }:
            if not isinstance(raw[field], str) or not raw[field].strip():
                raise ValueError(
                    "Generated-audio live fallback text fields must be non-empty"
                )
        if raw["schema"] != LIVE_FALLBACK_SCHEMA or not is_live_fallback_version(
            version
        ):
            raise ValueError("Generated-audio live fallback schema is unsupported")
        for field in ("text_sha256", "decision_sha256"):
            if not is_lowercase_sha256(raw[field]):
                raise ValueError(
                    "Generated-audio live fallback hashes must be lowercase SHA-256"
                )
        previous = raw["previous_result_sha256"]
        if previous is not None and not is_lowercase_sha256(previous):
            raise ValueError(
                "Generated-audio previous-result hash must be lowercase SHA-256"
            )
        if not has_supported_live_fallback_policy(raw):
            raise ValueError("Generated-audio live fallback policy is unsupported")
        expected_reason = LIVE_FALLBACK_EVIDENCE_REASONS.get(version)
        if expected_reason is not None and raw["reason"] != expected_reason:
            raise ValueError("Generated-audio live fallback reason is unsupported")
        if version == LIVE_FALLBACK_MISSING_VOICE_EVIDENCE_VERSION:
            validate_missing_voice_evidence(
                raw["evidence"], raw["queue_id"], raw["requested_voice_character"]
            )
        elif version == LIVE_FALLBACK_KNOWN_ROLE_EVIDENCE_VERSION:
            validate_known_role_evidence(
                raw["evidence"],
                raw["queue_id"],
                raw["speaker"],
                raw["requested_voice_character"],
            )
        elif version == LIVE_FALLBACK_AUDIO_EVENT_PROJECTION_VERSION:
            validate_audio_event_projection_evidence(
                raw["evidence"],
                raw["queue_id"],
                raw["speaker"],
                raw["requested_voice_character"],
                previous,
            )
        elif version == LIVE_FALLBACK_REVIEWED_REJECTION_VERSION:
            validate_reviewed_rejection_evidence(
                raw["evidence"],
                raw["queue_id"],
                raw["speaker"],
                raw["requested_voice_character"],
                previous,
            )
        elif version == LIVE_FALLBACK_AUTOMATIC_RECOVERY_VERSION:
            validate_automatic_recovery_evidence(
                raw["evidence"], raw["queue_id"], previous
            )
        elif version != LIVE_FALLBACK_VERSION:
            validate_hypotheses_evidence(raw["evidence"], previous)
        elif raw["reason"] == LIVE_FALLBACK_HYPOTHESES_EXHAUSTED:
            raise ValueError("Generated-audio live fallback evidence is missing")
        decision_document = {
            key: value for key, value in raw.items() if key != "decision_sha256"
        }
        if canonical_document_sha256(decision_document) != raw["decision_sha256"]:
            raise ValueError("Generated-audio live fallback decision hash changed")
        decision = LiveFallbackDecision(
            schema=str(raw["schema"]),
            schema_version=int(version),
            reason=str(raw["reason"]),
            provider=str(raw["provider"]),
            model=str(raw["model"]),
            generation_profile=str(raw["generation_profile"]),
            queue_id=str(raw["queue_id"]),
            line_id=str(raw["line_id"]),
            text_sha256=str(raw["text_sha256"]),
            speaker=str(raw["speaker"]),
            requested_voice_character=str(raw["requested_voice_character"]),
            previous_result_sha256=(str(previous) if previous is not None else None),
            decided_at=str(raw["decided_at"]),
            decision_sha256=str(raw["decision_sha256"]),
            evidence=(
                raw["evidence"]
                if version != LIVE_FALLBACK_VERSION
                and isinstance(raw["evidence"], dict)
                else None
            ),
        )
        identity = decision.line_id, decision.text_sha256
        if identity in indexed:
            raise ValueError("Generated-audio live fallback identity is duplicated")
        indexed[identity] = decision
    return indexed


def _audio_event_omission_index(
    metadata: dict[str, object],
) -> dict[tuple[str, str], AudioEventOmissionDecision]:
    value = metadata.get("vntts.authoring.audio_event_omission")
    if value is None:
        return {}
    if (
        not isinstance(value, dict)
        or set(value) != {"schema_version", "mode", "entries"}
        or not _has_schema_version(value.get("schema_version"), 1)
        or value.get("mode") != "explicit"
        or not isinstance(value.get("entries"), list)
    ):
        raise ValueError("Generated-audio audio-event omission ledger is malformed")
    fields = {
        "schema",
        "schema_version",
        "reason",
        "queue_id",
        "line_id",
        "text_sha256",
        "speaker",
        "plan_sha256",
        "spoken_text_sha256",
        "decided_at",
        "authority",
        "decision_sha256",
    }
    authority_fields = {
        "batch_id",
        "base_workspace_id",
        "base_workspace_sha256",
        "base_state_sha256",
        "queue_sha256",
    }
    indexed: dict[tuple[str, str], AudioEventOmissionDecision] = {}
    for raw in value["entries"]:
        authority = raw.get("authority") if isinstance(raw, dict) else None
        if (
            not isinstance(raw, dict)
            or set(raw) != fields
            or raw.get("schema") != "vntts.authoring-audio-event-omission"
            or not _has_schema_version(raw.get("schema_version"), 1)
            or raw.get("reason") != "no_validated_source_or_supported_generator"
            or not isinstance(authority, dict)
            or set(authority) != authority_fields
        ):
            raise ValueError("Generated-audio audio-event omission entry is malformed")
        if any(
            not isinstance(raw.get(field), str) or not raw[field].strip()
            for field in ("queue_id", "line_id", "speaker", "decided_at")
        ) or (
            not isinstance(authority.get("base_workspace_id"), str)
            or not authority["base_workspace_id"].strip()
        ):
            raise ValueError(
                "Generated-audio audio-event omission text fields are malformed"
            )
        if any(
            not is_lowercase_sha256(raw.get(field))
            for field in (
                "text_sha256",
                "plan_sha256",
                "spoken_text_sha256",
                "decision_sha256",
            )
        ) or any(
            not is_lowercase_sha256(authority.get(field))
            for field in (
                "batch_id",
                "base_workspace_sha256",
                "base_state_sha256",
                "queue_sha256",
            )
        ):
            raise ValueError(
                "Generated-audio audio-event omission hashes are malformed"
            )
        decision_document = {
            key: field_value
            for key, field_value in raw.items()
            if key != "decision_sha256"
        }
        if canonical_document_sha256(decision_document) != raw["decision_sha256"]:
            raise ValueError(
                "Generated-audio audio-event omission decision checksum changed"
            )
        decision = AudioEventOmissionDecision(**raw)
        identity = decision.line_id, decision.text_sha256
        if identity in indexed:
            raise ValueError("Generated-audio audio-event omission is duplicated")
        indexed[identity] = decision
    return indexed


def _read_pcm16_mono_wav_bytes(
    payload: bytes,
) -> tuple[NDArray[np.float32], int]:
    try:
        with wave.open(io.BytesIO(payload), "rb") as source:
            if source.getnchannels() != 1:
                raise Pcm16MonoWavError("WAV must be mono")
            if source.getsampwidth() != 2:
                raise Pcm16MonoWavError("WAV must contain 16-bit PCM")
            if source.getcomptype() != "NONE":
                raise Pcm16MonoWavError("WAV must contain uncompressed PCM")
            sample_rate = source.getframerate()
            sample_count = source.getnframes()
            if sample_rate <= 0:
                raise Pcm16MonoWavError("WAV sample rate must be positive")
            frames = source.readframes(sample_count)
    except (EOFError, wave.Error) as error:
        raise Pcm16MonoWavError(str(error)) from error
    if len(frames) != sample_count * 2:
        raise Pcm16MonoWavError("WAV frame data is truncated")
    return decode_pcm16(frames), sample_rate
