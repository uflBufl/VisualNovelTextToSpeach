"""Shared decisions about original speech, transcript coverage and playback timing."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import TIMEOUT_MAX

from vntts_artifacts.story_index import StoryIndexDocument, StoryIndexRecord

from vntts.document_identity import is_lowercase_sha256
from vntts.games.reverse1999.source_audio import (
    has_event_episode_original,
    has_full_main_story_source_audio,
    native_story_effect,
    project_source_audio,
    require_source_audio_support,
    uses_source_audio_policy,
)
from vntts.json_types import decode_json, is_json_object
from vntts.numeric_values import optional_finite_number
from vntts.path_safety import open_regular_text, read_regular_bytes
from vntts.source_audio_semantics import (
    SourceAudioSemanticEvidenceError,
    load_source_audio_semantic_evidence,
    source_audio_coverage,
)

VERIFIED_SOURCE_AUDIO_COMPLETION = "verified-media-duration-seconds"
GAME_EFFECT = "effect"
SOURCE_AUDIO_COMPLETION_MARGIN_SECONDS = 0.35


@dataclass(frozen=True, slots=True)
class SourceAudio:
    status: str = "unknown"
    audio_id: str | None = None
    wait_seconds: float | None = None
    completeness: str = "unknown"
    main_story_original: bool = False

    @property
    def authoritative(self) -> bool:
        return self.completeness in {"full", "partial"}


UNKNOWN_AUDIO = SourceAudio()


def _source_audio_status(entry: Mapping[str, object]) -> str:
    status = str(entry.get("source_audio_status") or "").strip()
    if status:
        return status
    return {
        "configured_unavailable": "unavailable",
        "installed": "available",
        "no_audio": "absent",
        "unchecked": "unknown",
        "unresolved": "unknown",
    }.get(str(entry.get("audio_status") or "").strip(), "unknown")


def has_source_media_identity(entry: Mapping[str, object]) -> bool:
    """A media identity is sufficient to request ASR, even before timing is known."""
    media_id = entry.get("source_audio_duration_media_id")
    digest = entry.get("source_audio_duration_media_sha256")
    return type(media_id) is int and is_lowercase_sha256(digest)


def _only_media(value: object, media_id: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 1
        and type(value[0]) is int
        and value[0] == media_id
    )


def verified_source_audio_timing(
    entry: Mapping[str, object], *, completion_contract: str | None = None
) -> tuple[float, float] | None:
    """Return measured speech duration and the wait including any trailing cues."""
    if completion_contract != VERIFIED_SOURCE_AUDIO_COMPLETION:
        return None
    duration = optional_finite_number(entry.get("source_audio_duration_seconds"))
    if duration is None or not 0 < duration <= 600:
        return None
    media_id = entry.get("source_audio_duration_media_id")
    sample_rate = entry.get("source_audio_duration_sample_rate")
    sample_count = entry.get("source_audio_duration_sample_count")
    decoder = entry.get("source_audio_duration_decoder")
    if (
        not has_source_media_identity(entry)
        or not _only_media(entry.get("source_media_ids"), media_id)
        or not _only_media(entry.get("available_media_ids"), media_id)
        or type(sample_rate) is not int
        or sample_rate <= 0
        or type(sample_count) is not int
        or sample_count <= 0
        or not isinstance(decoder, str)
        or not decoder.strip()
    ):
        return None
    try:
        measured = sample_count / sample_rate
    except OverflowError:
        return None
    if measured <= 0 or not math.isclose(
        duration, measured, rel_tol=0, abs_tol=0.000001
    ):
        return None
    # A trailing cue may outlast the measured file. Playback adds a margin before Event.wait.
    wait = optional_finite_number(entry.get("source_audio_wait_seconds", duration))
    if (
        wait is None
        or wait < duration
        or wait + SOURCE_AUDIO_COMPLETION_MARGIN_SECONDS > TIMEOUT_MAX
    ):
        return None
    return duration, wait


def _source_audio_completeness(
    entry: Mapping[str, object],
    duration: float,
    semantic_coverage: str | None,
) -> str:
    if semantic_coverage is not None:
        return semantic_coverage
    # Duration can rule out a full reading, but cannot prove that the words match.
    if (
        entry.get("source_audio_completeness") == "partial"
        and entry.get("source_audio_completeness_reason")
        == "duration-too-short-for-displayed-text"
    ):
        words = re.findall(
            r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", str(entry.get("text"))
        )
        minimum = max(len(words) / 6, sum(map(len, words)) / 24)
        if duration + 0.05 < minimum:
            return "partial"
    return "unknown"


def _evidence_path(path: str | Path) -> Path:
    return (
        Path(path)
        .expanduser()
        .resolve()
        .with_name("source-audio-semantic-evidence.json")
    )


def read_source_audio_evidence_bytes(
    path: str | Path, *, strict: bool = False
) -> bytes:
    try:
        return read_regular_bytes(_evidence_path(path))
    except FileNotFoundError:
        return b""
    except OSError:
        if strict:
            raise
        return b""


def _semantic_coverage(
    path: str | Path, document: StoryIndexDocument, evidence_payload: bytes | None
) -> dict[str, str]:
    if "source_audio_semantics" not in document.metadata:
        return {}
    require_source_audio_support()
    if (
        document.metadata.get("source_audio_completion")
        != VERIFIED_SOURCE_AUDIO_COMPLETION
    ):
        return {}
    try:
        evidence = load_source_audio_semantic_evidence(
            _evidence_path(path), document, payload=evidence_payload
        )
    except OSError, SourceAudioSemanticEvidenceError:
        return {}
    by_entry = {
        entry["entry_id"]: source_audio_coverage(entry) for entry in evidence["entries"]
    }
    return {
        record.line_id: by_entry[key]
        for record in document.records
        if isinstance(
            key := record.document.get("source_audio_semantic_evidence_entry_id"), str
        )
    }


def available_effect_lines(
    records: Sequence[StoryIndexRecord],
    metadata: Mapping[str, object],
    *,
    game_id: str | None,
) -> frozenset[str]:
    if not uses_source_audio_policy(metadata, game_id=game_id):
        return frozenset()
    return frozenset(
        record.line_id
        for record in records
        if native_story_effect(record.document, reverse_story=True) is not None
    )


def validated_source_audio_coverage(
    path: str | Path,
    document: StoryIndexDocument,
    *,
    evidence_payload: bytes | None = None,
    game_id: str | None = None,
) -> dict[str, str]:
    """Keep caption-only effects distinct from speech and its transcript evidence."""
    coverage = _semantic_coverage(path, document, evidence_payload)
    reverse_story = uses_source_audio_policy(document.metadata, game_id=game_id)
    completion = str(document.metadata.get("source_audio_completion") or "")
    for record in document.records:
        if (
            native_story_effect(record.document, reverse_story=reverse_story)
            is not None
        ):
            coverage[record.line_id] = GAME_EFFECT
            continue
        if has_full_main_story_source_audio(
            record.document, reverse_story=reverse_story
        ) or (
            reverse_story
            and coverage.get(record.line_id) != "partial"
            and has_event_episode_original(record.document)
            and (
                completion != VERIFIED_SOURCE_AUDIO_COMPLETION
                or verified_source_audio_timing(
                    record.document, completion_contract=completion
                )
                is not None
            )
        ):
            coverage[record.line_id] = "full"
    return coverage


def has_authoritative_source_audio(
    record: StoryIndexRecord,
    completion_contract: str | None,
    coverage: Mapping[str, str],
) -> bool:
    if coverage.get(record.line_id) == GAME_EFFECT:
        return True
    if coverage.get(record.line_id) != "full":
        return False
    entry, main_story = project_source_audio(record.document, reverse_story=True)
    if main_story or (
        completion_contract != VERIFIED_SOURCE_AUDIO_COMPLETION
        and has_event_episode_original(record.document)
    ):
        return True
    return (
        _source_audio_status(entry) == "available"
        and verified_source_audio_timing(entry, completion_contract=completion_contract)
        is not None
    )


class SourceAudioPolicy:
    """Project one story's media fields onto dialogue, including legacy indexes."""

    def __init__(
        self, metadata: Mapping[str, object], *, game_id: str | None = None
    ) -> None:
        self.reverse_story = uses_source_audio_policy(metadata, game_id=game_id)
        self.completion_contract = str(
            metadata.get("source_audio_completion") or ""
        ).strip()

    def project(
        self, entry: Mapping[str, object], semantic_coverage: str | None = None
    ) -> SourceAudio:
        effect = native_story_effect(entry, reverse_story=self.reverse_story)
        if effect is not None:
            # Reuse timed game playback without claiming a recorded character voice.
            return SourceAudio(
                "available", effect.audio_id, effect.wait_seconds, "full"
            )
        event_original = (
            self.reverse_story
            and semantic_coverage != "partial"
            and has_event_episode_original(entry)
        )
        entry, main_story = project_source_audio(
            entry, reverse_story=self.reverse_story
        )
        status = _source_audio_status(entry)
        audio_id = (
            str(
                entry.get("source_audio_id") or entry.get("source_voice_id") or ""
            ).strip()
            or None
        )
        timing = verified_source_audio_timing(
            entry, completion_contract=self.completion_contract
        )
        if timing is None:
            return SourceAudio(
                status,
                audio_id,
                completeness="full"
                if event_original
                and self.completion_contract != VERIFIED_SOURCE_AUDIO_COMPLETION
                else "unknown",
                main_story_original=main_story,
            )
        duration, wait = timing
        completeness = _source_audio_completeness(
            entry,
            duration,
            "full" if main_story or event_original else semantic_coverage,
        )
        return SourceAudio(status, audio_id, wait, completeness, main_story)

    def index(
        self,
        path: str | Path,
        lines: Sequence[object],
        document: StoryIndexDocument | None,
    ) -> dict[str, SourceAudio]:
        if document is not None:
            coverage = _semantic_coverage(path, document, None)
            return {
                record.line_id: self.project(
                    record.document, coverage.get(record.line_id)
                )
                for record in document.records
            }
        if (
            lines and not hasattr(lines[0], "source_audio_status")
        ) or self.completion_contract == VERIFIED_SOURCE_AUDIO_COMPLETION:
            return load_legacy_source_audio(path, self)
        return {}


def load_legacy_source_audio(
    path: str | Path, policy: SourceAudioPolicy | None = None
) -> dict[str, SourceAudio]:
    """Stream optional source-audio fields omitted by older contract readers."""
    result = {}
    try:
        with open_regular_text(path, encoding="utf-8") as stream:
            metadata = decode_json(next(stream, "{}"))
            if policy is None:
                policy = SourceAudioPolicy(metadata if is_json_object(metadata) else {})
            for row in stream:
                record = decode_json(row)
                if not is_json_object(record):
                    continue
                line_id = str(record.get("line_id") or "").strip()
                if line_id:
                    result[line_id] = policy.project(record)
    except OSError, TypeError, ValueError:
        return {}
    return result
