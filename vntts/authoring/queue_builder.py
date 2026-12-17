"""Collection-driven voice-generation queue planning and publication."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import cache, partial
from pathlib import Path, PurePosixPath

from vntts_artifacts import (
    VOICE_GENERATION_QUEUE_SCHEMA,
    VOICE_GENERATION_QUEUE_SCHEMA_VERSION,
    StoryIndexDocument,
    StoryIndexError,
    StoryIndexRecord,
    expected_voice_generation_queue_id,
    voice_generation_action,
    write_voice_generation_queue,
)
from vntts_artifacts.audio import Pcm16MonoWavError
from vntts_artifacts.voice_manifest import (
    VoiceManifestEntry,
    VoiceManifestError,
    normalize_character_name,
)

from vntts.anecdote_speech import (
    ANECDOTE_SPEECH_FIELD,
    ANECDOTE_SPEECH_VERSION,
    anecdote_parts_for_line,
)
from vntts.audio.wav import pcm16_mono_layout
from vntts.authoring.audio_events import (
    AUDIO_EVENT_PLAN_FIELD,
    audio_event_plan_for_record,
    fish_audio_event_renderable,
)
from vntts.authoring.delivery import (
    DELIVERY_ANNOTATION_VERSION,
    LEGACY_ENGLISH_POLICY,
    PRESERVE_DELIVERY_POLICY,
    DeliveryAnnotationError,
    apply_delivery_policy,
)
from vntts.authoring.missing_voice_policy import generation_voice_configured
from vntts.authoring.publication import publication_errors
from vntts.chapter_voice_preload import (
    _has_authoritative_source_audio,
    _validated_source_audio_coverage,
)
from vntts.document_identity import canonical_document_sha256, file_sha256
from vntts.json_types import decode_json
from vntts.path_safety import read_regular_bytes
from vntts.story_index_snapshot import load_story_index_snapshot
from vntts.voices import synthesis_character_for_line, voice_manifest_entries_at_path


class GenerationQueueBuildError(RuntimeError):
    """A story index cannot be turned into an unambiguous generation queue."""


@dataclass(frozen=True)
class GenerationQueueSummary:
    story_records: int
    selected_records: int
    queue_items: int
    character_count: int
    ready: int
    missing_reference: int
    recoverable_source_audio: int
    manual_review: int
    skipped_available: int
    skipped_unspeakable: int
    skipped_unselected: int
    action_counts: dict[str, int]
    source_audio_status_counts: dict[str, int]
    missing_reference_characters: tuple[str, ...]
    partial_source_audio: int = 0
    audio_event_composition: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "story_records": self.story_records,
            "selected_records": self.selected_records,
            "queue_items": self.queue_items,
            "character_count": self.character_count,
            "ready": self.ready,
            "missing_reference": self.missing_reference,
            "recoverable_source_audio": self.recoverable_source_audio,
            "manual_review": self.manual_review,
            "partial_source_audio": self.partial_source_audio,
            "audio_event_composition": self.audio_event_composition,
            "skipped_available": self.skipped_available,
            "skipped_unspeakable": self.skipped_unspeakable,
            "skipped_unselected": self.skipped_unselected,
            "action_counts": dict(self.action_counts),
            "source_audio_status_counts": dict(self.source_audio_status_counts),
            "missing_reference_characters": list(self.missing_reference_characters),
        }


@dataclass(frozen=True)
class GenerationQueuePlan:
    metadata: dict[str, object]
    items: tuple[dict[str, object], ...]
    summary: GenerationQueueSummary


_QUEUE_OWNED_FIELDS = frozenset(
    {
        "record_type",
        "queue_id",
        "line_id",
        "text_sha256",
        "text",
        "speaker",
        "voice_character",
        "kind",
        "previous_text",
        "next_text",
        "context",
        "source_kind",
        "chapter",
        "sequence",
        "collection_id",
        "source_audio_id",
        "source_audio_status",
        "source_audio_reason",
        "action",
        "state",
        ANECDOTE_SPEECH_FIELD,
        AUDIO_EVENT_PLAN_FIELD,
    }
)


_file_sha256 = partial(file_sha256, error_type=GenerationQueueBuildError)


def plan_generation_queue(
    document: StoryIndexDocument,
    voice_manifest: tuple[VoiceManifestEntry, ...],
    voice_manifest_path: str | Path,
    *,
    collection_ids: tuple[str, ...] | None = None,
    unknown_action: str | None = None,
    delivery_policy: str | None = None,
    backend: str | None = None,
    model_name: str | None = None,
    partial_source_audio_only: bool = False,
    generated_at: str | None = None,
) -> GenerationQueuePlan:
    """Plan a queue from typed shared artifacts without reading producer JSON."""
    if not isinstance(document, StoryIndexDocument):
        raise GenerationQueueBuildError("story_index must be a StoryIndexDocument")
    entries = tuple(voice_manifest)
    if not all(isinstance(entry, VoiceManifestEntry) for entry in entries):
        raise GenerationQueueBuildError(
            "voice_manifest must contain validated VoiceManifestEntry values"
        )
    document_path = Path(document.path).expanduser().resolve()
    voice_manifest_path = Path(voice_manifest_path).expanduser().resolve()
    if not document_path.is_file():
        raise GenerationQueueBuildError(
            "StoryIndexDocument.path must identify the exact readable source file"
        )
    if not voice_manifest_path.is_file():
        raise GenerationQueueBuildError(
            "voice_manifest_path must identify the exact readable source file"
        )

    selected_collection_ids = _selected_collection_ids(document, collection_ids)
    completion_contract = document.metadata.get("source_audio_completion")
    authoritative_source_lines = _validated_source_audio_coverage(
        document_path, document
    )
    selected = tuple(
        record
        for record in document.records
        if selected_collection_ids is None
        or record.collection_id in selected_collection_ids
    )
    if partial_source_audio_only:
        selected = tuple(
            record
            for record in selected
            if authoritative_source_lines.get(record.line_id) == "partial"
            and record.source_audio_status == "available"
        )
    voice_index = _voice_index(entries)
    manifest_directory = voice_manifest_path.parent
    reference_paths = {
        entry: _local_reference_paths(entry, manifest_directory) for entry in entries
    }

    valid_reference = cache(_valid_local_reference)

    @cache
    def voice_ready(entry: VoiceManifestEntry) -> bool:
        paths = reference_paths[entry]
        return generation_voice_configured(
            backend, entry.speaker, paths, model_name=model_name
        ) and all(valid_reference(path) for path in paths)

    def missing_voice(character: str) -> str | None:
        entry = voice_index.get(normalize_character_name(character))
        if entry is not None:
            return None if voice_ready(entry) else entry.character
        if character == "Narrator" and backend in {"pocket-tts", "zonos3-mini"}:
            return None
        return character

    delivery_policy = (
        PRESERVE_DELIVERY_POLICY
        if delivery_policy is None
        else str(delivery_policy).strip()
    )
    if delivery_policy not in {PRESERVE_DELIVERY_POLICY, LEGACY_ENGLISH_POLICY}:
        raise GenerationQueueBuildError(
            f"Unsupported delivery_policy: {delivery_policy!r}"
        )
    annotation_origins: Counter[str] = Counter()
    policy_generated_items: list[dict[str, object]] = []

    items: list[dict[str, object]] = []
    skipped_available = 0
    skipped_unspeakable = 0
    ready = 0
    missing_reference = 0
    recoverable = 0
    manual_review = 0
    partial_source_audio = 0
    audio_event_composition = 0
    missing_characters = set()
    for record in selected:
        if not record.speakable:
            skipped_unspeakable += 1
            continue
        source_covers_line = _has_authoritative_source_audio(
            record, completion_contract, authoritative_source_lines
        )
        if source_covers_line:
            skipped_available += 1
            continue
        if record.source_audio_status == "available":
            action = "generate"
            if record.line_id in authoritative_source_lines:
                partial_source_audio += 1
        else:
            action = voice_generation_action(
                record.source_audio_status,
                unknown_action=unknown_action,
            )
        if action is None:
            continue
        requested_character = synthesis_character_for_line(
            record.speaker, record.voice_character
        )
        try:
            audio_event_plan = audio_event_plan_for_record(record)
        except ValueError as error:
            raise GenerationQueueBuildError(
                f"Invalid story audio provenance for line {record.line_id!r}: {error}"
            ) from error
        entry = voice_index.get(normalize_character_name(requested_character))
        voice_character = entry.character if entry is not None else requested_character
        anecdote_speech = bool(
            anecdote_parts_for_line(record.line_id, record.speaker, record.text)
        )
        if action == "generate":
            if audio_event_plan is not None and not (
                backend == "fish-s2-pro"
                and fish_audio_event_renderable(record)
                and not (
                    record.source_audio_status == "available"
                    and record.line_id in authoritative_source_lines
                )
            ):
                audio_event_composition += 1
            else:
                required = (
                    (requested_character, "Narrator")
                    if anecdote_speech
                    else (requested_character,)
                )
                missing = {
                    voice
                    for character in required
                    if (voice := missing_voice(character))
                }
                if missing:
                    missing_reference += 1
                    missing_characters.update(missing)
                else:
                    ready += 1
        elif action in {"prefer_source_audio", "resolve_audio"}:
            recoverable += 1
        else:
            manual_review += 1
        item = _queue_item(
            record,
            voice_character,
            action,
            audio_event_plan=audio_event_plan,
            anecdote_speech=anecdote_speech,
        )
        if record.source_audio_status == "available" and not source_covers_line:
            item["source_audio_completeness"] = (
                "partial"
                if authoritative_source_lines.get(record.line_id) == "partial"
                else "unknown"
            )
        try:
            application = apply_delivery_policy(item, delivery_policy)
        except DeliveryAnnotationError as error:
            raise GenerationQueueBuildError(
                f"Unable to annotate story line {record.line_id!r}: {error}"
            ) from error
        annotation_origins[application.origin] += 1
        items.append(application.record)
        if application.provenance is not None:
            policy_generated_items.append(
                {
                    "queue_id": application.record["queue_id"],
                    **application.provenance,
                }
            )

    action_counts = _counts(item["action"] for item in items)
    status_counts = _counts(item["source_audio_status"] for item in items)
    characters = {str(item["voice_character"]) for item in items}
    summary = GenerationQueueSummary(
        story_records=len(document.records),
        selected_records=len(selected),
        queue_items=len(items),
        character_count=len(characters),
        ready=ready,
        missing_reference=missing_reference,
        recoverable_source_audio=recoverable,
        manual_review=manual_review,
        partial_source_audio=partial_source_audio,
        audio_event_composition=audio_event_composition,
        skipped_available=skipped_available,
        skipped_unspeakable=skipped_unspeakable,
        skipped_unselected=len(document.records) - len(selected),
        action_counts=action_counts,
        source_audio_status_counts=status_counts,
        missing_reference_characters=tuple(
            sorted(missing_characters, key=str.casefold)
        ),
    )
    metadata = {
        "record_type": "metadata",
        "schema": VOICE_GENERATION_QUEUE_SCHEMA,
        "schema_version": VOICE_GENERATION_QUEUE_SCHEMA_VERSION,
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(),
        "item_count": len(items),
        "character_count": len(characters),
        "source_audio_status_counts": status_counts,
        "action_counts": action_counts,
        "partial_source_audio_count": partial_source_audio,
        "source_kind_counts": _counts(item["source_kind"] for item in items),
        "filters": {
            "collection_ids": []
            if selected_collection_ids is None
            else sorted(selected_collection_ids),
            "unknown_action": unknown_action,
            "partial_source_audio_only": bool(partial_source_audio_only),
        },
        **_source_queue_metadata(document, document_path, entries, voice_manifest_path),
    }
    if delivery_policy != PRESERVE_DELIVERY_POLICY:
        metadata["delivery_annotation_policy"] = {
            "name": delivery_policy,
            "version": DELIVERY_ANNOTATION_VERSION,
            "mode": "missing-only",
            "policy_generated_count": annotation_origins["policy"],
            "source_complete_count": annotation_origins["source_complete"],
            "source_partial_count": annotation_origins["source_partial"],
            "unannotated_count": annotation_origins["none"],
            "generated_items": policy_generated_items,
        }
    return GenerationQueuePlan(metadata, tuple(items), summary)


def _source_document_sha256(document: object, label: str) -> str:
    try:
        return canonical_document_sha256(document)
    except UnicodeEncodeError as error:
        raise GenerationQueueBuildError(
            f"{label} contains invalid UTF-8 text"
        ) from error


def _source_queue_metadata(
    document: StoryIndexDocument,
    document_path: Path,
    entries: tuple[VoiceManifestEntry, ...],
    voice_manifest_path: Path,
) -> dict[str, object]:
    metadata: dict[str, object] = {
        "source_story_index_document_sha256": _source_document_sha256(
            {
                "metadata": document.metadata,
                "records": [record.to_record() for record in document.records],
            },
            "Source story-index document",
        ),
        **voice_queue_metadata(entries, voice_manifest_path),
    }
    if document.game is not None:
        metadata["game"] = document.game
    if document.language is not None:
        metadata["language"] = document.language
    metadata["source_story_index"] = str(document_path)
    metadata["source_story_index_sha256"] = _file_sha256(document_path)
    return metadata


def voice_queue_metadata(
    entries: tuple[VoiceManifestEntry, ...], voice_manifest_path: Path
) -> dict[str, object]:
    """Bind the queue header to the voices independently of its dialogue rows."""
    return {
        "source_voice_manifest": str(voice_manifest_path),
        "source_voice_manifest_sha256": _file_sha256(voice_manifest_path),
        "source_voice_manifest_entries_sha256": _source_document_sha256(
            [
                {
                    "character": entry.character,
                    "speaker": entry.speaker,
                    "aliases": list(entry.aliases),
                    "references": list(entry.references),
                }
                for entry in entries
            ],
            "Source voice-manifest entries",
        ),
    }


def inspect_generation_queue(
    story_index_path: str | Path,
    voice_manifest_path: str | Path,
    *,
    collection_ids: tuple[str, ...] | None = None,
    unknown_action: str | None = None,
    delivery_policy: str | None = None,
    backend: str | None = None,
    model_name: str | None = None,
    partial_source_audio_only: bool = False,
    generated_at: str | None = None,
    story_snapshot: tuple[StoryIndexDocument, str] | None = None,
) -> GenerationQueuePlan:
    """Load public shared artifacts and return a non-mutating queue plan."""
    story_index_path = Path(story_index_path).expanduser().resolve()
    voice_manifest_path = Path(voice_manifest_path).expanduser().resolve()
    if story_snapshot is None:
        try:
            story_payload = read_regular_bytes(story_index_path)
        except OSError as error:
            raise StoryIndexError(
                f"Unable to open story index {story_index_path}: {error}"
            ) from error
        story_sha256 = hashlib.sha256(story_payload).hexdigest()
        document = load_story_index_snapshot(story_index_path, story_payload)
    else:
        # A newly projected story may have moved from the Fish staging directory.
        # The plan's source digest below must still match those exact bytes.
        document, story_sha256 = story_snapshot
        document = replace(document, path=story_index_path)
    try:
        try:
            manifest_payload = read_regular_bytes(voice_manifest_path)
            manifest = decode_json(manifest_payload.decode("utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise VoiceManifestError(
                f"Unable to read voice manifest {voice_manifest_path}: {error}"
            ) from error
        entries = voice_manifest_entries_at_path(
            manifest, voice_manifest_path, allow_legacy=False
        )
    except VoiceManifestError as error:
        raise GenerationQueueBuildError(
            "Voice manifest reference leaves its canonical manifest directory or "
            f"is otherwise unsafe: {error}"
        ) from error
    manifest_sha256 = hashlib.sha256(manifest_payload).hexdigest()
    plan = plan_generation_queue(
        document,
        entries,
        voice_manifest_path,
        collection_ids=collection_ids,
        unknown_action=unknown_action,
        delivery_policy=delivery_policy,
        backend=backend,
        model_name=model_name,
        partial_source_audio_only=partial_source_audio_only,
        generated_at=generated_at,
    )
    for field, expected, label in (
        ("source_story_index_sha256", story_sha256, "Story index"),
        ("source_voice_manifest_sha256", manifest_sha256, "Voice manifest"),
    ):
        if plan.metadata[field] != expected:
            raise GenerationQueueBuildError(f"{label} changed during queue planning")
    return plan


@publication_errors(GenerationQueueBuildError)
def publish_generation_queue(
    plan: GenerationQueuePlan, output_path: str | Path
) -> Path:
    """Atomically publish a previously inspected queue plan."""
    if not isinstance(plan, GenerationQueuePlan):
        raise GenerationQueueBuildError("plan must be a GenerationQueuePlan")
    output = Path(output_path).expanduser().resolve()
    write_voice_generation_queue(output, plan.metadata, plan.items)
    return output


def _selected_collection_ids(
    document: StoryIndexDocument, collection_ids: tuple[str, ...] | None
) -> frozenset[str] | None:
    if collection_ids is None:
        return None
    normalized = tuple(dict.fromkeys(str(value).strip() for value in collection_ids))
    if not normalized or any(not value for value in normalized):
        raise GenerationQueueBuildError("collection_ids must contain non-empty values")
    for collection_id in normalized:
        document.records_for_collection(collection_id)
    return frozenset(normalized)


def _voice_index(
    entries: tuple[VoiceManifestEntry, ...],
) -> dict[str, VoiceManifestEntry]:
    result: dict[str, VoiceManifestEntry] = {}
    for entry in entries:
        for name in (entry.character, *entry.aliases):
            result[normalize_character_name(name)] = entry
    return result


def _valid_local_reference(path: Path) -> bool:
    try:
        pcm16_mono_layout(path)
    except Pcm16MonoWavError:
        return False
    return True


def _local_reference_paths(
    entry: VoiceManifestEntry, manifest_directory: Path
) -> tuple[Path, ...]:
    candidates = []
    root = Path(manifest_directory).resolve()
    for reference in entry.references:
        if (
            not isinstance(reference, str)
            or not reference
            or "\\" in reference
            or "\x00" in reference
        ):
            raise GenerationQueueBuildError(
                "Voice reference must be a non-empty POSIX-relative path"
            )
        pure = PurePosixPath(reference)
        if (
            pure.is_absolute()
            or any(part in {"", ".", ".."} for part in reference.split("/"))
            or (pure.parts and ":" in pure.parts[0])
        ):
            raise GenerationQueueBuildError(
                f"Voice reference must stay inside the manifest directory: {reference!r}"
            )
        candidate = (root / Path(*pure.parts)).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as error:
            raise GenerationQueueBuildError(
                f"Voice reference leaves the manifest directory: {reference!r}"
            ) from error
        candidates.append(candidate)
    return tuple(candidates)


def _queue_item(
    record: StoryIndexRecord,
    voice_character: str,
    action: str,
    *,
    audio_event_plan: dict[str, object] | None = None,
    anecdote_speech: bool = False,
) -> dict[str, object]:
    if AUDIO_EVENT_PLAN_FIELD in record.producer_fields:
        raise GenerationQueueBuildError(
            f"Story line {record.line_id!r} collides with reserved audio-event plan"
        )
    item = {
        key: value
        for key, value in record.producer_fields.items()
        if key not in _QUEUE_OWNED_FIELDS
    }
    item.update(
        {
            "record_type": "generation_item",
            "queue_id": expected_voice_generation_queue_id(
                record.line_id, record.text_sha256
            ),
            "line_id": record.line_id,
            "text_sha256": record.text_sha256,
            "text": record.text,
            "speaker": record.speaker,
            "voice_character": voice_character,
            "kind": record.kind,
            "previous_text": record.previous_text,
            "next_text": record.next_text,
            "context": record.context,
            "source_kind": record.source_kind,
            "chapter": record.chapter,
            "sequence": record.sequence,
            "collection_id": record.collection_id,
            "source_audio_id": record.source_audio_id,
            "source_audio_status": record.source_audio_status,
            "source_audio_reason": record.source_audio_reason or "not_reported",
            "action": action,
            "state": "pending",
        }
    )
    if audio_event_plan is not None:
        item[AUDIO_EVENT_PLAN_FIELD] = audio_event_plan
    if anecdote_speech:
        item[ANECDOTE_SPEECH_FIELD] = ANECDOTE_SPEECH_VERSION
    return item


def _counts(values: Iterable[object]) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))
