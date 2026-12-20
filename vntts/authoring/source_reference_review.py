"""Import extractor-owned source-reference decisions without flattening variants."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Iterable, Mapping, MutableSequence, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from durable_file import atomic_write_json
from vntts_artifacts import (
    VoiceGenerationQueue,
    VoiceGenerationQueueError,
    expected_voice_generation_queue_id,
    write_voice_generation_queue,
)
from vntts_artifacts.story_index import (
    StoryIndexDocument,
    StoryIndexError,
)
from vntts_artifacts.voice_generation_queue import VoiceGenerationQueueItem
from vntts_artifacts.voice_manifest import (
    VoiceManifestEntry,
    VoiceManifestError,
    normalize_character_name,
    write_voice_manifest,
)

from vntts.authoring.bulk_generation import (
    BulkGenerationError,
    JsonDocument,
)
from vntts.authoring.generation_state import (
    decode_generation_state_snapshot,
    load_generation_state_from_snapshot,
    load_stable_generation_queue,
    read_generation_state_payload,
)
from vntts.authoring.listening import (
    ModelListeningError,
    create_listening_session_from_reports,
    load_listening_session,
)
from vntts.authoring.publication import publication_errors
from vntts.authoring.source_reference_bindings import (
    SOURCE_REFERENCE_BINDINGS_FIELD,
    SOURCE_REFERENCE_BINDINGS_MULTI_VERSION,
    SOURCE_REFERENCE_BINDINGS_RETIREMENT_VERSION,
    SOURCE_REFERENCE_BINDINGS_SCHEMA,
    SOURCE_REFERENCE_BINDINGS_VERSION,
    SOURCE_REFERENCE_RETIREMENT_REASONS,
    SourceReferenceBindingError,
    queue_voice_overrides_from_manifest,
    queue_voice_overrides_sha256,
    retired_source_reference_variants_from_manifest,
)
from vntts.authoring.workspace_foundation import contained_regular_file
from vntts.cleanup import temporary_directory as owned_temporary_directory
from vntts.directory_publication import rename_directory_no_replace, staged_directory
from vntts.document_identity import (
    canonical_document_sha256,
    file_sha256,
    is_lowercase_sha256,
    sha256_file,
)
from vntts.json_types import decode_json, has_schema_version
from vntts.path_safety import (
    copy_regular_file,
    no_replace_destination,
    read_regular_bytes,
)
from vntts.reading.content.original_speech import (
    has_authoritative_source_audio,
    validated_source_audio_coverage,
)
from vntts.story_index_snapshot import load_story_index_snapshot
from vntts.voices import load_voice_manifest, voice_manifest_entries_at_path

SOURCE_REPORT_SCHEMA = "r1999.story-voice-reference-candidates"
SOURCE_REPORT_VERSIONS = frozenset({1, 2})
SOURCE_ORIGIN_STORY_LINE = "story_line_route"
SOURCE_ORIGIN_EXACT_BANK = "exact_bank_unrouted_media"
SOURCE_REVIEW_SCHEMA = "r1999.story-voice-reference-review"
SOURCE_REVIEW_VERSIONS = frozenset({1, 2})
REFERENCE_PLAN_SCHEMA = "vntts.authoring-source-reference-plan"
REFERENCE_PLAN_VERSION = 1
REFERENCE_EVALUATION_SCHEMA = "vntts.authoring-source-reference-evaluation"
REFERENCE_EVALUATION_VERSION = 1
REFERENCE_DECISIONS = frozenset({"accept", "reject", "uncertain"})
JsonObject = dict[str, object]
CandidateMap = dict[str, JsonObject]
ClusterGroups = dict[tuple[str, str | None, str], list[JsonObject]]
QueueItemsByCharacter = dict[tuple[str, str | None], list[JsonObject]]
PlanVariants = dict[str, tuple[JsonObject, JsonObject]]
SourceSnapshots = MutableSequence[tuple[Path, str]]
FIXED_EVALUATION_CORPUS = (
    "I knew this path would be difficult, but I chose it anyway.",
    "Wait. Did you hear that behind us?",
    "No, I won't let fear decide what happens next.",
)


class SourceReferenceReviewError(RuntimeError):
    """Extractor source-reference evidence cannot be imported safely."""


@dataclass(frozen=True)
class SourceReferencePlanResult:
    directory: Path
    accepted_clusters: int
    accepted_candidates: int
    mapped_queue_items: int
    pending_candidates: int

    def to_dict(self) -> dict[str, object]:
        return {
            "directory": str(self.directory),
            "accepted_clusters": self.accepted_clusters,
            "accepted_candidates": self.accepted_candidates,
            "mapped_queue_items": self.mapped_queue_items,
            "pending_candidates": self.pending_candidates,
        }


@dataclass(frozen=True)
class SourceReferenceEvaluationResult:
    directory: Path
    variants: int
    queue_items: int

    def to_dict(self) -> dict[str, object]:
        return {
            "directory": str(self.directory),
            "variants": self.variants,
            "queue_items": self.queue_items,
        }


@dataclass(frozen=True)
class SourceReferenceListeningReportsResult:
    directory: Path
    reports: int
    samples: int
    blind_trials: int

    def to_dict(self) -> dict[str, object]:
        return {
            "directory": str(self.directory),
            "reports": self.reports,
            "samples": self.samples,
            "blind_trials": self.blind_trials,
        }


@dataclass(frozen=True)
class SourceReferenceBindingsResult:
    directory: Path
    selected_variants: int
    bound_queue_items: int

    def to_dict(self) -> dict[str, object]:
        return {
            "directory": str(self.directory),
            "manifest": str(self.directory / "voice-manifest.json"),
            "selected_variants": self.selected_variants,
            "bound_queue_items": self.bound_queue_items,
        }


_file_sha256 = partial(file_sha256, error_type=SourceReferenceReviewError)


@publication_errors(SourceReferenceReviewError)
def import_source_reference_review(
    report_path: str | Path,
    review_path: str | Path,
    story_index_path: str | Path,
    output: str | Path,
) -> SourceReferencePlanResult:
    """Publish a no-overwrite self-contained plan from exact extractor evidence."""
    report_path, report_payload, report = _read_json(report_path, "candidate report")
    review_path, review_payload, review = _read_json(review_path, "candidate review")
    story_index_path = Path(story_index_path).expanduser().resolve()
    output = no_replace_destination(output)
    if output.exists() or output.is_symlink():
        raise SourceReferenceReviewError(
            f"Source-reference plan output exists: {output}"
        )
    if (
        report.get("schema") != SOURCE_REPORT_SCHEMA
        or type(report.get("schema_version")) is not int
        or report.get("schema_version") not in SOURCE_REPORT_VERSIONS
    ):
        raise SourceReferenceReviewError(
            "Unsupported extractor candidate report schema"
        )
    if (
        review.get("schema") != SOURCE_REVIEW_SCHEMA
        or type(review.get("schema_version")) is not int
        or review.get("schema_version") not in SOURCE_REVIEW_VERSIONS
    ):
        raise SourceReferenceReviewError(
            "Unsupported extractor candidate review schema"
        )
    report_sha256 = hashlib.sha256(report_payload).hexdigest()
    review_sha256 = hashlib.sha256(review_payload).hexdigest()
    declared_report_sha256 = _sha256(
        review.get("candidate_report_sha256"), "Review candidate-report hash"
    )
    if review["schema_version"] == 1 and declared_report_sha256 != report_sha256:
        raise SourceReferenceReviewError(
            "Legacy source-reference review belongs to a different candidate report"
        )
    candidates = _load_candidates(report_path, report)
    decisions, invalidated = _load_decisions(review, candidates)
    try:
        story_payload = read_regular_bytes(story_index_path)
    except OSError as error:
        raise SourceReferenceReviewError(
            f"Unable to read story index {story_index_path}: {error}"
        ) from error
    story_sha256 = hashlib.sha256(story_payload).hexdigest()
    try:
        story = load_story_index_snapshot(story_index_path, story_payload)
    except StoryIndexError as error:
        raise SourceReferenceReviewError(str(error)) from error

    accepted = [
        candidate
        for candidate in candidates.values()
        if decisions.get(
            _text(candidate.get("candidate_key"), "Candidate key"), {}
        ).get("decision")
        == "accept"
    ]
    groups: ClusterGroups = {}
    for candidate in accepted:
        identity = _candidate_cluster_identity(candidate)
        groups.setdefault(identity, []).append(candidate)
    queue_items_by_character = _queue_items_by_character(story)

    return _publish_source_reference_plan(
        output,
        groups,
        queue_items_by_character,
        report_path,
        report_sha256,
        review_path,
        review_sha256,
        story_index_path,
        story_sha256,
        candidates,
        decisions,
        invalidated,
        accepted,
    )


def _publish_source_reference_plan(
    output: Path,
    groups: ClusterGroups,
    queue_items_by_character: QueueItemsByCharacter,
    report_path: Path,
    report_sha256: str,
    review_path: Path,
    review_sha256: str,
    story_index_path: Path,
    story_sha256: str,
    candidates: CandidateMap,
    decisions: CandidateMap,
    invalidated: list[JsonObject],
    accepted: list[JsonObject],
) -> SourceReferencePlanResult:
    output.parent.mkdir(parents=True, exist_ok=True)
    with staged_directory(output.parent, prefix=f".{output.name}.staging-") as staging:
        clusters = []
        copied_sources = []
        mapped_queue_ids: set[str] = set()
        for identity, members in sorted(
            groups.items(),
            key=lambda value: tuple(str(part or "").casefold() for part in value[0]),
        ):
            character, portrait, bank = identity
            cluster_id = _cluster_id(character, portrait, bank)
            references = []
            for index, candidate in enumerate(members, start=1):
                reference_path = _candidate_path(candidate, "reference_path")
                suffix = reference_path.suffix.lower() or ".wav"
                relative = (
                    Path("references")
                    / cluster_id
                    / f"{index:02d}-{candidate['media_id']}{suffix}"
                )
                destination = staging / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                payload = _candidate_bytes(candidate, "reference_payload")
                destination.write_bytes(payload)
                if _file_sha256(destination) != candidate["reference_sha256"]:
                    raise SourceReferenceReviewError(
                        f"Copied reference checksum changed: {candidate['reference_relative']}"
                    )
                references.append(
                    {
                        "path": relative.as_posix(),
                        "sha256": candidate["reference_sha256"],
                        "candidate_key": candidate["candidate_key"],
                        "candidate_evidence_sha256": candidate["evidence_sha256"],
                        "media_id": candidate["media_id"],
                        "candidate_origin": candidate["candidate_origin"],
                        "source_event_ids": list(
                            _candidate_integers(candidate, "source_event_ids")
                        ),
                        "source_reference": candidate["reference_relative"],
                        "source_transcripts": list(
                            _candidate_strings(candidate, "transcripts")
                        ),
                    }
                )
                copied_sources.append(candidate)
            queue_items = queue_items_by_character.get(
                (normalize_character_name(character), portrait), ()
            )
            mapped_queue_ids.update(
                _text(item.get("queue_id"), "Mapped queue ID") for item in queue_items
            )
            clusters.append(
                {
                    "cluster_id": cluster_id,
                    "character": character,
                    "portrait": portrait,
                    "source_bank": bank,
                    "references": references,
                    "queue_items": queue_items,
                    "mapped_queue_item_count": len(queue_items),
                    "requires_generated_quality_review": True,
                }
            )

        decision_counts = {
            value: sum(item.get("decision") == value for item in decisions.values())
            for value in sorted(REFERENCE_DECISIONS)
        }
        plan = {
            "schema": REFERENCE_PLAN_SCHEMA,
            "schema_version": REFERENCE_PLAN_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "sources": {
                "candidate_report": str(report_path),
                "candidate_report_sha256": report_sha256,
                "candidate_review": str(review_path),
                "candidate_review_sha256": review_sha256,
                "story_index": str(story_index_path),
                "story_index_sha256": story_sha256,
            },
            "summary": {
                "candidate_count": len(candidates),
                "decision_counts": decision_counts,
                "pending_candidates": len(candidates) - len(decisions),
                "invalidated_decisions": len(invalidated),
                "accepted_cluster_count": len(clusters),
                "mapped_queue_item_count": len(mapped_queue_ids),
            },
            "clusters": clusters,
            "invalidated_decisions": invalidated,
            "fixed_evaluation_corpus": [
                {
                    "evaluation_id": f"source-reference-eval-{index}",
                    "text": text,
                    "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                }
                for index, text in enumerate(FIXED_EVALUATION_CORPUS, start=1)
            ],
            "authority": (
                "Accepted source anchors are not generated-voice approval. Preserve exact "
                "clusters and queue IDs; run the fixed evaluation corpus and blind A/B gate "
                "before using a cluster for bulk generation."
            ),
        }
        atomic_write_json(staging / "plan.json", plan)
        _assert_source_unchanged(report_path, report_sha256, "candidate report")
        _assert_source_unchanged(review_path, review_sha256, "candidate review")
        _assert_source_unchanged(story_index_path, story_sha256, "story index")
        for candidate in copied_sources:
            _assert_source_unchanged(
                _candidate_path(candidate, "reference_path"),
                _sha256(candidate.get("reference_sha256"), "Candidate reference hash"),
                f"candidate reference {candidate['reference_relative']}",
            )
        rename_directory_no_replace(staging, output)
        return SourceReferencePlanResult(
            output,
            len(clusters),
            len(accepted),
            len(mapped_queue_ids),
            len(candidates) - len(decisions),
        )


def load_source_reference_plan(directory: str | Path) -> JsonObject:
    """Validate a published plan and every copied reference checksum."""
    return _load_source_reference_plan_snapshot(directory)[1]


def _load_source_reference_plan_snapshot(
    directory: str | Path,
) -> tuple[bytes, JsonObject]:
    directory = Path(directory).expanduser().resolve()
    plan_path, payload, plan = _read_json(
        directory / "plan.json", "source-reference plan"
    )
    if plan_path.parent != directory:
        raise SourceReferenceReviewError("Source-reference plan path is inconsistent")
    if plan.get("schema") != REFERENCE_PLAN_SCHEMA or not has_schema_version(
        plan, REFERENCE_PLAN_VERSION
    ):
        raise SourceReferenceReviewError("Unsupported source-reference plan schema")
    clusters = plan.get("clusters")
    if not isinstance(clusters, list):
        raise SourceReferenceReviewError(
            "Source-reference plan clusters must be a list"
        )
    seen_clusters: set[str] = set()
    seen_queue_ids: set[str] = set()
    for cluster_index, cluster in enumerate(clusters):
        _validate_plan_cluster(
            directory, cluster, cluster_index, seen_clusters, seen_queue_ids
        )
    return payload, plan


def _validate_plan_cluster(
    directory: Path,
    cluster: object,
    cluster_index: int,
    seen_clusters: set[str],
    seen_queue_ids: set[str],
) -> None:
    if not isinstance(cluster, dict):
        raise SourceReferenceReviewError(
            f"Plan cluster {cluster_index} must be an object"
        )
    cluster_id = _text(cluster.get("cluster_id"), f"cluster {cluster_index} ID")
    if cluster_id in seen_clusters:
        raise SourceReferenceReviewError(
            f"Duplicate source-reference cluster: {cluster_id}"
        )
    seen_clusters.add(cluster_id)
    character = _text(cluster.get("character"), f"cluster {cluster_index} character")
    portrait = cluster.get("portrait")
    if portrait is not None and (not isinstance(portrait, str) or not portrait.strip()):
        raise SourceReferenceReviewError(
            f"Plan cluster {cluster_index} portrait is invalid"
        )
    source_bank = _text(
        cluster.get("source_bank"), f"cluster {cluster_index} source bank"
    )
    try:
        expected_cluster_id = _cluster_id(character, portrait, source_bank)
    except ValueError as error:
        raise SourceReferenceReviewError(
            f"Plan cluster {cluster_index} identity is invalid"
        ) from error
    if cluster_id != expected_cluster_id:
        raise SourceReferenceReviewError(
            f"Plan cluster {cluster_index} ID does not match its identity"
        )
    references = cluster.get("references")
    if not isinstance(references, list) or not references:
        raise SourceReferenceReviewError(
            f"Plan cluster {cluster_index} has no references"
        )
    for reference_index, reference in enumerate(references):
        _validate_plan_reference(directory, reference, cluster_index, reference_index)
    _validate_plan_queue_items(
        cluster.get("queue_items"),
        cluster_index,
        character,
        portrait,
        seen_queue_ids,
    )


def _validate_plan_reference(
    directory: Path, reference: object, cluster_index: int, reference_index: int
) -> None:
    if not isinstance(reference, dict):
        raise SourceReferenceReviewError(
            f"Plan reference {cluster_index}:{reference_index} must be an object"
        )
    relative = _text(
        reference.get("path"), f"reference {cluster_index}:{reference_index} path"
    )
    path = _contained_file(directory, relative)
    expected = _sha256(
        reference.get("sha256"),
        f"reference {cluster_index}:{reference_index} hash",
    )
    if _file_sha256(path) != expected:
        raise SourceReferenceReviewError(f"Plan reference changed: {relative}")


def _validate_plan_queue_items(
    queue_items: object,
    cluster_index: int,
    character: str,
    portrait: str | None,
    seen_queue_ids: set[str],
) -> None:
    if not isinstance(queue_items, list):
        raise SourceReferenceReviewError(
            f"Plan cluster {cluster_index} queue_items must be a list"
        )
    for item in queue_items:
        if not isinstance(item, dict):
            raise SourceReferenceReviewError(
                f"Plan cluster {cluster_index} queue item is invalid"
            )
        queue_id = _text(item.get("queue_id"), "plan queue ID")
        line_id = _text(item.get("line_id"), "plan queue line ID")
        text_hash = _sha256(item.get("text_sha256"), "plan queue text hash")
        if queue_id != expected_voice_generation_queue_id(line_id, text_hash):
            raise SourceReferenceReviewError(
                "Plan queue ID does not match its line and text hash"
            )
        queue_character = _text(
            item.get("voice_character"), "plan queue voice character"
        )
        if normalize_character_name(queue_character) != normalize_character_name(
            character
        ):
            raise SourceReferenceReviewError(
                "Plan queue voice character does not match its cluster"
            )
        if item.get("portrait") != portrait:
            raise SourceReferenceReviewError(
                "Plan queue portrait does not match its cluster"
            )
        if queue_id in seen_queue_ids:
            raise SourceReferenceReviewError(
                f"Queue ID belongs to multiple source-reference clusters: {queue_id}"
            )
        seen_queue_ids.add(queue_id)


def _plan_clusters(plan: Mapping[str, object]) -> list[JsonObject]:
    clusters = plan.get("clusters")
    if not isinstance(clusters, list) or any(
        not isinstance(cluster, dict) for cluster in clusters
    ):
        raise SourceReferenceReviewError(
            "Source-reference plan clusters must be a list"
        )
    return clusters


def _plan_references(cluster: Mapping[str, object]) -> list[JsonObject]:
    references = cluster.get("references")
    if not isinstance(references, list) or any(
        not isinstance(reference, dict) for reference in references
    ):
        raise SourceReferenceReviewError(
            "Source-reference plan references must be a list"
        )
    return references


def _plan_queue_items(cluster: Mapping[str, object]) -> list[JsonObject]:
    items = cluster.get("queue_items")
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise SourceReferenceReviewError(
            "Source-reference plan queue items are invalid"
        )
    return items


def _binding_variants(binding: Mapping[str, object]) -> list[JsonObject]:
    variants = binding.get("selected_variants")
    if not isinstance(variants, list) or any(
        not isinstance(variant, dict) for variant in variants
    ):
        raise SourceReferenceReviewError(
            "Source-reference binding variants are invalid"
        )
    return variants


def _candidate_cluster_identity(
    candidate: Mapping[str, object],
) -> tuple[str, str | None, str]:
    portrait = candidate.get("portrait")
    if portrait is not None and not isinstance(portrait, str):
        raise SourceReferenceReviewError("Candidate portrait is invalid")
    return (
        _text(candidate.get("character"), "Candidate character"),
        portrait,
        _text(candidate.get("source_bank"), "Candidate source bank"),
    )


def _candidate_path(candidate: Mapping[str, object], field: str) -> Path:
    value = candidate.get(field)
    if not isinstance(value, Path):
        raise SourceReferenceReviewError(f"Candidate {field} is invalid")
    return value


def _candidate_strings(candidate: Mapping[str, object], field: str) -> tuple[str, ...]:
    value = candidate.get(field)
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(item, str) for item in value
    ):
        raise SourceReferenceReviewError(f"Candidate {field} is invalid")
    return tuple(value)


def _candidate_bytes(candidate: Mapping[str, object], field: str) -> bytes:
    value = candidate.get(field)
    if not isinstance(value, bytes):
        raise SourceReferenceReviewError(f"Candidate {field} is invalid")
    return value


def _candidate_integers(candidate: Mapping[str, object], field: str) -> tuple[int, ...]:
    value = candidate.get(field)
    if not isinstance(value, (list, tuple)) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        raise SourceReferenceReviewError(f"Candidate {field} is invalid")
    return tuple(value)


def _quality_review_selection(
    quality_review: str | Path | None,
    selected_variant_ids: Iterable[str] | None,
    plan_sha256: str,
) -> tuple[Iterable[str] | None, Path | None, str | None]:
    if quality_review is None:
        return selected_variant_ids, None, None
    if selected_variant_ids is not None:
        raise SourceReferenceReviewError(
            "Quality-reviewed bindings cannot also accept variant IDs"
        )
    from vntts.authoring.source_reference_quality_records import (
        SourceReferenceQualityError,
        accepted_source_reference_variants,
        validate_source_reference_quality_review_document,
    )
    from vntts.authoring.source_reference_quality_records import (
        _read_json as read_quality_review,
    )

    quality_review_path = Path(quality_review).expanduser().resolve()
    try:
        payload, snapshot = read_quality_review(
            quality_review_path, "source-reference quality review"
        )
        document = validate_source_reference_quality_review_document(
            snapshot, quality_review_path.parent
        )
        if read_regular_bytes(quality_review_path) != payload:
            raise SourceReferenceReviewError(
                "Source-reference quality review changed while it was loaded"
            )
        if document["source_reference_plan_sha256"] != plan_sha256:
            raise SourceReferenceReviewError(
                "Quality review belongs to a different source-reference plan"
            )
        selected_variant_ids = accepted_source_reference_variants(document)
    except (OSError, SourceReferenceQualityError) as error:
        raise SourceReferenceReviewError(str(error)) from error
    if not selected_variant_ids:
        raise SourceReferenceReviewError(
            "Completed quality review accepts no source-reference variants"
        )
    return (
        selected_variant_ids,
        quality_review_path,
        hashlib.sha256(payload).hexdigest(),
    )


def _load_binding_base(
    base_voice_manifest: str | Path,
    narrator_character: str,
    base_characters: Iterable[str],
) -> tuple[Path, JsonObject, str, VoiceManifestEntry, list[VoiceManifestEntry]]:
    base_voice_manifest = Path(base_voice_manifest).expanduser().resolve()
    try:
        _path, base_payload, base_document = _read_json(
            base_voice_manifest, "base voice manifest"
        )
        base_voices = voice_manifest_entries_at_path(
            base_document, base_voice_manifest, allow_legacy=False
        )
    except (OSError, VoiceManifestError) as error:
        raise SourceReferenceReviewError(str(error)) from error
    narrator_character = _text(narrator_character, "Narrator character")
    narrator = next(
        (
            voice
            for voice in base_voices
            if normalize_character_name(voice.character)
            == normalize_character_name(narrator_character)
        ),
        None,
    )
    if narrator is None or not narrator.references:
        raise SourceReferenceReviewError(
            f"Narrator character has no references: {narrator_character}"
        )
    requested = tuple(
        _text(value, "Included base character") for value in base_characters
    )
    normalized = tuple(normalize_character_name(value) for value in requested)
    if len(normalized) != len(set(normalized)):
        raise SourceReferenceReviewError("Included base characters must be distinct")
    if normalize_character_name(narrator.character) in normalized:
        raise SourceReferenceReviewError(
            "Narrator is already included and must not be repeated as a base character"
        )
    by_character = {
        normalize_character_name(voice.character): voice for voice in base_voices
    }
    included = []
    for character, key in zip(requested, normalized, strict=True):
        voice = by_character.get(key)
        if voice is None or not voice.references:
            raise SourceReferenceReviewError(
                f"Included base character has no references: {character}"
            )
        included.append(voice)
    return (
        base_voice_manifest,
        base_document,
        hashlib.sha256(base_payload).hexdigest(),
        narrator,
        included,
    )


def _select_plan_variants(
    plan: JsonObject, selected_variant_ids: Iterable[str]
) -> tuple[tuple[str, ...], PlanVariants]:
    requested = tuple(
        _text(value, "Selected source-reference variant")
        for value in selected_variant_ids
    )
    if not requested or len(requested) != len(set(requested)):
        raise SourceReferenceReviewError(
            "Select one or more distinct source-reference variants"
        )
    available: PlanVariants = {}
    for cluster in _plan_clusters(plan):
        for reference_index, reference in enumerate(_plan_references(cluster), start=1):
            variant_id = (
                f"{_text(cluster.get('cluster_id'), 'Plan cluster ID')}-anchor-"
                f"{reference_index}"
            )
            available[variant_id] = (cluster, reference)
    unknown = set(requested) - set(available)
    if unknown:
        raise SourceReferenceReviewError(
            "Selected source-reference variants are absent from the plan: "
            + ", ".join(sorted(unknown))
        )
    selected_clusters = [
        _text(available[value][0].get("cluster_id"), "Plan cluster ID")
        for value in requested
    ]
    if len(selected_clusters) != len(set(selected_clusters)):
        raise SourceReferenceReviewError(
            "Select at most one source-reference variant per portrait cluster"
        )
    return requested, available


def _copy_binding_voice_references(
    staging: Path,
    source_root: Path,
    voice: VoiceManifestEntry,
    target_root: Path,
    source_snapshots: SourceSnapshots,
    error_message: str,
) -> tuple[list[str], list[str]]:
    copied: list[str] = []
    digests: list[str] = []
    for index, relative in enumerate(voice.references, start=1):
        source = _contained_file(source_root, relative)
        digest = _file_sha256(source)
        suffix = source.suffix.lower() or ".wav"
        target_relative = target_root / f"{index:02d}{suffix}"
        target = staging / target_relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copy_regular_file(source, target)
        if _file_sha256(target) != digest:
            raise SourceReferenceReviewError(error_message)
        copied.append(target_relative.as_posix())
        digests.append(digest)
        source_snapshots.append((source, digest))
    return copied, digests


def _copy_selected_binding_variant(
    staging: Path,
    plan_directory: Path,
    variant_id: str,
    cluster: JsonObject,
    reference: JsonObject,
    queue_overrides: dict[str, str],
    snapshots: SourceSnapshots,
) -> tuple[JsonObject, JsonObject]:
    source = _contained_file(
        plan_directory, _text(reference.get("path"), "Variant reference path")
    )
    digest = _sha256(reference.get("sha256"), f"variant {variant_id} reference hash")
    if _file_sha256(source) != digest:
        raise SourceReferenceReviewError(
            f"Source-reference plan artifact changed: {variant_id}"
        )
    suffix = source.suffix.lower() or ".wav"
    target_relative = Path("references") / variant_id / f"source{suffix}"
    target = staging / target_relative
    target.parent.mkdir(parents=True, exist_ok=True)
    copy_regular_file(source, target)
    if _file_sha256(target) != digest:
        raise SourceReferenceReviewError(
            f"Source-reference variant changed while copied: {variant_id}"
        )
    snapshots.append((source, digest))
    voice_character = f"Source reference {cluster['character']} {variant_id}"
    voice: JsonObject = {
        "character": voice_character,
        "speaker": f"source-reference:{variant_id}",
        "references": [target_relative.as_posix()],
    }
    queue_ids: list[str] = []
    for item in _plan_queue_items(cluster):
        queue_id = _text(item.get("queue_id"), "Bound queue ID")
        if queue_id in queue_overrides:
            raise SourceReferenceReviewError(
                f"Queue ID belongs to multiple selected variants: {queue_id}"
            )
        queue_overrides[queue_id] = voice_character
        queue_ids.append(queue_id)
    selected: JsonObject = {
        "variant_id": variant_id,
        "cluster_id": cluster["cluster_id"],
        "character": cluster["character"],
        "portrait": cluster["portrait"],
        "source_bank": cluster["source_bank"],
        "voice_character": voice_character,
        "reference_sha256": digest,
        "queue_ids": queue_ids,
    }
    return voice, selected


@publication_errors(SourceReferenceReviewError)
def publish_source_reference_bindings(
    plan_directory: str | Path,
    base_voice_manifest: str | Path,
    narrator_character: str,
    selected_variant_ids: Iterable[str] | None,
    output: str | Path,
    *,
    quality_review: str | Path | None = None,
    base_characters: Iterable[str] = (),
) -> SourceReferenceBindingsResult:
    """Publish a partial manifest with explicit queue-to-variant bindings."""
    plan_directory = Path(plan_directory).expanduser().resolve()
    plan_payload, plan = _load_source_reference_plan_snapshot(plan_directory)
    plan_path = plan_directory / "plan.json"
    plan_sha256 = hashlib.sha256(plan_payload).hexdigest()
    selected_variant_ids, quality_review_path, quality_review_sha256 = (
        _quality_review_selection(quality_review, selected_variant_ids, plan_sha256)
    )
    (
        base_voice_manifest,
        base_document,
        base_sha256,
        narrator,
        included_base_voices,
    ) = _load_binding_base(base_voice_manifest, narrator_character, base_characters)
    requested_variants, available = _select_plan_variants(
        plan, selected_variant_ids or ()
    )

    output = no_replace_destination(output)
    if output.exists() or output.is_symlink():
        raise SourceReferenceReviewError(
            f"Source-reference bindings output exists: {output}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    source_snapshots: list[tuple[Path, str]] = []
    with staged_directory(output.parent, prefix=f".{output.name}.staging-") as staging:
        narrator_references, _digests = _copy_binding_voice_references(
            staging,
            base_voice_manifest.parent,
            narrator,
            Path("references") / "narrator",
            source_snapshots,
            "Narrator reference changed while copied",
        )
        voices = [
            {
                "character": narrator.character,
                "speaker": narrator.speaker,
                "aliases": list(narrator.aliases),
                "references": narrator_references,
            }
        ]

        included_base_characters = []
        for voice_index, voice in enumerate(included_base_voices, start=1):
            copied_references, reference_sha256s = _copy_binding_voice_references(
                staging,
                base_voice_manifest.parent,
                voice,
                Path("references") / "base" / f"{voice_index:02d}",
                source_snapshots,
                f"Base voice reference changed while copied: {voice.character}",
            )
            voices.append(
                {
                    "character": voice.character,
                    "speaker": voice.speaker,
                    "aliases": list(voice.aliases),
                    "references": copied_references,
                }
            )
            included_base_characters.append(
                {
                    "character": voice.character,
                    "reference_sha256s": reference_sha256s,
                }
            )

        queue_overrides: dict[str, str] = {}
        selected_variants: list[JsonObject] = []
        for variant_id in requested_variants:
            cluster, reference = available[variant_id]
            voice, selected = _copy_selected_binding_variant(
                staging,
                plan_directory,
                variant_id,
                cluster,
                reference,
                queue_overrides,
                source_snapshots,
            )
            voices.append(voice)
            selected_variants.append(selected)
        bindings = {
            "schema": SOURCE_REFERENCE_BINDINGS_SCHEMA,
            "schema_version": SOURCE_REFERENCE_BINDINGS_VERSION,
            "source_reference_plan_sha256": plan_sha256,
            "selected_variants": selected_variants,
            "queue_voice_overrides": dict(sorted(queue_overrides.items())),
            "queue_voice_overrides_sha256": queue_voice_overrides_sha256(
                queue_overrides
            ),
        }
        if included_base_characters:
            bindings["included_base_characters"] = included_base_characters
        if quality_review_sha256 is not None:
            bindings["source_reference_quality_review_sha256"] = quality_review_sha256
        manifest = {
            "version": 2,
            "game": base_document.get("game"),
            "language": base_document.get("language"),
            "voices": voices,
            SOURCE_REFERENCE_BINDINGS_FIELD: bindings,
        }
        manifest_path = staging / "voice-manifest.json"
        write_voice_manifest(manifest_path, manifest)
        if _file_sha256(plan_path) != plan_sha256:
            raise SourceReferenceReviewError(
                "Source-reference plan changed during binding publication"
            )
        if _file_sha256(base_voice_manifest) != base_sha256:
            raise SourceReferenceReviewError(
                "Base voice manifest changed during binding publication"
            )
        for source, digest in source_snapshots:
            _assert_source_unchanged(source, digest, f"voice reference {source.name}")
        if (
            quality_review_path is not None
            and _file_sha256(quality_review_path) != quality_review_sha256
        ):
            raise SourceReferenceReviewError(
                "Source-reference quality review changed during binding publication"
            )
        rename_directory_no_replace(staging, output)
        return SourceReferenceBindingsResult(
            output, len(selected_variants), len(queue_overrides)
        )


def _load_bound_manifest(
    path: Path,
) -> tuple[bytes, JsonObject, tuple[VoiceManifestEntry, ...], dict[str, str]]:
    try:
        _path, payload, document = _read_json(path, "source-reference voice manifest")
        voices = voice_manifest_entries_at_path(document, path, allow_legacy=False)
        overrides = queue_voice_overrides_from_manifest(document, voices=voices)
    except (OSError, VoiceManifestError, SourceReferenceBindingError) as error:
        raise SourceReferenceReviewError(str(error)) from error
    return payload, document, voices, overrides


def _validate_successor_sources(
    base_document: Mapping[str, object],
    addition_document: Mapping[str, object],
    base_overrides: Mapping[str, str],
    addition_overrides: Mapping[str, str],
) -> None:
    conflicts = sorted(set(base_overrides) & set(addition_overrides))
    if conflicts:
        raise SourceReferenceReviewError(
            "Successor source-reference plans overlap queue IDs: "
            + ", ".join(conflicts)
        )
    if base_document.get("game") != addition_document.get("game") or base_document.get(
        "language"
    ) != addition_document.get("language"):
        raise SourceReferenceReviewError(
            "Successor source-reference manifests have different game or language"
        )


def _copy_successor_voices(
    staging: Path,
    sources: Sequence[tuple[Path, Sequence[VoiceManifestEntry]]],
    snapshots: SourceSnapshots,
) -> list[JsonObject]:
    voices: list[JsonObject] = []
    voice_digests: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {}
    for source_index, (manifest_path, manifest_voices) in enumerate(sources, start=1):
        for voice_index, voice in enumerate(manifest_voices, start=1):
            copied_references, reference_digests = _copy_binding_voice_references(
                staging,
                manifest_path.parent,
                voice,
                Path("references")
                / f"source-{source_index:02d}"
                / f"voice-{voice_index:02d}",
                snapshots,
                f"Successor reference changed while copied: {voice.character}",
            )
            normalized = normalize_character_name(voice.character)
            identity = (voice.speaker, tuple(voice.aliases), tuple(reference_digests))
            previous = voice_digests.get(normalized)
            if previous is not None:
                if previous != identity:
                    raise SourceReferenceReviewError(
                        "Successor manifests define different bytes for voice "
                        f"{voice.character}"
                    )
                continue
            voice_digests[normalized] = identity
            voices.append(
                {
                    "character": voice.character,
                    "speaker": voice.speaker,
                    "aliases": list(voice.aliases),
                    "references": copied_references,
                }
            )
    return voices


@publication_errors(SourceReferenceReviewError)
def publish_source_reference_binding_successor(
    base_binding_manifest: str | Path,
    plan_directory: str | Path,
    quality_review: str | Path,
    narrator_character: str,
    output: str | Path,
) -> SourceReferenceBindingsResult:
    """Add one reviewed plan without dropping existing exact queue bindings."""
    base_binding_manifest = Path(base_binding_manifest).expanduser().resolve()
    plan_directory = Path(plan_directory).expanduser().resolve()
    quality_review = Path(quality_review).expanduser().resolve()
    output = no_replace_destination(output)
    if output.exists() or output.is_symlink():
        raise SourceReferenceReviewError(
            f"Source-reference bindings output exists: {output}"
        )
    base_payload, base_document, base_voices, base_overrides = _load_bound_manifest(
        base_binding_manifest
    )
    base_binding = base_document.get(SOURCE_REFERENCE_BINDINGS_FIELD)
    if not isinstance(base_binding, dict):
        raise SourceReferenceReviewError(
            "Base voice manifest has no source-reference binding authority"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with owned_temporary_directory(
        prefix=f".{output.name}.addition-", dir=output.parent
    ) as temporary_directory:
        addition_directory = Path(temporary_directory) / "binding"
        publish_source_reference_bindings(
            plan_directory,
            base_binding_manifest,
            narrator_character,
            None,
            addition_directory,
            quality_review=quality_review,
        )
        addition_manifest = addition_directory / "voice-manifest.json"
        (
            addition_payload,
            addition_document,
            addition_voices,
            addition_overrides,
        ) = _load_bound_manifest(addition_manifest)
        addition_binding = addition_document.get(SOURCE_REFERENCE_BINDINGS_FIELD)
        if not isinstance(addition_binding, dict):
            raise SourceReferenceReviewError(
                "Added voice manifest has no source-reference binding authority"
            )
        _validate_successor_sources(
            base_document, addition_document, base_overrides, addition_overrides
        )

        snapshots: list[tuple[Path, str]] = []
        with staged_directory(
            output.parent, prefix=f".{output.name}.staging-"
        ) as staging:
            voices = _copy_successor_voices(
                staging,
                (
                    (base_binding_manifest, base_voices),
                    (addition_manifest, addition_voices),
                ),
                snapshots,
            )

            sources, selected_variants = _combined_binding_ledgers(
                base_binding, addition_binding
            )
            retired_variants = sorted(
                (
                    *retired_source_reference_variants_from_manifest(base_document),
                    *retired_source_reference_variants_from_manifest(addition_document),
                ),
                key=lambda record: _text(
                    record.get("variant_id"), "Retired variant ID"
                ),
            )
            overrides = dict(sorted({**base_overrides, **addition_overrides}.items()))
            bindings = {
                "schema": SOURCE_REFERENCE_BINDINGS_SCHEMA,
                "schema_version": (
                    SOURCE_REFERENCE_BINDINGS_RETIREMENT_VERSION
                    if retired_variants
                    else SOURCE_REFERENCE_BINDINGS_MULTI_VERSION
                ),
                "predecessor_manifest_sha256": hashlib.sha256(base_payload).hexdigest(),
                "sources": sources,
                "selected_variants": selected_variants,
                "queue_voice_overrides": overrides,
                "queue_voice_overrides_sha256": queue_voice_overrides_sha256(overrides),
            }
            if retired_variants:
                bindings["retired_variants"] = retired_variants
            manifest = {
                **base_document,
                "voices": voices,
                SOURCE_REFERENCE_BINDINGS_FIELD: bindings,
            }
            manifest_path = staging / "voice-manifest.json"
            write_voice_manifest(manifest_path, manifest)
            validated_document, validated_voices = load_voice_manifest(
                manifest_path, allow_legacy=False
            )
            parsed = queue_voice_overrides_from_manifest(
                validated_document, voices=validated_voices
            )
            if parsed != overrides:
                raise SourceReferenceReviewError(
                    "Successor queue bindings changed during publication"
                )
            if read_regular_bytes(base_binding_manifest) != base_payload:
                raise SourceReferenceReviewError(
                    "Base source-reference manifest changed during publication"
                )
            if read_regular_bytes(addition_manifest) != addition_payload:
                raise SourceReferenceReviewError(
                    "Added source-reference manifest changed during publication"
                )
            for source, digest in snapshots:
                _assert_source_unchanged(
                    source, digest, f"successor voice reference {source.name}"
                )
            rename_directory_no_replace(staging, output)
            return SourceReferenceBindingsResult(
                output, len(selected_variants), len(overrides)
            )


def _retirement_request(
    variant_ids: Iterable[str] | None, reason: str
) -> tuple[str, ...]:
    if reason not in SOURCE_REFERENCE_RETIREMENT_REASONS:
        raise SourceReferenceReviewError(
            f"Unsupported source-reference retirement reason: {reason}"
        )
    requested = tuple(sorted(set(variant_ids or ())))
    if not requested or any(
        not isinstance(value, str) or not value for value in requested
    ):
        raise SourceReferenceReviewError(
            "Source-reference retirement requires exact variant IDs"
        )
    return requested


def _retirement_records(
    requested: Iterable[str],
    variants: Mapping[str, JsonObject],
    voices_by_character: Mapping[str, VoiceManifestEntry],
    base_binding_manifest: Path,
    base_overrides: Mapping[str, str],
    retired_records: list[JsonObject],
    reason: str,
) -> set[str]:
    removed_queue_ids: set[str] = set()
    for variant_id in requested:
        variant = variants[variant_id]
        voice_character = _text(
            variant.get("voice_character"), "retired source-reference voice"
        )
        voice = voices_by_character.get(normalize_character_name(voice_character))
        if voice is None or len(voice.references) != 1:
            raise SourceReferenceReviewError(
                f"Retired source-reference voice is missing or ambiguous: {voice_character}"
            )
        reference = _contained_file(base_binding_manifest.parent, voice.references[0])
        reference_sha256 = _file_sha256(reference)
        if reference_sha256 != _sha256(
            variant.get("reference_sha256"),
            "retired source-reference variant SHA-256",
        ):
            raise SourceReferenceReviewError(
                f"Retired source-reference bytes changed: {variant_id}"
            )
        queue_ids = variant.get("queue_ids")
        if (
            not isinstance(queue_ids, list)
            or not queue_ids
            or queue_ids != sorted(set(queue_ids))
        ):
            raise SourceReferenceReviewError(
                f"Retired source-reference queue IDs are invalid: {variant_id}"
            )
        for queue_id in queue_ids:
            if base_overrides.get(queue_id) != voice_character:
                raise SourceReferenceReviewError(
                    f"Retired source-reference queue binding changed: {queue_id}"
                )
            if queue_id in removed_queue_ids:
                raise SourceReferenceReviewError(
                    f"Retired source-reference queue ID is duplicated: {queue_id}"
                )
            removed_queue_ids.add(queue_id)
        retired_records.append(
            {
                "variant_id": variant_id,
                "source_reference_plan_sha256": _sha256(
                    variant.get("source_reference_plan_sha256"),
                    "retired source-reference plan SHA-256",
                ),
                "voice_character": voice_character,
                "reference_sha256": reference_sha256,
                "queue_ids": queue_ids,
                "reason": reason,
            }
        )
    return removed_queue_ids


def _copy_retirement_voices(
    staging: Path,
    base_binding_manifest: Path,
    base_voices: Sequence[VoiceManifestEntry],
    snapshots: SourceSnapshots,
) -> list[JsonObject]:
    voices: list[JsonObject] = []
    for voice_index, voice in enumerate(base_voices, start=1):
        references, _digests = _copy_binding_voice_references(
            staging,
            base_binding_manifest.parent,
            voice,
            Path("references") / f"voice-{voice_index:02d}",
            snapshots,
            f"Retired binding reference changed while copied: {voice.character}",
        )
        voices.append(
            {
                "character": voice.character,
                "speaker": voice.speaker,
                "aliases": list(voice.aliases),
                "references": references,
            }
        )
    return voices


@publication_errors(SourceReferenceReviewError)
def publish_source_reference_binding_retirement(
    base_binding_manifest: str | Path,
    variant_ids: Iterable[str] | None,
    output: str | Path,
    *,
    reason: str = "real_story_quality_failure",
) -> SourceReferenceBindingsResult:
    """Publish an immutable successor with exact selected variants retired."""
    requested = _retirement_request(variant_ids, reason)
    base_binding_manifest = Path(base_binding_manifest).expanduser().resolve()
    output = no_replace_destination(output)
    if output.exists() or output.is_symlink():
        raise SourceReferenceReviewError(
            f"Source-reference bindings output exists: {output}"
        )
    base_payload, base_document, base_voices, base_overrides = _load_bound_manifest(
        base_binding_manifest
    )
    base_binding = base_document.get(SOURCE_REFERENCE_BINDINGS_FIELD)
    if not isinstance(base_binding, dict) or base_binding.get("schema_version") not in {
        SOURCE_REFERENCE_BINDINGS_MULTI_VERSION,
        SOURCE_REFERENCE_BINDINGS_RETIREMENT_VERSION,
    }:
        raise SourceReferenceReviewError(
            "Source-reference retirement requires a multi-plan binding manifest"
        )
    variants = {
        _text(
            variant.get("variant_id"), "Selected source-reference variant ID"
        ): variant
        for variant in _binding_variants(base_binding)
    }
    missing = sorted(set(requested) - set(variants))
    if missing:
        raise SourceReferenceReviewError(
            "Source-reference retirement variants are not selected: "
            + ", ".join(missing)
        )
    voices_by_character = {
        normalize_character_name(voice.character): voice for voice in base_voices
    }
    retired_records = list(
        retired_source_reference_variants_from_manifest(base_document)
    )
    retired_ids = {
        _text(record.get("variant_id"), "Retired source-reference variant ID")
        for record in retired_records
    }
    if retired_ids & set(requested):
        raise SourceReferenceReviewError("Source-reference variant is already retired")
    removed_queue_ids = _retirement_records(
        requested,
        variants,
        voices_by_character,
        base_binding_manifest,
        base_overrides,
        retired_records,
        reason,
    )
    remaining_variants = [
        variant
        for variant in _binding_variants(base_binding)
        if _text(variant.get("variant_id"), "Selected source-reference variant ID")
        not in requested
    ]
    if not remaining_variants:
        raise SourceReferenceReviewError(
            "Source-reference retirement cannot remove every selected variant"
        )
    overrides = {
        queue_id: character
        for queue_id, character in base_overrides.items()
        if queue_id not in removed_queue_ids
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    snapshots: list[tuple[Path, str]] = []
    with staged_directory(
        output.parent, prefix=f".{output.name}.retirement-"
    ) as staging:
        voices = _copy_retirement_voices(
            staging, base_binding_manifest, base_voices, snapshots
        )
        binding = {
            "schema": SOURCE_REFERENCE_BINDINGS_SCHEMA,
            "schema_version": SOURCE_REFERENCE_BINDINGS_RETIREMENT_VERSION,
            "predecessor_manifest_sha256": hashlib.sha256(base_payload).hexdigest(),
            "sources": base_binding["sources"],
            "selected_variants": remaining_variants,
            "retired_variants": sorted(
                retired_records,
                key=lambda record: _text(
                    record.get("variant_id"), "Retired variant ID"
                ),
            ),
            "queue_voice_overrides": dict(sorted(overrides.items())),
            "queue_voice_overrides_sha256": queue_voice_overrides_sha256(overrides),
        }
        manifest = {
            **base_document,
            "voices": voices,
            SOURCE_REFERENCE_BINDINGS_FIELD: binding,
        }
        manifest_path = staging / "voice-manifest.json"
        write_voice_manifest(manifest_path, manifest)
        validated_document, validated_voices = load_voice_manifest(
            manifest_path, allow_legacy=False
        )
        parsed = queue_voice_overrides_from_manifest(
            validated_document, voices=validated_voices
        )
        if parsed != overrides:
            raise SourceReferenceReviewError(
                "Retired source-reference queue bindings changed during publication"
            )
        if read_regular_bytes(base_binding_manifest) != base_payload:
            raise SourceReferenceReviewError(
                "Base source-reference manifest changed during retirement"
            )
        for source, digest in snapshots:
            _assert_source_unchanged(
                source, digest, f"retired binding reference {source.name}"
            )
        rename_directory_no_replace(staging, output)
        return SourceReferenceBindingsResult(
            output, len(remaining_variants), len(overrides)
        )


def _combined_binding_ledgers(
    *bindings: JsonObject,
) -> tuple[list[JsonObject], list[JsonObject]]:
    sources: list[JsonObject] = []
    selected_variants: list[JsonObject] = []
    seen_sources: dict[str, str] = {}
    seen_variants: set[str] = set()
    for binding in bindings:
        binding_sources = _binding_sources(binding)
        for source in binding_sources:
            plan_sha256 = _sha256(
                source.get("source_reference_plan_sha256"),
                "successor source-reference plan SHA-256",
            )
            review_sha256 = _sha256(
                source.get("source_reference_quality_review_sha256"),
                "successor source-reference quality-review SHA-256",
            )
            previous = seen_sources.get(plan_sha256)
            if previous is not None and previous != review_sha256:
                raise SourceReferenceReviewError(
                    "One source-reference plan has conflicting quality reviews"
                )
            if previous is None:
                seen_sources[plan_sha256] = review_sha256
                sources.append(
                    {
                        "source_reference_plan_sha256": plan_sha256,
                        "source_reference_quality_review_sha256": review_sha256,
                    }
                )
        if not binding_sources:
            raise SourceReferenceReviewError(
                "Successor source-reference sources are empty"
            )
        default_plan = _sha256(
            binding_sources[0].get("source_reference_plan_sha256"),
            "successor source-reference plan SHA-256",
        )
        for variant in _binding_variants(binding):
            variant_id = _text(
                variant.get("variant_id"), "successor selected variant ID"
            )
            if variant_id in seen_variants:
                raise SourceReferenceReviewError(
                    f"Successor source-reference variant is duplicated: {variant_id}"
                )
            seen_variants.add(variant_id)
            selected_variants.append(
                {
                    **variant,
                    "source_reference_plan_sha256": variant.get(
                        "source_reference_plan_sha256", default_plan
                    ),
                }
            )
    return sources, selected_variants


def _binding_sources(binding: Mapping[str, object]) -> list[JsonObject]:
    version = binding.get("schema_version")
    if version == SOURCE_REFERENCE_BINDINGS_VERSION:
        return [
            {
                "source_reference_plan_sha256": binding.get(
                    "source_reference_plan_sha256"
                ),
                "source_reference_quality_review_sha256": binding.get(
                    "source_reference_quality_review_sha256"
                ),
            }
        ]
    if version not in {
        SOURCE_REFERENCE_BINDINGS_MULTI_VERSION,
        SOURCE_REFERENCE_BINDINGS_RETIREMENT_VERSION,
    }:
        raise SourceReferenceReviewError(
            "Successor source-reference binding schema is unsupported"
        )
    sources = binding.get("sources")
    if not isinstance(sources, list) or any(
        not isinstance(source, dict) for source in sources
    ):
        raise SourceReferenceReviewError(
            "Successor source-reference sources are invalid"
        )
    return sources


def _stage_evaluation_variant(
    staging: Path,
    plan_directory: Path,
    cluster: JsonObject,
    reference: JsonObject,
    reference_index: int,
) -> tuple[JsonObject, JsonObject, list[JsonObject], tuple[Path, str]]:
    cluster_id = _text(cluster.get("cluster_id"), "Plan cluster ID")
    character = _text(cluster.get("character"), "Plan cluster character")
    variant_id = f"{cluster_id}-anchor-{reference_index}"
    evaluation_character = f"Source reference {character} {variant_id}"
    source = _contained_file(
        plan_directory, _text(reference.get("path"), "Plan reference path")
    )
    media_id = reference.get("media_id")
    if isinstance(media_id, bool) or not isinstance(media_id, int):
        raise SourceReferenceReviewError("Plan reference media ID is invalid")
    reference_sha256 = _sha256(reference.get("sha256"), "Plan reference hash")
    relative = Path("references") / variant_id / f"source-{media_id}.wav"
    destination = staging / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = read_regular_bytes(source)
    if hashlib.sha256(payload).hexdigest() != reference_sha256:
        raise SourceReferenceReviewError(
            f"Source-reference plan changed during evaluation: {reference['path']}"
        )
    destination.write_bytes(payload)
    source_transcripts = reference.get("source_transcripts")
    if not isinstance(source_transcripts, list) or any(
        not isinstance(text, str) or not text.strip() for text in source_transcripts
    ):
        raise SourceReferenceReviewError(
            f"Source-reference anchor transcripts are invalid: {variant_id}"
        )
    evaluation_texts: list[tuple[str, str]] = []
    if source_transcripts:
        evaluation_texts.append(("source-match", source_transcripts[0]))
    evaluation_texts.extend(
        (f"fixed-{index}", text)
        for index, text in enumerate(FIXED_EVALUATION_CORPUS, start=1)
    )
    queue_ids: dict[str, str] = {}
    items: list[JsonObject] = []
    for evaluation_kind, text in evaluation_texts:
        text_hash = hashlib.sha256(text.encode()).hexdigest()
        line_id = f"source-reference:{variant_id}:{evaluation_kind}"
        queue_id = expected_voice_generation_queue_id(line_id, text_hash)
        queue_ids[evaluation_kind] = queue_id
        items.append(
            {
                "record_type": "generation_item",
                "queue_id": queue_id,
                "line_id": line_id,
                "text": text,
                "text_sha256": text_hash,
                "speaker": character,
                "voice_character": evaluation_character,
                "source_audio_status": "absent",
                "source_audio_reason": "source_reference_evaluation",
                "source_kind": "authoring_evaluation",
                "action": "generate",
                "state": "pending",
                "reference_cluster_id": cluster_id,
                "reference_candidate_key": _text(
                    reference.get("candidate_key"), "Plan reference candidate key"
                ),
                "evaluation_kind": evaluation_kind,
            }
        )
    variant: JsonObject = {
        "variant_id": variant_id,
        "character": character,
        "portrait": cluster["portrait"],
        "source_bank": _text(cluster.get("source_bank"), "Plan cluster source bank"),
        "media_id": media_id,
        "source_audio": relative.as_posix(),
        "source_audio_sha256": reference_sha256,
        "fixed_queue_ids": [
            queue_ids[f"fixed-{index}"]
            for index in range(1, len(FIXED_EVALUATION_CORPUS) + 1)
        ],
        "affected_queue_item_count": len(_plan_queue_items(cluster)),
        "manual_blind_review_required": True,
    }
    if "source-match" in queue_ids:
        variant["source_match_queue_id"] = queue_ids["source-match"]
    voice: JsonObject = {
        "character": evaluation_character,
        "speaker": f"source-reference:{variant_id}",
        "references": [relative.as_posix()],
    }
    return voice, variant, items, (source, reference_sha256)


@publication_errors(SourceReferenceReviewError)
def publish_source_reference_evaluation(
    plan_directory: str | Path, output: str | Path
) -> SourceReferenceEvaluationResult:
    """Publish self-contained fixed-corpus inputs for every accepted anchor."""
    plan_directory = Path(plan_directory).expanduser().resolve()
    plan_payload, plan = _load_source_reference_plan_snapshot(plan_directory)
    plan_path = plan_directory / "plan.json"
    plan_sha256 = hashlib.sha256(plan_payload).hexdigest()
    output = no_replace_destination(output)
    if output.exists() or output.is_symlink():
        raise SourceReferenceReviewError(
            f"Source-reference evaluation output exists: {output}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with staged_directory(output.parent, prefix=f".{output.name}.staging-") as staging:
        voices: list[JsonObject] = []
        items: list[JsonObject] = []
        variants: list[JsonObject] = []
        source_snapshots: list[tuple[Path, str]] = []
        clusters = sorted(
            _plan_clusters(plan),
            key=lambda cluster: (
                -len(_plan_queue_items(cluster)),
                _text(cluster.get("cluster_id"), "Plan cluster ID"),
            ),
        )
        for cluster in clusters:
            for reference_index, reference in enumerate(
                _plan_references(cluster), start=1
            ):
                voice, variant, variant_items, snapshot = _stage_evaluation_variant(
                    staging,
                    plan_directory,
                    cluster,
                    reference,
                    reference_index,
                )
                voices.append(voice)
                variants.append(variant)
                items.extend(variant_items)
                source_snapshots.append(snapshot)
        manifest_path = staging / "voice-manifest.json"
        write_voice_manifest(
            manifest_path,
            {
                "version": 2,
                "game": "Source reference evaluation",
                "language": "en",
                "voices": voices,
                "vntts.authoring.source_reference_plan_sha256": plan_sha256,
            },
        )
        queue_path = staging / "queue.jsonl"
        write_voice_generation_queue(
            queue_path,
            {
                "game": "Source reference evaluation",
                "language": "en",
                "source_reference_plan_sha256": plan_sha256,
                "variant_count": len(variants),
            },
            items,
        )
        try:
            _, queue_sha256 = load_stable_generation_queue(queue_path)
        except BulkGenerationError as error:
            raise SourceReferenceReviewError(str(error)) from error
        comparison = {
            "schema": REFERENCE_EVALUATION_SCHEMA,
            "schema_version": REFERENCE_EVALUATION_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_reference_plan": str(plan_directory),
            "source_reference_plan_sha256": plan_sha256,
            "voice_manifest": manifest_path.name,
            "voice_manifest_sha256": _file_sha256(manifest_path),
            "queue": queue_path.name,
            "queue_sha256": queue_sha256,
            "variants": variants,
            "review_policy": (
                "Source-match trials compare original and generated audio blindly. "
                "Fixed-corpus trials compare accepted anchors under identical text. "
                "No result authorizes bulk generation until manually approved."
            ),
        }
        atomic_write_json(staging / "comparison.json", comparison)
        load_voice_manifest(manifest_path)
        if _file_sha256(plan_path) != plan_sha256:
            raise SourceReferenceReviewError(
                "Source-reference plan changed during evaluation publication"
            )
        for source, expected_sha256 in source_snapshots:
            _assert_source_unchanged(
                source,
                expected_sha256,
                f"source-reference plan artifact {source.name}",
            )
        for variant in variants:
            source = staging / _text(variant.get("source_audio"), "Evaluation source")
            if _file_sha256(source) != _sha256(
                variant.get("source_audio_sha256"), "Evaluation source hash"
            ):
                raise SourceReferenceReviewError(
                    f"Evaluation reference changed before publication: {source}"
                )
        rename_directory_no_replace(staging, output)
        return SourceReferenceEvaluationResult(output, len(variants), len(items))


def _load_evaluation_generation(
    evaluation_directory: Path, state_path: str | Path
) -> tuple[
    Path,
    bytes,
    JsonObject,
    Path,
    str,
    Path,
    str,
    VoiceGenerationQueue,
    tuple[VoiceManifestEntry, ...],
    JsonDocument,
    str,
]:
    comparison_path, comparison_payload, comparison = _read_json(
        evaluation_directory / "comparison.json", "source-reference evaluation"
    )
    if comparison.get(
        "schema"
    ) != REFERENCE_EVALUATION_SCHEMA or not has_schema_version(
        comparison, REFERENCE_EVALUATION_VERSION
    ):
        raise SourceReferenceReviewError(
            "Unsupported source-reference evaluation schema"
        )
    queue_path = _contained_file(
        evaluation_directory,
        _text(comparison.get("queue"), "Evaluation queue path"),
    )
    manifest_path = _contained_file(
        evaluation_directory,
        _text(comparison.get("voice_manifest"), "Evaluation manifest path"),
    )
    queue_sha256 = _sha256(comparison.get("queue_sha256"), "Evaluation queue hash")
    manifest_sha256 = _sha256(
        comparison.get("voice_manifest_sha256"), "Evaluation manifest hash"
    )
    queue_payload = read_regular_bytes(queue_path)
    if hashlib.sha256(queue_payload).hexdigest() != queue_sha256:
        raise SourceReferenceReviewError("Evaluation queue changed")
    if _file_sha256(manifest_path) != manifest_sha256:
        raise SourceReferenceReviewError("Evaluation voice manifest changed")
    try:
        queue = VoiceGenerationQueue.from_bytes(queue_path, queue_payload)
        _manifest, voices = load_voice_manifest(manifest_path, allow_legacy=False)
        state_path = Path(state_path).expanduser().resolve()
        state_payload = read_generation_state_payload(state_path)
        state_document = decode_generation_state_snapshot(state_payload)
        state = load_generation_state_from_snapshot(
            state_path, queue, queue_sha256, state_document=state_document
        )
    except (
        BulkGenerationError,
        VoiceGenerationQueueError,
        VoiceManifestError,
    ) as error:
        raise SourceReferenceReviewError(str(error)) from error
    return (
        comparison_path,
        comparison_payload,
        comparison,
        queue_path,
        queue_sha256,
        manifest_path,
        manifest_sha256,
        queue,
        voices,
        state,
        hashlib.sha256(state_payload).hexdigest(),
    )


def _variant_evaluation_queue_ids(
    variant: Mapping[str, object], variant_id: str
) -> list[tuple[str, str]]:
    queue_ids: list[tuple[str, str]] = []
    source_match_queue_id = variant.get("source_match_queue_id")
    if source_match_queue_id is not None:
        queue_ids.append(
            (
                "source-match",
                _text(
                    source_match_queue_id,
                    f"variant {variant_id} source-match queue ID",
                ),
            )
        )
    fixed_queue_ids = variant.get("fixed_queue_ids")
    if not isinstance(fixed_queue_ids, list):
        raise SourceReferenceReviewError(
            f"Variant {variant_id} fixed queue IDs must be a list"
        )
    queue_ids.extend(
        (
            f"fixed-{index}",
            _text(value, f"variant {variant_id} fixed queue ID"),
        )
        for index, value in enumerate(fixed_queue_ids, start=1)
    )
    if len(queue_ids) != len({queue_id for _kind, queue_id in queue_ids}):
        raise SourceReferenceReviewError(
            f"Variant {variant_id} evaluation queue IDs are duplicated"
        )
    return queue_ids


def _validate_listening_variant(
    evaluation_directory: Path,
    variant: object,
    variant_index: int,
    voices_by_character: Mapping[str, VoiceManifestEntry],
    checked_audio: SourceSnapshots,
) -> tuple[str, str, str, str, Path, str, list[tuple[str, str]]]:
    if not isinstance(variant, dict):
        raise SourceReferenceReviewError(
            f"Evaluation variant {variant_index} must be an object"
        )
    variant_id = _text(
        variant.get("variant_id"), f"evaluation variant {variant_index} ID"
    )
    source_relative = _text(variant.get("source_audio"), f"variant {variant_id} source")
    source = _contained_file(evaluation_directory, source_relative)
    source_sha256 = _sha256(
        variant.get("source_audio_sha256"), f"variant {variant_id} source hash"
    )
    if _file_sha256(source) != source_sha256:
        raise SourceReferenceReviewError(
            f"Evaluation source audio changed: {variant_id}"
        )
    checked_audio.append((source, source_sha256))
    character = _text(
        variant.get("character"), f"evaluation variant {variant_id} character"
    )
    evaluation_character = f"Source reference {character} {variant_id}"
    voice = voices_by_character.get(evaluation_character)
    if voice is None or voice.references != (source_relative,):
        raise SourceReferenceReviewError(
            f"Evaluation variant voice binding changed: {variant_id}"
        )
    cluster_id, separator, anchor = variant_id.rpartition("-anchor-")
    if not separator or not cluster_id or not anchor.isdigit():
        raise SourceReferenceReviewError(
            f"Evaluation variant ID is invalid: {variant_id}"
        )
    return (
        variant_id,
        character,
        evaluation_character,
        cluster_id,
        source,
        source_sha256,
        _variant_evaluation_queue_ids(variant, variant_id),
    )


def _collect_generated_variant_samples(
    variant_id: str,
    character: str,
    evaluation_character: str,
    cluster_id: str,
    source: Path,
    source_sha256: str,
    queue_ids: Iterable[tuple[str, str]],
    queue_by_id: Mapping[str, VoiceGenerationQueueItem],
    state: JsonDocument,
    state_path: Path,
    checked_audio: SourceSnapshots,
) -> tuple[list[JsonObject], list[JsonObject], str | None, str | None]:
    samples: list[JsonObject] = []
    originals: list[JsonObject] = []
    report_provider: str | None = None
    report_model: str | None = None
    state_items = state.get("items")
    if not isinstance(state_items, dict):
        raise SourceReferenceReviewError("Generation state items are invalid")
    for expected_kind, queue_id in queue_ids:
        item = queue_by_id.get(queue_id)
        if item is None:
            raise SourceReferenceReviewError(
                f"Variant {variant_id} queue ID is missing: {queue_id}"
            )
        if (
            item.speaker != character
            or item.voice_character != evaluation_character
            or item.document.get("reference_cluster_id") != cluster_id
            or item.document.get("evaluation_kind") != expected_kind
        ):
            raise SourceReferenceReviewError(
                f"Variant {variant_id} queue binding changed: {queue_id}"
            )
        result = state_items.get(queue_id)
        if not isinstance(result, dict) or result.get("status") not in {
            "generated",
            "approved",
        }:
            continue
        relative_audio = _text(result.get("path"), f"generated result {queue_id} path")
        audio = _contained_file(state_path.parent, relative_audio)
        audio_sha256 = _sha256(
            result.get("file_sha256"), f"generated result {queue_id} hash"
        )
        if _file_sha256(audio) != audio_sha256:
            raise SourceReferenceReviewError(
                f"Generated evaluation audio changed: {queue_id}"
            )
        checked_audio.append((audio, audio_sha256))
        sample_id = (
            f"source-match:{variant_id}"
            if expected_kind == "source-match"
            else expected_kind
        )
        sample = {
            "id": sample_id,
            "line_id": item.line_id,
            "character": character,
            "text": item.text,
            "text_sha256": item.text_sha256,
            "audio": str(audio),
            "audio_sha256": audio_sha256,
            "variant_id": variant_id,
            "evaluation_kind": item.document.get("evaluation_kind"),
        }
        samples.append(sample)
        provider = _text(
            result.get("provider"), f"generated result {queue_id} provider"
        )
        model = _text(result.get("model"), f"generated result {queue_id} model")
        if report_provider is None:
            report_provider = provider
            report_model = model
        elif (report_provider, report_model) != (provider, model):
            raise SourceReferenceReviewError(
                f"Variant {variant_id} mixes generation backends or models"
            )
        if expected_kind == "source-match":
            originals.append(
                {**sample, "audio": str(source), "audio_sha256": source_sha256}
            )
    return samples, originals, report_provider, report_model


def _collect_listening_variants(
    evaluation_directory: Path,
    comparison: JsonObject,
    voices: Iterable[VoiceManifestEntry],
    queue: VoiceGenerationQueue,
    state: JsonDocument,
    state_path: Path,
) -> tuple[list[JsonObject], list[JsonObject], list[tuple[Path, str]]]:
    queue_by_id = {item.queue_id: item for item in queue.items}
    voices_by_character = {voice.character: voice for voice in voices}
    variants = comparison.get("variants")
    if not isinstance(variants, list) or not variants:
        raise SourceReferenceReviewError("Evaluation variants must be a non-empty list")
    originals: list[JsonObject] = []
    generated_reports: list[JsonObject] = []
    checked_audio: list[tuple[Path, str]] = []
    seen_variants: set[str] = set()
    for variant_index, variant in enumerate(variants):
        if not isinstance(variant, dict):
            raise SourceReferenceReviewError(
                f"Evaluation variant {variant_index} must be an object"
            )
        variant_id = _text(
            variant.get("variant_id"), f"evaluation variant {variant_index} ID"
        )
        if variant_id in seen_variants:
            raise SourceReferenceReviewError(
                f"Duplicate evaluation variant: {variant_id}"
            )
        seen_variants.add(variant_id)
        (
            _validated_id,
            character,
            evaluation_character,
            cluster_id,
            source,
            source_sha256,
            queue_ids,
        ) = _validate_listening_variant(
            evaluation_directory,
            variant,
            variant_index,
            voices_by_character,
            checked_audio,
        )
        samples, variant_originals, provider, model = (
            _collect_generated_variant_samples(
                variant_id,
                character,
                evaluation_character,
                cluster_id,
                source,
                source_sha256,
                queue_ids,
                queue_by_id,
                state,
                state_path,
                checked_audio,
            )
        )
        originals.extend(variant_originals)
        if samples:
            generated_reports.append(
                {
                    "variant_id": variant_id,
                    "samples": samples,
                    "provider": provider,
                    "model": model,
                    "affected_queue_item_count": variant.get(
                        "affected_queue_item_count"
                    ),
                }
            )
    return originals, generated_reports, checked_audio


@publication_errors(SourceReferenceReviewError)
def publish_source_reference_listening_reports(
    evaluation_directory: str | Path, state_path: str | Path, output: str | Path
) -> SourceReferenceListeningReportsResult:
    """Publish strict reports for blind original/generated and variant review."""
    evaluation_directory = Path(evaluation_directory).expanduser().resolve()
    (
        comparison_path,
        comparison_payload,
        comparison,
        queue_path,
        queue_sha256,
        manifest_path,
        manifest_sha256,
        queue,
        voices,
        state,
        state_sha256,
    ) = _load_evaluation_generation(evaluation_directory, state_path)
    comparison_sha256 = hashlib.sha256(comparison_payload).hexdigest()
    state_path = Path(state_path).expanduser().resolve()
    output = no_replace_destination(output)
    if output.exists() or output.is_symlink():
        raise SourceReferenceReviewError(
            f"Source-reference listening reports output exists: {output}"
        )

    originals, generated_reports, checked_audio = _collect_listening_variants(
        evaluation_directory, comparison, voices, queue, state, state_path
    )
    if not originals:
        raise SourceReferenceReviewError(
            "No successful source-match result is available for blind review; "
            "use the fixed-corpus source-reference quality review for unrouted media"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with staged_directory(output.parent, prefix=f".{output.name}.staging-") as staging:
        reports = []
        original_report = staging / "original-source.json"
        atomic_write_json(
            original_report,
            _model_report(
                "original-source",
                "original-game-audio",
                "checksum-bound accepted source WAV",
                originals,
                comparison_path=comparison_path,
                comparison_sha256=comparison_sha256,
                state_path=state_path,
                state_sha256=state_sha256,
            ),
        )
        reports.append(original_report)
        for index, report in enumerate(generated_reports, start=1):
            path = staging / f"generated-{index:02d}.json"
            atomic_write_json(
                path,
                _model_report(
                    f"generated:{report['variant_id']}",
                    _text(report.get("provider"), "Generated report provider"),
                    _text(report.get("model"), "Generated report model"),
                    _report_samples(report),
                    comparison_path=comparison_path,
                    comparison_sha256=comparison_sha256,
                    state_path=state_path,
                    state_sha256=state_sha256,
                    affected_queue_item_count=report["affected_queue_item_count"],
                ),
            )
            reports.append(path)
        validation = staging / ".validation-session"
        try:
            session_path = create_listening_session_from_reports(
                reports, validation, seed=0
            )
        except ModelListeningError as error:
            raise SourceReferenceReviewError(str(error)) from error
        blind_trials = _nonnegative_int(
            load_listening_session(session_path).get("trial_count"),
            "Listening trial count",
        )
        shutil.rmtree(validation)
        if _file_sha256(queue_path) != queue_sha256:
            raise SourceReferenceReviewError(
                "Evaluation queue changed during report publication"
            )
        if _file_sha256(comparison_path) != comparison_sha256:
            raise SourceReferenceReviewError(
                "Evaluation comparison changed during report publication"
            )
        if _file_sha256(manifest_path) != manifest_sha256:
            raise SourceReferenceReviewError(
                "Evaluation voice manifest changed during report publication"
            )
        if _file_sha256(state_path) != state_sha256:
            raise SourceReferenceReviewError(
                "Evaluation generation state changed during report publication"
            )
        for audio, expected_sha256 in checked_audio:
            _assert_source_unchanged(
                audio, expected_sha256, f"evaluation audio {audio.name}"
            )
        rename_directory_no_replace(staging, output)
        return SourceReferenceListeningReportsResult(
            output,
            len(reports),
            sum(len(_report_samples(report)) for report in generated_reports)
            + len(originals),
            blind_trials,
        )


def _model_report(
    model_id: str,
    backend: str,
    model: str,
    samples: list[JsonObject],
    *,
    comparison_path: Path,
    comparison_sha256: str,
    state_path: Path,
    state_sha256: str,
    affected_queue_item_count: object = None,
) -> JsonObject:
    return {
        "schema": "vntts.voice-model-report",
        "schema_version": 1,
        "model_id": model_id,
        "provider": backend,
        "backend": backend,
        "model": model,
        "samples": samples,
        "source_reference_evaluation": str(comparison_path),
        "source_reference_evaluation_sha256": comparison_sha256,
        "generation_state": str(state_path),
        "generation_state_sha256": state_sha256,
        "affected_queue_item_count": affected_queue_item_count,
    }


def _report_samples(report: Mapping[str, object]) -> list[JsonObject]:
    samples = report.get("samples")
    if not isinstance(samples, list) or any(
        not isinstance(sample, dict) for sample in samples
    ):
        raise SourceReferenceReviewError("Generated report samples are invalid")
    return samples


def _nonnegative_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SourceReferenceReviewError(f"{label} is invalid")
    return value


def _load_candidates(report_path: Path, report: JsonObject) -> CandidateMap:
    values = report.get("candidates")
    if not isinstance(values, list) or not values:
        raise SourceReferenceReviewError("Candidate report contains no candidates")
    root = report_path.parent.resolve()
    report_version = report.get("schema_version")
    if not isinstance(report_version, int):
        raise SourceReferenceReviewError("Candidate report version is invalid")
    candidates: CandidateMap = {}
    for index, value in enumerate(values):
        candidate = _load_candidate(root, report_version, value, index)
        candidate_key = _text(candidate.get("candidate_key"), "Candidate key")
        if candidate_key in candidates:
            raise SourceReferenceReviewError(
                f"Duplicate candidate identity: {candidate_key}"
            )
        candidates[candidate_key] = candidate
    return candidates


def _load_candidate(
    root: Path, report_version: int, value: object, index: int
) -> JsonObject:
    if not isinstance(value, dict):
        raise SourceReferenceReviewError(f"Candidate {index} must be an object")
    character = _text(value.get("character"), f"candidate {index} character")
    portrait = value.get("portrait")
    if portrait is not None and (not isinstance(portrait, str) or not portrait.strip()):
        raise SourceReferenceReviewError(f"Candidate {index} portrait is invalid")
    bank = _text(value.get("source_bank"), f"candidate {index} bank")
    media_id = value.get("media_id")
    if isinstance(media_id, bool) or not isinstance(media_id, int) or media_id < 0:
        raise SourceReferenceReviewError(f"Candidate {index} media ID is invalid")
    candidate_origin = value.get("candidate_origin", SOURCE_ORIGIN_STORY_LINE)
    if candidate_origin not in {SOURCE_ORIGIN_STORY_LINE, SOURCE_ORIGIN_EXACT_BANK}:
        raise SourceReferenceReviewError(f"Candidate {index} origin is invalid")
    source_event_ids = value.get("source_event_ids", [])
    if not isinstance(source_event_ids, list) or any(
        isinstance(event_id, bool) or not isinstance(event_id, int) or event_id < 0
        for event_id in source_event_ids
    ):
        raise SourceReferenceReviewError(
            f"Candidate {index} source event IDs are invalid"
        )
    if report_version >= 2 and not source_event_ids:
        raise SourceReferenceReviewError(
            f"Candidate {index} has no exact source event IDs"
        )
    relative = _text(value.get("reference"), f"candidate {index} reference")
    reference_path = _contained_file(root, relative)
    payload = read_regular_bytes(reference_path)
    reference_sha256 = _sha256(
        value.get("reference_sha256"), f"candidate {index} reference hash"
    )
    if hashlib.sha256(payload).hexdigest() != reference_sha256:
        raise SourceReferenceReviewError(
            f"Candidate {index} reference checksum changed"
        )
    try:
        candidate_key = _candidate_key(
            character, portrait, bank, media_id, reference_sha256
        )
        evidence_sha256 = canonical_document_sha256(value, allow_nan=True)
    except ValueError as error:
        raise SourceReferenceReviewError(
            f"Candidate {index} evidence is invalid"
        ) from error
    return {
        "candidate_key": candidate_key,
        "evidence_sha256": evidence_sha256,
        "character": character,
        "portrait": portrait,
        "source_bank": bank,
        "media_id": media_id,
        "candidate_origin": candidate_origin,
        "source_event_ids": tuple(source_event_ids),
        "reference_relative": relative,
        "reference_path": reference_path,
        "reference_payload": payload,
        "reference_sha256": reference_sha256,
        "transcripts": _candidate_transcripts(
            value,
            index,
            allow_empty=candidate_origin == SOURCE_ORIGIN_EXACT_BANK,
        ),
    }


def _load_decisions(
    review: JsonObject, candidates: CandidateMap
) -> tuple[dict[str, JsonObject], list[JsonObject]]:
    values = review.get("decisions")
    if not isinstance(values, list):
        raise SourceReferenceReviewError("Candidate review decisions must be a list")
    decisions: dict[str, JsonObject] = {}
    invalidated: list[JsonObject] = []
    version = review["schema_version"]
    for index, value in enumerate(values):
        _record_review_decision(
            value, index, version, candidates, decisions, invalidated
        )
    archived = review.get("invalidated_decisions", []) if version == 2 else []
    if not isinstance(archived, list) or any(
        not isinstance(value, dict) for value in archived
    ):
        raise SourceReferenceReviewError("Review invalidated_decisions must be a list")
    invalidated.extend(archived)
    return decisions, invalidated


def _record_review_decision(
    value: object,
    index: int,
    version: object,
    candidates: CandidateMap,
    decisions: dict[str, JsonObject],
    invalidated: list[JsonObject],
) -> None:
    if not isinstance(value, dict):
        raise SourceReferenceReviewError(f"Review decision {index} must be an object")
    key = _text(value.get("candidate_key"), f"decision {index} key")
    if key in decisions:
        raise SourceReferenceReviewError(f"Review decision {index} is duplicated")
    if value.get("decision") not in REFERENCE_DECISIONS:
        raise SourceReferenceReviewError(f"Review decision {index} value is invalid")
    candidate = candidates.get(key)
    if candidate is None:
        if version == 1:
            raise SourceReferenceReviewError(
                f"Review decision {index} candidate is absent"
            )
        invalidated.append(value)
        return
    if (
        _sha256(value.get("reference_sha256"), f"decision {index} reference hash")
        != candidate["reference_sha256"]
    ):
        raise SourceReferenceReviewError(f"Review decision {index} reference changed")
    if (
        version == 2
        and _sha256(
            value.get("candidate_evidence_sha256"), f"decision {index} evidence hash"
        )
        != candidate["evidence_sha256"]
    ):
        invalidated.append(value)
        return
    decisions[key] = value


def _queue_items_by_character(story: StoryIndexDocument) -> QueueItemsByCharacter:
    values: QueueItemsByCharacter = {}
    completion_contract = story.metadata.get("source_audio_completion")
    authoritative_source_lines = validated_source_audio_coverage(story.path, story)
    for record in story.records:
        record_portrait = record.producer_fields.get("portrait")
        if not record.speakable or has_authoritative_source_audio(
            record, completion_contract, authoritative_source_lines
        ):
            continue
        key = (normalize_character_name(record.voice_character), record_portrait)
        values.setdefault(key, []).append(
            {
                "queue_id": expected_voice_generation_queue_id(
                    record.line_id, record.text_sha256
                ),
                "line_id": record.line_id,
                "text_sha256": record.text_sha256,
                "collection_id": record.collection_id,
                "speaker": record.speaker,
                "voice_character": record.voice_character,
                "portrait": record_portrait,
            }
        )
    return values


def _candidate_key(
    character: str,
    portrait: str | None,
    bank: str,
    media_id: int,
    reference_sha256: str,
) -> str:
    return canonical_document_sha256(
        [character, portrait, bank, media_id, reference_sha256], allow_nan=True
    )


def _candidate_transcripts(
    value: Mapping[str, object], index: int, *, allow_empty: bool = False
) -> tuple[str, ...]:
    source_lines = value.get("source_lines")
    if not isinstance(source_lines, list) or (not source_lines and not allow_empty):
        raise SourceReferenceReviewError(f"Candidate {index} source lines are missing")
    if allow_empty and source_lines:
        raise SourceReferenceReviewError(
            f"Candidate {index} unrouted media must not invent source lines"
        )
    transcripts: list[str] = []
    for line_index, line in enumerate(source_lines):
        if not isinstance(line, dict):
            raise SourceReferenceReviewError(
                f"Candidate {index} source line {line_index} is invalid"
            )
        transcripts.append(
            _text(line.get("text"), f"candidate {index} source transcript")
        )
    return tuple(transcripts)


def _cluster_id(character: str, portrait: str | None, bank: str) -> str:
    return (
        "cluster-"
        + canonical_document_sha256([character, portrait, bank], allow_nan=True)[:24]
    )


def _read_json(path: str | Path, label: str) -> tuple[Path, bytes, JsonObject]:
    path = Path(path).expanduser().resolve()
    try:
        payload = read_regular_bytes(path)
        document = decode_json(payload.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise SourceReferenceReviewError(
            f"Unable to read {label} {path}: {error}"
        ) from error
    if not isinstance(document, dict):
        raise SourceReferenceReviewError(f"{label.title()} must be a JSON object")
    return path, payload, document


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SourceReferenceReviewError(f"{label} must be non-empty text")
    return value.strip()


def _sha256(value: object, label: str) -> str:
    value = _text(value, label)
    if not is_lowercase_sha256(value):
        raise SourceReferenceReviewError(f"{label} must be lowercase SHA-256")
    return value


def _contained_file(root: Path, relative: str) -> Path:
    relative = _text(relative, "Reference path")
    return Path(
        contained_regular_file(
            root, relative, "reference path", error_type=SourceReferenceReviewError
        )
    )


def _assert_source_unchanged(path: Path, expected_sha256: str, label: str) -> None:
    try:
        current = sha256_file(path)
    except OSError as error:
        raise SourceReferenceReviewError(
            f"Unable to recheck {label}: {error}"
        ) from error
    if current != expected_sha256:
        raise SourceReferenceReviewError(f"{label.title()} changed during import")
