"""Workspace creation and carry-forward lifecycle."""

from __future__ import annotations

import copy
import hashlib
import io
import re
from collections.abc import Iterable, Mapping, MutableSequence, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeAlias, TypeGuard, cast

from durable_file import atomic_write_json
from platformdirs import user_data_path
from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
    VoiceGenerationQueueError,
    VoiceGenerationQueueItem,
)
from vntts_artifacts.voice_manifest import VoiceManifestError

import vntts.authoring.legacy_import as legacy_import
from vntts.authoring.audio_event_composition import (
    AudioEventComposition,
    AudioEventCompositionError,
    load_audio_event_composition,
)
from vntts.authoring.audio_event_workspace import (
    AUDIO_EVENT_MODEL,
    AUDIO_EVENT_PROFILE,
    AUDIO_EVENT_PROVIDER,
    AUDIO_EVENT_VOICE,
    AUDIO_EVENT_WORKSPACE_SCHEMA,
    AUDIO_EVENT_WORKSPACE_VERSION,
    AudioEventWorkspaceError,
    composition_item_ledger,
    validate_audio_event_composition_workspace,
)
from vntts.authoring.audio_events import (
    FISH_AUDIO_EVENTS_TRANSFORM,
    audio_event_plan_for_record,
)
from vntts.authoring.bulk_generation import (
    NO_PROMPT_SHA256,
    BulkGenerationError,
    JsonDocument,
    fish_generation_text,
    generation_item_instruction,
    load_generation_state,
    normalize_short_trailing_ellipsis,
    sha256_control_path,
    snapshot_generation_control_files,
    validate_generation_output,
)
from vntts.authoring.bulk_generation import (
    inspect_generated_wav as inspect_generated_wav,
)
from vntts.authoring.failure_reference_binding_records import (
    FailureReferenceBinding,
    FailureReferenceBindingError,
    load_failure_reference_binding,
    load_failure_reference_binding_document,
)
from vntts.authoring.failure_repair import (
    BOUNDED_SEED_RETRY,
    INLINE_PAUSE_MARKER,
    MAX_BOUNDED_TOTAL_ATTEMPTS,
    OFFLINE_FALLBACK_BACKEND,
    SENTENCE_BOUNDARY_SEGMENTATION,
    FailureRepairPolicy,
    FailureRepairPolicyError,
)
from vntts.authoring.game_pack import FinalGamePackError
from vntts.authoring.generation_failures import (
    failure_repair_history,
    inline_pause_matches_failure,
    normalized_failure_record,
    sentence_repair_matches_failure,
)
from vntts.authoring.generation_lease import (
    GenerationLease,
    process_is_alive,
)
from vntts.authoring.generation_manifest import (
    approved_manifest_entries,
    inspect_generated_wav_with_samples,
)
from vntts.authoring.generation_state import (
    generation_state_sha256,
    generation_state_snapshot,
    load_generation_state_from_snapshot,
    read_generation_state_document,
    write_generation_state,
)
from vntts.authoring.missing_voice_policy import (
    MissingVoicePolicy,
    MissingVoicePolicyError,
    narrator_fallback_overrides,
)
from vntts.authoring.offline_fallback_authority import (
    OfflineFallbackAuthority,
    OfflineFallbackAuthorityError,
    load_offline_fallback_authorities,
)
from vntts.authoring.publication import (
    AtomicPublicationError,
    generation_publication_leases,
    publication_errors,
    staged_directory,
)
from vntts.authoring.publication import (
    rename_directory_no_replace as _rename_directory_no_replace,
)
from vntts.authoring.queue_extension import (
    QueueExtensionError,
    workspace_queue_extension,
)
from vntts.authoring.reference_selection import (
    ReferenceSelectionError,
    validate_reference_selection_provenance,
)
from vntts.authoring.source_reference_bindings import (
    SourceReferenceBindingError,
    queue_voice_overrides_from_manifest,
    queue_voice_overrides_sha256,
)
from vntts.authoring.speech_quality import (
    SPEECH_QUALITY_ANALYSIS_VERSION,
    measure_generated_speech_samples,
)
from vntts.authoring.speech_quality import (
    measure_generated_speech_bytes as measure_generated_speech_bytes,
)
from vntts.authoring.terminal_conflict_records import is_terminal_review_outcome
from vntts.authoring.workbench_contracts import (
    WORKSPACE_SCHEMA,
    WORKSPACE_VERSION,
    AuthoringWorkbenchError,
    WorkspaceCreationResult,
    _read_bound_bytes,
)
from vntts.authoring.workspace_authority import (
    GenerationState,
    WorkspaceDocument,
    _legacy_input_digest,
    _load_bound_workspace_queue,
    _load_json,
    _load_json_snapshot,
    _load_workspace,
    _load_workspace_snapshot,
    _require_sha256,
    _required_text,
    _safe_relative,
    _stable_workspace_state,
    _validate_import_history,
    _validate_workspace_carry_forward,
    _validate_workspace_failure_reference_binding,
    _validate_workspace_input_config,
    _validate_workspace_offline_fallback_state,
    _validate_workspace_outcome_merge,
    _within,
    _workspace_failure_repair_policy,
    _workspace_run_config_with_policy,
    _workspace_title,
)
from vntts.authoring.workspace_config import (
    selected_voice_manifest_path,
    workspace_audio_event_spoken_projection_queue_ids,
    workspace_config_fingerprint,
    workspace_id_for_config,
    workspace_missing_voice_policy,
    workspace_successor_config_fingerprint,
)
from vntts.authoring.workspace_foundation import (
    copy_workspace_tree_snapshot,
    read_regular_file,
)
from vntts.authoring.workspace_voice_runtime import (
    FailureReferenceRuntimeBinding,
    load_failure_reference_runtime_binding,
    load_workspace_queue_voice_overrides,
    load_workspace_voice_registry,
)
from vntts.document_identity import canonical_document_sha256, file_sha256, sha256_file
from vntts.json_types import is_json_object as _is_json_document
from vntts.path_safety import (
    contained_no_replace_destination,
    copy_regular_file,
    read_regular_bytes,
)
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
    load_voice_manifest,
    synthesis_character_for_line,
)

_terminal_review_outcome = is_terminal_review_outcome
_workspace_config_fingerprint = workspace_config_fingerprint
_IMPORT_ID_PATTERN = re.compile(r"legacy-[0-9a-f]{24}")

WorkspaceSnapshot: TypeAlias = tuple[Path, str]
SelectedSource: TypeAlias = tuple[Path, str, str]
ArtifactRecord: TypeAlias = JsonDocument
GenerationStateItems: TypeAlias = dict[str, JsonDocument]
GenerationControls: TypeAlias = dict[str, tuple[Path, str]]


def _json_document(value: object, label: str) -> JsonDocument:
    if not _is_json_document(value):
        raise AuthoringWorkbenchError(f"{label} must be a JSON object")
    return value


def _is_generation_state_items(value: object) -> TypeGuard[GenerationStateItems]:
    return _is_json_document(value) and all(
        _is_json_document(item) for item in value.values()
    )


def _state_items(state: GenerationState) -> GenerationStateItems:
    items = state.get("items")
    if not _is_generation_state_items(items):
        raise AuthoringWorkbenchError(
            "Generation state items must contain JSON objects"
        )
    return items


def default_workspaces_root() -> Path:
    return (
        Path(user_data_path("VisualNovelTextToSpeech", appauthor=False))
        / "authoring"
        / "workspaces"
    )


@dataclass(frozen=True)
class _ResumeSource:
    directory: Path
    manifest: JsonDocument
    import_path: Path
    import_sha256: str
    import_payload: bytes
    import_id: str
    source_fingerprint: str
    queue_artifact: ArtifactRecord
    state_artifact: ArtifactRecord
    copied: tuple[ArtifactRecord, ...]


def create_resume_workspace(
    import_directory: str | Path,
    workspaces_root: str | Path | None = None,
    *,
    story_index: str | Path | None = None,
    voice_manifest: str | Path | None = None,
    narrator_character: str | None = None,
    backend: str | None = None,
    model: str | None = None,
    generation_profile: str | None = None,
    missing_voice_policy: MissingVoicePolicy | Mapping[str, object] | None = None,
    failure_repair_policy: FailureRepairPolicy | Mapping[str, object] | None = None,
    carry_forward_from: str | Path | None = None,
    carry_forward_characters: Iterable[object] | None = None,
    offline_fallback_authorities: Iterable[str | Path] | None = None,
    generation_queue: str | Path | None = None,
    audio_event_spoken_projection_queue_ids: Iterable[object] | None = None,
) -> WorkspaceCreationResult:
    """Copy one immutable import into a separate mutable resume workspace."""
    source = _load_resume_source(import_directory)
    root = Path(workspaces_root or default_workspaces_root()).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with staged_directory(root, prefix=".resume-staging-") as staging:
        return _stage_resume_workspace(
            staging,
            root,
            source,
            story_index=story_index,
            voice_manifest=voice_manifest,
            narrator_character=narrator_character,
            backend=backend,
            model=model,
            generation_profile=generation_profile,
            missing_voice_policy=missing_voice_policy,
            failure_repair_policy=failure_repair_policy,
            carry_forward_from=carry_forward_from,
            carry_forward_characters=carry_forward_characters,
            offline_fallback_authorities=offline_fallback_authorities,
            generation_queue=generation_queue,
            audio_event_spoken_projection_queue_ids=(
                audio_event_spoken_projection_queue_ids
            ),
        )


def _load_resume_source(import_directory: str | Path) -> _ResumeSource:
    source = Path(import_directory).expanduser().resolve()
    import_path = source / "import.json"
    manifest, import_sha256, import_payload = _load_json_snapshot(
        import_path, "legacy import"
    )
    schema_version = manifest.get("schema_version")
    if (
        manifest.get("schema") != legacy_import.IMPORT_SCHEMA
        or type(schema_version) is not int
        or schema_version not in legacy_import.SUPPORTED_IMPORT_SCHEMA_VERSIONS
    ):
        raise AuthoringWorkbenchError("Only validated VNTTS legacy imports can resume")
    _validate_import_history(manifest)
    source_document = _json_document(manifest.get("source"), "Legacy import source")
    if source_document.get("kind") != ("reverse1999-extractor-pregeneration-job"):
        raise AuthoringWorkbenchError(
            "Resume workspaces require a job-backed legacy import"
        )
    import_id = _required_text(manifest.get("import_id"), "Legacy import ID")
    if not _IMPORT_ID_PATTERN.fullmatch(import_id) or source.name != import_id:
        raise AuthoringWorkbenchError(
            "Legacy import ID must be canonical and match its source directory"
        )
    source_fingerprint = _required_text(
        source_document.get("source_fingerprint"),
        "Legacy source fingerprint",
    )
    artifacts = _validated_import_inventory(source, manifest)
    queue_artifact = next(
        (item for item in artifacts if item["path"] == "queue.jsonl"), None
    )
    state_artifact = next(
        (
            item
            for item in artifacts
            if item["path"] == "generated-audio/generation-state.sqlite3"
        ),
        None,
    )
    if queue_artifact is None or state_artifact is None:
        raise AuthoringWorkbenchError(
            "Resume requires an imported queue and authoritative generation state"
        )
    copied = tuple(
        item
        for item in artifacts
        if (
            (path := item.get("path")) == "queue.jsonl"
            or (isinstance(path, str) and path.startswith("generated-audio/"))
        )
    )
    return _ResumeSource(
        source,
        manifest,
        import_path,
        import_sha256,
        import_payload,
        import_id,
        source_fingerprint,
        queue_artifact,
        state_artifact,
        copied,
    )


def _copy_resume_seed_inputs(staging: Path, source: _ResumeSource) -> None:
    import_snapshot = staging / "provenance" / "import.json"
    import_snapshot.parent.mkdir(parents=True)
    import_snapshot.write_bytes(source.import_payload)
    if sha256_file(import_snapshot) != source.import_sha256:
        raise AuthoringWorkbenchError("Unable to preserve exact import manifest")
    for item in source.copied:
        relative = _safe_relative(item["path"], "Imported artifact path")
        if relative == Path("generated-audio/manifest.json"):
            continue
        source_path = _within(source.directory, relative, "Imported artifact")
        target = staging / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copy_regular_file(source_path, target, preserve_metadata=True)
        if sha256_file(target) != item["sha256"]:
            raise AuthoringWorkbenchError(
                f"Imported artifact changed during workspace copy: {relative}"
            )


def _resume_queue_inputs(
    staging: Path, source: _ResumeSource, generation_queue: str | Path | None
) -> tuple[JsonDocument, JsonDocument | None, Path | None, VoiceGenerationQueue]:
    seed_state = _preserve_seed_generation_state(staging, source.state_artifact)
    queue_extension = None
    selected_queue_source = None
    if generation_queue is not None:
        selected_queue_source = Path(generation_queue).expanduser().resolve()
        queue_extension = _install_extended_generation_queue(
            staging,
            selected_queue_source,
            imported_queue_sha256=source.queue_artifact["sha256"],
        )
    try:
        queue = VoiceGenerationQueue.load(staging / "queue.jsonl")
    except VoiceGenerationQueueError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    return seed_state, queue_extension, selected_queue_source, queue


def _resume_policies(
    missing_voice_policy: MissingVoicePolicy | Mapping[str, object] | None,
    failure_repair_policy: FailureRepairPolicy | Mapping[str, object] | None,
) -> tuple[MissingVoicePolicy, FailureRepairPolicy]:
    try:
        policy = (
            missing_voice_policy
            if isinstance(missing_voice_policy, MissingVoicePolicy)
            else MissingVoicePolicy.from_document(missing_voice_policy)
        )
    except MissingVoicePolicyError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    try:
        repair_policy = (
            failure_repair_policy
            if isinstance(failure_repair_policy, FailureRepairPolicy)
            else FailureRepairPolicy.from_document(failure_repair_policy)
        )
    except FailureRepairPolicyError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    return policy, repair_policy


def _resume_projection_ids(
    staging: Path,
    queue: VoiceGenerationQueue,
    values: Iterable[object] | None,
    repair_policy: FailureRepairPolicy,
) -> tuple[str, ...]:
    projection_ids = tuple(
        sorted(
            _required_text(value, "Audio-event spoken projection queue ID")
            for value in (values or ())
        )
    )
    if len(projection_ids) != len(set(projection_ids)):
        raise AuthoringWorkbenchError(
            "Audio-event spoken projection queue IDs must be unique"
        )
    if projection_ids and not repair_policy.is_empty:
        raise AuthoringWorkbenchError(
            "Audio-event spoken projection cannot mix with failure repair"
        )
    queue_by_id = {item.queue_id: item for item in queue.items}
    for queue_id in projection_ids:
        item = queue_by_id.get(queue_id)
        if item is None or item.action != "generate":
            raise AuthoringWorkbenchError(
                f"Audio-event spoken projection item is unavailable: {queue_id!r}"
            )
        try:
            plan = audio_event_plan_for_record(item)
        except ValueError as error:
            raise AuthoringWorkbenchError(str(error)) from error
        if (
            not isinstance(plan, dict)
            or not plan.get("requires_composition")
            or not plan.get("events")
            or not plan.get("spoken_text")
        ):
            raise AuthoringWorkbenchError(
                f"Audio-event spoken projection requires mixed speech: {queue_id!r}"
            )
    _validate_unrendered_projections(staging, projection_ids)
    return projection_ids


def _validate_unrendered_projections(
    staging: Path, projection_ids: Sequence[str]
) -> None:
    if not projection_ids:
        return
    try:
        state = load_generation_state(
            staging / "generated-audio/generation-state.sqlite3",
            staging / "queue.jsonl",
        )
    except BulkGenerationError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    already_rendered = sorted(set(projection_ids) & set(_state_items(state)))
    if already_rendered:
        raise AuthoringWorkbenchError(
            "Audio-event spoken projection requires items without seed state: "
            + ", ".join(already_rendered)
        )


def _resume_run_config(
    backend: str | None,
    model: str | None,
    generation_profile: str | None,
    policy: MissingVoicePolicy,
    repair_policy: FailureRepairPolicy,
    projection_ids: Sequence[str],
) -> JsonDocument:
    if backend in {"zonos3-mini", "fish-s2-pro"}:
        if backend == "fish-s2-pro":
            from vntts.fish_model import (
                MODEL_4BIT_IDENTITY,
                MODEL_4BIT_REPO,
                MODEL_GGUF,
                MODEL_GGUF_IDENTITY,
                MODEL_IDENTITY,
                MODEL_REPO,
                fish_model_identity,
            )

            if model not in (
                None,
                backend,
                MODEL_REPO,
                MODEL_IDENTITY,
                MODEL_4BIT_REPO,
                MODEL_4BIT_IDENTITY,
                MODEL_GGUF,
                MODEL_GGUF_IDENTITY,
            ) and not (model is not None and Path(model).expanduser().is_dir()):
                raise AuthoringWorkbenchError(
                    f"Fish S2 Pro uses {MODEL_REPO}, {MODEL_4BIT_REPO} or {MODEL_GGUF}"
                )
            label = "Fish S2 Pro"
            pinned_model = (
                model
                if model is not None and Path(model).expanduser().is_dir()
                else fish_model_identity(None if model == backend else model)
            )
        else:
            from vntts.zonos_backend import ZONOS_MODEL, ZONOS_MODEL_IDENTITY

            label, model_repo, pinned_model = (
                "ZONOS3-Mini",
                ZONOS_MODEL,
                ZONOS_MODEL_IDENTITY,
            )
            if model not in (None, backend, model_repo, pinned_model):
                raise AuthoringWorkbenchError(f"{label} uses {model_repo}")
        if generation_profile not in (None, "stable"):
            raise AuthoringWorkbenchError(f"{label} supports the stable profile")
        model, generation_profile = pinned_model, "stable"
    config: JsonDocument = {
        "backend": _optional_text(backend),
        "model": _optional_text(model),
        "generation_profile": _optional_text(generation_profile),
        "missing_voice_policy": policy.to_document(),
        "failure_repair_policy": repair_policy.to_document(),
    }
    if projection_ids:
        config["audio_event_spoken_projection_queue_ids"] = list(projection_ids)
    return config


def _resume_identity_and_document(
    root: Path,
    source: _ResumeSource,
    story_config: JsonDocument | None,
    voice_config: JsonDocument | None,
    narrator: str,
    run_config: JsonDocument,
    seed_state: JsonDocument,
    carry_forward: JsonDocument | None,
    failure_reference_binding: JsonDocument | None,
    queue_extension: JsonDocument | None,
) -> tuple[Path, WorkspaceDocument]:
    config_fingerprint = _workspace_config_fingerprint(
        source.import_id,
        story_config,
        voice_config,
        narrator,
        run_config,
        carry_forward,
        failure_reference_binding=failure_reference_binding,
        queue_extension=queue_extension,
    )
    workspace_id = workspace_id_for_config(source.import_id, config_fingerprint)
    destination = contained_no_replace_destination(
        root,
        Path(workspace_id),
        "Workspace destination",
        error_type=AuthoringWorkbenchError,
    )
    for existing in root.iterdir():
        if (
            existing.name.casefold() == workspace_id.casefold()
            and existing != destination
        ):
            raise AuthoringWorkbenchError(
                f"Workspace name collides by case with {existing.name!r}"
            )
    workspace = {
        "schema": WORKSPACE_SCHEMA,
        "schema_version": WORKSPACE_VERSION,
        "workspace_id": workspace_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "title": _workspace_title(source.manifest, source.import_id),
        "source": {
            "kind": "legacy-import",
            "import_id": source.import_id,
            "import_sha256": source.import_sha256,
            "source_fingerprint": source.source_fingerprint,
            "snapshot": "provenance/import.json",
        },
        "queue": "queue.jsonl",
        "output": "generated-audio",
        "story_index": story_config,
        "voice_manifest": voice_config,
        "legacy_external_inputs": source.manifest.get("external_inputs", []),
        "narrator_character": narrator,
        "run_config": run_config,
        "seed_generation_state": seed_state,
        "carry_forward": carry_forward,
        "failure_reference_binding": failure_reference_binding,
        "queue_extension": queue_extension,
        "config_fingerprint": config_fingerprint,
        "seed_inventory": [
            {"path": "provenance/import.json", "sha256": source.import_sha256},
            *(
                {"path": item["path"], "sha256": item["sha256"]}
                for item in source.copied
            ),
        ],
    }
    return destination, workspace


def _publish_resume_workspace(
    staging: Path,
    destination: Path,
    source: _ResumeSource,
) -> WorkspaceCreationResult:
    if destination.exists():
        _validate_existing_workspace(
            destination,
            import_id=source.import_id,
            import_sha256=source.import_sha256,
            source_fingerprint=source.source_fingerprint,
        )
        return WorkspaceCreationResult(destination, False)
    try:
        _rename_directory_no_replace(staging, destination)
    except (AtomicPublicationError, OSError, FinalGamePackError) as error:
        if destination.exists():
            _validate_existing_workspace(
                destination,
                import_id=source.import_id,
                import_sha256=source.import_sha256,
                source_fingerprint=source.source_fingerprint,
            )
            return WorkspaceCreationResult(destination, False)
        raise AuthoringWorkbenchError(
            f"Unable to publish authoring workspace: {error}"
        ) from error
    return WorkspaceCreationResult(destination, True)


def _failure_reference_workspace_binding(
    binding_directory: str | Path,
) -> tuple[FailureReferenceBinding, JsonDocument]:
    try:
        binding = load_failure_reference_binding(binding_directory)
        document = load_failure_reference_binding_document(binding.directory)
    except FailureReferenceBindingError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    return binding, document


def _assert_failure_reference_workspace_base(base_document: WorkspaceDocument) -> None:
    if base_document.get("failure_reference_binding") is not None:
        raise AuthoringWorkbenchError(
            "Failure-reference successor already has a selected-reference overlay"
        )


def _assert_failure_reference_generation_available(
    state: GenerationState,
) -> None:
    if state.get("active") is not None:
        raise AuthoringWorkbenchError(
            "Failure-reference successor cannot copy an active generation attempt"
        )


def _assert_failure_reference_binding_authority(
    base_document: WorkspaceDocument, document: JsonDocument, queue_sha256: str
) -> None:
    authority = _json_document(
        document.get("source_authority"), "Failure-reference binding authority"
    )
    voice = base_document.get("voice_manifest")
    authority_queue_sha256 = _required_text(
        authority.get("queue_sha256"), "Failure-reference binding queue SHA-256"
    )
    authority_voice_sha256 = _required_text(
        authority.get("voice_manifest_sha256"),
        "Failure-reference binding voice manifest SHA-256",
    )
    authority_workspace_id = _required_text(
        authority.get("workspace_id"), "Failure-reference binding workspace ID"
    )
    base_workspace_id = _required_text(
        base_document.get("workspace_id"), "Base workspace ID"
    )
    if (
        queue_sha256 != authority_queue_sha256
        or not isinstance(voice, dict)
        or voice.get("sha256") != authority_voice_sha256
    ):
        raise AuthoringWorkbenchError(
            "Failure-reference binding belongs to different queue or voice controls"
        )
    if authority_workspace_id.split("-")[1:2] != base_workspace_id.split("-")[1:2]:
        raise AuthoringWorkbenchError(
            "Failure-reference binding belongs to a different immutable import"
        )


def _assert_failure_reference_binding_items(
    queue: VoiceGenerationQueue, state: GenerationState, document: JsonDocument
) -> None:
    queue_ids = {item.queue_id for item in queue.items}
    state_items = _state_items(state)
    selected_ids = set()
    groups = document.get("groups")
    if not isinstance(groups, list):
        raise AuthoringWorkbenchError("Failure-reference binding groups are malformed")
    for group_value in groups:
        group = _json_document(group_value, "Failure-reference binding group")
        cases = group.get("cases")
        if not isinstance(cases, list):
            raise AuthoringWorkbenchError(
                "Failure-reference binding cases are malformed"
            )
        for case_value in cases:
            case = _json_document(case_value, "Failure-reference binding case")
            queue_id = _required_text(
                case.get("queue_id"), "Failure-reference queue ID"
            )
            result = state_items.get(queue_id)
            if queue_id not in queue_ids or not isinstance(result, dict):
                raise AuthoringWorkbenchError(
                    f"Failure-reference base item is missing: {queue_id!r}"
                )
            if canonical_document_sha256(result) != case["failure_sha256"]:
                raise AuthoringWorkbenchError(
                    f"Failure-reference base authority is stale for {queue_id!r}"
                )
            if result.get("status") != "failed":
                raise AuthoringWorkbenchError(
                    f"Failure-reference base item is no longer failed: {queue_id!r}"
                )
            selected_ids.add(queue_id)
    overrides = document.get("queue_voice_overrides")
    if not _is_json_document(overrides):
        raise AuthoringWorkbenchError(
            "Failure-reference binding selection inventory is inconsistent"
        )
    if selected_ids != set(overrides):
        raise AuthoringWorkbenchError(
            "Failure-reference binding selection inventory is inconsistent"
        )


def _failure_reference_workspace_document(
    root: Path,
    base: WorkspaceDocument,
    binding: FailureReferenceBinding,
    document: JsonDocument,
    target: Path,
    binding_path: Path,
    workspace_sha256: str,
    state_sha256: str,
) -> tuple[JsonDocument, Path, WorkspaceDocument]:
    controls = _failure_reference_controls(document, target)
    config: JsonDocument = {
        "path": "inputs/failure-reference-binding/binding.json",
        "sha256": sha256_file(binding_path),
        "binding_id": binding.binding_id,
        "controls": controls,
        "base_workspace_id": _required_text(base.get("workspace_id"), "Workspace ID"),
        "base_workspace_sha256": workspace_sha256,
        "base_state_sha256": state_sha256,
    }
    import_id = _required_text(
        _json_document(base.get("source"), "Workspace source").get("import_id"),
        "Workspace import ID",
    )
    fingerprint = workspace_successor_config_fingerprint(
        base,
        import_id,
        overlays={"failure_reference_binding": config},
    )
    workspace_id = workspace_id_for_config(import_id, fingerprint)
    workspace = copy.deepcopy(base)
    workspace.update(
        {
            "workspace_id": workspace_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "failure_reference_binding": config,
            "config_fingerprint": fingerprint,
        }
    )
    destination = contained_no_replace_destination(
        root,
        Path(workspace_id),
        "Workspace destination",
        error_type=AuthoringWorkbenchError,
    )
    return config, destination, workspace


def _failure_reference_controls(
    document: JsonDocument, target: Path
) -> list[JsonDocument]:
    controls: list[JsonDocument] = []
    groups = document.get("groups")
    if not isinstance(groups, list):
        raise AuthoringWorkbenchError("Failure-reference binding groups are malformed")
    for group_value in groups:
        group = _json_document(group_value, "Failure-reference binding group")
        relative = _safe_relative(group["reference"], "Selected reference")
        _within(target, relative, "Selected reference")
        controls.append(
            {
                "path": (
                    Path("inputs") / "failure-reference-binding" / relative
                ).as_posix(),
                "sha256": group["reference_sha256"],
            }
        )
    return controls


def _stage_resume_workspace(
    staging: Path,
    root: Path,
    source: _ResumeSource,
    *,
    story_index: str | Path | None,
    voice_manifest: str | Path | None,
    narrator_character: str | None,
    backend: str | None,
    model: str | None,
    generation_profile: str | None,
    missing_voice_policy: MissingVoicePolicy | Mapping[str, object] | None,
    failure_repair_policy: FailureRepairPolicy | Mapping[str, object] | None,
    carry_forward_from: str | Path | None,
    carry_forward_characters: Iterable[object] | None,
    offline_fallback_authorities: Iterable[str | Path] | None,
    generation_queue: str | Path | None,
    audio_event_spoken_projection_queue_ids: Iterable[object] | None,
) -> WorkspaceCreationResult:
    _copy_resume_seed_inputs(staging, source)
    seed_state, queue_extension, selected_queue_source, queue = _resume_queue_inputs(
        staging, source, generation_queue
    )
    narrator = _required_text(
        narrator_character or _legacy_narrator(source.manifest), "Narrator character"
    )
    story_config, voice_config, selected_sources = _copy_input_snapshots(
        staging,
        story_index=story_index,
        voice_manifest=voice_manifest,
        import_manifest=source.manifest,
        queue=queue,
    )
    policy, repair_policy = _resume_policies(
        missing_voice_policy, failure_repair_policy
    )
    projection_ids = _resume_projection_ids(
        staging,
        queue,
        audio_event_spoken_projection_queue_ids,
        repair_policy,
    )
    run_config = _resume_run_config(
        backend, model, generation_profile, policy, repair_policy, projection_ids
    )
    failure_reference_binding, binding_sources = (
        _copy_carry_forward_failure_reference_binding(
            staging,
            carry_forward_from,
            repair_policy.queue_ids,
        )
    )
    carry_forward, authority_sources = _carry_forward_review_outcomes(
        carry_forward_from,
        staging,
        queue,
        import_id=source.import_id,
        voice_config=voice_config,
        run_config=run_config,
        characters=carry_forward_characters,
        failure_repair_policy=repair_policy,
        failure_reference_binding=failure_reference_binding,
        offline_fallback_authorities=offline_fallback_authorities,
    )
    selected_sources = (*selected_sources, *binding_sources, *authority_sources)
    if selected_queue_source is not None:
        if queue_extension is None:
            raise AuthoringWorkbenchError(
                "Extended generation queue metadata is missing"
            )
        selected_sources = (
            *selected_sources,
            (
                selected_queue_source,
                _require_sha256(
                    queue_extension.get("queue_sha256"),
                    "Extended generation queue SHA-256",
                ),
                "generation queue",
            ),
        )
    destination, workspace = _resume_identity_and_document(
        root,
        source,
        story_config,
        voice_config,
        narrator,
        run_config,
        seed_state,
        carry_forward,
        failure_reference_binding,
        queue_extension,
    )
    atomic_write_json(staging / "workspace.json", workspace, sort_keys=True)
    _validate_workspace_failure_reference_binding(staging, workspace)
    _verify_import_sources(
        source.directory, source.copied, source.import_path, source.import_sha256
    )
    _verify_selected_sources(selected_sources)
    return _publish_resume_workspace(staging, destination, source)


def create_failure_reference_workspace(
    base_workspace: str | Path,
    binding_directory: str | Path,
    workspaces_root: str | Path | None = None,
) -> WorkspaceCreationResult:
    """Create a successor that preserves state and adds one exact-ID overlay."""
    base_directory, base_document, base_workspace_sha256 = _load_workspace_snapshot(
        base_workspace, "failure-reference base"
    )
    _assert_failure_reference_workspace_base(base_document)
    queue, state, _state_payload, state_sha256 = _stable_workspace_state(
        base_directory, base_document, "failure-reference base"
    )
    _assert_failure_reference_generation_available(state)
    binding, binding_document = _failure_reference_workspace_binding(binding_directory)
    queue_sha256 = sha256_file(base_directory / "queue.jsonl")
    _assert_failure_reference_binding_authority(
        base_document, binding_document, queue_sha256
    )
    _assert_failure_reference_binding_items(queue, state, binding_document)

    root = Path(workspaces_root or default_workspaces_root()).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    base_snapshots = [
        (base_directory / "workspace.json", base_workspace_sha256),
        (base_directory / "generated-audio/generation-state.sqlite3", state_sha256),
        (base_directory / "queue.jsonl", queue_sha256),
    ]
    return _publish_failure_reference_workspace(
        root,
        base_directory,
        base_document,
        binding,
        binding_document,
        queue_sha256,
        base_workspace_sha256,
        state_sha256,
        base_snapshots,
    )


def _publish_failure_reference_workspace(
    root: Path,
    base_directory: Path,
    base_document: WorkspaceDocument,
    binding: FailureReferenceBinding,
    binding_document: JsonDocument,
    queue_sha256: str,
    base_workspace_sha256: str,
    state_sha256: str,
    base_snapshots: list[WorkspaceSnapshot],
) -> WorkspaceCreationResult:
    binding_snapshots: list[WorkspaceSnapshot] = []
    try:
        with (
            generation_publication_leases(
                ((base_directory / "generated-audio", queue_sha256),),
                process_checker=process_is_alive,
            ) as leases,
            staged_directory(root, prefix=".reference-binding-staging-") as staging,
        ):
            binding_config, destination = _stage_failure_reference_workspace(
                staging,
                root,
                base_directory,
                base_document,
                binding,
                binding_document,
                base_workspace_sha256,
                state_sha256,
                base_snapshots,
                binding_snapshots,
            )
            _assert_failure_reference_sources_unchanged(
                (*base_snapshots, *binding_snapshots)
            )
            for lease in leases:
                lease.assert_owned()
            return _publish_failure_reference_staging(
                staging, destination, binding_config, leases
            )
    except BulkGenerationError as error:
        raise AuthoringWorkbenchError(str(error)) from error


def _stage_failure_reference_workspace(
    staging: Path,
    root: Path,
    base_directory: Path,
    base_document: WorkspaceDocument,
    binding: FailureReferenceBinding,
    binding_document: JsonDocument,
    base_workspace_sha256: str,
    state_sha256: str,
    base_snapshots: list[WorkspaceSnapshot],
    binding_snapshots: list[WorkspaceSnapshot],
) -> tuple[JsonDocument, Path]:
    if any((base_directory / "generated-audio").rglob("*.partial.wav")):
        raise AuthoringWorkbenchError(
            "Failure-reference base became active before publication"
        )
    for tree_name in ("provenance", "inputs", "generated-audio"):
        _copy_workspace_tree_snapshot(
            base_directory / tree_name, staging / tree_name, base_snapshots
        )
    (staging / "generated-audio/.generation-lease.json").unlink(missing_ok=True)
    (staging / "generated-audio/.generation-lease.guard").unlink(missing_ok=True)
    (staging / "queue.jsonl").write_bytes(
        _read_file_bytes(base_directory / "queue.jsonl", "failure-reference base queue")
    )
    target_binding = staging / "inputs" / "failure-reference-binding"
    _copy_workspace_tree_snapshot(binding.directory, target_binding, binding_snapshots)
    binding_path = target_binding / "binding.json"
    binding_config, destination, workspace = _failure_reference_workspace_document(
        root,
        base_document,
        binding,
        binding_document,
        target_binding,
        binding_path,
        base_workspace_sha256,
        state_sha256,
    )
    atomic_write_json(staging / "workspace.json", workspace, sort_keys=True)
    import_snapshot = _load_json(
        staging / "provenance/import.json", "failure-reference import snapshot"
    )
    _validate_workspace_input_config(staging, workspace, import_snapshot)
    _validate_workspace_failure_reference_binding(staging, workspace)
    _validate_workspace_carry_forward(staging, workspace)
    _validate_workspace_offline_fallback_state(staging, workspace)
    _validate_workspace_outcome_merge(staging, workspace)
    return binding_config, destination


@publication_errors(AuthoringWorkbenchError)
def _assert_failure_reference_sources_unchanged(
    snapshots: Iterable[WorkspaceSnapshot],
) -> None:
    for path, digest in snapshots:
        if not path.is_file() or sha256_file(path) != digest:
            raise AuthoringWorkbenchError(
                "Failure-reference source changed before workspace publication"
            )


def _publish_failure_reference_staging(
    staging: Path,
    destination: Path,
    binding_config: JsonDocument,
    leases: Sequence[GenerationLease],
) -> WorkspaceCreationResult:
    if destination.exists():
        _directory, existing = _load_workspace(destination)
        if existing.get("failure_reference_binding") != binding_config:
            raise AuthoringWorkbenchError(
                "Failure-reference destination conflicts with another binding"
            )
        return WorkspaceCreationResult(destination, False)
    try:
        _rename_directory_no_replace(staging, destination)
    except (AtomicPublicationError, OSError, FinalGamePackError) as error:
        if destination.exists():
            _directory, existing = _load_workspace(destination)
            if existing.get("failure_reference_binding") == binding_config:
                for lease in leases:
                    lease.mark_committed()
                return WorkspaceCreationResult(destination, False)
        raise AuthoringWorkbenchError(
            f"Unable to publish failure-reference workspace: {error}"
        ) from error
    for lease in leases:
        lease.mark_committed()
    return WorkspaceCreationResult(destination, True)


def create_audio_event_composition_workspace(
    base_workspace: str | Path,
    composition_directory: str | Path,
    workspaces_root: str | Path | None = None,
) -> WorkspaceCreationResult:
    """Create a successor with one approved exact event WAV pending review."""
    base_directory, base_document, base_workspace_sha256 = _load_workspace_snapshot(
        base_workspace, "audio-event base"
    )
    _assert_audio_event_workspace_base(base_document)
    queue, state, state_payload, state_sha256 = _stable_workspace_state(
        base_directory, base_document, "audio-event base"
    )
    (
        composition,
        composition_root,
        composition_sha256,
        decision_sha256,
        queue_sha256,
        queue_item,
        previous,
        previous_relative,
        previous_audio,
        previous_audio_sha256,
    ) = _audio_event_workspace_inputs(
        base_directory, queue, state, composition_directory
    )
    base_workspace_payload = _read_file_bytes(
        base_directory / "workspace.json", "audio-event base workspace"
    )
    previous_audio_payload = _read_file_bytes(
        previous_audio, "rejected audio-event rendition"
    )

    root = Path(workspaces_root or default_workspaces_root()).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    base_snapshots = [
        (base_directory / "workspace.json", base_workspace_sha256),
        (base_directory / "generated-audio/generation-state.sqlite3", state_sha256),
        (base_directory / "queue.jsonl", queue_sha256),
        (previous_audio, previous_audio_sha256),
    ]
    composition_snapshots: list[WorkspaceSnapshot] = []
    with staged_directory(root, prefix=".audio-event-staging-") as staging:
        for tree_name in ("provenance", "inputs", "generated-audio"):
            _copy_workspace_tree_snapshot(
                base_directory / tree_name,
                staging / tree_name,
                base_snapshots,
            )
        (staging / "queue.jsonl").write_bytes(
            _read_file_bytes(base_directory / "queue.jsonl", "audio-event base queue")
        )
        copied_composition = staging / "inputs" / "audio-event-composition"
        _copy_workspace_tree_snapshot(
            composition_root,
            copied_composition,
            composition_snapshots,
        )
        copied_base = staging / "inputs" / "audio-event-base"
        copied_base.mkdir(parents=True)
        (copied_base / "workspace.json").write_bytes(base_workspace_payload)
        (copied_base / "generation-state.sqlite3").write_bytes(state_payload)
        (copied_base / "rejected.wav").write_bytes(previous_audio_payload)
        composition_config, destination, workspace = _audio_event_workspace_document(
            root,
            base_document,
            composition,
            composition_sha256,
            decision_sha256,
            base_workspace_sha256,
            state_sha256,
            previous,
            previous_audio_sha256,
        )
        atomic_write_json(staging / "workspace.json", workspace, sort_keys=True)

        target_state = _install_audio_event_composition(
            staging,
            state,
            previous,
            previous_relative,
            composition,
            composition_config,
            queue_item,
        )
        target_state_path = staging / "generated-audio/generation-state.sqlite3"
        write_generation_state(target_state_path, target_state)
        approved_manifest_entries(target_state, staging / "generated-audio")
        try:
            validate_audio_event_composition_workspace(staging, workspace)
            load_generation_state(target_state_path, staging / "queue.jsonl")
        except (AudioEventWorkspaceError, BulkGenerationError) as error:
            raise AuthoringWorkbenchError(str(error)) from error

        try:
            with generation_publication_leases(
                ((base_directory / "generated-audio", queue_sha256),),
                process_checker=process_is_alive,
            ) as held_leases:
                return _publish_audio_event_workspace(
                    staging,
                    destination,
                    base_directory,
                    base_snapshots,
                    composition_snapshots,
                    composition_config,
                    held_leases,
                )
        except BulkGenerationError as error:
            raise AuthoringWorkbenchError(str(error)) from error


def _install_audio_event_composition(
    staging: Path,
    state: GenerationState,
    previous: JsonDocument,
    previous_relative: Path,
    composition: AudioEventComposition,
    config: JsonDocument,
    queue_item: VoiceGenerationQueueItem,
) -> GenerationState:
    output = staging / "generated-audio"
    obsolete = _within(output, previous_relative, "Replaced audio-event rendition")
    if obsolete.is_file():
        obsolete.unlink()
    relative = Path("audio/audio-events") / f"{composition.composition_id[:24]}.wav"
    audio = _within(output, relative, "Composed audio-event WAV")
    audio.parent.mkdir(parents=True, exist_ok=True)
    copy_regular_file(composition.audio, audio)
    payload = read_regular_bytes(audio)
    if hashlib.sha256(payload).hexdigest() != composition.audio_sha256:
        raise AuthoringWorkbenchError(
            "Audio-event composition changed while copied into its successor"
        )
    attempts_value = previous.get("attempts", 0)
    if not isinstance(attempts_value, (str, bytes, bytearray, int, float)):
        raise TypeError("Audio-event attempts must be numeric")
    attempts = int(attempts_value)
    providers = copy.deepcopy(previous.get("attempts_by_provider"))
    if providers is None:
        providers = (
            {previous["provider"]: attempts}
            if attempts and isinstance(previous.get("provider"), str)
            else {}
        )
    try:
        audio_quality, samples = inspect_generated_wav_with_samples(
            io.BytesIO(payload), allow_short_audio_event=True
        )
        quality = asdict(audio_quality)
        speech_quality = asdict(
            measure_generated_speech_samples(
                samples,
                sample_rate=audio_quality.sample_rate,
                duration_seconds=audio_quality.sample_count / audio_quality.sample_rate,
                analysis_version=SPEECH_QUALITY_ANALYSIS_VERSION,
            )
        )
    except BulkGenerationError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    target_state = copy.deepcopy(state)
    ledger = composition_item_ledger(config)
    target_item = {
        "status": "generated",
        "review_status": "pending_review",
        "attempts": attempts,
        "attempts_by_provider": providers,
        "path": relative.as_posix(),
        "line_id": queue_item.line_id,
        "text_sha256": queue_item.text_sha256,
        "file_sha256": composition.audio_sha256,
        "provider": AUDIO_EVENT_PROVIDER,
        "model": AUDIO_EVENT_MODEL,
        "prompt_sha256": NO_PROMPT_SHA256,
        "prompt_applied": False,
        "queue_annotations_sha256": canonical_document_sha256(
            queue_item.document.get("prompt_adapters") or {}
        ),
        "synthesis_text_sha256": queue_item.text_sha256,
        "text_transform": "audio-event-composition-v1",
        "synthesis_provenance_sha256": canonical_document_sha256(ledger),
        "seed": 0,
        "generation_profile": AUDIO_EVENT_PROFILE,
        "speaker": queue_item.speaker,
        "voice_character": AUDIO_EVENT_VOICE,
        "quality": quality,
        "speech_quality": speech_quality,
        "audio_event_composition": ledger,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _state_items(target_state)[composition.queue_id] = target_item
    target_state["active"] = None
    return target_state


def _publish_audio_event_workspace(
    staging: Path,
    destination: Path,
    base_directory: Path,
    base_snapshots: Sequence[WorkspaceSnapshot],
    composition_snapshots: Sequence[WorkspaceSnapshot],
    config: JsonDocument,
    leases: Sequence[GenerationLease],
) -> WorkspaceCreationResult:
    if any((base_directory / "generated-audio").rglob("*.partial.wav")):
        raise AuthoringWorkbenchError(
            "Audio-event base became active before publication"
        )
    _verify_audio_event_publication_sources((*base_snapshots, *composition_snapshots))
    for lease in leases:
        lease.assert_owned()
    if destination.exists():
        return _existing_audio_event_workspace(destination, config)
    try:
        _rename_directory_no_replace(staging, destination)
    except (AtomicPublicationError, OSError, FinalGamePackError) as error:
        if destination.exists():
            existing = _existing_audio_event_workspace(destination, config)
            for lease in leases:
                lease.mark_committed()
            return existing
        raise AuthoringWorkbenchError(
            f"Unable to publish audio-event workspace: {error}"
        ) from error
    for lease in leases:
        lease.mark_committed()
    return WorkspaceCreationResult(destination, True)


@publication_errors(AuthoringWorkbenchError)
def _verify_audio_event_publication_sources(
    snapshots: Iterable[WorkspaceSnapshot],
) -> None:
    for path, digest in snapshots:
        if not path.is_file() or sha256_file(path) != digest:
            raise AuthoringWorkbenchError(
                "Audio-event source changed before workspace publication"
            )


def _existing_audio_event_workspace(
    destination: Path, config: JsonDocument
) -> WorkspaceCreationResult:
    _directory, existing = _load_workspace(destination)
    if existing.get("audio_event_composition") != config:
        raise AuthoringWorkbenchError(
            "Audio-event destination conflicts with another composition"
        )
    return WorkspaceCreationResult(destination, False)


def _failure_reference_runtime_binding(
    directory: Path, workspace: WorkspaceDocument
) -> FailureReferenceRuntimeBinding | None:
    return load_failure_reference_runtime_binding(
        directory,
        workspace,
        error_type=AuthoringWorkbenchError,
    )


def _assert_audio_event_workspace_base(base: WorkspaceDocument) -> None:
    if base.get("audio_event_composition") is not None:
        raise AuthoringWorkbenchError(
            "Audio-event successor already contains a composition"
        )


def _audio_event_workspace_inputs(
    directory: Path,
    queue: VoiceGenerationQueue,
    state: GenerationState,
    composition_directory: str | Path,
) -> tuple[
    AudioEventComposition,
    Path,
    str,
    str,
    str,
    VoiceGenerationQueueItem,
    JsonDocument,
    Path,
    Path,
    str,
]:
    try:
        composition = load_audio_event_composition(composition_directory)
    except AudioEventCompositionError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    if composition.decision != "approved":
        raise AuthoringWorkbenchError(
            "Audio-event workspace requires an approved composition"
        )
    root = composition.directory
    document, composition_sha256, _payload = _load_json_snapshot(
        root / "composition.json", "audio-event composition"
    )
    _decision, decision_sha256, _payload = _load_json_snapshot(
        root / "composition-decision.json", "audio-event composition decision"
    )
    queue_sha256 = sha256_file(directory / "queue.jsonl")
    queue_item = {item.queue_id: item for item in queue.items}.get(composition.queue_id)
    previous = _state_items(state).get(composition.queue_id)
    _assert_audio_event_composition_matches(document, queue_sha256, queue_item)
    if not isinstance(previous, dict) or (
        previous.get("status"),
        previous.get("review_status"),
    ) != ("generated", "rejected"):
        raise AuthoringWorkbenchError(
            "Audio-event successor can replace only an explicitly rejected rendition"
        )
    relative = _safe_relative(previous.get("path"), "Rejected audio-event rendition")
    audio = _within(
        directory / "generated-audio", relative, "Rejected audio-event rendition"
    )
    digest = _require_sha256(
        previous.get("file_sha256"), "Rejected audio-event rendition SHA-256"
    )
    if not audio.is_file() or sha256_file(audio) != digest:
        raise AuthoringWorkbenchError(
            "Rejected audio-event rendition changed before successor publication"
        )
    return (
        composition,
        root,
        composition_sha256,
        decision_sha256,
        queue_sha256,
        queue_item,
        previous,
        relative,
        audio,
        digest,
    )


def _assert_audio_event_composition_matches(
    document: JsonDocument,
    queue_sha256: str,
    queue_item: VoiceGenerationQueueItem | None,
) -> None:
    if (
        queue_item is None
        or document.get("queue_sha256") != queue_sha256
        or document.get("line_id") != queue_item.line_id
        or document.get("text_sha256") != queue_item.text_sha256
        or document.get("text") != queue_item.text
    ):
        raise AuthoringWorkbenchError(
            "Audio-event composition belongs to a different queue item"
        )


def _audio_event_workspace_document(
    root: Path,
    base: WorkspaceDocument,
    composition: AudioEventComposition,
    composition_sha256: str,
    decision_sha256: str,
    workspace_sha256: str,
    state_sha256: str,
    previous: JsonDocument,
    audio_sha256: str,
) -> tuple[JsonDocument, Path, WorkspaceDocument]:
    base_source = _json_document(base.get("source"), "Workspace source")
    import_id = _required_text(base_source.get("import_id"), "Workspace import ID")
    config = {
        "schema": AUDIO_EVENT_WORKSPACE_SCHEMA,
        "schema_version": AUDIO_EVENT_WORKSPACE_VERSION,
        "path": "inputs/audio-event-composition/composition.json",
        "decision_path": "inputs/audio-event-composition/composition-decision.json",
        "composition_id": composition.composition_id,
        "composition_sha256": composition_sha256,
        "decision_sha256": decision_sha256,
        "final_audio_sha256": composition.audio_sha256,
        "queue_id": composition.queue_id,
        "base_workspace_id": base["workspace_id"],
        "base_workspace_path": "inputs/audio-event-base/workspace.json",
        "base_workspace_sha256": workspace_sha256,
        "base_state_path": "inputs/audio-event-base/generation-state.sqlite3",
        "base_state_sha256": state_sha256,
        "base_item_sha256": canonical_document_sha256(previous),
        "base_audio_path": "inputs/audio-event-base/rejected.wav",
        "base_audio_sha256": audio_sha256,
    }
    fingerprint = workspace_successor_config_fingerprint(
        base,
        import_id,
        overlays={"audio_event_composition": config},
    )
    workspace_id = workspace_id_for_config(import_id, fingerprint)
    workspace = copy.deepcopy(base)
    workspace.update(
        {
            "workspace_id": workspace_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "audio_event_composition": config,
            "config_fingerprint": fingerprint,
        }
    )
    destination = contained_no_replace_destination(
        root,
        Path(workspace_id),
        "Workspace destination",
        error_type=AuthoringWorkbenchError,
    )
    return config, destination, workspace


def _preserve_seed_generation_state(
    staging: Path, state_artifact: ArtifactRecord
) -> JsonDocument:
    source = staging / "generated-audio" / "generation-state.sqlite3"
    expected = _require_sha256(
        state_artifact.get("sha256"), "Imported generation state SHA-256"
    )
    payload = _read_bound_bytes(source, expected, "Imported generation state")
    relative = Path("provenance/seed-generation-state.sqlite3")
    target = staging / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    if sha256_file(target) != expected:
        raise AuthoringWorkbenchError("Unable to preserve seed generation state")
    return {"path": relative.as_posix(), "sha256": expected}


def _install_extended_generation_queue(
    staging: Path, selected_queue: Path, *, imported_queue_sha256: object
) -> JsonDocument:
    base_queue = staging / "queue.jsonl"
    if sha256_file(base_queue) != _require_sha256(
        imported_queue_sha256, "Imported queue SHA-256"
    ):
        raise AuthoringWorkbenchError("Imported queue changed before extension")
    try:
        config = workspace_queue_extension(selected_queue, base_queue=base_queue)
    except QueueExtensionError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    payload, digest = _read_source_bytes(selected_queue, "generation queue")
    if digest != config["queue_sha256"]:
        raise AuthoringWorkbenchError(
            "Selected generation queue changed while it was validated"
        )
    snapshot = staging / _required_text(
        config.get("queue_path"), "Extended queue snapshot"
    )
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    snapshot.write_bytes(payload)
    base_snapshot = staging / _required_text(
        config.get("base_queue_path"), "Base queue snapshot"
    )
    base_snapshot.parent.mkdir(parents=True, exist_ok=True)
    copy_regular_file(base_queue, base_snapshot)
    base_queue.write_bytes(payload)

    state_path = staging / "generated-audio/generation-state.sqlite3"
    state = read_generation_state_document(state_path)
    if state.get("active") is not None:
        raise AuthoringWorkbenchError("Queue extension source has an active attempt")
    state["queue_sha256"] = digest
    state_path.unlink()
    write_generation_state(state_path, state)
    try:
        load_generation_state(state_path, base_queue)
    except BulkGenerationError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    return config


@dataclass(frozen=True)
class _CarryForwardSelection:
    repair_policy: FailureRepairPolicy
    failed_queue_ids: tuple[str, ...]
    sentence_queue_ids: frozenset[str]
    bounded_queue_ids: frozenset[str]
    offline_queue_ids: frozenset[str]
    inline_pause_queue_ids: frozenset[str]
    characters: tuple[str, ...]


@dataclass(frozen=True)
class _CarryForwardSource:
    directory: Path
    document: WorkspaceDocument
    output: Path
    run_config: JsonDocument
    items: GenerationStateItems
    state_path: Path
    state_sha256: str


def _validate_carry_forward_source_config(
    source_document: WorkspaceDocument,
    run_config: JsonDocument,
    selection: _CarryForwardSelection,
) -> JsonDocument:
    source_run_config = source_document.get("run_config")
    source_run_config_normalized = _workspace_run_config_with_policy(source_run_config)
    target_run_config_normalized = _workspace_run_config_with_policy(run_config)
    if (
        source_run_config_normalized != target_run_config_normalized
        and not selection.failed_queue_ids
    ):
        raise AuthoringWorkbenchError(
            "Carry-forward source and target model configuration differs"
        )
    same_backend = (
        selection.sentence_queue_ids
        | selection.bounded_queue_ids
        | selection.inline_pause_queue_ids
    )
    if same_backend and selection.offline_queue_ids:
        raise AuthoringWorkbenchError(
            "One carry-forward workspace cannot mix same-backend failure repair "
            "with cross-backend offline fallback"
        )
    source_base_config = dict(source_run_config_normalized)
    source_base_config["failure_repair_policy"] = FailureRepairPolicy().to_document()
    target_base_config = dict(target_run_config_normalized)
    target_base_config["failure_repair_policy"] = FailureRepairPolicy().to_document()
    if same_backend and source_base_config != target_base_config:
        raise AuthoringWorkbenchError(
            "Same-backend repair requires the exact source backend, model, profile "
            "and missing-voice policy"
        )
    if selection.offline_queue_ids and (
        run_config.get("backend") != "pocket-tts"
        or source_run_config_normalized.get("backend") == run_config.get("backend")
        or run_config.get("model") not in {None, "pocket-tts"}
        or run_config.get("generation_profile") not in {None, "default"}
    ):
        raise AuthoringWorkbenchError(
            "Offline fallback requires a different source backend and the exact "
            "Pocket TTS default model/profile"
        )
    return source_run_config_normalized


def _select_carry_forward_outcomes(
    source_workspace: str | Path | None,
    characters: Iterable[object] | None,
    failure_repair_policy: FailureRepairPolicy,
    offline_fallback_authorities: Iterable[str | Path] | None,
) -> _CarryForwardSelection | None:
    repair_policy = failure_repair_policy
    failed_queue_ids = repair_policy.queue_ids
    sentence_queue_ids = frozenset(repair_policy.sentence_segment_queue_ids)
    bounded_queue_ids = frozenset(repair_policy.bounded_seed_retry_queue_ids)
    offline_queue_ids = frozenset(repair_policy.offline_fallback_queue_ids)
    inline_pause_queue_ids = frozenset(repair_policy.inline_pause_queue_ids)
    unsupported = (
        set(failed_queue_ids)
        - sentence_queue_ids
        - bounded_queue_ids
        - offline_queue_ids
        - inline_pause_queue_ids
    )
    if unsupported:
        raise AuthoringWorkbenchError(
            "Carry-forward currently supports only bounded seed, sentence "
            "segmentation, inline pause and offline fallback failures"
        )
    if source_workspace is None:
        if characters is not None or offline_queue_ids or offline_fallback_authorities:
            raise AuthoringWorkbenchError(
                "Carry-forward outcomes require a source workspace"
            )
        return None
    if characters is None and not failed_queue_ids:
        raise AuthoringWorkbenchError(
            "Carry-forward requires characters or exact repair failures"
        )
    selected = (
        ()
        if characters is None
        else tuple(
            sorted(
                {
                    _required_text(value, "Carry-forward character")
                    for value in characters
                }
            )
        )
    )
    if "Narrator" in selected:
        raise AuthoringWorkbenchError(
            "Carry-forward characters must be explicit and exclude Narrator"
        )
    return _CarryForwardSelection(
        repair_policy,
        failed_queue_ids,
        sentence_queue_ids,
        bounded_queue_ids,
        offline_queue_ids,
        inline_pause_queue_ids,
        selected,
    )


def _load_carry_forward_source(
    source_workspace: str | Path,
    staging: Path,
    target_queue: VoiceGenerationQueue,
    *,
    import_id: str,
    run_config: JsonDocument,
    failure_reference_binding: JsonDocument | None,
    selection: _CarryForwardSelection,
) -> _CarryForwardSource:
    source_directory, source_document = _load_workspace(source_workspace)
    if (
        failure_reference_binding is not None
        and source_document.get("failure_reference_binding")
        != failure_reference_binding
    ):
        raise AuthoringWorkbenchError(
            "Carry-forward failure-reference binding differs from its source"
        )
    source_metadata = _json_document(source_document.get("source"), "Workspace source")
    if source_metadata.get("import_id") != import_id:
        raise AuthoringWorkbenchError(
            "Carry-forward source and target must share one immutable import"
        )
    source_queue = _load_bound_workspace_queue(source_directory, source_document)
    target_queue_path = staging / "queue.jsonl"
    source_queue_path = source_directory / "queue.jsonl"
    source_queue_sha256 = sha256_file(source_queue_path)
    if (
        source_queue_sha256 != sha256_file(target_queue_path)
        or source_queue.metadata != target_queue.metadata
        or [item.document for item in source_queue.items]
        != [item.document for item in target_queue.items]
    ):
        raise AuthoringWorkbenchError(
            "Carry-forward source and target queues are not byte-identical"
        )
    source_run_config_normalized = _validate_carry_forward_source_config(
        source_document, run_config, selection
    )
    source_output = source_directory / "generated-audio"
    source_state_path = source_output / "generation-state.sqlite3"
    try:
        state, source_state_sha256, _payload = generation_state_snapshot(
            source_state_path
        )
        load_generation_state_from_snapshot(
            source_state_path,
            source_queue,
            source_queue_sha256,
            state_document=state,
        )
        if (
            generation_state_sha256(
                source_state_path, error_type=AuthoringWorkbenchError
            )
            != source_state_sha256
        ):
            raise AuthoringWorkbenchError(
                "Carry-forward source state changed while it was loaded"
            )
    except (OSError, UnicodeDecodeError, ValueError, BulkGenerationError) as error:
        raise AuthoringWorkbenchError(
            f"Carry-forward source state is invalid: {error}"
        ) from error
    if state.get("active") is not None:
        raise AuthoringWorkbenchError(
            "Carry-forward source has an active generation attempt"
        )
    return _CarryForwardSource(
        source_directory,
        source_document,
        source_output,
        source_run_config_normalized,
        _state_items(state),
        source_state_path,
        source_state_sha256,
    )


def _stage_offline_fallback_authorities(
    staging: Path,
    source: _CarryForwardSource,
    selection: _CarryForwardSelection,
    authorities: Iterable[str | Path] | None,
) -> tuple[
    tuple[OfflineFallbackAuthority, ...],
    dict[str, OfflineFallbackAuthority],
    list[JsonDocument],
    tuple[SelectedSource, ...],
]:
    try:
        loaded: tuple[OfflineFallbackAuthority, ...] = (
            load_offline_fallback_authorities(
                authorities,
                source.items,
                selection.offline_queue_ids,
            )
        )
    except OfflineFallbackAuthorityError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    authority_by_queue_id = {
        queue_id: authority for authority in loaded for queue_id in authority.queue_ids
    }
    records: list[JsonDocument] = []
    sources: list[SelectedSource] = []
    for authority in loaded:
        relative = (
            Path("provenance/offline-fallback-authorities")
            / f"{authority.authority_id}.json"
        )
        target = staging / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(authority.payload)
        if sha256_file(target) != authority.source_sha256:
            raise AuthoringWorkbenchError(
                "Unable to preserve offline fallback authority"
            )
        records.append(authority.snapshot_record(relative.as_posix()))
        sources.append(
            (authority.source, authority.source_sha256, "offline fallback authority")
        )
    return loaded, authority_by_queue_id, records, tuple(sources)


def _load_carry_forward_target(
    staging: Path,
    target_queue_path: Path,
    voice_config: JsonDocument | None,
    failure_reference_binding: JsonDocument | None,
    source: _CarryForwardSource,
) -> tuple[
    Path,
    GenerationState,
    GenerationState,
    CharacterVoiceRegistry,
    CharacterVoiceRegistry,
    dict[str, str],
    dict[str, str],
]:
    target_state_path = staging / "generated-audio" / "generation-state.sqlite3"
    try:
        target_state = load_generation_state(target_state_path, target_queue_path)
    except BulkGenerationError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    if target_state.get("active") is not None:
        raise AuthoringWorkbenchError(
            "Carry-forward target seed has an active generation attempt"
        )
    target_registry = _registry_from_staged_voice(
        staging, voice_config, failure_reference_binding
    )
    source_registry = _workspace_voice_registry(source.directory, source.document)
    source_queue_overrides = _workspace_queue_voice_overrides(
        source.directory, source.document
    )
    if voice_config is None:
        raise AuthoringWorkbenchError(
            "Carry-forward target requires a voice manifest snapshot"
        )
    target_manifest = _within(
        staging,
        _safe_relative(voice_config.get("path"), "Voice manifest snapshot"),
        "Voice manifest snapshot",
    )
    target_queue_overrides = _queue_voice_overrides_for_manifest(target_manifest)
    runtime_binding = _failure_reference_runtime_binding(
        staging, {"failure_reference_binding": failure_reference_binding}
    )
    if runtime_binding is not None:
        target_queue_overrides = {
            **target_queue_overrides,
            **runtime_binding.queue_voice_overrides,
        }
    return (
        target_state_path,
        target_state,
        copy.deepcopy(target_state),
        source_registry,
        target_registry,
        source_queue_overrides,
        target_queue_overrides,
    )


def _carry_forward_reviewed_items(
    staging: Path,
    target_queue: VoiceGenerationQueue,
    source: _CarryForwardSource,
    target_state: GenerationState,
    target_seed: GenerationState,
    selection: _CarryForwardSelection,
    source_registry: CharacterVoiceRegistry,
    target_registry: CharacterVoiceRegistry,
    source_queue_overrides: Mapping[str, str],
    target_queue_overrides: Mapping[str, str],
) -> tuple[list[JsonDocument], list[WorkspaceSnapshot]]:
    source_provenance = None
    snapshots: list[WorkspaceSnapshot] = []
    carried: list[JsonDocument] = []
    source_items = source.items
    target_items = _state_items(target_state)
    target_seed_items = _state_items(target_seed)
    target_seed_paths: dict[str, list[str]] = {}
    for queue_id, seed_result in target_seed_items.items():
        path = seed_result.get("path")
        if isinstance(path, str):
            target_seed_paths.setdefault(path, []).append(queue_id)
    for queue_item in target_queue.items:
        result = source_items.get(queue_item.queue_id)
        if result is None or not _terminal_review_outcome(result):
            continue
        character = synthesis_character_for_line(
            queue_item.speaker, queue_item.voice_character
        )
        if character == "Narrator" or character not in selection.characters:
            continue
        carry_record, snapshot, source_provenance = _carry_forward_reviewed_item(
            staging,
            queue_item,
            result,
            character,
            source,
            target_items,
            target_seed_items,
            target_seed_paths,
            source_provenance,
            source_registry,
            target_registry,
            source_queue_overrides,
            target_queue_overrides,
        )
        carried.append({"queue_id": queue_item.queue_id, **carry_record})
        snapshots.append(snapshot)
    return carried, snapshots


def _carry_forward_reviewed_item(
    staging: Path,
    queue_item: VoiceGenerationQueueItem,
    result: JsonDocument,
    character: str,
    source: _CarryForwardSource,
    target_items: GenerationStateItems,
    target_seed_items: GenerationStateItems,
    target_seed_paths: Mapping[str, list[str]],
    source_provenance: str | None,
    source_registry: CharacterVoiceRegistry,
    target_registry: CharacterVoiceRegistry,
    source_queue_overrides: Mapping[str, str],
    target_queue_overrides: Mapping[str, str],
) -> tuple[JsonDocument, WorkspaceSnapshot, str | None]:
    mode = "review-only"
    if not _same_seed_generation(target_seed_items.get(queue_item.queue_id), result):
        mode = "full-outcome"
        if source_provenance is None:
            source_provenance = _workspace_generation_provenance(
                source.directory, source.document
            )
        source_character = source_queue_overrides.get(queue_item.queue_id, character)
        target_character = target_queue_overrides.get(queue_item.queue_id, character)
        if source_character != target_character:
            raise AuthoringWorkbenchError(
                f"Carry-forward queue voice differs for {queue_item.queue_id!r}"
            )
        _validate_full_carry_forward_item(
            queue_item,
            result,
            source_character,
            source.document,
            source.run_config,
            source_provenance,
            source_registry,
            target_registry,
        )
    relative = _safe_relative(
        result.get("path"), f"Carry-forward item {queue_item.queue_id!r} path"
    )
    for other_queue_id in target_seed_paths.get(relative.as_posix(), ()):
        if other_queue_id != queue_item.queue_id:
            raise AuthoringWorkbenchError(
                f"Carry-forward WAV path collides with {other_queue_id!r}"
            )
    source_audio = _within(source.output, relative, "Carry-forward source WAV")
    audio_payload = _read_file_bytes(source_audio, "carry-forward source WAV")
    audio_sha256 = hashlib.sha256(audio_payload).hexdigest()
    if audio_sha256 != _require_sha256(
        result.get("file_sha256"),
        f"Carry-forward item {queue_item.queue_id!r} WAV SHA-256",
    ):
        raise AuthoringWorkbenchError(
            f"Carry-forward source WAV changed for {queue_item.queue_id!r}"
        )
    target_audio = _within(
        staging / "generated-audio", relative, "Carry-forward target WAV"
    )
    if mode == "full-outcome":
        target_audio.parent.mkdir(parents=True, exist_ok=True)
        target_audio.write_bytes(audio_payload)
    elif not target_audio.is_file() or sha256_file(target_audio) != audio_sha256:
        raise AuthoringWorkbenchError(
            f"Carry-forward seed WAV differs for {queue_item.queue_id!r}"
        )
    carry_record = {
        "mode": mode,
        "source_workspace_id": source.document["workspace_id"],
        "source_state_sha256": source.state_sha256,
        "source_item_sha256": canonical_document_sha256(result),
        "audio_sha256": audio_sha256,
        "character": character,
    }
    copied_result = copy.deepcopy(result)
    copied_result["carry_forward"] = carry_record
    target_items[queue_item.queue_id] = copied_result
    return carry_record, (source_audio, audio_sha256), source_provenance


def _validate_failed_carry_forward_kind(
    strategy: str,
    failure: JsonDocument,
    text: str,
    fallback_authority: object | None,
    source_provider_attempts: object,
    source_repair_strategy: object,
) -> bool:
    if strategy == SENTENCE_BOUNDARY_SEGMENTATION:
        return not sentence_repair_matches_failure(failure, text)
    if strategy == INLINE_PAUSE_MARKER:
        return not inline_pause_matches_failure(failure, text)
    if strategy != OFFLINE_FALLBACK_BACKEND:
        return bool(failure.get("kind") != "missed_eos_audio_limit")
    attempts_exhausted = (
        isinstance(source_provider_attempts, int)
        and not isinstance(source_provider_attempts, bool)
        and source_provider_attempts >= MAX_BOUNDED_TOTAL_ATTEMPTS
    )
    speech_silence = (
        failure.get("kind") == "speech_silence"
        and source_repair_strategy in {None, BOUNDED_SEED_RETRY, INLINE_PAUSE_MARKER}
        and (
            fallback_authority is not None
            or inline_pause_matches_failure(failure, text)
        )
    )
    return not (
        (fallback_authority is not None or attempts_exhausted)
        and (failure.get("kind") == "missed_eos_audio_limit" or speech_silence)
    )


@dataclass(frozen=True)
class _CarryForwardFailure:
    result: JsonDocument
    failure: JsonDocument
    attempts: int
    source_model: str
    source_profile: str
    strategy: str
    fallback_authority: OfflineFallbackAuthority | None
    source_provider_attempts: object
    source_repair_strategy: object
    provider_attempts: int | None


def _validate_failed_carry_forward_source(
    source: _CarryForwardSource,
    selection: _CarryForwardSelection,
    queue_by_id: Mapping[str, VoiceGenerationQueueItem],
    authority_by_queue_id: Mapping[str, OfflineFallbackAuthority],
    queue_id: str,
) -> _CarryForwardFailure:
    if queue_id not in queue_by_id:
        raise AuthoringWorkbenchError(
            f"Failure repair references unknown queue item {queue_id!r}"
        )
    result = source.items.get(queue_id)
    if result is None or result.get("status") != "failed":
        raise AuthoringWorkbenchError(
            f"Failure repair requires a current failed source outcome for {queue_id!r}"
        )
    queue_item = queue_by_id[queue_id]
    failure = normalized_failure_record(result, text=queue_item.text)
    attempts = result.get("attempts")
    source_model = _required_text(
        result.get("model"), f"Offline fallback source model for {queue_id!r}"
    )
    source_profile = _required_text(
        result.get("generation_profile"),
        f"Offline fallback source profile for {queue_id!r}",
    )
    strategy = _required_text(
        selection.repair_policy.strategy_for(queue_id),
        f"Failure repair strategy for {queue_id!r}",
    )
    fallback_authority = authority_by_queue_id.get(queue_id)
    attempts_by_provider = result.get("attempts_by_provider")
    provider = result.get("provider")
    source_provider_attempts = (
        attempts_by_provider.get(provider, 0)
        if _is_json_document(attempts_by_provider) and isinstance(provider, str)
        else attempts
    )
    source_repair = result.get("failure_repair")
    source_repair_strategy = (
        source_repair.get("strategy") if _is_json_document(source_repair) else None
    )
    minimum_attempts = (
        MAX_BOUNDED_TOTAL_ATTEMPTS
        if strategy == OFFLINE_FALLBACK_BACKEND and fallback_authority is None
        else 1
    )
    if (
        strategy == SENTENCE_BOUNDARY_SEGMENTATION
        and SENTENCE_BOUNDARY_SEGMENTATION in failure_repair_history(result)
        or _validate_failed_carry_forward_kind(
            strategy,
            failure,
            queue_item.text,
            fallback_authority,
            source_provider_attempts,
            source_repair_strategy,
        )
        or not isinstance(attempts, int)
        or isinstance(attempts, bool)
        or attempts < minimum_attempts
        or result.get("provider") != source.run_config.get("backend")
        or (
            source.run_config.get("model") is not None
            and source_model != source.run_config.get("model")
        )
        or (
            source.run_config.get("generation_profile") is not None
            and source_profile != source.run_config.get("generation_profile")
        )
    ):
        raise AuthoringWorkbenchError(
            f"Failure-repair source is not a compatible typed backend failure for {queue_id!r}"
        )
    provider_attempts: int | None = None
    if strategy in {BOUNDED_SEED_RETRY, INLINE_PAUSE_MARKER}:
        provider_attempts_value = source_provider_attempts
        if (
            not isinstance(provider_attempts_value, int)
            or isinstance(provider_attempts_value, bool)
            or not 1 <= provider_attempts_value < 3
        ):
            raise AuthoringWorkbenchError(
                f"Bounded repair source attempts are exhausted for {queue_id!r}"
            )
        provider_attempts = provider_attempts_value
    return _CarryForwardFailure(
        result=result,
        failure=failure,
        attempts=attempts,
        source_model=source_model,
        source_profile=source_profile,
        strategy=strategy,
        fallback_authority=fallback_authority,
        source_provider_attempts=source_provider_attempts,
        source_repair_strategy=source_repair_strategy,
        provider_attempts=provider_attempts,
    )


def _carry_forward_failed_items(
    source: _CarryForwardSource,
    target_state: GenerationState,
    target_queue: VoiceGenerationQueue,
    selection: _CarryForwardSelection,
    authority_by_queue_id: Mapping[str, OfflineFallbackAuthority],
    source_registry: CharacterVoiceRegistry,
) -> list[JsonDocument]:
    queue_by_id = {item.queue_id: item for item in target_queue.items}
    target_items = _state_items(target_state)
    carried = []
    for queue_id in selection.failed_queue_ids:
        failed = _validate_failed_carry_forward_source(
            source, selection, queue_by_id, authority_by_queue_id, queue_id
        )
        result = failed.result
        queue_item = queue_by_id[queue_id]
        requested_character = synthesis_character_for_line(
            queue_item.speaker, queue_item.voice_character
        )
        effective_character = _required_text(
            result.get("voice_character", requested_character),
            f"Failure-repair source voice character for {queue_id!r}",
        )
        reference_character = (
            _required_text(
                source.document.get("narrator_character"),
                "Carry-forward source narrator character",
            )
            if effective_character == "Narrator"
            else effective_character
        )
        carry_record = {
            "mode": "failed-outcome",
            "source_workspace_id": source.document["workspace_id"],
            "source_state_sha256": source.state_sha256,
            "source_item_sha256": canonical_document_sha256(result),
            "character": effective_character,
            "source_provider": result["provider"],
            "source_model": failed.source_model,
            "source_generation_profile": failed.source_profile,
            "source_attempts": failed.attempts,
            "source_seed": result.get("seed"),
            "source_failure_kind": failed.failure["kind"],
            "source_voice_reference": _voice_reference_identity(
                source_registry, reference_character
            ),
        }
        if failed.source_repair_strategy is not None:
            carry_record["source_repair_strategy"] = failed.source_repair_strategy
        if failed.strategy == OFFLINE_FALLBACK_BACKEND:
            carry_record["source_provider_attempts"] = failed.source_provider_attempts
            if failed.fallback_authority is not None:
                carry_record["source_unresolved_authority"] = (
                    failed.fallback_authority.reference_record(queue_id)
                )
        if failed.strategy == BOUNDED_SEED_RETRY:
            carry_record["source_provider_attempts"] = failed.provider_attempts
        parent_carry = result.get("carry_forward")
        if isinstance(parent_carry, dict):
            carry_record["source_parent_carry_forward"] = copy.deepcopy(parent_carry)
        copied_result = copy.deepcopy(result)
        copied_result["carry_forward"] = carry_record
        target_items[queue_id] = copied_result
        carried.append({"queue_id": queue_id, **carry_record})
    return carried


def _validate_carry_forward_results(
    selection: _CarryForwardSelection, carried: Sequence[JsonDocument]
) -> None:
    if not carried:
        raise AuthoringWorkbenchError(
            "Carry-forward source has no terminal review outcomes for the selected characters"
        )
    unknown = set(selection.characters) - {value["character"] for value in carried}
    if unknown:
        raise AuthoringWorkbenchError(
            "Carry-forward has no terminal review outcomes for: "
            + ", ".join(sorted(unknown))
        )


@publication_errors(AuthoringWorkbenchError)
def _publish_carry_forward_staging(
    target_state_path: Path,
    target_state: GenerationState,
    source: _CarryForwardSource,
    snapshots: Iterable[WorkspaceSnapshot],
) -> None:
    write_generation_state(target_state_path, target_state)
    try:
        validate_generation_output(target_state_path)
    except BulkGenerationError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    if (
        generation_state_sha256(source.state_path, error_type=AuthoringWorkbenchError)
        != source.state_sha256
    ):
        raise AuthoringWorkbenchError(
            "Carry-forward source state changed before workspace publication"
        )
    for path, digest in snapshots:
        if not path.is_file() or file_sha256(path, error_type=OSError) != digest:
            raise AuthoringWorkbenchError(
                "Carry-forward source WAV changed before workspace publication"
            )


def _carry_forward_document(
    source: _CarryForwardSource,
    selection: _CarryForwardSelection,
    carried: Sequence[JsonDocument],
    authorities: Sequence[OfflineFallbackAuthority],
    authority_records: Sequence[JsonDocument],
) -> JsonDocument:
    document = {
        "schema": "vntts.authoring-carry-forward",
        "schema_version": 4
        if authorities
        else (3 if selection.failed_queue_ids else 1),
        "source_workspace_id": source.document["workspace_id"],
        "source_state_sha256": source.state_sha256,
        "characters": list(selection.characters),
        "items": carried,
    }
    if selection.failed_queue_ids:
        document["failed_queue_ids"] = list(selection.failed_queue_ids)
        document["source_run_config"] = source.document.get("run_config")
    if authorities:
        document["offline_fallback_authorities"] = authority_records
    return document


def _carry_forward_review_outcomes(
    source_workspace: str | Path | None,
    staging: Path,
    target_queue: VoiceGenerationQueue,
    *,
    import_id: str,
    voice_config: JsonDocument | None,
    run_config: JsonDocument,
    characters: Iterable[object] | None,
    failure_repair_policy: FailureRepairPolicy,
    failure_reference_binding: JsonDocument | None,
    offline_fallback_authorities: Iterable[str | Path] | None,
) -> tuple[JsonDocument | None, tuple[SelectedSource, ...]]:
    selection = _select_carry_forward_outcomes(
        source_workspace,
        characters,
        failure_repair_policy,
        offline_fallback_authorities,
    )
    if selection is None:
        return None, ()
    if source_workspace is None:
        raise AuthoringWorkbenchError(
            "Carry-forward outcomes require a source workspace"
        )
    source = _load_carry_forward_source(
        source_workspace,
        staging,
        target_queue,
        import_id=import_id,
        run_config=run_config,
        failure_reference_binding=failure_reference_binding,
        selection=selection,
    )
    authorities, authority_by_queue_id, authority_records, authority_sources = (
        _stage_offline_fallback_authorities(
            staging, source, selection, offline_fallback_authorities
        )
    )
    (
        target_state_path,
        target_state,
        target_seed,
        source_registry,
        target_registry,
        source_queue_overrides,
        target_queue_overrides,
    ) = _load_carry_forward_target(
        staging,
        staging / "queue.jsonl",
        voice_config,
        failure_reference_binding,
        source,
    )
    carried, snapshots = _carry_forward_reviewed_items(
        staging,
        target_queue,
        source,
        target_state,
        target_seed,
        selection,
        source_registry,
        target_registry,
        source_queue_overrides,
        target_queue_overrides,
    )
    carried.extend(
        _carry_forward_failed_items(
            source,
            target_state,
            target_queue,
            selection,
            authority_by_queue_id,
            source_registry,
        )
    )
    _validate_carry_forward_results(selection, carried)
    _publish_carry_forward_staging(target_state_path, target_state, source, snapshots)
    return (
        _carry_forward_document(
            source, selection, carried, authorities, authority_records
        ),
        authority_sources,
    )


def _same_seed_generation(seed_result: object, reviewed_result: JsonDocument) -> bool:
    if not isinstance(seed_result, dict):
        return False
    seed = copy.deepcopy(seed_result)
    reviewed = copy.deepcopy(reviewed_result)
    for value in (seed, reviewed):
        value.pop("carry_forward", None)
        value.pop("updated_at", None)
        value["status"] = "generated"
        value["review_status"] = "pending_review"
    return bool(seed == reviewed)


def _validate_full_carry_forward_item(
    queue_item: VoiceGenerationQueueItem,
    result: JsonDocument,
    character: str,
    source_document: WorkspaceDocument,
    run_config: JsonDocument,
    source_provenance: str,
    source_registry: CharacterVoiceRegistry,
    target_registry: CharacterVoiceRegistry,
) -> None:
    model = run_config.get("model")
    if run_config.get("backend") == "fish-s2-pro":
        from vntts.fish_model import fish_model_identity

        model = fish_model_identity(cast(str | None, model))
    expected = {
        "provider": run_config.get("backend"),
        "model": model,
        "generation_profile": run_config.get("generation_profile"),
        "voice_character": character,
        "prompt_sha256": NO_PROMPT_SHA256,
        "prompt_applied": False,
        "queue_annotations_sha256": canonical_document_sha256(
            queue_item.document.get("prompt_adapters") or {}
        ),
        "synthesis_provenance_sha256": source_provenance,
    }
    instruction = generation_item_instruction(
        queue_item, str(run_config.get("backend") or "")
    )
    expected["prompt_sha256"] = hashlib.sha256(
        (instruction or "").encode("utf-8")
    ).hexdigest()
    expected["prompt_applied"] = instruction is not None
    projection_values = run_config.get("audio_event_spoken_projection_queue_ids")
    projection_ids = (
        {value for value in projection_values if isinstance(value, str)}
        if isinstance(projection_values, (list, tuple))
        else set()
    )
    synthesis_text = queue_item.text
    text_transform = None
    if queue_item.queue_id in projection_ids:
        plan = audio_event_plan_for_record(queue_item)
        if not isinstance(plan, dict) or not plan.get("spoken_text"):
            raise AuthoringWorkbenchError(
                f"Carry-forward audio-event projection changed for {queue_item.queue_id!r}"
            )
        synthesis_text = plan["spoken_text"]
        text_transform = "audio-event-spoken-projection-v1"
    elif run_config.get("backend") == "fish-s2-pro":
        synthesis_text = fish_generation_text(synthesis_text)
        text_transform = FISH_AUDIO_EVENTS_TRANSFORM
    elif run_config.get("backend") in {"moss-tts", "qwen-tts"}:
        synthesis_text = normalize_short_trailing_ellipsis(synthesis_text)
        text_transform = "short-trailing-ellipsis-v1"
    expected["synthesis_text_sha256"] = hashlib.sha256(
        synthesis_text.encode("utf-8")
    ).hexdigest()
    expected["text_transform"] = text_transform
    mismatched = [
        field for field, value in expected.items() if result.get(field) != value
    ]
    if mismatched:
        raise AuthoringWorkbenchError(
            f"Carry-forward controls differ for {queue_item.queue_id!r}: "
            + ", ".join(mismatched)
        )
    source_voice = _voice_reference_identity(source_registry, character)
    target_voice = _voice_reference_identity(target_registry, character)
    if source_voice != target_voice:
        raise AuthoringWorkbenchError(
            f"Carry-forward voice references differ for {character!r}"
        )
    if _workspace_run_config_with_policy(
        source_document.get("run_config")
    ) != _workspace_run_config_with_policy(run_config):
        raise AuthoringWorkbenchError("Carry-forward run configuration changed")


def _workspace_generation_provenance(
    directory: Path, workspace: WorkspaceDocument
) -> str:
    run_config = _json_document(workspace.get("run_config"), "Workspace run config")
    backend = _required_text(run_config.get("backend"), "Generation backend")
    model = _required_text(run_config.get("model"), "Generation model")
    profile = _required_text(run_config.get("generation_profile"), "Generation profile")
    manifest = _selected_voice_manifest(directory, workspace)
    if manifest is None:
        raise AuthoringWorkbenchError("Carry-forward source has no voice manifest")
    registry = _workspace_voice_registry(directory, workspace)
    queue = _load_bound_workspace_queue(directory, workspace)
    queue_overrides = _workspace_queue_voice_overrides(directory, workspace)
    missing_voice_policy = _workspace_missing_voice_policy(workspace)
    failure_repair_policy = _workspace_failure_repair_policy(workspace)
    projection_ids = workspace_audio_event_spoken_projection_queue_ids(
        workspace, error_type=AuthoringWorkbenchError
    )
    narrator = _required_text(workspace.get("narrator_character"), "Narrator character")
    narrator_voice = registry.resolve(narrator)
    synthesis_character_overrides = narrator_fallback_overrides(
        queue, registry, narrator_voice, missing_voice_policy, backend, model_name=model
    )
    controls = _workspace_generation_controls(
        directory,
        workspace,
        manifest,
        model,
        narrator,
        narrator_voice,
        registry,
    )
    try:
        snapshots = snapshot_generation_control_files(controls)
    except BulkGenerationError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    synthesis_configuration = _workspace_synthesis_configuration(
        missing_voice_policy,
        failure_repair_policy,
        synthesis_character_overrides,
        projection_ids,
        queue_overrides,
    )
    if backend == "fish-s2-pro":
        from vntts.fish_model import fish_model_identity

        model = fish_model_identity(model)
    fingerprint: str = canonical_document_sha256(
        {
            "provider": backend,
            "model": model,
            "generation_profile": profile,
            "text_transform": (
                "audio-event-spoken-projection-v1"
                if projection_ids
                else (
                    FISH_AUDIO_EVENTS_TRANSFORM
                    if backend == "fish-s2-pro"
                    else (
                        "short-trailing-ellipsis-v1"
                        if backend in {"moss-tts", "qwen-tts"}
                        else None
                    )
                )
            ),
            **synthesis_configuration,
            "controls": [
                {"role": value["role"], "sha256": value["sha256"]}
                for value in snapshots
            ],
        }
    )
    return fingerprint


def _workspace_generation_controls(
    directory: Path,
    workspace: WorkspaceDocument,
    manifest: Path,
    model: str,
    narrator: str,
    narrator_voice: CharacterVoice | None,
    registry: CharacterVoiceRegistry,
) -> GenerationControls:
    controls: GenerationControls = {
        "voice_manifest": (manifest, sha256_control_path(manifest))
    }
    references = sorted(
        {
            path.resolve()
            for voice in registry.unique_voices()
            for path in voice.references
        },
        key=str,
    )
    for index, path in enumerate(references, start=1):
        controls[f"voice_reference:{index:04d}"] = (
            path,
            sha256_control_path(path),
        )
    runtime_binding = _failure_reference_runtime_binding(directory, workspace)
    if runtime_binding is not None:
        binding_path = (runtime_binding.directory / "binding.json").resolve()
        controls["failure_reference_binding"] = (
            binding_path,
            runtime_binding.controls[binding_path],
        )
        selected_paths = sorted(
            (path for path in runtime_binding.controls if path != binding_path),
            key=str,
        )
        for index, path in enumerate(selected_paths, start=1):
            controls[f"failure_reference_selected:{index:04d}"] = (
                path,
                runtime_binding.controls[path],
            )
    model_path = Path(model).expanduser()
    if model_path.exists():
        model_path = model_path.resolve()
        controls["model_artifact"] = (
            model_path,
            sha256_control_path(model_path),
        )
    if narrator_voice is not None and narrator_voice.references:
        reference = narrator_voice.references[0]
        controls[f"narrator_selection:{narrator}"] = (
            reference,
            sha256_control_path(reference),
        )
    return controls


def _workspace_synthesis_configuration(
    missing_voice_policy: MissingVoicePolicy,
    failure_repair_policy: FailureRepairPolicy,
    synthesis_character_overrides: Mapping[str, str],
    projection_ids: Iterable[str],
    queue_overrides: Mapping[str, str],
) -> JsonDocument:
    configuration: JsonDocument = {
        "missing_voice_policy": missing_voice_policy.to_document(),
        "synthesis_character_overrides": dict(
            sorted(synthesis_character_overrides.items())
        ),
        "failure_repair_policy": failure_repair_policy.to_document(),
    }
    if projection_ids:
        configuration["audio_event_spoken_projection_queue_ids"] = list(projection_ids)
    if queue_overrides:
        configuration["queue_voice_overrides_sha256"] = queue_voice_overrides_sha256(
            queue_overrides
        )
    return configuration


def _workspace_voice_registry(
    directory: Path, workspace: WorkspaceDocument
) -> CharacterVoiceRegistry:
    return load_workspace_voice_registry(
        directory,
        workspace,
        error_type=AuthoringWorkbenchError,
    )


def _registry_from_staged_voice(
    staging: Path,
    voice_config: JsonDocument | None,
    failure_reference_binding: JsonDocument | None = None,
) -> CharacterVoiceRegistry:
    if not isinstance(voice_config, dict):
        raise AuthoringWorkbenchError(
            "Carry-forward target requires a voice manifest snapshot"
        )
    manifest = _within(
        staging,
        _safe_relative(voice_config.get("path"), "Voice manifest snapshot"),
        "Voice manifest snapshot",
    )
    try:
        registry = CharacterVoiceRegistry.from_file(manifest)
    except VoiceManifestError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    runtime_binding = _failure_reference_runtime_binding(
        staging,
        {"failure_reference_binding": failure_reference_binding},
    )
    if runtime_binding is None:
        return registry
    try:
        return CharacterVoiceRegistry(
            (*registry.unique_voices(), *runtime_binding.voices)
        )
    except VoiceManifestError as error:
        raise AuthoringWorkbenchError(str(error)) from error


def _voice_reference_identity(
    registry: CharacterVoiceRegistry, character: str
) -> JsonDocument:
    voice = registry.resolve(character)
    if voice is None or not voice.references:
        raise AuthoringWorkbenchError(
            f"Carry-forward voice references are missing for {character!r}"
        )
    return {
        "character": voice.character,
        "speaker": voice.speaker,
        "aliases": list(voice.aliases),
        "references": [sha256_control_path(path) for path in voice.references],
    }


def _queue_voice_overrides_for_manifest(manifest: Path) -> dict[str, str]:
    try:
        document, entries = load_voice_manifest(manifest, allow_legacy=False)
        overrides: dict[str, str] = queue_voice_overrides_from_manifest(
            document, voices=entries
        )
        return overrides
    except (SourceReferenceBindingError, VoiceManifestError, OSError) as error:
        raise AuthoringWorkbenchError(
            f"Unable to load carry-forward queue voice bindings: {error}"
        ) from error


def _workspace_queue_voice_overrides(
    directory: Path, workspace: WorkspaceDocument
) -> dict[str, str]:
    overrides: dict[str, str] = load_workspace_queue_voice_overrides(
        directory,
        workspace,
        error_type=AuthoringWorkbenchError,
    )
    return overrides


def _read_file_bytes(path: str | Path, label: str) -> bytes:
    payload: bytes = read_regular_file(path, label, error_type=AuthoringWorkbenchError)
    return payload


def _validated_import_inventory(
    source: Path, manifest: JsonDocument
) -> tuple[ArtifactRecord, ...]:
    values = manifest.get("artifacts")
    if not isinstance(values, list) or not values:
        raise AuthoringWorkbenchError("Legacy import artifact inventory is missing")
    inventory: list[ArtifactRecord] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, dict):
            raise AuthoringWorkbenchError(
                "Legacy import artifact inventory is malformed"
            )
        relative = _safe_relative(value.get("path"), "Imported artifact path")
        digest = _require_sha256(value.get("sha256"), "Imported artifact SHA-256")
        path = _within(source, relative, "Imported artifact")
        if relative.as_posix() in seen:
            raise AuthoringWorkbenchError("Legacy import has duplicate artifact paths")
        seen.add(relative.as_posix())
        if not path.is_file() or sha256_file(path) != digest:
            raise AuthoringWorkbenchError(
                f"Imported artifact is missing or changed: {relative}"
            )
        inventory.append({"path": relative.as_posix(), "sha256": digest})
    return tuple(inventory)


def _validate_existing_workspace(
    destination: Path,
    *,
    import_id: str,
    import_sha256: str,
    source_fingerprint: str,
) -> None:
    _directory, workspace = _load_workspace(destination)
    source = workspace.get("source")
    expected = {
        "kind": "legacy-import",
        "import_id": import_id,
        "import_sha256": import_sha256,
        "source_fingerprint": source_fingerprint,
        "snapshot": "provenance/import.json",
    }
    if source != expected:
        raise AuthoringWorkbenchError(
            f"Workspace destination conflicts with another source: {destination}"
        )


def _legacy_narrator(manifest: JsonDocument) -> str:
    legacy = manifest.get("legacy_job")
    if isinstance(legacy, dict):
        value = legacy.get("narrator_character")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "Narrator"


def _copy_input_snapshots(
    staging: Path,
    *,
    story_index: str | Path | None,
    voice_manifest: str | Path | None,
    import_manifest: JsonDocument,
    queue: VoiceGenerationQueue,
) -> tuple[JsonDocument | None, JsonDocument | None, tuple[SelectedSource, ...]]:
    selected_sources: list[SelectedSource] = []
    story_config: JsonDocument | None = None
    if story_index is not None:
        source = Path(story_index).expanduser().resolve()
        payload, digest = _read_source_bytes(source, "story index")
        legacy_digest = _legacy_input_digest(import_manifest, "story_index")
        target = staging / "inputs" / "story-index.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        story_config = {
            "path": "inputs/story-index.jsonl",
            "sha256": digest,
            "legacy_sha256_at_import": legacy_digest,
            "matches_legacy": legacy_digest == digest if legacy_digest else None,
        }
        selected_sources.append((source, digest, "story index"))

    voice_config: JsonDocument | None = None
    if voice_manifest is not None:
        source = Path(voice_manifest).expanduser().resolve()
        payload, digest = _read_source_bytes(source, "voice manifest")
        legacy_digest = _legacy_input_digest(import_manifest, "voice_manifest")
        target = staging / "inputs" / "voice" / "manifest.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        try:
            document, entries = load_voice_manifest(target)
        except VoiceManifestError as error:
            raise AuthoringWorkbenchError(str(error)) from error
        for field in ("game", "language"):
            declared = document.get(field)
            if declared is not None and declared != queue.metadata.get(field):
                raise AuthoringWorkbenchError(
                    f"Selected voice manifest {field} does not match the queue"
                )
        controls: list[JsonDocument] = []
        seen: set[str] = set()
        for entry in entries:
            for value in entry.references:
                relative = _safe_relative(value, "Voice reference")
                key = relative.as_posix()
                if key in seen:
                    continue
                seen.add(key)
                reference_source = _within(
                    source.parent, relative, "Voice reference source"
                )
                reference_payload, reference_digest = _read_source_bytes(
                    reference_source, "voice reference"
                )
                reference_target = staging / "inputs" / "voice" / relative
                reference_target.parent.mkdir(parents=True, exist_ok=True)
                reference_target.write_bytes(reference_payload)
                control_path = (Path("inputs") / "voice" / relative).as_posix()
                controls.append({"path": control_path, "sha256": reference_digest})
                selected_sources.append(
                    (reference_source, reference_digest, "voice reference")
                )
        try:
            validate_reference_selection_provenance(target, document)
        except ReferenceSelectionError as error:
            raise AuthoringWorkbenchError(str(error)) from error
        voice_config = {
            "path": "inputs/voice/manifest.json",
            "sha256": digest,
            "controls": controls,
            "legacy_sha256_at_import": legacy_digest,
            "matches_legacy": legacy_digest == digest if legacy_digest else None,
        }
        selected_sources.append((source, digest, "voice manifest"))
    return story_config, voice_config, tuple(selected_sources)


def _copy_carry_forward_failure_reference_binding(
    staging: Path,
    source_workspace: str | Path | None,
    failure_queue_ids: Iterable[str],
) -> tuple[JsonDocument | None, tuple[SelectedSource, ...]]:
    selected = set(failure_queue_ids)
    if source_workspace is None or not selected:
        return None, ()
    source_directory, source_document = _load_workspace(source_workspace)
    runtime_binding = _failure_reference_runtime_binding(
        source_directory,
        source_document,
    )
    if runtime_binding is None or not (
        selected & set(runtime_binding.queue_voice_overrides)
    ):
        return None, ()
    config = _json_document(
        copy.deepcopy(source_document["failure_reference_binding"]),
        "Failure-reference binding",
    )
    snapshots: list[WorkspaceSnapshot] = []
    target = staging / "inputs" / "failure-reference-binding"
    _copy_workspace_tree_snapshot(runtime_binding.directory, target, snapshots)
    return config, tuple(
        (path, digest, "failure-reference binding") for path, digest in snapshots
    )


def _read_source_bytes(path: Path, label: str) -> tuple[bytes, str]:
    try:
        payload = read_regular_bytes(path)
    except OSError as error:
        raise AuthoringWorkbenchError(
            f"Unable to read {label} {path}: {error}"
        ) from error
    return payload, hashlib.sha256(payload).hexdigest()


@publication_errors(AuthoringWorkbenchError)
def _verify_selected_sources(selected_sources: Iterable[SelectedSource]) -> None:
    for path, digest, label in selected_sources:
        if not path.is_file() or file_sha256(path, error_type=OSError) != digest:
            raise AuthoringWorkbenchError(
                f"Selected {label} changed while workspace was being created"
            )


def _copy_workspace_tree_snapshot(
    source: str | Path,
    target: str | Path,
    snapshots: MutableSequence[WorkspaceSnapshot],
) -> None:
    copy_workspace_tree_snapshot(
        source,
        target,
        snapshots,
        error_type=AuthoringWorkbenchError,
    )


def _workspace_missing_voice_policy(workspace: WorkspaceDocument) -> MissingVoicePolicy:
    return workspace_missing_voice_policy(
        workspace,
        error_type=AuthoringWorkbenchError,
    )


def _selected_voice_manifest(
    directory: Path,
    workspace: WorkspaceDocument,
    selected: str | Path | None = None,
) -> Path | None:
    manifest: Path | None = selected_voice_manifest_path(
        directory,
        workspace,
        selected,
        error_type=AuthoringWorkbenchError,
    )
    return manifest


@publication_errors(AuthoringWorkbenchError)
def _verify_import_sources(
    source: Path,
    copied: Iterable[ArtifactRecord],
    import_path: Path,
    import_sha256: str,
) -> None:
    if not import_path.is_file() or sha256_file(import_path) != import_sha256:
        raise AuthoringWorkbenchError(
            "Immutable import manifest changed while workspace was being created"
        )
    for item in copied:
        path = _within(
            source,
            _safe_relative(item["path"], "Imported artifact"),
            "Imported artifact",
        )
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise AuthoringWorkbenchError(
                "Immutable import changed while workspace was being created"
            )


def _optional_text(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


__all__ = [
    "_CarryForwardSelection",
    "_CarryForwardSource",
    "_carry_forward_document",
    "_carry_forward_failed_items",
    "_carry_forward_review_outcomes",
    "_carry_forward_reviewed_item",
    "_carry_forward_reviewed_items",
    "_copy_carry_forward_failure_reference_binding",
    "_copy_input_snapshots",
    "_copy_workspace_tree_snapshot",
    "_failure_reference_runtime_binding",
    "_install_extended_generation_queue",
    "_legacy_narrator",
    "_load_carry_forward_source",
    "_load_carry_forward_target",
    "_optional_text",
    "_preserve_seed_generation_state",
    "_publish_carry_forward_staging",
    "_queue_voice_overrides_for_manifest",
    "_read_file_bytes",
    "_read_source_bytes",
    "_registry_from_staged_voice",
    "_same_seed_generation",
    "_select_carry_forward_outcomes",
    "_selected_voice_manifest",
    "_stage_offline_fallback_authorities",
    "_validate_carry_forward_results",
    "_validate_carry_forward_source_config",
    "_validate_existing_workspace",
    "_validate_failed_carry_forward_kind",
    "_validate_failed_carry_forward_source",
    "_validate_full_carry_forward_item",
    "_validated_import_inventory",
    "_verify_import_sources",
    "_verify_selected_sources",
    "_voice_reference_identity",
    "_workspace_generation_provenance",
    "_workspace_missing_voice_policy",
    "_workspace_queue_voice_overrides",
    "_workspace_voice_registry",
    "create_audio_event_composition_workspace",
    "create_failure_reference_workspace",
    "create_resume_workspace",
    "default_workspaces_root",
]
