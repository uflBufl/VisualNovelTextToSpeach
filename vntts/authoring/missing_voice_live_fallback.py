"""Atomically authorize an audited known-role live fallback cohort."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import TypedDict

from vntts_artifacts import VoiceGenerationQueue, VoiceGenerationQueueItem

from vntts.authoring.authority import canonical_document_sha256
from vntts.authoring.bulk_generation import (
    BulkGenerationError,
    BulkGenerationSourceChangedError,
)
from vntts.authoring.generation_lease import GenerationLease
from vntts.authoring.generation_manifest import GenerationVoiceManifest
from vntts.authoring.generation_state import (
    LIVE_FALLBACK_MISSING_VOICE_EVIDENCE_VERSION,
    MISSING_VOICE_LIVE_FALLBACK_EVIDENCE_SCHEMA,
    generation_state_sha256,
    live_fallback_decision,
    load_generation_queue_snapshot,
    load_generation_state_object_snapshot,
    validate_generation_state_snapshot,
    write_generation_state,
)
from vntts.authoring.missing_voice_reuse import (
    MissingVoiceReuseError,
    _validate_plan,
)
from vntts.authoring.missing_voice_reuse_binding import (
    MISSING_VOICE_REUSE_DECISION_SCHEMA,
    MissingVoiceReuseBindingError,
    _validate_binding_bundle,
)
from vntts.authoring.workbench_contracts import VoiceControl, verify_voice_controls
from vntts.authoring.workspace_authority import (
    load_workspace_transfer_inputs,
    requires_stable_workspace_state,
    validate_workspace_state_extensions,
)
from vntts.authoring.workspace_foundation import (
    load_json_object,
    load_json_object_snapshot,
)
from vntts.authoring.workspace_state import (
    check_generation_artifacts,
    share_workspace_generation_state,
    shared_workspace_state_reads,
)
from vntts.authoring.workspace_voice_runtime import WorkspaceVoiceRouting
from vntts.document_identity import file_sha256
from vntts.json_types import has_schema_version
from vntts.process_status import process_is_alive
from vntts.voices import synthesis_character_for_line

AUTOMATIC_UNRESOLVED_ORIGIN = "automatic_no_complete_candidate"
JsonObject = dict[str, object]


class MissingVoiceAuthority(TypedDict):
    decision: JsonObject
    decision_sha256: str
    bundle: JsonObject
    bundle_sha256: str
    plan: Mapping[str, object]
    files: dict[Path, str]
    manifest: GenerationVoiceManifest


@dataclass(frozen=True)
class MissingVoiceWorkspace:
    directory: Path
    document: JsonObject
    document_sha256: str
    queue: VoiceGenerationQueue
    queue_sha256: str
    queue_by_id: dict[str, VoiceGenerationQueueItem]
    state: JsonObject
    state_sha256: str
    routing: WorkspaceVoiceRouting | None
    controls: tuple[VoiceControl, ...]

    def assert_current(self, error_type: type[Exception]) -> None:
        verify_voice_controls(self.controls, final=True)
        for name, digest in (
            ("workspace.json", self.document_sha256),
            ("queue.jsonl", self.queue_sha256),
        ):
            path = self.directory / name
            if path.is_symlink() or file_sha256(path, error_type=error_type) != digest:
                raise error_type(f"Workspace {name} was modified")
        output = self.directory / "generated-audio"
        if generation_state_sha256(
            output / "generation-state.sqlite3", error_type=error_type
        ) != self.state_sha256 or any(output.rglob("*.partial.wav")):
            raise error_type("Workspace generation state changed")


def load_missing_voice_workspace(
    workspace: Path, label: str, error_type: type[Exception]
) -> MissingVoiceWorkspace:
    document, digest, _, queue_file, voices = load_workspace_transfer_inputs(workspace)
    output = workspace / "generated-audio"
    state, state_sha256, payload = load_generation_state_object_snapshot(
        output / "generation-state.sqlite3", "generation state", error_type=error_type
    )
    if state.get("active") is not None:
        raise error_type(f"{label} requires an inactive workspace")
    if requires_stable_workspace_state(document):
        check_generation_artifacts(output, label, error_type)
    elif any(output.rglob("*.partial.wav")):
        raise error_type(f"{label} requires an inactive workspace")
    try:
        queue = load_generation_queue_snapshot(queue_file.path, queue_file.payload)
        validate_generation_state_snapshot(state, output, queue, queue_file.sha256)
    except BulkGenerationError as error:
        raise error_type(str(error)) from error
    # Extensions may borrow the audited rows. Never expose mutable fallback
    # decisions to an enclosing workbench read.
    with shared_workspace_state_reads(fresh=True):
        share_workspace_generation_state(
            workspace, document, (queue, state, payload, state_sha256), inactive=True
        )
        validate_workspace_state_extensions(
            workspace, document, state, recordings_audited=True, voices=voices
        )
    return MissingVoiceWorkspace(
        workspace,
        document,
        digest,
        queue,
        queue_file.sha256,
        {item.queue_id: item for item in queue.items},
        state,
        state_sha256,
        voices.routing if voices else None,
        voices.controls if voices else (),
    )


class MissingVoiceLiveFallbackError(RuntimeError):
    """An audited missing-voice cohort cannot become one live fallback batch."""


@dataclass(frozen=True)
class MissingVoiceLiveFallbackResult:
    workspace: Path
    character: str
    narrator_character: str
    target_count: int
    cohort_count: int
    batch_id: str
    authority_decision_id: str
    state_sha256_before: str
    state_sha256_after: str
    applied: bool
    created: bool

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "workspace": str(self.workspace)}


_file_sha256 = partial(file_sha256, error_type=MissingVoiceLiveFallbackError)


def authorize_missing_voice_live_fallback(
    workspace: str | Path,
    authority_directory: str | Path,
    character: str,
    *,
    accept_known_role_narrator_fallback: bool = False,
) -> MissingVoiceLiveFallbackResult:
    """Validate, then optionally commit, one exact zero-override cohort batch."""
    workspace = Path(workspace).expanduser().resolve()
    authority_directory = Path(authority_directory).expanduser().resolve()
    character = _required_text(character, "Missing-voice fallback character")
    state_path = workspace / "generated-audio/generation-state.sqlite3"
    snapshot = load_missing_voice_workspace(
        workspace, "Missing-voice fallback", MissingVoiceLiveFallbackError
    )
    workspace_document, workspace_sha256 = snapshot.document, snapshot.document_sha256
    narrator_character = _required_text(
        workspace_document.get("narrator_character"), "Configured narrator character"
    )
    queue, queue_sha256 = snapshot.queue, snapshot.queue_sha256
    queue_by_id = snapshot.queue_by_id
    state, state_sha256 = snapshot.state, snapshot.state_sha256
    authority = _load_authority(authority_directory)
    plan = authority["plan"]
    authority_decision = authority["decision"]
    binding = _object_field(
        authority_decision, "binding", "Missing-voice fallback binding"
    )
    plan_source = _object_field(plan, "source", "Missing-voice fallback plan source")
    authority_bundle = authority["bundle"]
    authority_decision_id = _text_field(
        authority_decision, "decision_id", "Missing-voice fallback decision ID"
    )
    targets, target_ids = _validated_targets(plan, binding, character, queue_by_id)
    source_workspace = Path(
        _text_field(plan_source, "workspace", "Missing-voice fallback source workspace")
    ).resolve()
    source_document = (
        workspace_document
        if source_workspace == workspace
        else _read_json(source_workspace / "workspace.json", "source workspace")
    )
    if (
        workspace_document.get("source") != source_document.get("source")
        or queue_sha256
        != _text_field(plan_source, "queue_sha256", "Missing-voice fallback queue")
        or binding.get("source_workspace_id")
        != _text_field(plan_source, "workspace_id", "Missing-voice fallback source")
        or binding.get("source_workspace_sha256")
        != _text_field(plan_source, "workspace_sha256", "Missing-voice fallback source")
    ):
        raise MissingVoiceLiveFallbackError(
            "Missing-voice fallback workspace differs from its audited source"
        )

    state_items = _object_field(state, "items", "Generation state items")
    existing = [state_items.get(queue_id) for queue_id in target_ids]
    already_applied = _existing_batch_id(
        existing,
        targets,
        authority,
        character,
        narrator_character,
    )
    if already_applied is not None:
        snapshot.assert_current(MissingVoiceLiveFallbackError)
        return MissingVoiceLiveFallbackResult(
            workspace,
            character,
            narrator_character,
            len(targets),
            len({target["cohort_id"] for target in targets}),
            already_applied,
            authority_decision_id,
            state_sha256,
            state_sha256,
            applied=True,
            created=False,
        )
    if any(value is not None for value in existing):
        raise MissingVoiceLiveFallbackError(
            "Missing-voice fallback target scope is stale or partially applied"
        )

    batch_body = {
        "schema": "vntts.authoring-missing-voice-live-fallback-batch",
        "schema_version": 1,
        "workspace_id": workspace_document["workspace_id"],
        "workspace_sha256": workspace_sha256,
        "state_sha256": state_sha256,
        "queue_sha256": queue_sha256,
        "authority_bundle_id": _text_field(
            authority_bundle, "bundle_id", "Missing-voice fallback bundle ID"
        ),
        "authority_bundle_sha256": authority["bundle_sha256"],
        "authority_decision_id": authority_decision_id,
        "authority_decision_sha256": authority["decision_sha256"],
        "plan_id": _text_field(plan, "plan_id", "Missing-voice fallback plan ID"),
        "character": character,
        "configured_narrator_character": narrator_character,
        "provider": "pocket-tts",
        "model": "pocket-tts",
        "generation_profile": "default",
        "queue_ids": target_ids,
    }
    batch_id = canonical_document_sha256(batch_body)
    if not accept_known_role_narrator_fallback:
        snapshot.assert_current(MissingVoiceLiveFallbackError)
        return MissingVoiceLiveFallbackResult(
            workspace,
            character,
            narrator_character,
            len(targets),
            len({target["cohort_id"] for target in targets}),
            batch_id,
            authority_decision_id,
            state_sha256,
            state_sha256,
            applied=False,
            created=False,
        )

    decided_at = datetime.now(timezone.utc).isoformat()
    for queue_id, target in zip(target_ids, targets, strict=True):
        queue_item = queue_by_id[queue_id]
        evidence = {
            "schema": MISSING_VOICE_LIVE_FALLBACK_EVIDENCE_SCHEMA,
            "schema_version": 1,
            "authority_bundle_id": _text_field(
                authority_bundle, "bundle_id", "Missing-voice fallback bundle ID"
            ),
            "authority_bundle_sha256": authority["bundle_sha256"],
            "authority_decision_id": authority_decision_id,
            "authority_decision_sha256": authority["decision_sha256"],
            "plan_id": _text_field(plan, "plan_id", "Missing-voice fallback plan ID"),
            "source_workspace_id": _text_field(
                plan_source, "workspace_id", "Missing-voice fallback source"
            ),
            "source_workspace_sha256": _text_field(
                plan_source, "workspace_sha256", "Missing-voice fallback source"
            ),
            "cohort_id": _text_field(target, "cohort_id", "Fallback target cohort ID"),
            "queue_id": queue_id,
            "decision_origin": AUTOMATIC_UNRESOLVED_ORIGIN,
            "requested_voice_character": character,
            "configured_narrator_character": narrator_character,
            "batch_id": batch_id,
        }
        decision = live_fallback_decision(
            schema_version=LIVE_FALLBACK_MISSING_VOICE_EVIDENCE_VERSION,
            reason="reference_unavailable_after_audit",
            queue_id=queue_id,
            line_id=queue_item.line_id,
            text_sha256=queue_item.text_sha256,
            speaker=queue_item.speaker,
            requested_voice_character=character,
            previous_result_sha256=None,
            decided_at=decided_at,
            evidence=evidence,
        )
        state_items[queue_id] = {
            "status": "live_fallback",
            "review_status": "live_fallback",
            "attempts": 0,
            "line_id": queue_item.line_id,
            "text_sha256": queue_item.text_sha256,
            "speaker": queue_item.speaker,
            "requested_voice_character": character,
            "voice_character": character,
            "live_fallback": decision,
            "updated_at": decided_at,
        }
    try:
        with GenerationLease(
            state_path.parent,
            queue_sha256,
            process_checker=process_is_alive,
        ) as lease:
            # A recording can change without altering the database while the
            # review bundle is being checked. Audit the proposed state under lease.
            validate_generation_state_snapshot(
                state, state_path.parent, queue, queue_sha256
            )
            for path, digest in authority["files"].items():
                if not path.is_file() or _file_sha256(path) != digest:
                    raise BulkGenerationSourceChangedError(
                        "Missing-voice fallback authority changed before commit"
                    )
            snapshot.assert_current(MissingVoiceLiveFallbackError)
            lease.assert_owned()
            write_generation_state(
                state_path,
                state,
                changed_items=tuple(target_ids),
                controls_unchanged=True,
            )
            try:
                lease.assert_owned()
            except BulkGenerationError as error:
                raise BulkGenerationError(
                    f"Missing-voice fallback decision was saved, but lease ownership changed: {error}"
                ) from error
            lease.mark_committed()
            committed_state_sha256 = _file_sha256(state_path)
    except BulkGenerationError as error:
        raise MissingVoiceLiveFallbackError(str(error)) from error
    return MissingVoiceLiveFallbackResult(
        workspace,
        character,
        narrator_character,
        len(targets),
        len({target["cohort_id"] for target in targets}),
        batch_id,
        authority_decision_id,
        state_sha256,
        committed_state_sha256,
        applied=True,
        created=True,
    )


def _load_authority(directory: Path) -> MissingVoiceAuthority:
    if not directory.is_dir():
        raise MissingVoiceLiveFallbackError(
            "Missing-voice fallback authority directory is missing"
        )
    decision_path = directory / "decision.json"
    bundle_path = directory / "bundle.json"
    decision, decision_sha256, _ = load_json_object_snapshot(
        decision_path,
        "missing-voice decision",
        error_type=MissingVoiceLiveFallbackError,
    )
    expected_fields = {
        "schema",
        "schema_version",
        "plan_path",
        "plan_sha256",
        "session_path",
        "binding",
        "decision_id",
    }
    if (
        set(decision) != expected_fields
        or decision.get("schema") != MISSING_VOICE_REUSE_DECISION_SCHEMA
        or not has_schema_version(decision, 1)
        or decision.get("decision_id")
        != canonical_document_sha256(
            {key: value for key, value in decision.items() if key != "decision_id"}
        )
    ):
        raise MissingVoiceLiveFallbackError(
            "Missing-voice fallback decision identity is invalid"
        )
    plan_path = (
        Path(_text_field(decision, "plan_path", "Missing-voice fallback plan path"))
        .expanduser()
        .resolve()
    )
    session_path = (
        Path(
            _text_field(decision, "session_path", "Missing-voice fallback session path")
        )
        .expanduser()
        .resolve()
    )
    plan_document, plan_sha256, _ = load_json_object_snapshot(
        plan_path, "missing-voice reuse plan", error_type=MissingVoiceLiveFallbackError
    )
    if plan_sha256 != _text_field(
        decision, "plan_sha256", "Missing-voice fallback plan checksum"
    ):
        raise MissingVoiceLiveFallbackError(
            "Missing-voice fallback plan authority changed"
        )
    binding = decision.get("binding")
    if (
        not session_path.is_file()
        or not isinstance(binding, dict)
        or _file_sha256(session_path) != binding.get("review_session_sha256")
    ):
        raise MissingVoiceLiveFallbackError(
            "Missing-voice fallback review session authority changed"
        )
    try:
        plan = _validate_plan(plan_document)
        checked = _validate_binding_bundle(
            directory, plan, binding, decision_snapshot=(decision, decision_sha256)
        )
    except (MissingVoiceReuseError, MissingVoiceReuseBindingError) as error:
        raise MissingVoiceLiveFallbackError(str(error)) from error
    return {
        "decision": decision,
        "decision_sha256": decision_sha256,
        "bundle": checked.document,
        "bundle_sha256": checked.files[bundle_path],
        "plan": plan,
        "files": checked.files,
        "manifest": checked.manifest,
    }


def _validated_targets(
    plan: Mapping[str, object],
    binding: dict[str, object],
    character: str,
    queue_by_id: dict[str, VoiceGenerationQueueItem],
) -> tuple[list[JsonObject], list[str]]:
    if (
        plan.get("target_mode") is not None
        or binding.get("mode") != "approved_cohort_reuse"
        or binding.get("queue_voice_overrides") != {}
        or binding.get("selected_candidates") != []
        or binding.get("plan_id")
        != _text_field(plan, "plan_id", "Missing-voice fallback plan ID")
    ):
        raise MissingVoiceLiveFallbackError(
            "Missing-voice fallback requires an unresolved missing-role authority"
        )
    decision_by_cohort: dict[str, set[str]] = {}
    authority_ids: list[str] = []
    for decision in _object_list(
        binding.get("decisions"), "Missing-voice fallback decisions"
    ):
        if (
            not isinstance(decision, dict)
            or decision.get("decision") != "neither"
            or decision.get("review_decision_origin") != AUTOMATIC_UNRESOLVED_ORIGIN
        ):
            raise MissingVoiceLiveFallbackError(
                "Missing-voice fallback authority is not automatically unresolved"
            )
        cohort_id = _text_field(
            decision, "cohort_id", "Missing-voice fallback cohort ID"
        )
        if cohort_id in decision_by_cohort:
            raise MissingVoiceLiveFallbackError(
                "Missing-voice fallback authority cohort is duplicated"
            )
        queue_ids = _text_list(
            decision.get("queue_ids"), "Missing-voice fallback cohort queue IDs"
        )
        if queue_ids != sorted(set(queue_ids)) or not queue_ids:
            raise MissingVoiceLiveFallbackError(
                "Missing-voice fallback authority scope is malformed"
            )
        decision_by_cohort[cohort_id] = set(queue_ids)
        authority_ids.extend(queue_ids)
    targets = sorted(
        _object_list(plan.get("targets"), "Missing-voice fallback targets"),
        key=lambda value: _text_field(
            value, "queue_id", "Missing-voice fallback target queue ID"
        ),
    )
    target_ids = [
        _text_field(target, "queue_id", "Missing-voice fallback target queue ID")
        for target in targets
    ]
    if (
        len(authority_ids) != len(set(authority_ids))
        or sorted(authority_ids) != target_ids
    ):
        raise MissingVoiceLiveFallbackError(
            "Missing-voice fallback authority does not cover the exact plan scope"
        )
    for queue_id, target in zip(target_ids, targets, strict=True):
        queue_item = queue_by_id.get(queue_id)
        if (
            target.get("state") != "absent"
            or target.get("voice_binding_status") != "missing"
            or target.get("declared_voice_character") != character
            or queue_id
            not in decision_by_cohort.get(
                _text_field(
                    target, "cohort_id", "Missing-voice fallback target cohort ID"
                ),
                set(),
            )
            or queue_item is None
            or queue_item.line_id
            != _text_field(target, "line_id", "Missing-voice fallback target line ID")
            or queue_item.text_sha256
            != _text_field(
                target, "text_sha256", "Missing-voice fallback target text checksum"
            )
            or queue_item.speaker
            != _text_field(target, "speaker", "Missing-voice fallback target speaker")
            or synthesis_character_for_line(
                queue_item.speaker, queue_item.voice_character
            )
            != character
        ):
            raise MissingVoiceLiveFallbackError(
                f"Missing-voice fallback target is stale or has the wrong role: {queue_id!r}"
            )
    return targets, target_ids


def _existing_batch_id(
    existing: list[object],
    targets: list[JsonObject],
    authority: MissingVoiceAuthority,
    character: str,
    narrator_character: str,
) -> str | None:
    present = [value is not None for value in existing]
    if not any(present):
        return None
    if not all(present):
        raise MissingVoiceLiveFallbackError(
            "Missing-voice fallback target scope is partially applied"
        )
    batch_ids = set()
    for item, target in zip(existing, targets, strict=True):
        decision = item.get("live_fallback") if isinstance(item, dict) else None
        evidence = decision.get("evidence") if isinstance(decision, dict) else None
        if (
            not isinstance(item, dict)
            or not isinstance(decision, dict)
            or not isinstance(evidence, dict)
            or item.get("status") != "live_fallback"
            or item.get("review_status") != "live_fallback"
            or decision.get("schema_version")
            != LIVE_FALLBACK_MISSING_VOICE_EVIDENCE_VERSION
            or decision.get("queue_id")
            != _text_field(target, "queue_id", "Missing-voice fallback target queue ID")
            or decision.get("requested_voice_character") != character
            or evidence.get("authority_bundle_id")
            != _text_field(
                authority["bundle"], "bundle_id", "Missing-voice fallback bundle ID"
            )
            or evidence.get("authority_bundle_sha256") != authority["bundle_sha256"]
            or evidence.get("authority_decision_id")
            != _text_field(
                authority["decision"],
                "decision_id",
                "Missing-voice fallback decision ID",
            )
            or evidence.get("authority_decision_sha256") != authority["decision_sha256"]
            or evidence.get("plan_id")
            != _text_field(
                authority["plan"], "plan_id", "Missing-voice fallback plan ID"
            )
            or evidence.get("source_workspace_id")
            != _text_field(
                _object_field(
                    authority["plan"], "source", "Missing-voice fallback plan source"
                ),
                "workspace_id",
                "Missing-voice fallback source",
            )
            or evidence.get("source_workspace_sha256")
            != _text_field(
                _object_field(
                    authority["plan"], "source", "Missing-voice fallback plan source"
                ),
                "workspace_sha256",
                "Missing-voice fallback source",
            )
            or evidence.get("cohort_id")
            != _text_field(
                target, "cohort_id", "Missing-voice fallback target cohort ID"
            )
            or evidence.get("decision_origin") != AUTOMATIC_UNRESOLVED_ORIGIN
            or evidence.get("requested_voice_character") != character
            or evidence.get("configured_narrator_character") != narrator_character
        ):
            raise MissingVoiceLiveFallbackError(
                "Missing-voice fallback target has conflicting terminal authority"
            )
        batch_ids.add(evidence.get("batch_id"))
    if len(batch_ids) != 1:
        raise MissingVoiceLiveFallbackError(
            "Missing-voice fallback target scope contains multiple batches"
        )
    batch_id = next(iter(batch_ids))
    if not isinstance(batch_id, str):
        raise MissingVoiceLiveFallbackError(
            "Missing-voice fallback batch ID is invalid"
        )
    return batch_id


def _read_json(path: str | Path, label: str) -> dict[str, object]:
    return load_json_object(path, label, error_type=MissingVoiceLiveFallbackError)


def _required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MissingVoiceLiveFallbackError(f"{label} must be non-empty text")
    return value.strip()


def _object_field(document: Mapping[str, object], field: str, label: str) -> JsonObject:
    value = document.get(field)
    if not isinstance(value, dict):
        raise MissingVoiceLiveFallbackError(f"{label} is invalid")
    return value


def _object_list(value: object, label: str) -> list[JsonObject]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise MissingVoiceLiveFallbackError(f"{label} is invalid")
    return value


def _text_field(document: Mapping[str, object], field: str, label: str) -> str:
    return _required_text(document.get(field), label)


def _text_list(value: object, label: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise MissingVoiceLiveFallbackError(f"{label} is invalid")
    return value


__all__ = [
    "MissingVoiceLiveFallbackError",
    "MissingVoiceLiveFallbackResult",
    "authorize_missing_voice_live_fallback",
]
