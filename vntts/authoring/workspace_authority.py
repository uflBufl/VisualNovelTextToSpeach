"""Validated workspace loading and provenance contracts."""

from __future__ import annotations

import importlib
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from re import Match
from typing import TypeAlias, cast

from vntts_artifacts.voice_generation_queue import VoiceGenerationQueue
from vntts_artifacts.voice_manifest import VoiceManifestError

import vntts.authoring.legacy_import as legacy_import
from vntts.authoring.audio_event_workspace import (
    AudioEventWorkspaceError,
    validate_audio_event_composition_workspace,
)
from vntts.authoring.authority import AuthoritySnapshot, canonical_document_sha256
from vntts.authoring.bulk_generation import (
    BulkGenerationError,
    JsonDocument,
    load_generation_state,
)
from vntts.authoring.failure_reference_binding_records import (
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
from vntts.authoring.generation_manifest import GenerationVoiceManifest
from vntts.authoring.generation_state import (
    StateItems,
    generation_state_sha256,
    load_generation_queue_snapshot,
    load_generation_state_from_snapshot,
    load_generation_state_object_snapshot,
)
from vntts.authoring.offline_fallback_authority import (
    OfflineFallbackAuthority,
    OfflineFallbackAuthorityError,
    validate_offline_fallback_authority_records,
)
from vntts.authoring.publication import publication_errors
from vntts.authoring.queue_extension import (
    WORKSPACE_SCHEMA as QUEUE_EXTENSION_WORKSPACE_SCHEMA,
)
from vntts.authoring.queue_extension import (
    WORKSPACE_VERSION as QUEUE_EXTENSION_WORKSPACE_VERSION,
)
from vntts.authoring.queue_extension import (
    QueueExtensionError,
    validate_additive_generation_queue,
)
from vntts.authoring.terminal_conflict_records import (
    is_terminal_review_outcome as _terminal_review_outcome,
)
from vntts.authoring.workbench_contracts import (
    WORKSPACE_SCHEMA,
    WORKSPACE_VERSION,
    AuthoringWorkbenchError,
    VoiceControl,
    _read_bound_bytes,
)
from vntts.authoring.workspace_config import (
    normalize_workspace_run_config,
    workspace_failure_repair_policy,
    workspace_queue_sha256,
    workspace_successor_config_fingerprint,
)
from vntts.authoring.workspace_foundation import (
    contained_path,
    contained_regular_file,
    load_json_object,
    load_json_object_snapshot,
    require_sha256,
    safe_relative_path,
)
from vntts.authoring.workspace_state import (
    audit_workspace_recordings,
    cached_workspace_generation_state,
    load_stable_workspace_generation_state,
    share_workspace_generation_state,
    shared_workspace_state_reads,
)
from vntts.authoring.workspace_voice_runtime import CheckedWorkspaceVoices
from vntts.content_revision import SourceSignature, reusable_file_signature
from vntts.document_identity import sha256_file
from vntts.json_types import (
    has_schema_version as _has_exact_schema_version,
)
from vntts.json_types import (
    is_json_object as _is_json_document,
)

WorkspaceDocument: TypeAlias = JsonDocument
ImportSnapshot: TypeAlias = JsonDocument
GenerationState: TypeAlias = JsonDocument
WorkspaceLoad: TypeAlias = tuple[Path, WorkspaceDocument, CheckedWorkspaceVoices | None]
CarryForwardAuthorities: TypeAlias = Mapping[str, OfflineFallbackAuthority]


def _json_document(value: object, message: str) -> JsonDocument:
    if not _is_json_document(value):
        raise AuthoringWorkbenchError(message)
    return value


def _load_bound_workspace_queue(
    directory: Path, workspace: WorkspaceDocument
) -> VoiceGenerationQueue:
    queue_digest = workspace_queue_sha256(workspace, error_type=AuthoringWorkbenchError)
    path = directory / "queue.jsonl"
    payload = _read_bound_bytes(path, queue_digest, "Workspace queue")
    try:
        return load_generation_queue_snapshot(path, payload)
    except BulkGenerationError as error:
        raise AuthoringWorkbenchError(str(error)) from error


def _parse_history_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed


def _load_workspace(workspace_directory: str | Path) -> WorkspaceLoad:
    with shared_workspace_state_reads():
        return _load_workspace_scoped(workspace_directory)


@publication_errors(AuthoringWorkbenchError)
def _load_workspace_scoped(workspace_directory: str | Path) -> WorkspaceLoad:
    directory = Path(workspace_directory).expanduser().resolve()
    workspace, match, snapshot, expected_import_id, expected_seed = (
        _load_workspace_identity(directory)
    )
    narrator, run_config, queue_digest = _validate_workspace_layout(
        directory, workspace, snapshot, expected_import_id, expected_seed
    )
    voices = _validate_workspace_input_config(directory, workspace, snapshot)
    state, state_sha256, queue_signature = _load_workspace_validation_state(
        directory, workspace
    )
    validate_workspace_state_extensions(
        directory, workspace, state, recordings_audited=state is not None, voices=voices
    )
    _validate_workspace_config_identity(
        workspace, match, expected_import_id, narrator, run_config
    )
    # Only a fresh state load has checked the live queue bytes. Stream the
    # digest for metadata, cached states and files without a reusable identity.
    queue_path = directory / "queue.jsonl"
    if (
        queue_signature is None
        or reusable_file_signature(queue_path) != queue_signature
    ):
        if queue_path.is_symlink() or sha256_file(queue_path) != queue_digest:
            raise AuthoringWorkbenchError("Workspace immutable queue was modified")
    if (
        state_sha256 is not None
        and generation_state_sha256(
            directory / "generated-audio/generation-state.sqlite3",
            error_type=AuthoringWorkbenchError,
        )
        != state_sha256
    ):
        raise AuthoringWorkbenchError("Workspace generation state changed while loaded")
    return directory, workspace, voices


@publication_errors(AuthoringWorkbenchError)
def load_workspace_transfer_inputs(
    directory: Path,
) -> tuple[WorkspaceDocument, str, bytes, AuthoritySnapshot]:
    """Bind the base inputs. State extensions require the later recording audit."""
    document, digest, payload = _load_json_snapshot(
        directory / "workspace.json", "authoring workspace"
    )
    workspace, match, snapshot, import_id, seed = _load_workspace_identity(
        directory, document
    )
    narrator, config, queue_digest = _validate_workspace_layout(
        directory, workspace, snapshot, import_id, seed
    )
    queue_path = directory / "queue.jsonl"
    queue = AuthoritySnapshot(
        queue_path,
        _read_bound_bytes(queue_path, queue_digest, "Workspace immutable queue"),
        queue_digest,
    )
    _validate_workspace_input_config(directory, workspace, snapshot)
    _validate_workspace_config_identity(workspace, match, import_id, narrator, config)
    return workspace, digest, payload, queue


def _load_workspace_identity(
    directory: Path,
    document: WorkspaceDocument | None = None,
) -> tuple[WorkspaceDocument, Match[str], ImportSnapshot, str, list[JsonDocument]]:
    workspace, match, source, expected_import_id = _load_workspace_document(
        directory, document
    )
    snapshot, snapshot_sha256 = _load_workspace_import_snapshot(
        directory, source, expected_import_id
    )
    artifacts = snapshot.get("artifacts")
    artifact_values = artifacts if isinstance(artifacts, list) else []
    expected_seed: list[JsonDocument] = [
        {"path": "provenance/import.json", "sha256": snapshot_sha256}
    ]
    expected_seed.extend(
        {"path": value["path"], "sha256": value["sha256"]}
        for value in artifact_values
        if _is_json_document(value)
        and (
            value.get("path") == "queue.jsonl"
            or str(value.get("path", "")).startswith("generated-audio/")
        )
    )
    if workspace.get("seed_inventory") != expected_seed:
        raise AuthoringWorkbenchError("Workspace seed inventory was modified")
    return workspace, match, snapshot, expected_import_id, expected_seed


def _load_workspace_document(
    directory: Path,
    workspace: WorkspaceDocument | None = None,
) -> tuple[WorkspaceDocument, Match[str], JsonDocument, str]:
    workspace_path = directory / "workspace.json"
    if workspace_path.is_symlink():
        raise AuthoringWorkbenchError("Workspace document must not be a symlink")
    if workspace is None:
        workspace = _load_json(workspace_path, "authoring workspace")
    if workspace.get("schema") != WORKSPACE_SCHEMA or not _has_exact_schema_version(
        workspace, WORKSPACE_VERSION
    ):
        raise AuthoringWorkbenchError(f"Unsupported authoring workspace: {directory}")
    match = re.fullmatch(r"resume-([0-9a-f]{24})-([0-9a-f]{16})", directory.name)
    if match is None:
        raise AuthoringWorkbenchError("Workspace directory name is not canonical")
    if workspace.get("workspace_id") != directory.name:
        raise AuthoringWorkbenchError("Workspace identity does not match its directory")
    if _parse_history_timestamp(workspace.get("created_at")) is None:
        raise AuthoringWorkbenchError(
            "Workspace creation timestamp is missing or invalid"
        )
    if (
        workspace.get("queue") != "queue.jsonl"
        or workspace.get("output") != "generated-audio"
    ):
        raise AuthoringWorkbenchError("Workspace core paths were modified")
    source = workspace.get("source")
    expected_import_id = f"legacy-{match.group(1)}"
    if not isinstance(source, dict) or source.get("import_id") != expected_import_id:
        raise AuthoringWorkbenchError("Workspace source identity was modified")
    if (
        source.get("kind") != "legacy-import"
        or source.get("snapshot") != "provenance/import.json"
    ):
        raise AuthoringWorkbenchError("Workspace provenance path was modified")
    return workspace, match, source, expected_import_id


def _load_workspace_import_snapshot(
    directory: Path, source: JsonDocument, expected_import_id: str
) -> tuple[ImportSnapshot, str]:
    snapshot_path = _within(
        directory, Path("provenance/import.json"), "Import snapshot"
    )
    if snapshot_path.is_symlink():
        raise AuthoringWorkbenchError("Import snapshot must not be a symlink")
    snapshot, snapshot_sha256, _payload = _load_json_snapshot(
        snapshot_path, "workspace import snapshot"
    )
    if snapshot_sha256 != _require_sha256(
        source.get("import_sha256"), "Workspace import SHA-256"
    ):
        raise AuthoringWorkbenchError("Workspace import snapshot was modified")
    snapshot_source = snapshot.get("source")
    source_fingerprint = (
        snapshot_source.get("source_fingerprint")
        if _is_json_document(snapshot_source)
        else None
    )
    if (
        snapshot.get("schema") != legacy_import.IMPORT_SCHEMA
        or type(snapshot.get("schema_version")) is not int
        or snapshot.get("schema_version")
        not in legacy_import.SUPPORTED_IMPORT_SCHEMA_VERSIONS
        or snapshot.get("import_id") != expected_import_id
        or source_fingerprint != source.get("source_fingerprint")
    ):
        raise AuthoringWorkbenchError("Workspace provenance identity is inconsistent")
    _validate_import_history(snapshot)
    return snapshot, snapshot_sha256


def _validate_workspace_layout(
    directory: Path,
    workspace: WorkspaceDocument,
    snapshot: ImportSnapshot,
    expected_import_id: str,
    expected_seed: Sequence[JsonDocument],
) -> tuple[str, object, str]:
    """Return the digest for streaming verification or a bound transfer capture."""
    _validate_workspace_carry_forward(directory, workspace)
    imported_queue_digest_value = next(
        (value["sha256"] for value in expected_seed if value["path"] == "queue.jsonl"),
        None,
    )
    imported_queue_digest = (
        imported_queue_digest_value
        if isinstance(imported_queue_digest_value, str)
        else None
    )
    _validate_workspace_queue_extension(
        directory, workspace, imported_queue_digest=imported_queue_digest
    )
    queue_digest = workspace_queue_sha256(workspace, error_type=AuthoringWorkbenchError)
    queue_path = directory / "queue.jsonl"
    if (
        queue_path.is_symlink()
        or not queue_path.is_file()
        or queue_path.resolve().parent != directory
    ):
        raise AuthoringWorkbenchError("Workspace immutable queue was modified")
    output_path = directory / "generated-audio"
    if (
        output_path.is_symlink()
        or not output_path.is_dir()
        or output_path.resolve().parent != directory
    ):
        raise AuthoringWorkbenchError(
            "Workspace generated-audio directory leaves its canonical root"
        )
    if workspace.get("title") != _workspace_title(snapshot, expected_import_id):
        raise AuthoringWorkbenchError("Workspace title provenance was modified")
    if workspace.get("legacy_external_inputs") != snapshot.get("external_inputs", []):
        raise AuthoringWorkbenchError("Workspace legacy input provenance was modified")
    narrator = _required_text(
        workspace.get("narrator_character"), "Workspace narrator character"
    )
    run_config = workspace.get("run_config")
    _workspace_run_config_with_policy(run_config)
    return narrator, run_config, queue_digest


def requires_stable_workspace_state(workspace: WorkspaceDocument) -> bool:
    stable_extensions = (
        "known_role_live_fallback",
        "audio_event_omission",
        "audio_event_projection_fallback",
        "reviewed_waveform_publication",
        "reviewed_rejection_live_fallback",
    )
    return any(workspace.get(field) is not None for field in stable_extensions)


def _load_workspace_validation_state(
    directory: Path, workspace: WorkspaceDocument
) -> tuple[GenerationState | None, str | None, SourceSignature | None]:
    direct_extensions = (
        "outcome_merge",
        "terminal_conflict_merge",
        "config_rebase",
        "explicit_fallback_merge",
    )
    carry = workspace.get("carry_forward")
    if requires_stable_workspace_state(workspace):
        cached = cached_workspace_generation_state(directory, workspace)
        if cached is not None:
            # The UI snapshot binds rows, not live files. Recheck all owners,
            # including recordings added after the config rebase.
            if workspace.get("config_rebase") is not None:
                try:
                    audit_workspace_recordings(
                        directory / "generated-audio",
                        cast(StateItems, cached[1]["items"]),
                        {},
                    )
                except BulkGenerationError as error:
                    raise AuthoringWorkbenchError(str(error)) from error
            return cached[1], cached[3], None
        signature = reusable_file_signature(directory / "queue.jsonl")
        _queue, state, _payload, state_sha256 = _stable_workspace_state(
            directory, workspace, "workspace validation"
        )
        return state, state_sha256, signature
    if any(workspace.get(field) is not None for field in direct_extensions) or (
        isinstance(carry, dict)
        and type(carry.get("schema_version")) is int
        and carry.get("schema_version") in {2, 3, 4}
    ):
        state_path = directory / "generated-audio/generation-state.sqlite3"
        state_document, state_sha256, payload = load_generation_state_object_snapshot(
            state_path,
            "workspace generation state",
            error_type=AuthoringWorkbenchError,
        )
        try:
            signature = reusable_file_signature(directory / "queue.jsonl")
            queue = _load_bound_workspace_queue(directory, workspace)
            state = load_generation_state_from_snapshot(
                state_path,
                queue,
                workspace_queue_sha256(workspace, error_type=AuthoringWorkbenchError),
                state_document=state_document,
                validate_files=False,
            )
            audit_workspace_recordings(
                state_path.parent, cast(StateItems, state["items"]), {}
            )
            if (
                generation_state_sha256(state_path, error_type=AuthoringWorkbenchError)
                != state_sha256
            ):
                raise BulkGenerationError(
                    "Workspace generation state changed while it was loaded"
                )
        except (
            BulkGenerationError,
            OSError,
            UnicodeDecodeError,
            ValueError,
        ) as error:
            raise AuthoringWorkbenchError(str(error)) from error
        share_workspace_generation_state(
            directory, workspace, (queue, state, payload, state_sha256), inactive=False
        )
        return state, state_sha256, signature
    return None, None, None


def _validate_optional_workspace_extension(
    directory: Path,
    workspace: WorkspaceDocument,
    state: GenerationState | None,
    field: str,
    module_name: str,
    validator_name: str,
    *,
    pass_state: bool,
) -> None:
    if workspace.get(field) is None:
        return
    validator = getattr(importlib.import_module(module_name), validator_name)
    if pass_state:
        validator(directory, workspace, state=state)
    else:
        validator(directory, workspace)


def validate_workspace_state_extensions(
    directory: Path,
    workspace: WorkspaceDocument,
    state: GenerationState | None,
    *,
    recordings_audited: bool = False,
    voices: CheckedWorkspaceVoices | None = None,
) -> None:
    """Check all provenance overlays against the current workspace state."""
    _validate_workspace_offline_fallback_state(directory, workspace, state=state)
    _validate_workspace_outcome_merge(directory, workspace, state=state)
    _validate_workspace_terminal_conflict_merge(directory, workspace, state=state)
    try:
        validate_audio_event_composition_workspace(directory, workspace)
    except AudioEventWorkspaceError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    if workspace.get("config_rebase") is not None:
        from vntts.authoring.config_rebase import validate_config_rebase_workspace

        validate_config_rebase_workspace(
            directory,
            workspace,
            state,
            recordings_audited=recordings_audited,
            voices=voices,
        )
    extensions = (
        (
            "explicit_fallback_merge",
            "vntts.authoring.explicit_fallback_merge",
            "validate_explicit_fallback_merge_workspace",
            True,
        ),
        (
            "known_role_live_fallback",
            "vntts.authoring.known_role_live_fallback",
            "validate_known_role_live_fallback_workspace",
            False,
        ),
        (
            "audio_event_omission",
            "vntts.authoring.audio_event_omission",
            "validate_audio_event_omission_workspace",
            False,
        ),
        (
            "audio_event_projection_fallback",
            "vntts.authoring.audio_event_projection_fallback",
            "validate_audio_event_projection_fallback_workspace",
            False,
        ),
        (
            "reviewed_waveform_publication",
            "vntts.authoring.reviewed_waveform_publication",
            "validate_reviewed_waveform_publication_workspace",
            False,
        ),
        (
            "reviewed_rejection_live_fallback",
            "vntts.authoring.reviewed_rejection_fallback",
            "validate_reviewed_rejection_fallback_workspace",
            False,
        ),
    )
    for field, module_name, validator_name, pass_state in extensions:
        _validate_optional_workspace_extension(
            directory,
            workspace,
            state,
            field,
            module_name,
            validator_name,
            pass_state=pass_state,
        )


def _validate_workspace_config_identity(
    workspace: WorkspaceDocument,
    match: Match[str],
    expected_import_id: str,
    narrator: str,
    run_config: object,
) -> None:
    expected_config = workspace_successor_config_fingerprint(
        {**workspace, "narrator_character": narrator},
        expected_import_id,
        overlays={"run_config": run_config},
    )
    if (
        workspace.get("config_fingerprint") != expected_config
        or match.group(2) != expected_config[:16]
    ):
        raise AuthoringWorkbenchError("Workspace configuration identity was modified")


def _workspace_title(manifest: JsonDocument, fallback: str) -> str:
    legacy = manifest.get("legacy_job")
    if isinstance(legacy, dict) and isinstance(legacy.get("title"), str):
        if legacy["title"].strip():
            return str(legacy["title"]).strip()
    return fallback


def _validate_import_history(manifest: ImportSnapshot) -> None:
    version = manifest.get("schema_version")
    source = manifest.get("source")
    if not isinstance(source, dict):
        raise AuthoringWorkbenchError("Import source provenance is malformed")
    kind = source.get("kind")
    job_kind = "reverse1999-extractor-pregeneration-job"
    standalone_kind = "reverse1999-extractor-standalone-generation"
    if kind not in {job_kind, standalone_kind}:
        raise AuthoringWorkbenchError("Import source kind is unsupported")
    legacy_job = manifest.get("legacy_job")
    artifacts = manifest.get("artifacts")
    has_job_artifact = isinstance(artifacts, list) and any(
        isinstance(value, dict) and value.get("role") == "legacy_job"
        for value in artifacts
    )
    has_job_markers = any(
        field in source
        for field in ("job_directory", "job_schema", "job_schema_version")
    )
    if kind == standalone_kind:
        if legacy_job is not None or has_job_artifact or has_job_markers:
            raise AuthoringWorkbenchError(
                "Standalone import contains inconsistent legacy job provenance"
            )
        return
    if (
        not isinstance(legacy_job, dict)
        or not has_job_artifact
        or source.get("job_schema") != legacy_import.LEGACY_JOB_SCHEMA
        or type(source.get("job_schema_version")) is not int
        or source.get("job_schema_version") != legacy_import.LEGACY_JOB_SCHEMA_VERSION
        or not isinstance(source.get("job_directory"), str)
        or not source["job_directory"].strip()
    ):
        raise AuthoringWorkbenchError("Version 2 import requires legacy job history")
    created_at = _parse_history_timestamp(legacy_job.get("created_at"))
    if version == 2 and created_at is None:
        raise AuthoringWorkbenchError(
            "Version 2 import requires a timezone-aware source created_at"
        )
    updated_value = legacy_job.get("updated_at")
    updated_at = _parse_history_timestamp(updated_value)
    if updated_value is not None and updated_at is None:
        raise AuthoringWorkbenchError(
            "Import source updated_at must be a timezone-aware timestamp"
        )
    if created_at is not None and updated_at is not None and updated_at < created_at:
        raise AuthoringWorkbenchError(
            "Import source updated_at must not precede created_at"
        )


def _external_input(manifest: ImportSnapshot, role: str) -> JsonDocument | None:
    external_inputs = manifest.get("external_inputs")
    for value in external_inputs if isinstance(external_inputs, list) else ():
        if _is_json_document(value) and value.get("role") == role:
            path = value.get("source_path")
            digest = value.get("sha256")
            if isinstance(path, str) and path.strip():
                result = {"path": path, "exists_at_import": bool(value.get("exists"))}
                if isinstance(digest, str):
                    result["sha256_at_import"] = digest
                return result
    return None


def _legacy_input_digest(manifest: ImportSnapshot, role: str) -> str | None:
    declared = _external_input(manifest, role)
    if declared is None:
        return None
    digest = declared.get("sha256_at_import")
    return _require_sha256(digest, f"Legacy {role} SHA-256") if digest else None


def _validate_workspace_queue_extension(
    directory: Path,
    workspace: WorkspaceDocument,
    *,
    imported_queue_digest: str | None,
) -> None:
    config = workspace.get("queue_extension")
    if config is None:
        return
    required = {
        "schema",
        "schema_version",
        "base_queue_path",
        "base_queue_sha256",
        "queue_path",
        "queue_sha256",
        "extension_queue_sha256",
        "extension_id",
        "added_item_count",
        "added_queue_ids",
    }
    if (
        not isinstance(config, dict)
        or set(config) != required
        or config.get("schema") != QUEUE_EXTENSION_WORKSPACE_SCHEMA
        or not _has_exact_schema_version(config, QUEUE_EXTENSION_WORKSPACE_VERSION)
        or config.get("base_queue_sha256") != imported_queue_digest
    ):
        raise AuthoringWorkbenchError("Workspace queue extension is malformed")
    base_path = _within(
        directory,
        _safe_relative(config["base_queue_path"], "Extended base queue snapshot"),
        "Extended base queue snapshot",
    )
    target_path = _within(
        directory,
        _safe_relative(config["queue_path"], "Extended queue snapshot"),
        "Extended queue snapshot",
    )
    # The archived extension and the live queue must each match the digest.
    # Parse the same archived bytes we verified, including for the base ledger.
    if not base_path.is_file() or base_path.is_symlink():
        raise AuthoringWorkbenchError("Workspace queue extension snapshot changed")
    payload = _read_bound_bytes(
        target_path,
        _require_sha256(config["queue_sha256"], "Extended queue SHA-256"),
        "Workspace queue extension snapshot",
    )
    try:
        queue = load_generation_queue_snapshot(target_path, payload)
        _queue, ledger = validate_additive_generation_queue(queue, base_queue=base_path)
    except (OSError, BulkGenerationError, QueueExtensionError) as error:
        raise AuthoringWorkbenchError(str(error)) from error
    if ledger["base_queue_sha256"] != imported_queue_digest:
        raise AuthoringWorkbenchError("Workspace queue extension snapshot changed")
    expected_ids = sorted(record["queue_id"] for record in ledger["added_items"])
    if (
        config.get("extension_queue_sha256") != ledger["extension_queue_sha256"]
        or config.get("extension_id") != ledger["extension_id"]
        or config.get("added_item_count") != len(expected_ids)
        or config.get("added_queue_ids") != expected_ids
    ):
        raise AuthoringWorkbenchError("Workspace queue extension ledger changed")


def validate_workspace_provenance_extensions(
    directory: Path, workspace: WorkspaceDocument, import_snapshot: ImportSnapshot
) -> None:
    """Read back the staged state once, independent of all source captures."""
    _validate_workspace_carry_forward(directory, workspace)
    _validate_workspace_input_config(directory, workspace, import_snapshot)
    with shared_workspace_state_reads(fresh=True):
        _, persisted, _, _ = _stable_workspace_state(directory, workspace, "staged")
        validate_workspace_state_extensions(
            directory, workspace, persisted, recordings_audited=True
        )


def _validate_workspace_carry_forward(
    directory: Path, workspace: WorkspaceDocument
) -> None:
    carry = _validated_carry_forward_seed_binding(
        directory,
        workspace.get("seed_generation_state"),
        workspace.get("carry_forward"),
    )
    if carry is None:
        return
    version, source_state_sha256, characters, failed_queue_ids, repair_policy = (
        _validate_carry_forward_header(workspace, carry)
    )
    items = carry.get("items")
    if not isinstance(items, list) or not items:
        raise AuthoringWorkbenchError("Workspace carry-forward item ledger is missing")
    authority_by_queue_id = _validate_carry_forward_authorities(
        directory, carry, items, version, failed_queue_ids
    )
    shapes = _carry_forward_item_shapes()
    seen: set[str] = set()
    for item in items:
        queue_id = _validate_carry_forward_item(
            item,
            shapes,
            seen,
            carry,
            version,
            source_state_sha256,
            characters,
            failed_queue_ids,
            repair_policy,
            authority_by_queue_id,
        )
        seen.add(queue_id)
    if version in {2, 3, 4} and set(failed_queue_ids) != {
        item["queue_id"] for item in items if item.get("mode") == "failed-outcome"
    }:
        raise AuthoringWorkbenchError(
            "Workspace carry-forward failure ledger is incomplete"
        )


def _validated_carry_forward_seed_binding(
    directory: Path, seed: object, carry: object
) -> JsonDocument | None:
    if seed is None:
        if carry is not None:
            raise AuthoringWorkbenchError(
                "Carry-forward workspace has no immutable seed state"
            )
        return None
    if not isinstance(seed, dict) or set(seed) != {"path", "sha256"}:
        raise AuthoringWorkbenchError("Workspace seed state binding is malformed")
    if seed.get("path") not in {
        "provenance/seed-generation-state.sqlite3",
        "provenance/seed-generation-state.json",
    }:
        raise AuthoringWorkbenchError("Workspace seed state path was modified")
    seed_path = _within(
        directory,
        _safe_relative(seed["path"], "Workspace seed state"),
        "Workspace seed state",
    )
    expected_seed = _require_sha256(seed.get("sha256"), "Workspace seed state SHA-256")
    _read_bound_bytes(seed_path, expected_seed, "Workspace seed state")
    return (
        None
        if carry is None
        else _json_document(carry, "Workspace carry-forward provenance is malformed")
    )


def _carry_forward_expected_fields(version: object) -> set[str]:
    fields = {
        "schema",
        "schema_version",
        "source_workspace_id",
        "source_state_sha256",
        "characters",
        "items",
    }
    if version != 1:
        fields |= {"failed_queue_ids", "source_run_config"}
    if version == 4:
        fields.add("offline_fallback_authorities")
    return fields


def _validate_carry_forward_header(
    workspace: WorkspaceDocument, carry: JsonDocument
) -> tuple[int, str, list[str], list[str], FailureRepairPolicy | None]:
    version = carry.get("schema_version") if isinstance(carry, dict) else None
    if type(version) is not int:
        raise AuthoringWorkbenchError("Workspace carry-forward provenance is malformed")
    if not isinstance(carry, dict) or set(carry) != _carry_forward_expected_fields(
        version
    ):
        raise AuthoringWorkbenchError("Workspace carry-forward provenance is malformed")
    source_workspace_id = carry.get("source_workspace_id")
    if (
        carry.get("schema") != "vntts.authoring-carry-forward"
        or version not in {1, 2, 3, 4}
        or not isinstance(source_workspace_id, str)
        or not re.fullmatch(r"resume-[0-9a-f]{24}-[0-9a-f]{16}", source_workspace_id)
    ):
        raise AuthoringWorkbenchError("Workspace carry-forward identity is invalid")
    source_state_sha256 = _require_sha256(
        carry.get("source_state_sha256"), "Carry-forward source state SHA-256"
    )
    characters = carry.get("characters")
    if (
        not isinstance(characters, list)
        or (version == 1 and not characters)
        or "Narrator" in characters
        or any(not isinstance(value, str) or not value.strip() for value in characters)
        or characters != sorted(set(characters))
    ):
        raise AuthoringWorkbenchError("Workspace carry-forward characters are invalid")
    failed_queue_ids, repair_policy = _validate_carry_forward_failure_policy(
        workspace, carry, version
    )
    return version, source_state_sha256, characters, failed_queue_ids, repair_policy


def _validate_carry_forward_failure_policy(
    workspace: WorkspaceDocument, carry: JsonDocument, version: int
) -> tuple[list[str], FailureRepairPolicy | None]:
    if version == 1:
        return [], None
    failed_queue_ids = carry.get("failed_queue_ids")
    if (
        not isinstance(failed_queue_ids, list)
        or not failed_queue_ids
        or any(
            not isinstance(value, str) or not value.strip()
            for value in failed_queue_ids
        )
        or failed_queue_ids != sorted(set(failed_queue_ids))
    ):
        raise AuthoringWorkbenchError(
            "Workspace carry-forward failure selection is invalid"
        )
    source_run_config = _workspace_run_config_with_policy(
        carry.get("source_run_config")
    )
    target_run_config = _workspace_run_config_with_policy(workspace.get("run_config"))
    if version == 2:
        _validate_offline_fallback_backend(source_run_config, target_run_config)
        return failed_queue_ids, None
    try:
        repair_policy = FailureRepairPolicy.from_document(
            target_run_config["failure_repair_policy"]
        )
    except FailureRepairPolicyError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    if set(failed_queue_ids) != set(repair_policy.queue_ids):
        raise AuthoringWorkbenchError(
            "Workspace carried failure selection differs from repair policy"
        )
    same_backend_selected = (
        set(repair_policy.sentence_segment_queue_ids)
        | set(repair_policy.bounded_seed_retry_queue_ids)
        | set(repair_policy.inline_pause_queue_ids)
    )
    offline_selected = set(repair_policy.offline_fallback_queue_ids)
    if same_backend_selected and offline_selected:
        raise AuthoringWorkbenchError(
            "Workspace carry-forward mixes incompatible repair backends"
        )
    source_base = dict(source_run_config)
    source_base["failure_repair_policy"] = FailureRepairPolicy().to_document()
    target_base = dict(target_run_config)
    target_base["failure_repair_policy"] = FailureRepairPolicy().to_document()
    if same_backend_selected and source_base != target_base:
        raise AuthoringWorkbenchError(
            "Workspace same-backend repair provenance is inconsistent"
        )
    if offline_selected:
        _validate_offline_fallback_backend(source_run_config, target_run_config)
    return failed_queue_ids, repair_policy


def _validate_offline_fallback_backend(
    source_run_config: JsonDocument, target_run_config: JsonDocument
) -> None:
    if (
        target_run_config["backend"] != "pocket-tts"
        or target_run_config["backend"] == source_run_config["backend"]
        or target_run_config["model"] not in {None, "pocket-tts"}
        or target_run_config["generation_profile"] not in {None, "default"}
    ):
        raise AuthoringWorkbenchError(
            "Workspace offline fallback backend provenance is inconsistent"
        )


def _validate_carry_forward_authorities(
    directory: Path,
    carry: JsonDocument,
    items: Sequence[JsonDocument],
    version: int,
    failed_queue_ids: Sequence[str],
) -> dict[str, OfflineFallbackAuthority]:
    if version != 4:
        return {}
    try:
        authorities = validate_offline_fallback_authority_records(
            carry.get("offline_fallback_authorities"),
            directory,
            {
                queue_id: item.get("source_item_sha256")
                for item in items
                if isinstance(item, dict) and item.get("mode") == "failed-outcome"
                for queue_id in (item.get("queue_id"),)
                if isinstance(queue_id, str)
            },
        )
    except OfflineFallbackAuthorityError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    authority_by_queue_id = {
        queue_id: authority
        for authority in authorities
        for queue_id in authority.queue_ids
    }
    if set(authority_by_queue_id) != set(failed_queue_ids):
        raise AuthoringWorkbenchError(
            "Workspace offline fallback authority selection is incomplete"
        )
    return authority_by_queue_id


def _carry_forward_item_shapes() -> set[frozenset[str]]:
    terminal = {
        "queue_id",
        "mode",
        "source_workspace_id",
        "source_state_sha256",
        "source_item_sha256",
        "audio_sha256",
        "character",
    }
    failed = terminal - {"audio_sha256"} | {
        "source_provider",
        "source_model",
        "source_generation_profile",
        "source_attempts",
        "source_seed",
        "source_failure_kind",
        "source_voice_reference",
    }
    bounded = failed | {"source_provider_attempts"}
    repaired = bounded | {"source_repair_strategy"}
    nested = failed | {"source_parent_carry_forward"}
    nested_bounded = bounded | {"source_parent_carry_forward"}
    nested_repaired = repaired | {"source_parent_carry_forward"}
    shapes = (
        terminal,
        failed,
        bounded,
        repaired,
        nested,
        nested_bounded,
        nested_repaired,
    )
    return {frozenset(fields) for fields in shapes} | {
        frozenset(fields | {"source_unresolved_authority"})
        for fields in (bounded, repaired, nested_bounded, nested_repaired)
    }


def _validate_carry_forward_item(
    item: object,
    shapes: set[frozenset[str]],
    seen: set[str],
    carry: JsonDocument,
    version: int,
    source_state_sha256: str,
    characters: Sequence[str],
    failed_queue_ids: Sequence[str],
    repair_policy: FailureRepairPolicy | None,
    authority_by_queue_id: CarryForwardAuthorities,
) -> str:
    if not isinstance(item, dict) or frozenset(item) not in shapes:
        raise AuthoringWorkbenchError("Workspace carry-forward item is malformed")
    queue_id = _required_text(item.get("queue_id"), "Carry-forward queue ID")
    if queue_id in seen:
        raise AuthoringWorkbenchError("Workspace carry-forward queue ID is duplicated")
    mode = item.get("mode")
    if (
        mode not in {"review-only", "full-outcome", "failed-outcome"}
        or item.get("source_workspace_id") != carry["source_workspace_id"]
        or item.get("source_state_sha256") != source_state_sha256
        or (mode != "failed-outcome" and item.get("character") not in characters)
    ):
        raise AuthoringWorkbenchError(
            "Workspace carry-forward item provenance is inconsistent"
        )
    _require_sha256(item.get("source_item_sha256"), "Carry-forward source item SHA-256")
    if mode == "failed-outcome":
        _validate_failed_carry_forward_item(
            item,
            queue_id,
            carry,
            version,
            failed_queue_ids,
            repair_policy,
            authority_by_queue_id,
        )
    else:
        _require_sha256(item.get("audio_sha256"), "Carry-forward WAV SHA-256")
    return queue_id


def _validate_failed_carry_forward_item(
    item: JsonDocument,
    queue_id: str,
    carry: JsonDocument,
    version: int,
    failed_queue_ids: Sequence[str],
    repair_policy: FailureRepairPolicy | None,
    authority_by_queue_id: CarryForwardAuthorities,
) -> None:
    if version not in {2, 3, 4} or queue_id not in failed_queue_ids:
        raise AuthoringWorkbenchError(
            "Workspace carry-forward failure item is not selected"
        )
    _required_text(item.get("source_provider"), "Carry-forward source provider")
    source_run_config = _json_document(
        carry.get("source_run_config"),
        "Workspace carry-forward provenance is malformed",
    )
    if item.get("source_provider") != source_run_config.get("backend"):
        raise AuthoringWorkbenchError(
            "Workspace carry-forward failure backend is inconsistent"
        )
    strategy = (
        repair_policy.strategy_for(queue_id)
        if version in {3, 4} and repair_policy is not None
        else None
    )
    authority = _validate_carry_forward_item_authority(
        item, queue_id, version, strategy, authority_by_queue_id
    )
    _validate_carry_forward_failure_details(item, version, strategy, authority)


def _validate_carry_forward_item_authority(
    item: JsonDocument,
    queue_id: str,
    version: int,
    strategy: str | None,
    authority_by_queue_id: CarryForwardAuthorities,
) -> OfflineFallbackAuthority | None:
    authority = authority_by_queue_id.get(queue_id)
    authority_reference = item.get("source_unresolved_authority")
    if version == 4:
        if (
            authority is None
            or authority_reference != authority.reference_record(queue_id)
            or strategy != OFFLINE_FALLBACK_BACKEND
        ):
            raise AuthoringWorkbenchError(
                "Workspace offline fallback authority reference is inconsistent"
            )
    elif authority_reference is not None:
        raise AuthoringWorkbenchError(
            "Workspace carries an unexpected offline fallback authority"
        )
    return authority


def _validate_carry_forward_failure_details(
    item: JsonDocument, version: int, strategy: str | None, authority: object | None
) -> None:
    source_repair_strategy = item.get("source_repair_strategy")
    source_provider_attempts = item.get("source_provider_attempts")
    allowed_failure_kinds = {"missed_eos_audio_limit"}
    if strategy in {SENTENCE_BOUNDARY_SEGMENTATION, INLINE_PAUSE_MARKER} or (
        strategy == OFFLINE_FALLBACK_BACKEND
        and source_repair_strategy in {None, BOUNDED_SEED_RETRY, INLINE_PAUSE_MARKER}
        and isinstance(source_provider_attempts, int)
        and not isinstance(source_provider_attempts, bool)
        and (
            authority is not None
            or source_provider_attempts >= MAX_BOUNDED_TOTAL_ATTEMPTS
        )
    ):
        allowed_failure_kinds.add("speech_silence")
    if item.get("source_failure_kind") not in allowed_failure_kinds:
        raise AuthoringWorkbenchError(
            "Workspace carry-forward failure kind is unsupported"
        )
    _validate_carry_forward_source_voice(item)
    _validate_carry_forward_attempts(
        item, version, strategy, authority, source_provider_attempts
    )
    if source_repair_strategy is not None and source_repair_strategy not in {
        BOUNDED_SEED_RETRY,
        INLINE_PAUSE_MARKER,
        SENTENCE_BOUNDARY_SEGMENTATION,
    }:
        raise AuthoringWorkbenchError(
            "Workspace carry-forward source repair is invalid"
        )
    parent_carry = item.get("source_parent_carry_forward")
    if parent_carry is not None and not isinstance(parent_carry, dict):
        raise AuthoringWorkbenchError(
            "Workspace nested carry-forward provenance is malformed"
        )


def _validate_carry_forward_source_voice(item: JsonDocument) -> None:
    source_voice = item.get("source_voice_reference")
    if (
        not isinstance(source_voice, dict)
        or set(source_voice) != {"character", "speaker", "aliases", "references"}
        or not isinstance(source_voice.get("references"), list)
        or not source_voice["references"]
    ):
        raise AuthoringWorkbenchError(
            "Workspace carry-forward source references are invalid"
        )


def _validate_carry_forward_attempts(
    item: JsonDocument,
    version: int,
    strategy: str | None,
    authority: object | None,
    source_provider_attempts: object,
) -> None:
    minimum_attempts = MAX_BOUNDED_TOTAL_ATTEMPTS
    if version in {3, 4}:
        minimum_attempts = (
            MAX_BOUNDED_TOTAL_ATTEMPTS
            if strategy == OFFLINE_FALLBACK_BACKEND and authority is None
            else 1
        )
    attempts = item.get("source_attempts")
    if (
        not isinstance(attempts, int)
        or isinstance(attempts, bool)
        or attempts < minimum_attempts
    ):
        raise AuthoringWorkbenchError(
            "Workspace carry-forward failure attempts are invalid"
        )
    if (
        version in {3, 4}
        and strategy == BOUNDED_SEED_RETRY
        and (
            not isinstance(source_provider_attempts, int)
            or isinstance(source_provider_attempts, bool)
            or not 1 <= source_provider_attempts < 3
        )
    ):
        raise AuthoringWorkbenchError(
            "Workspace bounded-seed source attempts are exhausted"
        )
    if (
        version in {3, 4}
        and strategy == OFFLINE_FALLBACK_BACKEND
        and authority is None
        and source_provider_attempts is not None
        and (
            not isinstance(source_provider_attempts, int)
            or isinstance(source_provider_attempts, bool)
            or source_provider_attempts < MAX_BOUNDED_TOTAL_ATTEMPTS
        )
    ):
        raise AuthoringWorkbenchError(
            "Workspace offline-fallback source attempts are not exhausted"
        )


def _validate_workspace_offline_fallback_state(
    directory: Path,
    workspace: WorkspaceDocument,
    *,
    state: GenerationState | None = None,
) -> None:
    carry = workspace.get("carry_forward")
    if (
        not isinstance(carry, dict)
        or type(carry.get("schema_version")) is not int
        or carry.get("schema_version") not in {2, 3, 4}
    ):
        return
    queue_path = directory / "queue.jsonl"
    state_path = directory / "generated-audio" / "generation-state.sqlite3"
    state = _load_workspace_generation_state(state, state_path, queue_path)
    carry_items = carry.get("items")
    if not isinstance(carry_items, list):
        raise AuthoringWorkbenchError(
            "Workspace carry-forward item ledger is malformed"
        )
    ledger: dict[str, JsonDocument] = {}
    for item_value in carry_items:
        if not _is_json_document(item_value):
            continue
        queue_id = item_value.get("queue_id")
        if isinstance(queue_id, str) and item_value.get("mode") == "failed-outcome":
            ledger[queue_id] = {
                key: value for key, value in item_value.items() if key != "queue_id"
            }
    run_config = _json_document(
        workspace.get("run_config"), "Workspace run configuration is malformed"
    )
    target_provider = _required_text(run_config.get("backend"), "Generation backend")
    state_items = _json_document(
        state.get("items"), "Workspace generation state items are malformed"
    )
    repair_policy = _workspace_failure_repair_policy(workspace)
    for queue_id, expected in ledger.items():
        _validate_offline_fallback_item(
            state_items.get(queue_id),
            queue_id,
            expected,
            target_provider,
            repair_policy.strategy_for(queue_id),
        )


def _validate_offline_fallback_item(
    result: object,
    queue_id: str,
    expected: JsonDocument,
    target_provider: str,
    strategy: str | None,
) -> None:
    if not isinstance(result, dict):
        raise AuthoringWorkbenchError(
            f"Workspace offline fallback state is missing {queue_id!r}"
        )
    observed = result.get("carry_forward")
    repair = result.get("failure_repair")
    if observed is None and isinstance(repair, dict):
        observed = repair.get("source_failure")
    if observed != expected:
        raise AuthoringWorkbenchError(
            f"Workspace carried failure source changed for {queue_id!r}"
        )
    same_backend_repair = (
        strategy
        in {
            SENTENCE_BOUNDARY_SEGMENTATION,
            BOUNDED_SEED_RETRY,
            INLINE_PAUSE_MARKER,
        }
        and isinstance(repair, dict)
        and repair.get("strategy") == strategy
    )
    if same_backend_repair:
        if result.get("provider") != target_provider:
            raise AuthoringWorkbenchError(
                f"Workspace same-backend repair provider changed for {queue_id!r}"
            )
        return
    if result.get("provider") == expected["source_provider"]:
        _validate_carried_failure_result(result, expected, queue_id)
    elif result.get("provider") != target_provider:
        raise AuthoringWorkbenchError(
            f"Workspace offline fallback provider changed for {queue_id!r}"
        )


def _validate_carried_failure_result(
    result: JsonDocument, expected: JsonDocument, queue_id: str
) -> None:
    source_result = result.copy()
    source_result.pop("carry_forward", None)
    parent_carry = expected.get("source_parent_carry_forward")
    if parent_carry is not None:
        source_result["carry_forward"] = parent_carry
    if canonical_document_sha256(source_result) != expected["source_item_sha256"]:
        raise AuthoringWorkbenchError(
            f"Workspace carried failure changed for {queue_id!r}"
        )


def _load_workspace_generation_state(
    state: GenerationState | None, state_path: Path, queue_path: Path
) -> GenerationState:
    if state is not None:
        return state
    try:
        return load_generation_state(state_path, queue_path)
    except BulkGenerationError as error:
        raise AuthoringWorkbenchError(str(error)) from error


def _validate_workspace_input_config(
    directory: Path, workspace: WorkspaceDocument, import_snapshot: ImportSnapshot
) -> CheckedWorkspaceVoices | None:
    story = workspace.get("story_index")
    if story is not None:
        _validate_story_input(directory, story, import_snapshot)
    voices = _validate_voice_input(directory, workspace, import_snapshot)
    _validate_workspace_failure_reference_binding(directory, workspace)
    return voices


def _validate_story_input(
    directory: Path, story: object, import_snapshot: ImportSnapshot
) -> None:
    if not isinstance(story, dict) or set(story) != {
        "path",
        "sha256",
        "legacy_sha256_at_import",
        "matches_legacy",
    }:
        raise AuthoringWorkbenchError("Workspace story snapshot binding is malformed")
    path = _within(
        directory,
        _safe_relative(story["path"], "Story index snapshot"),
        "Story index snapshot",
    )
    if story["path"] != "inputs/story-index.jsonl" or not path.is_file():
        raise AuthoringWorkbenchError("Workspace story snapshot path was modified")
    if sha256_file(path) != _require_sha256(
        story["sha256"], "Story index snapshot SHA-256"
    ):
        raise AuthoringWorkbenchError("Workspace story snapshot was modified")
    legacy_digest = _legacy_input_digest(import_snapshot, "story_index")
    matches_legacy = legacy_digest == story["sha256"] if legacy_digest else None
    if (
        story["legacy_sha256_at_import"] != legacy_digest
        or story["matches_legacy"] != matches_legacy
    ):
        raise AuthoringWorkbenchError("Workspace story provenance claim was modified")


def _validate_voice_input(
    directory: Path, workspace: WorkspaceDocument, import_snapshot: ImportSnapshot
) -> CheckedWorkspaceVoices | None:
    voice = workspace.get("voice_manifest")
    if voice is None:
        return None
    if not isinstance(voice, dict) or set(voice) != {
        "path",
        "sha256",
        "controls",
        "legacy_sha256_at_import",
        "matches_legacy",
    }:
        raise AuthoringWorkbenchError("Workspace voice snapshot binding is malformed")
    if voice["path"] != "inputs/voice/manifest.json":
        raise AuthoringWorkbenchError("Workspace voice snapshot path was modified")
    controls = voice.get("controls")
    if not isinstance(controls, list) or any(
        not isinstance(value, dict) or set(value) != {"path", "sha256"}
        for value in controls
    ):
        raise AuthoringWorkbenchError("Workspace voice controls are malformed")
    legacy_digest = _legacy_input_digest(import_snapshot, "voice_manifest")
    matches_legacy = legacy_digest == voice["sha256"] if legacy_digest else None
    if (
        voice["legacy_sha256_at_import"] != legacy_digest
        or voice["matches_legacy"] != matches_legacy
    ):
        raise AuthoringWorkbenchError("Workspace voice provenance claim was modified")
    manifest_path = contained_regular_file(
        directory,
        voice["path"],
        "Voice manifest snapshot",
        error_type=AuthoringWorkbenchError,
    )
    digest = _require_sha256(voice["sha256"], "Voice manifest snapshot SHA-256")
    checked = [
        VoiceControl(manifest_path, digest, reusable_file_signature(manifest_path))
    ]
    payload = _read_bound_bytes(
        manifest_path, digest, "Workspace voice manifest snapshot"
    )
    try:
        manifest = GenerationVoiceManifest.from_snapshot(
            manifest_path, payload, digest, strict_utf8=True
        )
    except VoiceManifestError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    # The inventory is ordered by the first use of each reference, including
    # when multiple characters share a recording.
    references: dict[Path, str] = {}
    inventory = []
    for name in dict.fromkeys(
        ref for entry in manifest.entries for ref in entry.references
    ):
        relative = Path("inputs/voice") / _safe_relative(name, "Voice reference")
        reference = contained_regular_file(
            directory, relative, "Voice reference", error_type=AuthoringWorkbenchError
        )
        signature = reusable_file_signature(reference)
        reference_digest = sha256_file(reference)
        references[reference] = reference_digest
        checked.append(VoiceControl(reference, reference_digest, signature))
        inventory.append({"path": relative.as_posix(), "sha256": reference_digest})
    if controls != inventory:
        raise AuthoringWorkbenchError("Workspace voice control inventory was modified")
    return CheckedWorkspaceVoices(
        directory, workspace, manifest, references, tuple(checked)
    )


def _validate_workspace_failure_reference_binding(
    directory: Path, workspace: WorkspaceDocument
) -> None:
    config_value = workspace.get("failure_reference_binding")
    if config_value is None:
        return
    config = _json_document(
        config_value, "Workspace failure-reference binding is malformed"
    )
    binding_path = _validate_failure_reference_binding_config(directory, config)
    try:
        binding = load_failure_reference_binding(binding_path.parent)
        document = load_failure_reference_binding_document(binding.directory)
    except FailureReferenceBindingError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    if binding.binding_id != config["binding_id"]:
        raise AuthoringWorkbenchError(
            "Workspace failure-reference binding identity was modified"
        )
    _validate_failure_reference_binding_source(workspace, document)
    expected_controls = _failure_reference_control_inventory(directory, document)
    if config.get("controls") != expected_controls:
        raise AuthoringWorkbenchError(
            "Workspace failure-reference control inventory was modified"
        )


def _validate_failure_reference_binding_config(directory: Path, config: object) -> Path:
    fields = {
        "path",
        "sha256",
        "binding_id",
        "controls",
        "base_workspace_id",
        "base_workspace_sha256",
        "base_state_sha256",
    }
    if not isinstance(config, dict) or set(config) != fields:
        raise AuthoringWorkbenchError(
            "Workspace failure-reference binding is malformed"
        )
    if config["path"] != "inputs/failure-reference-binding/binding.json":
        raise AuthoringWorkbenchError(
            "Workspace failure-reference binding path was modified"
        )
    for field in (
        "sha256",
        "binding_id",
        "base_workspace_sha256",
        "base_state_sha256",
    ):
        _require_sha256(config[field], f"Failure-reference {field}")
    base_workspace_id = config.get("base_workspace_id")
    if not isinstance(base_workspace_id, str) or not re.fullmatch(
        r"resume-[0-9a-f]{24}-[0-9a-f]{16}", base_workspace_id
    ):
        raise AuthoringWorkbenchError(
            "Workspace failure-reference base identity is malformed"
        )
    binding_path = _within(
        directory,
        _safe_relative(config["path"], "Failure-reference binding"),
        "Failure-reference binding",
    )
    if (
        binding_path.is_symlink()
        or not binding_path.is_file()
        or sha256_file(binding_path) != config["sha256"]
    ):
        raise AuthoringWorkbenchError(
            "Workspace failure-reference binding snapshot was modified"
        )
    return binding_path


def _validate_failure_reference_binding_source(
    workspace: WorkspaceDocument, document: JsonDocument
) -> None:
    source = _json_document(
        document.get("source_authority"),
        "Failure-reference binding source authority is malformed",
    )
    voice = workspace.get("voice_manifest")
    compatible_queue_sha256s = {
        workspace_queue_sha256(workspace, error_type=AuthoringWorkbenchError)
    }
    queue_extension = workspace.get("queue_extension")
    if _is_json_document(queue_extension):
        base_queue_sha256 = queue_extension.get("base_queue_sha256")
        if isinstance(base_queue_sha256, str):
            compatible_queue_sha256s.add(base_queue_sha256)
    if (
        source["queue_sha256"] not in compatible_queue_sha256s
        or not isinstance(voice, dict)
        or source["voice_manifest_sha256"] != voice.get("sha256")
    ):
        raise AuthoringWorkbenchError(
            "Workspace failure-reference binding controls differ from its workspace"
        )


def _failure_reference_control_inventory(
    directory: Path, document: JsonDocument
) -> list[JsonDocument]:
    expected_controls: list[JsonDocument] = []
    groups = document.get("groups")
    if not isinstance(groups, list):
        raise AuthoringWorkbenchError("Failure-reference binding groups are malformed")
    for group_value in groups:
        group = _json_document(
            group_value, "Failure-reference binding group is malformed"
        )
        relative = (
            Path("inputs")
            / "failure-reference-binding"
            / _safe_relative(group["reference"], "Selected reference")
        )
        control_path = _within(directory, relative, "Selected reference")
        if (
            control_path.is_symlink()
            or not control_path.is_file()
            or sha256_file(control_path) != group["reference_sha256"]
        ):
            raise AuthoringWorkbenchError(
                "Workspace selected-reference snapshot was modified"
            )
        expected_controls.append(
            {
                "path": relative.as_posix(),
                "sha256": group["reference_sha256"],
            }
        )
    return expected_controls


def _stable_workspace_state(
    directory: Path, workspace: WorkspaceDocument, label: str
) -> tuple[VoiceGenerationQueue, GenerationState, bytes, str]:
    loaded = load_stable_workspace_generation_state(
        directory,
        workspace,
        label,
        error_type=AuthoringWorkbenchError,
    )
    if (
        not isinstance(loaded, tuple)
        or len(loaded) != 4
        or not isinstance(loaded[0], VoiceGenerationQueue)
        or not isinstance(loaded[1], dict)
        or not isinstance(loaded[2], bytes)
        or not isinstance(loaded[3], str)
    ):
        raise AuthoringWorkbenchError("Workspace generation state is malformed")
    return loaded


@publication_errors(AuthoringWorkbenchError)
def _load_workspace_snapshot(
    workspace_directory: str | Path, label: str
) -> tuple[Path, WorkspaceDocument, str, CheckedWorkspaceVoices | None]:
    candidate = Path(workspace_directory).expanduser().resolve()
    document, digest, _payload = _load_json_snapshot(
        candidate / "workspace.json", f"outcome merge {label} workspace"
    )
    directory, validated, voices = _load_workspace(candidate)
    if document != validated or sha256_file(directory / "workspace.json") != digest:
        raise AuthoringWorkbenchError(
            f"Outcome merge {label} workspace changed while it was loaded"
        )
    return directory, validated, digest, voices


def load_workspace_authority(
    workspace_directory: str | Path,
) -> tuple[Path, WorkspaceDocument, str]:
    """Load one fully validated workspace from an exact document snapshot."""
    directory, workspace, digest, _ = _load_workspace_snapshot(
        workspace_directory, "authority"
    )
    return directory, workspace, digest


def _validate_workspace_outcome_merge(
    directory: Path,
    workspace: WorkspaceDocument,
    *,
    state: GenerationState | None = None,
) -> None:
    merge_value = workspace.get("outcome_merge")
    if merge_value is None:
        return
    _validate_outcome_merge_header(merge_value)
    merge = _json_document(
        merge_value, "Workspace outcome merge provenance is malformed"
    )
    source_by_id = _validate_outcome_merge_sources(merge)
    items = merge.get("items")
    if not isinstance(items, list) or not items:
        raise AuthoringWorkbenchError("Workspace outcome merge item ledger is empty")
    terminal_queue_ids, audio_event_queue_id, rejection_queue_ids = (
        _outcome_merge_extension_queue_ids(workspace)
    )
    state = _load_workspace_generation_state(
        state,
        directory / "generated-audio/generation-state.sqlite3",
        directory / "queue.jsonl",
    )
    state_items = _json_document(
        state.get("items"), "Workspace generation state items are malformed"
    )
    queue_ids = []
    counts: Counter[str] = Counter()
    for item in items:
        queue_id, source_workspace_id = _validate_outcome_merge_item(
            item,
            source_by_id,
            state_items,
            terminal_queue_ids,
            audio_event_queue_id,
            rejection_queue_ids,
        )
        queue_ids.append(queue_id)
        counts[source_workspace_id] += 1
    _validate_merge_ledger_counts(queue_ids, counts, source_by_id, "outcome merge")


def _validate_outcome_merge_header(merge: object) -> int:
    version = merge.get("schema_version") if isinstance(merge, dict) else None
    if type(version) is not int:
        raise AuthoringWorkbenchError("Workspace outcome merge provenance is malformed")
    fields = {
        "schema",
        "schema_version",
        "base_workspace_id",
        "base_state_sha256",
        "sources",
        "items",
    }
    if version == 2:
        fields.add("source_reconciliation_id")
    if (
        not isinstance(merge, dict)
        or set(merge) != fields
        or merge.get("schema") != "vntts.authoring-workspace-outcome-merge"
        or version not in {1, 2}
        or not re.fullmatch(
            r"resume-[0-9a-f]{24}-[0-9a-f]{16}",
            str(merge.get("base_workspace_id", "")),
        )
    ):
        raise AuthoringWorkbenchError("Workspace outcome merge provenance is malformed")
    _require_sha256(merge.get("base_state_sha256"), "Outcome merge base state SHA-256")
    if version == 2:
        _require_sha256(
            merge.get("source_reconciliation_id"), "Outcome merge reconciliation ID"
        )
    return 2 if version == 2 else 1


def _validate_outcome_merge_sources(merge: JsonDocument) -> dict[str, JsonDocument]:
    sources = merge.get("sources")
    if not isinstance(sources, list) or not sources:
        raise AuthoringWorkbenchError("Workspace outcome merge source ledger is empty")
    source_by_id: dict[str, JsonDocument] = {}
    validated_sources: list[JsonDocument] = []
    for source_value in sources:
        source = _json_document(
            source_value, "Workspace outcome merge source is malformed"
        )
        _validate_outcome_merge_source(source, source_by_id, merge["base_workspace_id"])
        workspace_id = _required_text(
            source.get("workspace_id"), "Outcome merge source workspace ID"
        )
        source_by_id[workspace_id] = source
        validated_sources.append(source)
    if validated_sources != sorted(
        validated_sources, key=lambda value: str(value["workspace_id"])
    ):
        raise AuthoringWorkbenchError(
            "Workspace outcome merge sources are not canonical"
        )
    return source_by_id


def _validate_outcome_merge_source(
    source: object, source_by_id: Mapping[str, JsonDocument], base_workspace_id: object
) -> None:
    if not isinstance(source, dict) or set(source) != {
        "workspace_id",
        "config_fingerprint",
        "state_sha256",
        "terminal_item_count",
    }:
        raise AuthoringWorkbenchError("Workspace outcome merge source is malformed")
    workspace_id = source.get("workspace_id")
    if (
        not isinstance(workspace_id, str)
        or not re.fullmatch(r"resume-[0-9a-f]{24}-[0-9a-f]{16}", workspace_id)
        or workspace_id in source_by_id
        or workspace_id == base_workspace_id
    ):
        raise AuthoringWorkbenchError(
            "Workspace outcome merge source identity is invalid"
        )
    _require_sha256(
        source.get("config_fingerprint"),
        "Outcome merge source configuration fingerprint",
    )
    _require_sha256(source.get("state_sha256"), "Outcome merge source state SHA-256")
    count = source.get("terminal_item_count")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise AuthoringWorkbenchError("Workspace outcome merge source count is invalid")


def _workspace_extension_queue_ids(
    workspace: WorkspaceDocument, field: str
) -> set[str]:
    extension = workspace.get(field)
    items = extension.get("items") if isinstance(extension, dict) else None
    if not isinstance(items, list):
        return set()
    return {
        str(value["queue_id"])
        for value in items
        if isinstance(value, dict) and isinstance(value.get("queue_id"), str)
    }


def _outcome_merge_extension_queue_ids(
    workspace: WorkspaceDocument,
) -> tuple[set[str], object, set[str]]:
    audio_event = workspace.get("audio_event_composition")
    audio_event_queue_id = (
        audio_event.get("queue_id") if isinstance(audio_event, dict) else None
    )
    return (
        _workspace_extension_queue_ids(workspace, "terminal_conflict_merge"),
        audio_event_queue_id,
        _workspace_extension_queue_ids(workspace, "reviewed_rejection_live_fallback"),
    )


def _validate_outcome_merge_item(
    item: object,
    source_by_id: Mapping[str, JsonDocument],
    state_items: JsonDocument,
    terminal_queue_ids: set[str],
    audio_event_queue_id: object,
    rejection_queue_ids: set[str],
) -> tuple[str, str]:
    if not isinstance(item, dict) or set(item) != {
        "queue_id",
        "source_workspace_id",
        "source_state_sha256",
        "source_item_sha256",
        "audio_sha256",
        "status",
        "review_status",
    }:
        raise AuthoringWorkbenchError("Workspace outcome merge item is malformed")
    queue_id = _required_text(item.get("queue_id"), "Outcome merge queue ID")
    source_workspace_id = _required_text(
        item.get("source_workspace_id"), "Outcome merge source workspace ID"
    )
    source = source_by_id.get(source_workspace_id)
    if (
        source is None
        or item.get("source_state_sha256") != source["state_sha256"]
        or (item.get("status"), item.get("review_status"))
        not in {("approved", "approved"), ("generated", "rejected")}
    ):
        raise AuthoringWorkbenchError(
            "Workspace outcome merge item provenance is inconsistent"
        )
    source_item_sha256 = _require_sha256(
        item.get("source_item_sha256"), "Outcome merge source item SHA-256"
    )
    audio_sha256 = _require_sha256(
        item.get("audio_sha256"), "Outcome merge WAV SHA-256"
    )
    if queue_id != audio_event_queue_id:
        _validate_outcome_merge_result(
            state_items.get(queue_id),
            item,
            queue_id,
            source_item_sha256,
            audio_sha256,
            terminal_queue_ids,
            rejection_queue_ids,
        )
    return queue_id, source_workspace_id


def _validate_outcome_merge_result(
    result: object,
    item: JsonDocument,
    queue_id: str,
    source_item_sha256: str,
    audio_sha256: str,
    terminal_queue_ids: set[str],
    rejection_queue_ids: set[str],
) -> None:
    if not isinstance(result, dict) or not _terminal_review_outcome(result):
        raise AuthoringWorkbenchError(
            f"Workspace outcome merge result is not terminal for {queue_id!r}"
        )
    expected = {key: value for key, value in item.items() if key != "queue_id"}
    if result.get("outcome_merge") != expected:
        raise AuthoringWorkbenchError(
            f"Workspace outcome merge result changed for {queue_id!r}"
        )
    source_result = result.copy()
    source_result.pop("outcome_merge", None)
    if queue_id in terminal_queue_ids:
        source_result.pop("terminal_conflict_resolution", None)
    if queue_id in rejection_queue_ids:
        _validate_merged_fallback_base(source_result, queue_id, terminal_queue_ids)
    if canonical_document_sha256(source_result) != source_item_sha256:
        raise AuthoringWorkbenchError(
            f"Workspace merged source item changed for {queue_id!r}"
        )
    # The state audit already verified the recording itself. Bind that
    # exact digest to the independent ledger entry.
    if result.get("file_sha256") != audio_sha256:
        raise AuthoringWorkbenchError(
            f"Workspace outcome merge WAV changed for {queue_id!r}"
        )


def _validate_merged_fallback_base(
    source_result: JsonDocument, queue_id: str, terminal_queue_ids: set[str]
) -> None:
    fallback = source_result.pop("live_fallback", None)
    evidence = fallback.get("evidence") if isinstance(fallback, dict) else None
    base_result = (
        evidence["base_result"].copy()
        if isinstance(evidence, dict) and isinstance(evidence.get("base_result"), dict)
        else None
    )
    if base_result is None:
        raise AuthoringWorkbenchError(
            f"Workspace merged fallback evidence changed for {queue_id!r}"
        )
    base_result.pop("outcome_merge", None)
    if queue_id in terminal_queue_ids:
        base_result.pop("terminal_conflict_resolution", None)
    if "updated_at" in base_result:
        source_result["updated_at"] = base_result["updated_at"]
    else:
        source_result.pop("updated_at", None)
    if source_result != base_result:
        raise AuthoringWorkbenchError(
            f"Workspace merged fallback base changed for {queue_id!r}"
        )


def _validate_merge_ledger_counts(
    queue_ids: Sequence[str],
    counts: Counter[str],
    source_by_id: Mapping[str, JsonDocument],
    label: str,
) -> None:
    if queue_ids != sorted(set(queue_ids)):
        raise AuthoringWorkbenchError(f"Workspace {label} item ledger is not canonical")
    if any(
        counts[workspace_id] != source["terminal_item_count"]
        for workspace_id, source in source_by_id.items()
    ):
        raise AuthoringWorkbenchError(
            f"Workspace {label} source counts are inconsistent"
        )


def _validate_workspace_terminal_conflict_merge(
    directory: Path,
    workspace: WorkspaceDocument,
    *,
    state: GenerationState | None = None,
) -> None:
    merge_value = workspace.get("terminal_conflict_merge")
    if merge_value is None:
        return
    _validate_terminal_conflict_merge_header(merge_value)
    merge = _json_document(
        merge_value, "Workspace terminal conflict merge provenance is malformed"
    )
    source_by_id = _validate_terminal_conflict_merge_sources(merge)
    items = merge.get("items")
    if not isinstance(items, list) or not items:
        raise AuthoringWorkbenchError(
            "Workspace terminal conflict item ledger is empty"
        )
    state = _load_workspace_generation_state(
        state,
        directory / "generated-audio/generation-state.sqlite3",
        directory / "queue.jsonl",
    )
    state_items = _json_document(
        state.get("items"), "Workspace generation state items are malformed"
    )
    queue_ids = []
    counts: Counter[str] = Counter()
    for item in items:
        queue_id, source_workspace_id = _validate_terminal_conflict_merge_item(
            item, source_by_id, state_items
        )
        queue_ids.append(queue_id)
        counts[source_workspace_id] += 1
    _validate_merge_ledger_counts(queue_ids, counts, source_by_id, "terminal conflict")


def _validate_terminal_conflict_merge_header(merge: object) -> int:
    fields = {
        "schema",
        "schema_version",
        "base_workspace_id",
        "base_state_sha256",
        "source_report_id",
        "source_reconciliation_sha256",
        "terminal_resolution_id",
        "terminal_resolution_sha256",
        "terminal_successor_id",
        "terminal_successor_sha256",
        "sources",
        "items",
    }
    if (
        not isinstance(merge, dict)
        or set(merge) != fields
        or merge.get("schema") != "vntts.authoring-terminal-conflict-workspace-merge"
        or not _has_exact_schema_version(merge, 1)
    ):
        raise AuthoringWorkbenchError(
            "Workspace terminal conflict merge provenance is malformed"
        )
    base_workspace_id = _required_text(
        merge.get("base_workspace_id"), "Terminal conflict base workspace ID"
    )
    if not re.fullmatch(r"resume-[0-9a-f]{24}-[0-9a-f]{16}", base_workspace_id):
        raise AuthoringWorkbenchError(
            "Workspace terminal conflict base identity is invalid"
        )
    for field in (
        "base_state_sha256",
        "source_report_id",
        "source_reconciliation_sha256",
        "terminal_resolution_id",
        "terminal_resolution_sha256",
        "terminal_successor_id",
        "terminal_successor_sha256",
    ):
        _require_sha256(
            merge.get(field), f"Terminal conflict {field.replace('_', ' ')}"
        )
    return 1


def _validate_terminal_conflict_merge_sources(
    merge: JsonDocument,
) -> dict[str, JsonDocument]:
    sources = merge.get("sources")
    if not isinstance(sources, list) or not sources:
        raise AuthoringWorkbenchError(
            "Workspace terminal conflict source ledger is empty"
        )
    source_by_id: dict[str, JsonDocument] = {}
    validated_sources: list[JsonDocument] = []
    for source_value in sources:
        source = _json_document(
            source_value, "Workspace terminal conflict source is malformed"
        )
        workspace_id = _validate_terminal_conflict_merge_source(source, source_by_id)
        source_by_id[workspace_id] = source
        validated_sources.append(source)
    if validated_sources != sorted(
        validated_sources, key=lambda value: str(value["workspace_id"])
    ):
        raise AuthoringWorkbenchError(
            "Workspace terminal conflict sources are not canonical"
        )
    return source_by_id


def _validate_terminal_conflict_merge_source(
    source: object, source_by_id: Mapping[str, JsonDocument]
) -> str:
    if not isinstance(source, dict) or set(source) != {
        "workspace_id",
        "config_fingerprint",
        "state_sha256",
        "terminal_item_count",
    }:
        raise AuthoringWorkbenchError("Workspace terminal conflict source is malformed")
    workspace_id = _required_text(
        source.get("workspace_id"), "Terminal conflict source workspace ID"
    )
    if (
        not re.fullmatch(r"resume-[0-9a-f]{24}-[0-9a-f]{16}", workspace_id)
        or workspace_id in source_by_id
    ):
        raise AuthoringWorkbenchError(
            "Workspace terminal conflict source identity is invalid"
        )
    _require_sha256(
        source.get("config_fingerprint"),
        "Terminal conflict source configuration fingerprint",
    )
    _require_sha256(
        source.get("state_sha256"), "Terminal conflict source state SHA-256"
    )
    count = source.get("terminal_item_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise AuthoringWorkbenchError(
            "Workspace terminal conflict source count is invalid"
        )
    return workspace_id


def _validate_terminal_conflict_merge_item(
    item: object,
    source_by_id: Mapping[str, JsonDocument],
    state_items: JsonDocument,
) -> tuple[str, str]:
    item_fields = {
        "queue_id",
        "source_workspace_id",
        "source_state_sha256",
        "source_item_sha256",
        "audio_sha256",
        "status",
        "review_status",
        "selected_candidate_id",
        "next_action",
    }
    if not isinstance(item, dict) or set(item) != item_fields:
        raise AuthoringWorkbenchError("Workspace terminal conflict item is malformed")
    queue_id = _required_text(item.get("queue_id"), "Terminal conflict queue ID")
    source_workspace_id = _required_text(
        item.get("source_workspace_id"), "Terminal conflict source workspace ID"
    )
    source = source_by_id.get(source_workspace_id)
    if (
        source is None
        or item.get("source_state_sha256") != source["state_sha256"]
        or (item.get("status"), item.get("review_status"))
        not in {("approved", "approved"), ("generated", "rejected")}
        or item.get("next_action")
        not in {"apply_selected_approved_outcome", "retain_explicit_rejection"}
    ):
        raise AuthoringWorkbenchError(
            "Workspace terminal conflict item provenance is inconsistent"
        )
    _validate_terminal_conflict_item_identity(item)
    _validate_terminal_conflict_result(state_items.get(queue_id), item, queue_id)
    return queue_id, source_workspace_id


def _validate_terminal_conflict_item_identity(item: JsonDocument) -> None:
    _require_sha256(
        item.get("source_item_sha256"), "Terminal conflict source item SHA-256"
    )
    _require_sha256(item.get("audio_sha256"), "Terminal conflict WAV SHA-256")
    _require_sha256(
        item.get("selected_candidate_id"), "Terminal conflict selected candidate ID"
    )
    expected_action = (
        "apply_selected_approved_outcome"
        if item["review_status"] == "approved"
        else "retain_explicit_rejection"
    )
    if item["next_action"] != expected_action:
        raise AuthoringWorkbenchError(
            "Workspace terminal conflict action is inconsistent"
        )


def _validate_terminal_conflict_result(
    result: object, item: JsonDocument, queue_id: str
) -> None:
    if not isinstance(result, dict) or not _terminal_review_outcome(result):
        raise AuthoringWorkbenchError(
            f"Workspace terminal conflict result is not terminal for {queue_id!r}"
        )
    expected = {key: value for key, value in item.items() if key != "queue_id"}
    if result.get("terminal_conflict_resolution") != expected:
        raise AuthoringWorkbenchError(
            f"Workspace terminal conflict result changed for {queue_id!r}"
        )
    source_result = result.copy()
    source_result.pop("terminal_conflict_resolution", None)
    if canonical_document_sha256(source_result) != item["source_item_sha256"]:
        raise AuthoringWorkbenchError(
            f"Workspace terminal conflict source item changed for {queue_id!r}"
        )
    # The state audit already verified the recording itself. Bind that
    # exact digest to the independent ledger entry.
    if result.get("file_sha256") != item["audio_sha256"]:
        raise AuthoringWorkbenchError(
            f"Workspace terminal conflict WAV changed for {queue_id!r}"
        )


def _workspace_run_config_with_policy(run_config: object) -> JsonDocument:
    return normalize_workspace_run_config(
        run_config,
        error_type=AuthoringWorkbenchError,
    )


def _workspace_failure_repair_policy(
    workspace: WorkspaceDocument,
) -> FailureRepairPolicy:
    return workspace_failure_repair_policy(
        workspace,
        error_type=AuthoringWorkbenchError,
    )


def _load_json(path: Path, description: str) -> JsonDocument:
    return load_json_object(path, description, error_type=AuthoringWorkbenchError)


def _load_json_snapshot(
    path: Path, description: str
) -> tuple[JsonDocument, str, bytes]:
    return load_json_object_snapshot(
        path, description, error_type=AuthoringWorkbenchError
    )


def _safe_relative(value: object, label: str) -> Path:
    return safe_relative_path(value, label, error_type=AuthoringWorkbenchError)


def _within(root: Path, relative: Path, label: str) -> Path:
    return contained_path(root, relative, label, error_type=AuthoringWorkbenchError)


def _require_sha256(value: object, label: str) -> str:
    return require_sha256(value, label, error_type=AuthoringWorkbenchError)


def _required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AuthoringWorkbenchError(f"{label} must be non-empty text")
    return value.strip()


__all__ = [
    "_external_input",
    "_legacy_input_digest",
    "_load_bound_workspace_queue",
    "_load_json",
    "_load_json_snapshot",
    "_load_workspace",
    "_load_workspace_generation_state",
    "_load_workspace_scoped",
    "_load_workspace_snapshot",
    "_parse_history_timestamp",
    "_require_sha256",
    "_required_text",
    "_safe_relative",
    "_stable_workspace_state",
    "_validate_import_history",
    "_validate_workspace_carry_forward",
    "_validate_workspace_failure_reference_binding",
    "_validate_workspace_input_config",
    "_validate_workspace_offline_fallback_state",
    "_validate_workspace_outcome_merge",
    "_validate_workspace_queue_extension",
    "_validate_workspace_terminal_conflict_merge",
    "_within",
    "_workspace_failure_repair_policy",
    "_workspace_run_config_with_policy",
    "_workspace_title",
    "load_workspace_authority",
    "load_workspace_transfer_inputs",
    "requires_stable_workspace_state",
    "validate_workspace_state_extensions",
    "validate_workspace_provenance_extensions",
]
