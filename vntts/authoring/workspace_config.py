"""Leaf identity and filesystem validation for workspace configuration."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from vntts.authoring.failure_repair import (
    FailureRepairPolicy,
    FailureRepairPolicyError,
)
from vntts.authoring.missing_voice_policy import (
    MissingVoicePolicy,
    MissingVoicePolicyError,
)
from vntts.authoring.workspace_foundation import (
    contained_regular_file,
    require_sha256,
)
from vntts.document_identity import canonical_document_sha256, sha256_file
from vntts.path_safety import read_regular_bytes


def normalize_workspace_run_config(
    run_config: object, *, error_type: type[Exception] = ValueError
) -> dict[str, object]:
    """Normalize every supported workspace run-config generation."""
    if not isinstance(run_config, dict):
        raise error_type("Workspace run configuration is malformed")
    legacy_fields = {"backend", "model", "generation_profile"}
    fallback_fields = legacy_fields | {"missing_voice_policy"}
    current_fields = fallback_fields | {"failure_repair_policy"}
    projection_fields = current_fields | {"audio_event_spoken_projection_queue_ids"}
    if frozenset(run_config) not in {
        frozenset(legacy_fields),
        frozenset(fallback_fields),
        frozenset(current_fields),
        frozenset(projection_fields),
    }:
        raise error_type("Workspace run configuration is malformed")
    try:
        policy = MissingVoicePolicy.from_document(
            run_config.get("missing_voice_policy")
        )
        repair_policy = FailureRepairPolicy.from_document(
            run_config.get("failure_repair_policy")
        )
    except (MissingVoicePolicyError, FailureRepairPolicyError) as error:
        raise error_type(str(error)) from error
    projection_ids = run_config.get("audio_event_spoken_projection_queue_ids", [])
    if (
        not isinstance(projection_ids, list)
        or any(
            not isinstance(value, str) or not value.strip() for value in projection_ids
        )
        or projection_ids != sorted(set(projection_ids))
    ):
        raise error_type("Workspace audio-event spoken projections are malformed")
    normalized = {
        "backend": run_config.get("backend"),
        "model": run_config.get("model"),
        "generation_profile": run_config.get("generation_profile"),
        "missing_voice_policy": policy.to_document(),
        "failure_repair_policy": repair_policy.to_document(),
    }
    if projection_ids:
        normalized["audio_event_spoken_projection_queue_ids"] = list(projection_ids)
    return normalized


def workspace_audio_event_spoken_projection_queue_ids(
    workspace: Mapping[str, object], *, error_type: type[Exception] = ValueError
) -> tuple[str, ...]:
    """Return exact mixed-event IDs authorized for spoken-only pregeneration."""
    config = normalize_workspace_run_config(
        workspace.get("run_config"), error_type=error_type
    )
    projection_ids = config.get("audio_event_spoken_projection_queue_ids", [])
    if not isinstance(projection_ids, list):
        raise error_type("Workspace audio-event spoken projections are malformed")
    return tuple(value for value in projection_ids if isinstance(value, str))


def workspace_missing_voice_policy(
    workspace: Mapping[str, object], *, error_type: type[Exception] = ValueError
) -> MissingVoicePolicy:
    """Load the normalized missing-voice policy bound to a workspace."""
    config = normalize_workspace_run_config(
        workspace.get("run_config"), error_type=error_type
    )
    return MissingVoicePolicy.from_document(config["missing_voice_policy"])


def workspace_failure_repair_policy(
    workspace: Mapping[str, object], *, error_type: type[Exception] = ValueError
) -> FailureRepairPolicy:
    """Load the normalized failure-repair policy bound to a workspace."""
    config = normalize_workspace_run_config(
        workspace.get("run_config"), error_type=error_type
    )
    return FailureRepairPolicy.from_document(config["failure_repair_policy"])


def workspace_config_fingerprint(
    import_id: str,
    story_config: object,
    voice_config: object,
    narrator_character: str,
    run_config: object,
    carry_forward: object | None = None,
    outcome_merge: object | None = None,
    failure_reference_binding: object | None = None,
    terminal_conflict_merge: object | None = None,
    config_rebase: object | None = None,
    audio_event_composition: object | None = None,
    explicit_fallback_merge: object | None = None,
    known_role_live_fallback: object | None = None,
    audio_event_omission: object | None = None,
    audio_event_projection_fallback: object | None = None,
    reviewed_waveform_publication: object | None = None,
    reviewed_rejection_live_fallback: object | None = None,
    queue_extension: object | None = None,
) -> str:
    """Return the canonical SHA-256 identity of one workspace configuration."""
    fingerprint: dict[str, object] = {
        "import_id": import_id,
        "story_index": story_config,
        "voice_manifest": voice_config,
        "narrator_character": narrator_character,
        "run_config": run_config,
    }
    fingerprint.update(
        {
            field: value
            for field, value in {
                "carry_forward": carry_forward,
                "outcome_merge": outcome_merge,
                "failure_reference_binding": failure_reference_binding,
                "terminal_conflict_merge": terminal_conflict_merge,
                "config_rebase": config_rebase,
                "audio_event_composition": audio_event_composition,
                "explicit_fallback_merge": explicit_fallback_merge,
                "known_role_live_fallback": known_role_live_fallback,
                "audio_event_omission": audio_event_omission,
                "audio_event_projection_fallback": audio_event_projection_fallback,
                "reviewed_waveform_publication": reviewed_waveform_publication,
                "reviewed_rejection_live_fallback": reviewed_rejection_live_fallback,
                "queue_extension": queue_extension,
            }.items()
            if value is not None
        }
    )
    return canonical_document_sha256(fingerprint, allow_nan=True)


_SUCCESSOR_OVERLAY_FIELDS = frozenset(
    {
        "run_config",
        "carry_forward",
        "outcome_merge",
        "failure_reference_binding",
        "terminal_conflict_merge",
        "config_rebase",
        "audio_event_composition",
        "explicit_fallback_merge",
        "known_role_live_fallback",
        "audio_event_omission",
        "audio_event_projection_fallback",
        "reviewed_waveform_publication",
        "reviewed_rejection_live_fallback",
        "queue_extension",
    }
)


def workspace_successor_config_fingerprint(
    workspace: Mapping[str, object],
    import_id: str,
    *,
    overlays: Mapping[str, object],
) -> str:
    """Fingerprint a successor that replaces only its named provenance overlays."""
    unknown = set(overlays) - _SUCCESSOR_OVERLAY_FIELDS
    if unknown:
        raise ValueError(f"Unknown workspace successor overlays: {sorted(unknown)!r}")
    narrator = workspace.get("narrator_character")
    if not isinstance(narrator, str) or not narrator.strip():
        raise ValueError("Workspace narrator character must be non-empty text")
    fields = {
        field: workspace.get(field)
        for field in _SUCCESSOR_OVERLAY_FIELDS
        if field != "run_config"
    }
    fields.update(
        {field: value for field, value in overlays.items() if field != "run_config"}
    )
    return workspace_config_fingerprint(
        import_id,
        workspace.get("story_index"),
        workspace.get("voice_manifest"),
        narrator,
        overlays.get("run_config", workspace.get("run_config")),
        **fields,
    )


def workspace_id_for_config(import_id: str, config_fingerprint: str) -> str:
    """Return the canonical directory name for one workspace configuration."""
    return f"resume-{import_id.removeprefix('legacy-')}-{config_fingerprint[:16]}"


def workspace_queue_sha256(
    workspace: Mapping[str, object], *, error_type: type[Exception] = ValueError
) -> str:
    """Return the current immutable queue identity for old and extended workspaces."""
    extension = workspace.get("queue_extension")
    if extension is not None:
        if not isinstance(extension, dict):
            raise error_type("Workspace queue extension is malformed")
        return require_sha256(
            extension.get("queue_sha256"),
            "Workspace extended queue SHA-256",
            error_type=error_type,
        )
    inventory = workspace.get("seed_inventory", [])
    if not isinstance(inventory, list):
        inventory = []
    digest = next(
        (
            value.get("sha256")
            for value in inventory
            if isinstance(value, dict) and value.get("path") == "queue.jsonl"
        ),
        None,
    )
    return require_sha256(digest, "Workspace queue SHA-256", error_type=error_type)


@dataclass(frozen=True)
class WorkspaceVoiceSnapshot:
    path: Path
    payload: bytes
    sha256: str
    references: dict[Path, str]


def selected_voice_manifest_path(
    directory: str | Path,
    workspace: Mapping[str, object],
    selected: str | Path | None = None,
    *,
    error_type: type[Exception] = ValueError,
) -> Path | None:
    """Resolve and checksum-validate the selected manifest and its references."""
    snapshot = load_workspace_voice_snapshot(
        directory, workspace, selected, error_type=error_type
    )
    return None if snapshot is None else snapshot.path


def load_workspace_voice_snapshot(
    directory: str | Path,
    workspace: Mapping[str, object],
    selected: str | Path | None = None,
    *,
    error_type: type[Exception] = ValueError,
) -> WorkspaceVoiceSnapshot | None:
    """Keep the exact manifest bytes and WAV hashes checked for this operation."""
    value = workspace.get("voice_manifest")
    if not isinstance(value, dict) or not isinstance(value.get("path"), str):
        return None
    path = contained_regular_file(
        directory, value["path"], "Voice manifest snapshot", error_type=error_type
    )
    if selected is not None and Path(selected).expanduser().resolve() != path:
        raise error_type("Configure the workspace voice snapshot before generation")
    try:
        payload = read_regular_bytes(path)
    except OSError as error:
        raise error_type(f"Unable to read voice manifest snapshot: {error}") from error
    digest = hashlib.sha256(payload).hexdigest()
    if digest != require_sha256(
        value.get("sha256"),
        "Voice manifest snapshot SHA-256",
        error_type=error_type,
    ):
        raise error_type("Workspace voice manifest snapshot was modified")
    references: dict[Path, str] = {}
    for control in value.get("controls", []):
        reference = contained_regular_file(
            directory,
            control.get("path"),
            "Voice reference snapshot",
            error_type=error_type,
        )
        expected = require_sha256(
            control.get("sha256"),
            "Voice reference snapshot SHA-256",
            error_type=error_type,
        )
        if sha256_file(reference) != expected:
            raise error_type("Workspace voice reference snapshot was modified")
        references[reference] = expected
    return WorkspaceVoiceSnapshot(path, payload, digest, references)


__all__ = [
    "WorkspaceVoiceSnapshot",
    "load_workspace_voice_snapshot",
    "normalize_workspace_run_config",
    "selected_voice_manifest_path",
    "workspace_audio_event_spoken_projection_queue_ids",
    "workspace_config_fingerprint",
    "workspace_id_for_config",
    "workspace_failure_repair_policy",
    "workspace_missing_voice_policy",
    "workspace_queue_sha256",
    "workspace_successor_config_fingerprint",
]
