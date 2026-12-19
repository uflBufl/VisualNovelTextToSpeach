"""Wire records for exact selected failure-reference projections."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath

from vntts.authoring.authority import (
    AuthoringAuthorityError,
    AuthoritySnapshot,
    assert_authority_snapshot,
    capture_authority_file,
)
from vntts.authoring.source_reference_bindings import queue_voice_overrides_sha256
from vntts.content_revision import SourceSignature, reusable_file_signature
from vntts.document_identity import (
    canonical_document_sha256,
    is_lowercase_sha256,
    sha256_file,
)
from vntts.json_types import has_schema_version
from vntts.path_safety import contained_regular_file, safe_relative_path

FAILURE_REFERENCE_BINDING_SCHEMA = "vntts.authoring-failure-reference-binding"
FAILURE_REFERENCE_BINDING_VERSION = 2
_LEGACY_FAILURE_REFERENCE_BINDING_VERSION = 1
_AUTHORITY_FIELDS = {
    "workspace_id",
    "workspace_sha256",
    "queue_sha256",
    "state_sha256",
    "voice_manifest_sha256",
    "audit_sha256",
    "blind_key_sha256",
    "decisions_sha256",
}
_GROUP_FIELDS = {
    "group_id",
    "synthesis_voice_character",
    "control_character",
    "speaker",
    "candidate_id",
    "voice_character",
    "reference",
    "reference_sha256",
    "source_reference",
    "cases",
}


class FailureReferenceBindingError(RuntimeError):
    """A selected-reference overlay is incomplete, unsafe or inconsistent."""


def _binding_document_sha256(document: object) -> str:
    try:
        return canonical_document_sha256(document)
    except (TypeError, ValueError) as error:
        raise FailureReferenceBindingError(
            f"Reference binding document cannot be canonically hashed: {error}"
        ) from error


@dataclass(frozen=True)
class FailureReferenceBinding:
    directory: Path
    binding_id: str
    audit_id: str
    decision_set_id: str
    group_count: int
    case_count: int
    created: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "directory": str(self.directory),
            "binding": str(self.directory / "binding.json"),
            "binding_id": self.binding_id,
            "audit_id": self.audit_id,
            "decision_set_id": self.decision_set_id,
            "group_count": self.group_count,
            "case_count": self.case_count,
            "created": self.created,
        }


# Keep public exception/result pickle and introspection identity at the original API.
FailureReferenceBindingError.__module__ = "vntts.authoring.failure_reference_binding"
FailureReferenceBinding.__module__ = "vntts.authoring.failure_reference_binding"


@dataclass(frozen=True)
class SelectedReference:
    group_id: str
    character: str
    relative: PurePosixPath
    path: Path
    sha256: str
    signature: SourceSignature | None


@dataclass(frozen=True)
class FailureReferenceSnapshot:
    """The exact binding document and its validated, ordered group selections."""

    binding: FailureReferenceBinding
    document: dict[str, object]
    sha256: str
    signature: SourceSignature | None
    selections: tuple[SelectedReference, ...]
    overrides: dict[str, str]

    def inventory(self, prefix: Path) -> list[dict[str, str]]:
        return [
            {
                "path": (prefix / item.relative).as_posix(),
                "sha256": item.sha256,
            }
            for item in self.selections
        ]


def load_failure_reference_binding(directory: str | Path) -> FailureReferenceBinding:
    """Validate one self-contained selected-reference overlay."""
    return load_failure_reference_snapshot(directory).binding


def load_failure_reference_snapshot(
    directory: str | Path, *, expected_sha256: str | None = None
) -> FailureReferenceSnapshot:
    """Bind the parsed bytes to the workspace hash or recheck an unbound input."""
    try:
        snapshot, signature = _load_binding_document(directory)
        if expected_sha256 is not None and snapshot.sha256 != expected_sha256:
            raise FailureReferenceBindingError(
                "Workspace failure-reference binding snapshot was modified"
            )
        checked = _validate_binding_document(snapshot, signature)
        if expected_sha256 is None:
            assert_authority_snapshot(snapshot, "reference binding")
    except (AuthoringAuthorityError, OSError) as error:
        raise FailureReferenceBindingError(str(error)) from error
    return checked


def _validate_binding_document(
    snapshot: AuthoritySnapshot, signature: SourceSignature | None
) -> FailureReferenceSnapshot:
    directory = snapshot.path.parent
    document = snapshot.json_document("reference binding document")
    binding_id, audit_id, decision_set_id, schema_version = _validate_binding_header(
        document
    )
    _validate_binding_authority(document.get("source_authority"))
    groups, overrides = _binding_inventory(document)
    expected_overrides, selections = _validate_binding_groups(
        directory, groups, schema_version
    )
    if overrides != dict(sorted(expected_overrides.items())):
        raise FailureReferenceBindingError(
            "Reference binding queue override inventory changed"
        )
    if document.get("queue_voice_overrides_sha256") != queue_voice_overrides_sha256(
        expected_overrides
    ):
        raise FailureReferenceBindingError(
            "Reference binding queue override checksum changed"
        )
    binding = FailureReferenceBinding(
        directory,
        binding_id,
        audit_id,
        decision_set_id,
        len(groups),
        len(expected_overrides),
        False,
    )
    return FailureReferenceSnapshot(
        binding, document, snapshot.sha256, signature, selections, expected_overrides
    )


def _load_binding_document(
    directory: str | Path,
) -> tuple[AuthoritySnapshot, SourceSignature | None]:
    argument = Path(directory).expanduser()
    if argument.is_symlink():
        raise FailureReferenceBindingError(
            "Reference binding directory must not be a symlink"
        )
    resolved = argument.resolve()
    path = resolved / "binding.json"
    if path.is_symlink():
        raise FailureReferenceBindingError("Reference binding must not be a symlink")
    signature = reusable_file_signature(path)
    return capture_authority_file(path, "reference binding", root=resolved), signature


def _validate_binding_header(
    document: dict[str, object],
) -> tuple[str, str, str, int]:
    schema_version = document.get("schema_version")
    if (
        document.get("schema") != FAILURE_REFERENCE_BINDING_SCHEMA
        or type(schema_version) is not int
        or schema_version
        not in {
            _LEGACY_FAILURE_REFERENCE_BINDING_VERSION,
            FAILURE_REFERENCE_BINDING_VERSION,
        }
    ):
        raise FailureReferenceBindingError("Unsupported reference binding schema")
    identity = {
        key: value
        for key, value in document.items()
        if key not in {"binding_id", "published_at"}
    }
    binding_id = _sha256(document.get("binding_id"), "Reference binding ID")
    if binding_id != _binding_document_sha256(identity):
        raise FailureReferenceBindingError("Reference binding identity changed")
    _validate_binding_timestamp(document)
    return (
        binding_id,
        _sha256(document.get("audit_id"), "Reference audit ID"),
        _sha256(document.get("decision_set_id"), "Reference decision-set ID"),
        schema_version,
    )


def _validate_binding_timestamp(document: dict[str, object]) -> None:
    try:
        value = document["published_at"]
        if not isinstance(value, str):
            raise TypeError
        published_at = datetime.fromisoformat(value)
    except (KeyError, TypeError, ValueError) as error:
        raise FailureReferenceBindingError(
            "Reference binding publication timestamp is malformed"
        ) from error
    if published_at.tzinfo is None or published_at.utcoffset() is None:
        raise FailureReferenceBindingError(
            "Reference binding publication timestamp requires a timezone"
        )


def _validate_binding_authority(authority: object) -> None:
    if not isinstance(authority, dict) or set(authority) != _AUTHORITY_FIELDS:
        raise FailureReferenceBindingError("Reference binding authority is malformed")
    _text(authority["workspace_id"], "Reference binding workspace ID")
    for field in set(authority) - {"workspace_id"}:
        _sha256(authority[field], f"Reference binding {field}")


def _binding_inventory(
    document: dict[str, object],
) -> tuple[list[object], dict[object, object]]:
    groups = document.get("groups")
    overrides = document.get("queue_voice_overrides")
    if not isinstance(groups, list) or not groups or not isinstance(overrides, dict):
        raise FailureReferenceBindingError("Reference binding inventory is malformed")
    return groups, overrides


def _validate_binding_groups(
    directory: Path, groups: list[object], schema_version: int
) -> tuple[dict[str, str], tuple[SelectedReference, ...]]:
    seen_groups: set[str] = set()
    seen_queue_ids: set[str] = set()
    expected_overrides: dict[str, str] = {}
    voices: set[str] = set()
    selections = []
    checked: dict[Path, SelectedReference] = {}
    for raw_group in groups:
        group = _binding_group(raw_group, schema_version)
        group_id, voice = _validate_group_identity(group, seen_groups, voices)
        selection = _validate_group_reference(
            directory, group, group_id, voice, checked
        )
        selections.append(selection)
        if "selection_authority" in group:
            _validate_selection_authority(
                group["selection_authority"], selected_reference_sha256=selection.sha256
            )
        _validate_group_cases(group["cases"], voice, seen_queue_ids, expected_overrides)
    return expected_overrides, tuple(selections)


def _binding_group(group: object, schema_version: int) -> dict[object, object]:
    accepted_shapes = {frozenset(_GROUP_FIELDS)}
    if schema_version == FAILURE_REFERENCE_BINDING_VERSION:
        accepted_shapes.add(frozenset({*_GROUP_FIELDS, "selection_authority"}))
    if not isinstance(group, dict) or frozenset(group) not in accepted_shapes:
        raise FailureReferenceBindingError("Reference binding group is malformed")
    return group


def _validate_group_identity(
    group: dict[object, object], seen_groups: set[str], voices: set[str]
) -> tuple[str, str]:
    group_id = _sha256(group["group_id"], "Reference binding group ID")
    if group_id in seen_groups:
        raise FailureReferenceBindingError("Reference binding group is duplicated")
    seen_groups.add(group_id)
    voice = _text(group["voice_character"], "Reference binding voice")
    if voice in voices:
        raise FailureReferenceBindingError("Reference binding voice is duplicated")
    voices.add(voice)
    _text(group["synthesis_voice_character"], "Audited synthesis voice")
    _text(group["control_character"], "Audited control character")
    _text(group["speaker"], "Audited speaker")
    _text(group["candidate_id"], "Reference binding candidate")
    return group_id, voice


def _validate_group_reference(
    directory: Path,
    group: dict[object, object],
    group_id: str,
    voice: str,
    checked: dict[Path, SelectedReference],
) -> SelectedReference:
    _safe_relative(group["source_reference"], "Audited source reference")
    relative = _safe_relative(group["reference"], "Selected reference")
    reference = _contained_regular_file(directory, relative, "selected reference")
    digest = _sha256(group["reference_sha256"], "Selected reference SHA-256")
    previous = checked.get(reference)
    if previous is None:
        signature = reusable_file_signature(reference)
        observed = sha256_file(reference)
    else:
        signature, observed = previous.signature, previous.sha256
    if observed != digest:
        raise FailureReferenceBindingError("Selected reference changed")
    selected = SelectedReference(
        group_id, voice, relative, reference, digest, signature
    )
    checked[reference] = selected
    return selected


def _validate_group_cases(
    cases: object,
    voice: str,
    seen_queue_ids: set[str],
    expected_overrides: dict[str, str],
) -> None:
    if not isinstance(cases, list) or not cases:
        raise FailureReferenceBindingError("Reference binding cases are malformed")
    for case in cases:
        if not isinstance(case, dict) or set(case) != {"queue_id", "failure_sha256"}:
            raise FailureReferenceBindingError("Reference binding case is malformed")
        queue_id = _text(case["queue_id"], "Reference binding queue ID")
        _sha256(case["failure_sha256"], "Reference failure SHA-256")
        if queue_id in seen_queue_ids:
            raise FailureReferenceBindingError(
                "Reference binding queue ID is duplicated"
            )
        seen_queue_ids.add(queue_id)
        expected_overrides[queue_id] = voice


def _validate_selection_authority(
    value: object, *, selected_reference_sha256: str
) -> None:
    blind_required = {
        "schema",
        "schema_version",
        "comparison_id",
        "comparison_sha256",
        "source_audit_id",
        "source_audit_sha256",
        "listening_session_sha256",
        "listening_key_sha256",
        "listening_report_sha256",
        "trial_id",
        "selected_side",
        "selected_arm_id",
        "selected_render_sha256",
        "source_candidate_group_id",
        "source_candidate_id",
        "source_reference",
        "selected_reference_sha256",
        "queue_id",
        "text_sha256",
    }
    hypothesis_required = {
        "schema",
        "schema_version",
        "review_id",
        "review_sha256",
        "decision_sha256",
        "comparison_id",
        "comparison_sha256",
        "source_audit_id",
        "source_audit_sha256",
        "selected_arm_id",
        "selected_arm_report_sha256",
        "selected_render_sha256",
        "source_candidate_group_id",
        "source_candidate_id",
        "source_reference",
        "selected_reference_sha256",
        "queue_id",
        "text_sha256",
    }
    if (
        not isinstance(value, dict)
        or not has_schema_version(value, 1)
        or value.get("selected_reference_sha256") != selected_reference_sha256
    ):
        raise FailureReferenceBindingError(
            "Reference binding selection authority is malformed"
        )
    schema = value.get("schema")
    if schema == "vntts.authoring-reference-render-selection":
        if set(value) != blind_required or value.get("selected_side") not in {"a", "b"}:
            raise FailureReferenceBindingError(
                "Reference binding selection authority is malformed"
            )
        hash_fields = {
            "comparison_id",
            "comparison_sha256",
            "source_audit_id",
            "source_audit_sha256",
            "listening_session_sha256",
            "listening_key_sha256",
            "listening_report_sha256",
            "selected_render_sha256",
            "source_candidate_group_id",
            "selected_reference_sha256",
            "text_sha256",
        }
        excluded_text_fields = {"schema_version", "selected_side"}
    elif schema == "vntts.authoring-render-hypothesis-selection":
        if set(value) != hypothesis_required:
            raise FailureReferenceBindingError(
                "Reference binding selection authority is malformed"
            )
        hash_fields = {
            "review_id",
            "review_sha256",
            "decision_sha256",
            "comparison_id",
            "comparison_sha256",
            "source_audit_id",
            "source_audit_sha256",
            "selected_arm_report_sha256",
            "selected_render_sha256",
            "source_candidate_group_id",
            "selected_reference_sha256",
            "text_sha256",
        }
        excluded_text_fields = {"schema_version"}
    else:
        raise FailureReferenceBindingError(
            "Reference binding selection authority is malformed"
        )
    for field in hash_fields:
        _sha256(value[field], f"Reference selection {field}")
    required = (
        blind_required
        if schema.endswith("reference-render-selection")
        else hypothesis_required
    )
    for field in required - hash_fields - excluded_text_fields:
        _text(value[field], f"Reference selection {field}")


def load_failure_reference_binding_document(directory: str | Path) -> dict[str, object]:
    """Return a validated binding document for runtime control construction."""
    return load_failure_reference_snapshot(directory).document


def _contained_regular_file(
    directory: str | Path, relative: object, label: str
) -> Path:
    return Path(
        contained_regular_file(
            directory, relative, label, error_type=FailureReferenceBindingError
        )
    )


def _safe_relative(value: object, label: str) -> PurePosixPath:
    if isinstance(value, PurePosixPath):
        value = value.as_posix()
    return PurePosixPath(
        *safe_relative_path(value, label, error_type=FailureReferenceBindingError).parts
    )


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise FailureReferenceBindingError(f"{label} must be non-empty text")
    return value


def _sha256(value: object, label: str) -> str:
    if not is_lowercase_sha256(value):
        raise FailureReferenceBindingError(f"{label} must be a lowercase SHA-256")
    return value


__all__ = [
    "FAILURE_REFERENCE_BINDING_SCHEMA",
    "FAILURE_REFERENCE_BINDING_VERSION",
    "FailureReferenceBinding",
    "FailureReferenceBindingError",
    "FailureReferenceSnapshot",
    "load_failure_reference_binding",
    "load_failure_reference_binding_document",
    "load_failure_reference_snapshot",
]
