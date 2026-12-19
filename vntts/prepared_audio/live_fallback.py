"""Shared on-disk live fallback policy and evidence validation."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import TypeGuard

from vntts.document_identity import canonical_document_sha256, is_lowercase_sha256
from vntts.json_types import has_schema_version

LIVE_FALLBACK_SCHEMA = "vntts.authoring-live-fallback-decision"
LIVE_FALLBACK_VERSION = 1
LIVE_FALLBACK_EVIDENCE_VERSION = 2
LIVE_FALLBACK_REVIEW_EVIDENCE_VERSION = 3
LIVE_FALLBACK_MISSING_VOICE_EVIDENCE_VERSION = 4
LIVE_FALLBACK_KNOWN_ROLE_EVIDENCE_VERSION = 5
LIVE_FALLBACK_AUDIO_EVENT_PROJECTION_VERSION = 6
LIVE_FALLBACK_REVIEWED_REJECTION_VERSION = 7
LIVE_FALLBACK_AUTOMATIC_RECOVERY_VERSION = 8
LIVE_FALLBACK_EVIDENCE_SCHEMA = "vntts.authoring-live-fallback-evidence"
MISSING_VOICE_LIVE_FALLBACK_EVIDENCE_SCHEMA = (
    "vntts.authoring-missing-voice-live-fallback-evidence"
)
KNOWN_ROLE_LIVE_FALLBACK_EVIDENCE_SCHEMA = (
    "vntts.authoring-known-role-live-fallback-evidence"
)
AUDIO_EVENT_PROJECTION_LIVE_FALLBACK_EVIDENCE_SCHEMA = (
    "vntts.authoring-audio-event-projection-live-fallback-evidence"
)
REVIEWED_REJECTION_LIVE_FALLBACK_EVIDENCE_SCHEMA = (
    "vntts.authoring-reviewed-rejection-live-fallback-evidence"
)
AUTOMATIC_RECOVERY_LIVE_FALLBACK_EVIDENCE_SCHEMA = (
    "vntts.self-service-automatic-recovery-live-fallback-evidence"
)
LIVE_FALLBACK_HYPOTHESES_EXHAUSTED = "generation_hypotheses_exhausted"
LIVE_FALLBACK_AUTOMATIC_RECOVERY_EXHAUSTED = "automatic_recovery_exhausted"
LIVE_FALLBACK_REASONS = frozenset(
    {
        "offline_fallback_exhausted",
        "reference_unavailable_after_audit",
        "generated_audio_rejected",
        LIVE_FALLBACK_HYPOTHESES_EXHAUSTED,
        LIVE_FALLBACK_AUTOMATIC_RECOVERY_EXHAUSTED,
    }
)

LIVE_FALLBACK_EVIDENCE_REASONS = {
    LIVE_FALLBACK_EVIDENCE_VERSION: LIVE_FALLBACK_HYPOTHESES_EXHAUSTED,
    LIVE_FALLBACK_REVIEW_EVIDENCE_VERSION: LIVE_FALLBACK_HYPOTHESES_EXHAUSTED,
    LIVE_FALLBACK_MISSING_VOICE_EVIDENCE_VERSION: "reference_unavailable_after_audit",
    LIVE_FALLBACK_KNOWN_ROLE_EVIDENCE_VERSION: LIVE_FALLBACK_HYPOTHESES_EXHAUSTED,
    LIVE_FALLBACK_AUDIO_EVENT_PROJECTION_VERSION: "generated_audio_rejected",
    LIVE_FALLBACK_REVIEWED_REJECTION_VERSION: "generated_audio_rejected",
    LIVE_FALLBACK_AUTOMATIC_RECOVERY_VERSION: LIVE_FALLBACK_AUTOMATIC_RECOVERY_EXHAUSTED,
}

_DECISION_FIELDS = {
    "schema",
    "schema_version",
    "reason",
    "provider",
    "model",
    "generation_profile",
    "queue_id",
    "line_id",
    "text_sha256",
    "speaker",
    "requested_voice_character",
    "previous_result_sha256",
    "decided_at",
}


def live_fallback_decision_fields(version: object) -> set[str]:
    if type(version) is int and version in LIVE_FALLBACK_EVIDENCE_REASONS:
        return _DECISION_FIELDS | {"evidence"}
    return _DECISION_FIELDS.copy()


def is_live_fallback_version(value: object) -> TypeGuard[int]:
    return type(value) is int and (
        value == LIVE_FALLBACK_VERSION or value in LIVE_FALLBACK_EVIDENCE_REASONS
    )


def has_supported_live_fallback_policy(decision: Mapping[str, object]) -> bool:
    reason = decision.get("reason")
    return (
        isinstance(reason, str)
        and reason in LIVE_FALLBACK_REASONS
        and decision.get("provider") == "pocket-tts"
        and decision.get("model") == "pocket-tts"
        and decision.get("generation_profile") == "default"
    )


# Schema v8 stores the failed source engine separately from the live destination.
AUTOMATIC_RECOVERY_LIVE_FALLBACK_ACTIONS = frozenset(
    {
        "backend_diagnosis",
        "bounded_seed_retry",
        "inline_pause_marker_comparison",
        "offline_fallback_backend",
        "provenance_recovery_or_regeneration",
        "reference_comparison",
        "reference_discovery",
    }
)


TERMINAL_LINE_FAILURE_KINDS = frozenset(
    {
        "speech_silence",
        "speech_content",
        "missed_eos_audio_limit",
        "reference_unavailable",
        "backend_error",
    }
)


def is_terminal_line_failure(provider: object, kind: object) -> bool:
    return (
        isinstance(provider, str)
        and bool(provider.strip())
        and isinstance(kind, str)
        and kind in TERMINAL_LINE_FAILURE_KINDS
    )


def supports_generation_seed(provider: object) -> bool:
    """Return whether this provider accepts an explicit synthesis seed."""
    return provider not in ("pocket-tts", "coqui-xtts")


def use_automatic_live_fallback(action: str, provider: object, kind: object) -> bool:
    if action == "bounded_seed_retry" and supports_generation_seed(provider):
        return False
    return (
        action in AUTOMATIC_RECOVERY_LIVE_FALLBACK_ACTIONS
        and is_terminal_line_failure(provider, kind)
    )


def validate_hypotheses_evidence(
    evidence: object,
    previous_result_sha256: object,
    *,
    error_type: type[Exception] = ValueError,
) -> None:
    if isinstance(evidence, dict) and has_schema_version(evidence, 2):
        return _validate_render_review_fallback_evidence(
            evidence, previous_result_sha256, error_type=error_type
        )
    fields = {
        "schema",
        "schema_version",
        "queue_sha256",
        "base_result_sha256",
        "hypotheses",
    }
    if (
        not isinstance(evidence, dict)
        or set(evidence) != fields
        or evidence.get("schema") != LIVE_FALLBACK_EVIDENCE_SCHEMA
        or not has_schema_version(evidence, 1)
        or evidence.get("base_result_sha256") != previous_result_sha256
        or not is_lowercase_sha256(evidence.get("queue_sha256"))
        or not is_lowercase_sha256(evidence.get("base_result_sha256"))
    ):
        raise error_type("Generated-audio live fallback evidence is malformed")
    hypotheses = evidence.get("hypotheses")
    if not isinstance(hypotheses, list) or not hypotheses:
        raise error_type("Generated-audio live fallback evidence is empty")
    order = []
    hypothesis_fields = {
        "workspace_id",
        "workspace_sha256",
        "state_sha256",
        "queue_sha256",
        "result_sha256",
        "strategy",
        "result",
    }
    for hypothesis in hypotheses:
        if (
            not isinstance(hypothesis, dict)
            or set(hypothesis) != hypothesis_fields
            or not isinstance(hypothesis.get("workspace_id"), str)
            or not hypothesis["workspace_id"].startswith("resume-")
            or hypothesis.get("strategy") != "sentence_boundary_segmentation"
            or hypothesis.get("queue_sha256") != evidence["queue_sha256"]
            or any(
                not is_lowercase_sha256(hypothesis.get(field))
                for field in ("workspace_sha256", "state_sha256", "result_sha256")
            )
            or not isinstance(hypothesis.get("result"), dict)
            or canonical_document_sha256(hypothesis["result"])
            != hypothesis["result_sha256"]
        ):
            raise error_type(
                "Generated-audio live fallback evidence hypothesis is malformed"
            )
        result = hypothesis["result"]
        repair = result.get("failure_repair")
        carry = result.get("carry_forward")
        if (
            result.get("status") != "failed"
            or not isinstance(result.get("failure"), dict)
            or not isinstance(repair, dict)
            or repair.get("strategy") != hypothesis["strategy"]
            or not isinstance(carry, dict)
            or carry.get("source_item_sha256") != evidence["base_result_sha256"]
        ):
            raise error_type(
                "Generated-audio live fallback evidence result is inconsistent"
            )
        order.append((hypothesis["workspace_id"], hypothesis["result_sha256"]))
    if order != sorted(order) or len(order) != len(set(order)):
        raise error_type(
            "Generated-audio live fallback evidence hypotheses are not canonical"
        )


def validate_missing_voice_evidence(
    evidence: object,
    queue_id: str,
    requested_voice_character: object,
    *,
    error_type: type[Exception] = ValueError,
) -> None:
    fields = {
        "schema",
        "schema_version",
        "authority_bundle_id",
        "authority_bundle_sha256",
        "authority_decision_id",
        "authority_decision_sha256",
        "plan_id",
        "source_workspace_id",
        "source_workspace_sha256",
        "cohort_id",
        "queue_id",
        "decision_origin",
        "requested_voice_character",
        "configured_narrator_character",
        "batch_id",
    }
    if (
        not isinstance(evidence, dict)
        or set(evidence) != fields
        or evidence.get("schema") != MISSING_VOICE_LIVE_FALLBACK_EVIDENCE_SCHEMA
        or not has_schema_version(evidence, 1)
        or evidence.get("queue_id") != queue_id
        or evidence.get("requested_voice_character") != requested_voice_character
        or evidence.get("decision_origin") != "automatic_no_complete_candidate"
    ):
        raise error_type("Generated-audio missing-voice fallback evidence is malformed")
    for field in (
        "authority_bundle_id",
        "authority_bundle_sha256",
        "authority_decision_id",
        "authority_decision_sha256",
        "plan_id",
        "source_workspace_sha256",
        "cohort_id",
        "batch_id",
    ):
        if not is_lowercase_sha256(evidence.get(field)):
            raise error_type("Generated-audio missing-voice fallback hash is malformed")
    for field in (
        "source_workspace_id",
        "queue_id",
        "requested_voice_character",
        "configured_narrator_character",
    ):
        if not isinstance(evidence.get(field), str) or not evidence[field].strip():
            raise error_type("Generated-audio missing-voice fallback text is malformed")


def validate_known_role_evidence(
    evidence: object,
    queue_id: str,
    source_character: object,
    synthesis_character: object,
    *,
    error_type: type[Exception] = ValueError,
) -> None:
    fields = {
        "schema",
        "schema_version",
        "batch_id",
        "queue_id",
        "voice_manifest_sha256",
        "route_binding_sha256",
        "queue_voice_overrides_sha256",
        "source_character",
        "synthesis_character",
        "evidence_workspace_id",
        "evidence_workspace_sha256",
        "evidence_state_sha256",
        "evidence_item_sha256",
        "evidence_item",
    }
    item = evidence.get("evidence_item") if isinstance(evidence, dict) else None
    if (
        not isinstance(evidence, dict)
        or set(evidence) != fields
        or evidence.get("schema") != KNOWN_ROLE_LIVE_FALLBACK_EVIDENCE_SCHEMA
        or not has_schema_version(evidence, 1)
        or evidence.get("queue_id") != queue_id
        or evidence.get("source_character") != source_character
        or evidence.get("synthesis_character") != synthesis_character
        or not isinstance(item, dict)
        or item.get("status") != "failed"
        or canonical_document_sha256(item) != evidence.get("evidence_item_sha256")
    ):
        raise error_type("Generated-audio known-role fallback evidence is malformed")
    for field in (
        "batch_id",
        "voice_manifest_sha256",
        "route_binding_sha256",
        "queue_voice_overrides_sha256",
        "evidence_workspace_sha256",
        "evidence_state_sha256",
        "evidence_item_sha256",
    ):
        if not is_lowercase_sha256(evidence.get(field)):
            raise error_type("Generated-audio known-role fallback hash is malformed")
    for field in (
        "source_character",
        "synthesis_character",
        "evidence_workspace_id",
    ):
        if not isinstance(evidence.get(field), str) or not evidence[field].strip():
            raise error_type("Generated-audio known-role fallback text is malformed")


def validate_audio_event_projection_evidence(
    evidence: object,
    queue_id: str,
    source_character: object,
    synthesis_character: object,
    previous_result_sha256: object,
    *,
    error_type: type[Exception] = ValueError,
) -> dict[str, object]:
    fields = {
        "schema",
        "schema_version",
        "batch_id",
        "base_workspace_id",
        "base_workspace_sha256",
        "base_state_sha256",
        "queue_sha256",
        "queue_id",
        "base_result_sha256",
        "base_result",
        "plan_sha256",
        "spoken_text",
        "spoken_text_sha256",
        "source_character",
        "synthesis_character",
    }
    base_result = evidence.get("base_result") if isinstance(evidence, dict) else None
    if (
        not isinstance(evidence, dict)
        or set(evidence) != fields
        or evidence.get("schema")
        != AUDIO_EVENT_PROJECTION_LIVE_FALLBACK_EVIDENCE_SCHEMA
        or not has_schema_version(evidence, 1)
        or evidence.get("queue_id") != queue_id
        or (
            source_character is not None
            and evidence.get("source_character") != source_character
        )
        or evidence.get("synthesis_character") != synthesis_character
        or synthesis_character != "Narrator"
        or evidence.get("base_result_sha256") != previous_result_sha256
        or not isinstance(base_result, dict)
        or base_result.get("status") != "generated"
        or base_result.get("review_status") != "rejected"
        or isinstance(base_result.get("live_fallback"), dict)
        or canonical_document_sha256(base_result) != evidence.get("base_result_sha256")
    ):
        raise error_type(
            "Generated-audio event projection fallback evidence is malformed"
        )
    for field in (
        "batch_id",
        "base_workspace_sha256",
        "base_state_sha256",
        "queue_sha256",
        "base_result_sha256",
        "plan_sha256",
        "spoken_text_sha256",
    ):
        if not is_lowercase_sha256(evidence.get(field)):
            raise error_type(
                "Generated-audio event projection fallback hash is malformed"
            )
    for field in (
        "base_workspace_id",
        "spoken_text",
        "source_character",
        "synthesis_character",
    ):
        if not isinstance(evidence.get(field), str) or not evidence[field].strip():
            raise error_type(
                "Generated-audio event projection fallback text is malformed"
            )
    if (
        hashlib.sha256(evidence["spoken_text"].encode("utf-8")).hexdigest()
        != evidence["spoken_text_sha256"]
    ):
        raise error_type("Generated-audio event spoken projection changed")
    return evidence


def validate_reviewed_rejection_evidence(
    evidence: object,
    queue_id: str,
    source_character: object,
    synthesis_character: object,
    previous_result_sha256: object,
    *,
    error_type: type[Exception] = ValueError,
) -> tuple[dict[str, object], dict[str, object]]:
    fields = {
        "schema",
        "schema_version",
        "batch_id",
        "base_workspace_id",
        "base_workspace_sha256",
        "base_state_sha256",
        "queue_sha256",
        "voice_manifest_sha256",
        "queue_id",
        "base_result_sha256",
        "base_result",
        "source_character",
        "synthesis_character",
        "route_source",
        "route_reference_sha256s",
    }
    base_result = evidence.get("base_result") if isinstance(evidence, dict) else None
    references = (
        evidence.get("route_reference_sha256s") if isinstance(evidence, dict) else None
    )
    if (
        not isinstance(evidence, dict)
        or set(evidence) != fields
        or evidence.get("schema") != REVIEWED_REJECTION_LIVE_FALLBACK_EVIDENCE_SCHEMA
        or not has_schema_version(evidence, 1)
        or evidence.get("queue_id") != queue_id
        or (
            source_character is not None
            and evidence.get("source_character") != source_character
        )
        or evidence.get("synthesis_character") != synthesis_character
        or evidence.get("base_result_sha256") != previous_result_sha256
        or evidence.get("route_source") not in {"config_rebase", "voice_manifest"}
        or not isinstance(base_result, dict)
        or base_result.get("status") != "generated"
        or base_result.get("review_status") != "rejected"
        or isinstance(base_result.get("live_fallback"), dict)
        or canonical_document_sha256(base_result) != evidence.get("base_result_sha256")
        or not isinstance(references, list)
        or not references
        or any(not isinstance(digest, str) for digest in references)
        or references != sorted(set(references))
    ):
        raise error_type(
            "Generated-audio reviewed-rejection fallback evidence is malformed"
        )
    for field in (
        "batch_id",
        "base_workspace_sha256",
        "base_state_sha256",
        "queue_sha256",
        "voice_manifest_sha256",
        "base_result_sha256",
    ):
        if not is_lowercase_sha256(evidence.get(field)):
            raise error_type(
                "Generated-audio reviewed-rejection fallback hash is malformed"
            )
    for field in ("base_workspace_id", "source_character", "synthesis_character"):
        if not isinstance(evidence.get(field), str) or not evidence[field].strip():
            raise error_type(
                "Generated-audio reviewed-rejection fallback text is malformed"
            )
    if any(not is_lowercase_sha256(digest) for digest in references):
        raise error_type(
            "Generated-audio reviewed-rejection reference hash is malformed"
        )
    if evidence["route_source"] == "config_rebase":
        rebase = base_result.get("config_rebase")
        if (
            not isinstance(rebase, dict)
            or rebase.get("target_route_status") != "active"
            or rebase.get("target_effective_character") != synthesis_character
            or not isinstance(rebase.get("target_reference_sha256s"), list)
            or any(
                not isinstance(digest, str)
                for digest in rebase["target_reference_sha256s"]
            )
            or sorted(set(rebase.get("target_reference_sha256s", []))) != references
        ):
            raise error_type("Generated-audio reviewed-rejection config route changed")
    elif base_result.get("voice_character") != synthesis_character:
        raise error_type("Generated-audio reviewed-rejection manifest route changed")
    return evidence, base_result


def _validate_render_review_fallback_evidence(
    evidence: object,
    previous_result_sha256: object,
    *,
    error_type: type[Exception] = ValueError,
) -> None:
    fields = {
        "schema",
        "schema_version",
        "queue_sha256",
        "base_result_sha256",
        "hypotheses",
    }
    if (
        not isinstance(evidence, dict)
        or set(evidence) != fields
        or evidence.get("schema") != LIVE_FALLBACK_EVIDENCE_SCHEMA
        or not has_schema_version(evidence, 2)
        or evidence.get("base_result_sha256") != previous_result_sha256
        or not is_lowercase_sha256(evidence.get("queue_sha256"))
        or not is_lowercase_sha256(evidence.get("base_result_sha256"))
    ):
        raise error_type("Generated-audio live fallback review evidence is malformed")
    hypotheses = evidence.get("hypotheses")
    if not isinstance(hypotheses, list) or not hypotheses:
        raise error_type("Generated-audio live fallback review evidence is empty")
    hypothesis_fields = {
        "kind",
        "review_id",
        "review_sha256",
        "review_document_sha256",
        "decision_sha256",
        "decision_document_sha256",
        "comparison_sha256",
        "arm_report_sha256",
        "reference_sha256",
        "result_sha256",
        "decision",
        "review",
        "decision_document",
    }
    order = []
    for hypothesis in hypotheses:
        if (
            not isinstance(hypothesis, dict)
            or set(hypothesis) != hypothesis_fields
            or hypothesis.get("kind") != "render_hypothesis_review"
            or hypothesis.get("decision") != "need_different"
            or not isinstance(hypothesis.get("review"), dict)
            or not isinstance(hypothesis.get("decision_document"), dict)
            or any(
                not is_lowercase_sha256(hypothesis.get(field))
                for field in hypothesis_fields
                - {"kind", "decision", "review", "decision_document"}
            )
        ):
            raise error_type(
                "Generated-audio live fallback render-review hypothesis is malformed"
            )
        review = hypothesis["review"]
        decision = hypothesis["decision_document"]
        if (
            canonical_document_sha256(review) != hypothesis["review_document_sha256"]
            or canonical_document_sha256(decision)
            != hypothesis["decision_document_sha256"]
            or review.get("review_id") != hypothesis["review_id"]
            or review.get("comparison_sha256") != hypothesis["comparison_sha256"]
            or review.get("arm_report_sha256") != hypothesis["arm_report_sha256"]
            or review.get("reference_sha256") != hypothesis["reference_sha256"]
            or review.get("result_sha256") != hypothesis["result_sha256"]
            or decision.get("schema") != "vntts.authoring-render-hypothesis-decision"
            or not has_schema_version(decision, 1)
            or decision.get("review_id") != hypothesis["review_id"]
            or decision.get("review_sha256") != hypothesis["review_sha256"]
            or decision.get("reference_sha256") != hypothesis["reference_sha256"]
            or decision.get("result_sha256") != hypothesis["result_sha256"]
            or decision.get("decision") != hypothesis["decision"]
        ):
            raise error_type(
                "Generated-audio live fallback render-review authority changed"
            )
        order.append((hypothesis["kind"], hypothesis["review_id"]))
    if order != sorted(order) or len(order) != len(set(order)):
        raise error_type(
            "Generated-audio live fallback render-review hypotheses are not canonical"
        )


def validate_automatic_recovery_evidence(
    evidence: object,
    queue_id: str,
    previous_result_sha256: object,
    *,
    error_type: type[Exception] = ValueError,
) -> tuple[dict[str, object], dict[str, object]]:
    fields = {
        "schema",
        "schema_version",
        "queue_sha256",
        "queue_id",
        "base_result_sha256",
        "base_result",
        "recovery_action",
        "failure_kind",
    }
    base_result = evidence.get("base_result") if isinstance(evidence, dict) else None
    failure = base_result.get("failure") if isinstance(base_result, dict) else None
    if (
        not isinstance(evidence, dict)
        or set(evidence) != fields
        or evidence.get("schema") != AUTOMATIC_RECOVERY_LIVE_FALLBACK_EVIDENCE_SCHEMA
        or not has_schema_version(evidence, 1)
        or evidence.get("queue_id") != queue_id
        or evidence.get("base_result_sha256") != previous_result_sha256
        or not is_lowercase_sha256(evidence.get("queue_sha256"))
        or not is_lowercase_sha256(evidence.get("base_result_sha256"))
        or not isinstance(base_result, dict)
        or base_result.get("status") != "failed"
        or not isinstance(failure, dict)
        or failure.get("kind") != evidence.get("failure_kind")
        or not is_terminal_line_failure(
            base_result.get("provider"), failure.get("kind")
        )
        or evidence.get("recovery_action")
        not in AUTOMATIC_RECOVERY_LIVE_FALLBACK_ACTIONS
    ):
        raise error_type("Generated-audio automatic recovery evidence is malformed")
    if canonical_document_sha256(base_result) != evidence["base_result_sha256"]:
        raise error_type("Generated-audio automatic recovery evidence changed")
    return base_result, failure
