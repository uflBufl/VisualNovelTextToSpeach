"""Shared projection of committed generation results into playback manifests."""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import TypeAlias, TypedDict, TypeGuard

from vntts_artifacts.audio import PCM16_MONO_WAV_FORMAT

from vntts.anecdote_speech import ANECDOTE_SPEECH_FIELD
from vntts.document_identity import canonical_document_sha256


class GenerationProjectionError(ValueError):
    """A stored generation result cannot be represented in a playback manifest."""


class RecordedVoice(TypedDict):
    source_character: str
    speaker: str
    reference_sha256s: list[str]


_JsonObject: TypeAlias = dict[str, object]
_GenerationResult: TypeAlias = _JsonObject
_GenerationState: TypeAlias = _JsonObject


def _is_generation_items(value: object) -> TypeGuard[dict[str, _GenerationResult]]:
    return isinstance(value, dict) and all(
        isinstance(queue_id, str) and isinstance(result, dict)
        for queue_id, result in value.items()
    )


def _generation_items(state: _GenerationState) -> dict[str, _GenerationResult]:
    items = state["items"]
    if not _is_generation_items(items):
        raise GenerationProjectionError("Generation state items are malformed")
    return items


def runtime_progress_manifest_entries(
    state: _GenerationState,
) -> list[dict[str, object]]:
    """Project complete validated WAVs for temporary playback during generation."""
    return project_manifest_entries(
        state,
        statuses={
            ("generated", "pending_review"),
            ("approved", "approved"),
        },
    )


def runtime_progress_live_fallback_entries(
    state: _GenerationState,
) -> list[dict[str, object]]:
    """Project terminal fallback decisions needed by partial playback."""
    entries = []
    for result in _generation_items(state).values():
        decision = result.get("live_fallback")
        if not isinstance(decision, dict):
            continue
        entries.append(
            {
                **copy.deepcopy(decision),
                "decision_sha256": canonical_document_sha256(decision),
            }
        )
    entries.sort(key=lambda entry: (entry["line_id"], entry["text_sha256"]))
    return entries


def project_manifest_entries(
    state: _GenerationState,
    *,
    statuses: set[tuple[str, str]],
    measure: Callable[[str, _GenerationResult, Path], tuple[int, int]] | None = None,
) -> list[dict[str, object]]:
    entries = []
    for queue_id, result in _generation_items(state).items():
        status = result.get("status"), result.get("review_status")
        if status not in statuses:
            continue
        relative = safe_generation_relative_path(
            result.get("path"), f"State item {queue_id!r} path"
        )
        if measure is not None:
            sample_rate, sample_count = measure(queue_id, result, relative)
        else:
            stored_quality = result.get("quality")
            if not isinstance(stored_quality, dict):
                raise GenerationProjectionError(
                    f"Generated WAV quality is missing for {queue_id!r}"
                )
            sample_rate = _nonnegative_int(
                stored_quality.get("sample_rate"),
                f"State item {queue_id!r} sample_rate",
            )
            sample_count = _nonnegative_int(
                stored_quality.get("sample_count"),
                f"State item {queue_id!r} sample_count",
            )
        entry = {
            "queue_id": queue_id,
            "line_id": result["line_id"],
            "text_sha256": result["text_sha256"],
            "audio": relative.as_posix(),
            "audio_format": PCM16_MONO_WAV_FORMAT,
            "audio_sha256": result["file_sha256"],
            "sample_rate": sample_rate,
            "sample_count": sample_count,
            "provider": result["provider"],
            "model": result["model"],
            "prompt_sha256": result["prompt_sha256"],
            "seed": result["seed"],
            "review_status": status[1],
        }
        for field in (
            "updated_at",
            "generation_profile",
            "prompt_applied",
            "queue_annotations_sha256",
            "synthesis_provenance_sha256",
            "synthesis_configuration",
            "synthesis_text_sha256",
            "text_transform",
            "speaker",
            "requested_voice_character",
            "voice_character",
            "synthesis_fallback",
            "narrator_character",
            "speech_quality",
            "carry_forward",
            "failure_repair",
            "attempts",
            "attempts_by_provider",
            "cohort_review",
            "outcome_merge",
            "terminal_conflict_resolution",
            "seed_applied",
            "audio_event_composition",
            "vntts.recorded_voice",
            ANECDOTE_SPEECH_FIELD,
        ):
            if field in result:
                entry[field] = result.get(field)
        entries.append(entry)
    entries.sort(key=lambda entry: (entry["line_id"], entry["text_sha256"]))
    return entries


def audio_event_omission_entries(state: _GenerationState) -> list[dict[str, object]]:
    """Project the same validated terminal decisions into every playback manifest."""
    entries = []
    for item in _generation_items(state).values():
        if item.get("status") != "omitted":
            continue
        decision = item.get("audio_event_omission")
        if not isinstance(decision, dict):
            raise GenerationProjectionError(
                "Audio-event omission decision is malformed"
            )
        entries.append(
            {
                **copy.deepcopy(decision),
                "decision_sha256": canonical_document_sha256(decision),
            }
        )
    return sorted(entries, key=lambda entry: (entry["line_id"], entry["text_sha256"]))


def safe_generation_relative_path(value: object, label: str) -> Path:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise GenerationProjectionError(f"{label} must be a relative POSIX path")
    if "\\" in value:
        raise GenerationProjectionError(f"{label} must use POSIX separators")
    path = Path(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise GenerationProjectionError(f"{label} must stay within generation output")
    return path


def _integer(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise GenerationProjectionError(f"{label} must be an integer")
    return value


def _nonnegative_int(value: object, label: str) -> int:
    value = _integer(value, label)
    if value < 0:
        raise GenerationProjectionError(f"{label} must be nonnegative")
    return value
