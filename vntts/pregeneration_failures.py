"""Failure explanations, diagnostic playback and exact recording acceptance."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from vntts_artifacts.voice_generation_queue import VoiceGenerationQueueItem
from vntts_artifacts.voice_manifest import normalize_character_name

from vntts import generation_database
from vntts.audio_store import _sync_directory
from vntts.authoring.failed_audio import failed_audio_path, read_failed_audio
from vntts.authoring.generation_failures import normalized_failure_record
from vntts.authoring.generation_lease import (
    BulkGenerationError,
    GenerationLease,
    process_is_alive,
)
from vntts.authoring.generation_manifest import (
    GenerationControlSnapshot,
    RecordedVoice,
    inspect_generated_wav_with_samples,
    snapshot_recorded_voices,
)
from vntts.authoring.generation_state import (
    STATE_SCHEMA,
    STATE_VERSION,
    load_generation_state_from_snapshot,
    load_stable_generation_queue,
    validate_success_item,
)
from vntts.authoring.speech_quality import (
    MAX_INTERNAL_SILENCE_SECONDS,
    MAX_LEADING_SILENCE_SECONDS,
    MAX_SILENCE_RATIO,
    MAX_TRAILING_SILENCE_SECONDS,
    SPEECH_QUALITY_ANALYSIS_VERSION,
    measure_generated_speech_samples,
)
from vntts.document_identity import canonical_document_sha256
from vntts.numeric_values import optional_finite_number
from vntts.path_safety import (
    contained_no_replace_destination,
    contained_regular_file,
    read_regular_bytes,
)
from vntts.pregeneration_queue import PregenerationInput


@dataclass(frozen=True)
class PreparationFailure:
    queue_id: str
    line_id: str
    speaker: str
    text: str
    reason: str
    details: str
    audio_status: str
    audio: object
    acceptance_available: bool = False
    acceptance_reason: str = "This failure cannot be accepted as a recording."
    result_sha256: str = ""
    recognized_speech: str = ""
    live_fallback: bool = False


def inspect_preparation_failures(
    generation_input: PregenerationInput,
) -> tuple[PreparationFailure, ...]:
    path = generation_database.state_path(generation_input.output_directory)
    if not path.exists() and not path.is_symlink():
        return ()
    queue, digest = load_stable_generation_queue(generation_input.queue)
    if digest != generation_input.queue_sha256:
        raise ValueError("Preparation queue changed")
    by_id = {item.queue_id: item for item in queue.items}
    state = generation_database.read_state(path, allowed_queue_ids=frozenset(by_id))
    if (
        state.get("schema") != STATE_SCHEMA
        or type(state.get("schema_version")) is not int
        or state.get("schema_version") != STATE_VERSION
        or state.get("queue_sha256") != digest
    ):
        raise ValueError("Preparation state does not match the queue")
    items = state["items"]
    assert isinstance(items, dict)
    failures = []
    for item in queue.items:
        result = items.get(item.queue_id)
        if not isinstance(result, dict) or result.get("status") not in {
            "failed",
            "live_fallback",
        }:
            continue
        if result.get("status") == "live_fallback" and not (
            result.get("failure") or result.get("last_error")
        ):
            continue
        result_sha256 = canonical_document_sha256(result)
        live_fallback = result["status"] == "live_fallback"
        result, failure = _completed_failure(item, result)
        if not result:
            continue
        audio = result.get("failure_audio")
        audio_status = _failure_audio_status(generation_input, item.queue_id, audio)
        acceptance_reason = _acceptance_blocker(
            generation_input, item, result, failure, audio_status, state
        )
        details = str(result.get("last_error") or "")
        render = failure.get("render")
        if isinstance(render, dict):
            details += ("\n" if details else "") + json.dumps(render, sort_keys=True)
        speech_content = failure.get("speech_content")
        observed = (
            speech_content.get("observed") if isinstance(speech_content, dict) else None
        )
        failures.append(
            PreparationFailure(
                item.queue_id,
                item.line_id,
                item.speaker,
                item.text,
                _failure_reason(failure),
                details,
                audio_status,
                audio,
                not acceptance_reason,
                acceptance_reason,
                result_sha256,
                recognized_speech=observed if isinstance(observed, str) else "",
                live_fallback=live_fallback,
            )
        )
    return tuple(failures)


def _acceptance_blocker(
    generation_input: PregenerationInput,
    item: VoiceGenerationQueueItem,
    result: dict[str, object],
    failure: dict[str, object],
    audio_status: str,
    state: dict[str, object],
) -> str:
    if state.get("active") is not None:
        return "Wait for preparation to stop before using a recording."
    kind = failure.get("kind")
    pause_check = (
        kind == "speech_silence"
        and failure.get("completion") in {None, "complete"}
        and isinstance(failure.get("speech_quality"), dict)
    )
    content_check = (
        kind == "speech_content"
        and failure.get("completion") == "complete"
        and isinstance(failure.get("speech_content"), dict)
    )
    if failure.get("inferred_from_legacy_error") or not (pause_check or content_check):
        return "This recording did not complete the required checks."
    if audio_status != "available":
        return "The recording is missing or unavailable."
    audio = result.get("failure_audio")
    assert isinstance(audio, dict)
    candidate = {**result, "path": audio["path"]}
    try:
        validate_success_item(
            item.queue_id,
            candidate,
            generation_input.output_directory,
            item,
            validate_files=False,
        )
    except OSError, ValueError, BulkGenerationError:
        return "The recording has no compatible generation identity."
    if _recorded_failure_voice(generation_input, state, result) is None:
        return "The recording's original voice identity cannot be verified."
    return ""


def _recorded_failure_voice(
    generation_input: PregenerationInput,
    state: dict[str, object],
    result: dict[str, object],
) -> RecordedVoice | None:
    registry = state.get("synthesis_controls")
    controls = (
        registry.get(result.get("synthesis_provenance_sha256"))
        if isinstance(registry, dict)
        else None
    )
    if not isinstance(controls, list):
        return None
    snapshots: list[GenerationControlSnapshot] = []
    for control in controls:
        if not isinstance(control, dict) or not all(
            isinstance(control.get(field), str)
            for field in ("role", "kind", "path", "sha256")
        ):
            return None
        snapshots.append(
            GenerationControlSnapshot(
                role=control["role"],
                kind=control["kind"],
                path=Path(control["path"]),
                sha256=control["sha256"],
            )
        )
    manifest = next(
        (value for value in snapshots if value["role"] == "voice_manifest"), None
    )
    if (
        manifest is None
        or manifest["path"].resolve() != generation_input.voice_manifest.resolve()
        or manifest["sha256"] != generation_input.voice_manifest_sha256
    ):
        return None
    try:
        voices = snapshot_recorded_voices(
            snapshots,
            narrator_character=str(result.get("narrator_character") or "Narrator"),
            backend=str(result.get("provider") or ""),
            model_name=str(result.get("model") or ""),
        )
    except OSError, ValueError, BulkGenerationError:
        return None
    return voices.get(
        normalize_character_name(str(result.get("voice_character") or ""))
    )


def accept_preparation_failure(
    generation_input: PregenerationInput, failure: PreparationFailure
) -> None:
    """Use exactly one reviewed WAV without changing an already published pack."""
    with GenerationLease(
        generation_input.output_directory,
        generation_input.queue_sha256,
        process_checker=process_is_alive,
    ) as lease:
        current = next(
            (
                value
                for value in inspect_preparation_failures(generation_input)
                if value.queue_id == failure.queue_id
            ),
            None,
        )
        if current != failure:
            raise ValueError("Preparation result changed; refresh before deciding")
        if not current.acceptance_available:
            raise ValueError(current.acceptance_reason)
        queue, digest = load_stable_generation_queue(generation_input.queue)
        if digest != generation_input.queue_sha256:
            raise ValueError("Preparation queue changed")
        path = generation_database.state_path(generation_input.output_directory)
        state = load_generation_state_from_snapshot(
            path, queue, digest, validate_files=False
        )
        items = state["items"]
        assert isinstance(items, dict)
        original = items[failure.queue_id]
        if canonical_document_sha256(original) != failure.result_sha256:
            raise ValueError("Preparation result changed; refresh before deciding")
        item = next(item for item in queue.items if item.queue_id == failure.queue_id)
        result, _typed_failure = _completed_failure(item, original)
        recorded_voice = _recorded_failure_voice(generation_input, state, result)
        if recorded_voice is None:
            raise ValueError(
                "The recording's original voice identity cannot be verified"
            )
        payload = read_failed_audio(
            generation_input.output_directory, failure.queue_id, failure.audio
        )
        quality, samples = inspect_generated_wav_with_samples(io.BytesIO(payload))
        speech = measure_generated_speech_samples(
            samples,
            sample_rate=quality.sample_rate,
            duration_seconds=quality.duration_seconds,
            analysis_version=SPEECH_QUALITY_ANALYSIS_VERSION,
        )
        checksum = hashlib.sha256(payload).hexdigest()
        relative = store_approved_audio(generation_input.output_directory, payload)
        accepted = copy.deepcopy(result)
        for field in ("failure", "failure_audio", "last_error", "live_fallback"):
            accepted.pop(field, None)
        accepted.update(
            status="approved",
            review_status="approved",
            path=relative.as_posix(),
            file_sha256=checksum,
            quality=asdict(quality),
            speech_quality=asdict(speech),
            updated_at=datetime.now(timezone.utc).isoformat(),
            accepted_failure={
                "schema_version": 1,
                "queue_sha256": digest,
                "result_sha256": failure.result_sha256,
                "audio_sha256": checksum,
                "previous_result": copy.deepcopy(original),
            },
        )
        accepted["vntts.recorded_voice"] = {
            "schema_version": 1,
            **recorded_voice,
            "audio_sha256": checksum,
            **{
                field: result[field]
                for field in (
                    "synthesis_provenance_sha256",
                    "provider",
                    "model",
                    "voice_character",
                )
            },
        }
        items[failure.queue_id] = accepted
        load_generation_state_from_snapshot(
            path,
            queue,
            digest,
            state_document=state,
            selected_line_ids=frozenset({item.line_id}),
        )
        # Re-read both authorities after validation, before the transactional item CAS.
        if load_stable_generation_queue(generation_input.queue)[1] != digest:
            raise ValueError("Preparation queue changed")
        if (
            read_failed_audio(
                generation_input.output_directory, failure.queue_id, failure.audio
            )
            != payload
        ):
            raise ValueError("Failed audio changed before acceptance")
        lease.assert_owned()
        generation_database.replace_items_if_current(
            path, digest, {failure.queue_id: (original, accepted)}
        )
        lease.mark_committed()


def accepted_preparation_line_ids(
    generation_input: PregenerationInput,
) -> frozenset[str]:
    """Return verified manual approvals and new takes for this exact input queue."""
    path = generation_database.state_path(generation_input.output_directory)
    if not path.exists() and not path.is_symlink():
        return frozenset()
    queue, digest = load_stable_generation_queue(generation_input.queue)
    if digest != generation_input.queue_sha256:
        raise ValueError("Preparation queue changed")
    state = load_generation_state_from_snapshot(
        path, queue, digest, validate_files=False
    )
    items = state["items"]
    assert isinstance(items, dict)
    accepted = set()
    for item in queue.items:
        result = items.get(item.queue_id)
        if not isinstance(result, dict) or result.get("status") != "approved":
            continue
        receipt = result.get("accepted_failure")
        if receipt is None:
            receipt = result.get("story_retake")
        if receipt is None:
            continue
        if (
            not isinstance(receipt, dict)
            or type(receipt.get("schema_version")) is not int
            or receipt.get("schema_version") != 1
            or receipt.get("queue_sha256") != digest
            or receipt.get("audio_sha256") != result.get("file_sha256")
            or not isinstance(receipt.get("previous_result"), dict)
            or receipt.get("result_sha256")
            != canonical_document_sha256(receipt["previous_result"])
        ):
            raise ValueError("Accepted recording review receipt changed")
        validate_success_item(
            item.queue_id, result, generation_input.output_directory, item
        )
        accepted.add(item.line_id)
    return frozenset(accepted)


def store_approved_audio(output: Path, payload: bytes) -> Path:
    """Publish immutable audio independently of diagnostics and temporary renders."""
    relative = Path("accepted-audio") / f"{hashlib.sha256(payload).hexdigest()}.wav"
    directory = output / relative.parent
    if directory.is_symlink():
        raise ValueError("Accepted audio directory is a symbolic link")
    directory.mkdir(exist_ok=True)
    destination = contained_no_replace_destination(output, relative, "Accepted audio")
    temporary = None
    try:
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            pass
        if (
            read_regular_bytes(
                contained_regular_file(output, relative, "Accepted audio")
            )
            != payload
        ):
            raise ValueError("Accepted recording checksum changed")
        _sync_directory(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return relative


def _failure_audio_status(
    generation_input: PregenerationInput,
    queue_id: str,
    audio: object,
) -> str:
    audio_status = "unavailable"
    if isinstance(audio, dict) and audio.get("created") is False:
        audio_status = "not_created"
    else:
        try:
            failed_audio_path(generation_input.output_directory, queue_id, audio)
        except OSError, ValueError:
            pass
        else:
            audio_status = "available"
    return audio_status


def _completed_failure(
    item: VoiceGenerationQueueItem, result: dict[str, object]
) -> tuple[dict[str, object], dict[str, object]]:
    while True:
        for name in ("queue_id", "line_id", "text_sha256", "speaker", "text"):
            if name in result and result[name] != getattr(item, name):
                raise ValueError(f"Preparation failure {name} differs from the queue")
        failure = normalized_failure_record(result, text=item.text)
        if failure.get("kind") != "cancelled":
            break
        previous = failure.get("previous_failure")
        if not isinstance(previous, dict):
            result = {}
            break
        result = previous
    return result, failure


def load_preparation_failure_audio(
    generation_input: PregenerationInput, failure: PreparationFailure
) -> bytes:
    current = next(
        (
            value
            for value in inspect_preparation_failures(generation_input)
            if value.queue_id == failure.queue_id
        ),
        None,
    )
    if current != failure or current.audio_status != "available":
        raise ValueError("Failed audio is no longer available for this failure")
    return read_failed_audio(
        generation_input.output_directory, failure.queue_id, failure.audio
    )


def _failure_reason(failure: dict[str, object]) -> str:
    kind = failure.get("kind")
    if kind == "speech_silence":
        quality = failure.get("speech_quality")
        exceeded = []
        if isinstance(quality, dict):
            for name, label, threshold in (
                (
                    "leading_silence_seconds",
                    "Leading silence",
                    MAX_LEADING_SILENCE_SECONDS,
                ),
                (
                    "trailing_silence_seconds",
                    "Trailing silence",
                    MAX_TRAILING_SILENCE_SECONDS,
                ),
                (
                    "longest_internal_silence_seconds",
                    "Long pause",
                    MAX_INTERNAL_SILENCE_SECONDS,
                ),
                ("silence_ratio", "Silence", MAX_SILENCE_RATIO),
            ):
                value = optional_finite_number(quality.get(name))
                if value is not None and value > threshold:
                    measured = (
                        f"{value * 100:g}%"
                        if name == "silence_ratio"
                        else f"{value:g} s"
                    )
                    exceeded.append(f"{label} ({measured})")
        return ", ".join(exceeded) or "Unexpected silence"
    if failure.get("error_type") == "SpeechCheckIncomplete":
        return "Speech check incomplete"
    return {
        "speech_content": "Possible text mismatch",
        "missed_eos_audio_limit": "Possible cutoff",
        "reference_unavailable": "Voice reference unavailable",
        "interrupted": "Generation interrupted",
    }.get(str(kind), "Generation failed")
