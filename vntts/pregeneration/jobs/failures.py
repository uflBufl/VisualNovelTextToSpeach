"""Failure explanations, diagnostic playback and exact recording acceptance."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import cache, partial
from pathlib import Path
from tempfile import NamedTemporaryFile

from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
    VoiceGenerationQueueItem,
)
from vntts_artifacts.voice_manifest import normalize_character_name

from vntts import generation_database
from vntts.audio.store import _sync_directory
from vntts.authoring.failed_audio import failed_audio_path, read_failed_audio
from vntts.authoring.generation_failures import normalized_failure_record
from vntts.authoring.generation_lease import BulkGenerationError, GenerationLease
from vntts.authoring.generation_manifest import (
    GenerationControlSnapshot,
    GenerationVoiceManifest,
    RecordedVoice,
    inspect_generated_wav_with_samples,
    snapshot_recorded_voices,
)
from vntts.authoring.generation_state import (
    STATE_SCHEMA,
    STATE_VERSION,
    generation_state_items,
    load_generation_state_from_snapshot,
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
from vntts.document_identity import canonical_document_sha256, sha256_file
from vntts.numeric_values import optional_finite_number
from vntts.path_safety import (
    contained_no_replace_destination,
    contained_regular_file,
    read_regular_bytes,
)
from vntts.pregeneration.jobs.queue import (
    RECORDING_REVIEW_RECEIPTS,
    PregenerationInput,
    PregenerationQueueError,
)
from vntts.prepared_audio import PregenerationSetupError
from vntts.process_status import process_is_alive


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
    controls_sha256: str | None = None


@dataclass(frozen=True)
class ReviewSource:
    """The original generation that owns these lines in a saved story."""

    generation_input: PregenerationInput
    line_ids: frozenset[str] | None = None

    def includes(self, row: PreparationFailure) -> bool:
        return self.line_ids is None or row.line_id in self.line_ids

    def verified_lines(self, lines: frozenset[str]) -> frozenset[str]:
        """Credit each usable replacement in this source independently."""
        owned = lines if self.line_ids is None else lines & self.line_ids
        if not owned:
            return frozenset()
        try:
            return accepted_preparation_line_ids(
                self.generation_input, line_ids=owned, skip_invalid_recordings=True
            )
        except (
            OSError,
            ValueError,
            BulkGenerationError,
            PregenerationSetupError,
            PregenerationQueueError,
        ) as error:
            # A damaged queue cannot invalidate the independent base queues.
            logging.getLogger(__name__).warning(
                "Unable to verify reviewed recordings: %s", error
            )
            return frozenset()


@dataclass(frozen=True)
class _FailureEvidence:
    row: PreparationFailure
    result: dict[str, object]
    voice: RecordedVoice | None


class FailureReview:
    """One read of the current review evidence, in the checked queue's order."""

    def __init__(
        self, source: PregenerationInput, selected: frozenset[str] | None = None
    ) -> None:
        self.source = source
        self.queue = source.checked_queue()
        self.by_id = {item.queue_id: item for item in self.queue.items}
        path = generation_database.state_path(source.output_directory)
        state = generation_database.read_state(
            path,
            allowed_queue_ids=frozenset(self.by_id),
            selected_queue_ids=selected,
            failures_only=selected is None,
        )
        if (
            state.get("schema") != STATE_SCHEMA
            or type(state.get("schema_version")) is not int
            or state.get("schema_version") != STATE_VERSION
            or state.get("queue_sha256") != source.queue_sha256
        ):
            raise ValueError("Preparation state does not match the queue")
        if "reviewed_waveform_publication" in state:
            load_generation_state_from_snapshot(
                path,
                self.queue,
                source.queue_sha256,
                state_document=state,
                validate_files=False,
            )
        self.state = state
        self.items = generation_state_items(state)
        self._control_digests: dict[str, str] = {}
        # A manifest can describe many failed lines. Never carry it across actions.
        self._voices = cache(partial(_recorded_voices, source, state))

    def evidence(self, key: str) -> _FailureEvidence | None:
        original = self.items.get(key)
        if original is None or original.get("status") not in {
            "failed",
            "live_fallback",
        }:
            return None
        live_fallback = original["status"] == "live_fallback"
        if live_fallback and not (
            original.get("failure") or original.get("last_error")
        ):
            return None
        item = self.by_id[key]
        result, failure = _completed_failure(item, original)
        if not result:
            return None
        audio = result.get("failure_audio")
        audio_status = _failure_audio_status(self.source, key, audio)
        acceptance_reason = _acceptance_blocker(
            self.source, item, result, failure, audio_status, self.state
        )
        provenance = result.get("synthesis_provenance_sha256")
        voice = None
        if not acceptance_reason:
            voices = self._voices(
                str(provenance),
                str(result.get("narrator_character") or "Narrator"),
                str(result.get("provider") or ""),
                str(result.get("model") or ""),
            )
            voice = voices.get(
                normalize_character_name(str(result.get("voice_character") or ""))
            )
            if voice is None:
                acceptance_reason = (
                    "The recording's original voice identity cannot be verified."
                )
        registry = self.state.get("synthesis_controls")
        controls_sha256 = None
        if (
            isinstance(provenance, str)
            and isinstance(registry, dict)
            and provenance in registry
        ):
            if provenance not in self._control_digests:
                self._control_digests[provenance] = canonical_document_sha256(
                    registry[provenance]
                )
            controls_sha256 = self._control_digests[provenance]

        details = str(result.get("last_error") or "")
        render = failure.get("render")
        if isinstance(render, dict):
            details += ("\n" if details else "") + json.dumps(render, sort_keys=True)
        speech_content = failure.get("speech_content")
        observed = (
            speech_content.get("observed") if isinstance(speech_content, dict) else None
        )
        row = PreparationFailure(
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
            canonical_document_sha256(original),
            recognized_speech=observed if isinstance(observed, str) else "",
            live_fallback=live_fallback,
            controls_sha256=controls_sha256,
        )
        return _FailureEvidence(row, result, voice)

    def matches(self, row: PreparationFailure) -> bool:
        current = self.evidence(row.queue_id)
        return current is not None and current.row == row


def inspect_preparation_failures(
    generation_input: PregenerationInput,
    *,
    line_ids: frozenset[str] | None = None,
) -> tuple[PreparationFailure, ...]:
    path = generation_database.state_path(generation_input.output_directory)
    if not path.exists() and not path.is_symlink():
        return ()
    selected = None
    if line_ids is not None:
        selected = frozenset(
            item.queue_id
            for item in generation_input.checked_queue().items
            if item.line_id in line_ids
        )
        if not selected:
            return ()
    review = FailureReview(generation_input, selected)
    return tuple(
        current.row
        for key in review.by_id
        if key in review.items and (current := review.evidence(key)) is not None
    )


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
    return ""


def _recorded_voices(
    generation_input: PregenerationInput,
    state: dict[str, object],
    provenance: str,
    narrator: str,
    provider: str,
    model: str,
) -> dict[str, RecordedVoice]:
    registry = state.get("synthesis_controls")
    controls = registry.get(provenance) if isinstance(registry, dict) else None
    if not isinstance(controls, list):
        return {}
    snapshots: list[GenerationControlSnapshot] = []
    for control in controls:
        if not isinstance(control, dict) or not all(
            isinstance(control.get(field), str)
            for field in ("role", "kind", "path", "sha256")
        ):
            return {}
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
        or manifest["kind"] != "file"
        or manifest["path"].resolve() != generation_input.voice_manifest.resolve()
        or manifest["sha256"] != generation_input.voice_manifest_sha256
    ):
        return {}
    try:
        return snapshot_recorded_voices(
            snapshots,
            GenerationVoiceManifest.load(
                manifest["path"], expected_sha256=manifest["sha256"]
            ),
            narrator_character=narrator,
            backend=provider,
            model_name=model,
        )
    except OSError, ValueError, BulkGenerationError:
        return {}


def accept_preparation_failure(
    generation_input: PregenerationInput, failure: PreparationFailure
) -> None:
    """Use exactly one reviewed WAV without changing an already published pack."""
    with GenerationLease(
        generation_input.output_directory,
        generation_input.queue_sha256,
        process_checker=process_is_alive,
    ) as lease:
        review = FailureReview(generation_input, frozenset({failure.queue_id}))
        current = review.evidence(failure.queue_id)
        if current is None or current.row != failure:
            raise ValueError("Preparation result changed; refresh before deciding")
        if current.voice is None:
            raise ValueError(current.row.acceptance_reason)
        queue, digest = review.queue, generation_input.queue_sha256
        path = generation_database.state_path(generation_input.output_directory)
        state = review.state
        load_generation_state_from_snapshot(
            path, queue, digest, state_document=state, validate_files=False
        )
        original = review.items[failure.queue_id]
        result = current.result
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
        relative, checksum = store_approved_audio(
            generation_input.output_directory, payload
        )
        accepted = result.copy()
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
                "previous_result": original,
            },
        )
        accepted["vntts.recorded_voice"] = {
            "schema_version": 1,
            **current.voice,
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
        review.items[failure.queue_id] = accepted
        load_generation_state_from_snapshot(
            path,
            queue,
            digest,
            state_document=state,
            selected_line_ids=frozenset({failure.line_id}),
        )
        # Recheck the files after validation, before the transactional item update.
        if sha256_file(generation_input.queue) != digest:
            raise ValueError("Preparation queue changed")
        if (
            sha256_file(generation_input.voice_manifest)
            != generation_input.voice_manifest_sha256
        ):
            raise ValueError("Preparation voice manifest changed")
        if (
            read_failed_audio(
                generation_input.output_directory, failure.queue_id, failure.audio
            )
            != payload
        ):
            raise ValueError("Failed audio changed before acceptance")
        controls = state["synthesis_controls"]
        provenance = result["synthesis_provenance_sha256"]
        assert isinstance(controls, dict) and isinstance(provenance, str)
        lease.assert_owned()
        generation_database.replace_items_if_current(
            path,
            digest,
            {failure.queue_id: (failure.result_sha256, accepted)},
            expected_controls={provenance: controls[provenance]},
        )
        lease.mark_committed()


def load_review_selection(
    source: PregenerationInput,
    queue: VoiceGenerationQueue,
    keys: frozenset[str] | None,
    *,
    validate_files: bool,
) -> dict[str, object]:
    """Validate current results against a queue checked for this review."""
    path = generation_database.state_path(source.output_directory)
    state = generation_database.read_state(
        path,
        selected_queue_ids=keys,
        allowed_queue_ids=frozenset(item.queue_id for item in queue.items),
    )
    # A waveform ledger can require the full document even for a single take.
    lines = None
    if validate_files and keys is not None and "reviewed_waveform_publication" in state:
        lines = frozenset(item.line_id for item in queue.items if item.queue_id in keys)
    return load_generation_state_from_snapshot(
        path,
        queue,
        source.queue_sha256,
        state_document=state,
        selected_line_ids=lines,
        validate_files=validate_files,
    )


def accepted_preparation_line_ids(
    generation_input: PregenerationInput,
    *,
    line_ids: frozenset[str] | None = None,
    skip_invalid_recordings: bool = False,
) -> frozenset[str]:
    """Return verified approvals, retakes and reused recordings for this exact queue."""
    path = generation_database.state_path(generation_input.output_directory)
    if not path.exists() and not path.is_symlink():
        return frozenset()
    queue, digest = generation_input.checked_queue(), generation_input.queue_sha256
    selected = {
        item.queue_id: item
        for item in queue.items
        if line_ids is None or item.line_id in line_ids
    }
    state = load_review_selection(
        generation_input,
        queue,
        frozenset(selected) if line_ids is not None else None,
        validate_files=False,
    )
    items = state["items"]
    assert isinstance(items, dict)
    accepted = set()
    for item in selected.values():
        result = items.get(item.queue_id)
        if not isinstance(result, dict) or result.get("status") != "approved":
            continue
        receipt = next(
            (result[field] for field in RECORDING_REVIEW_RECEIPTS if field in result),
            None,
        )
        if receipt is None:
            continue
        try:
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
        except (OSError, ValueError, BulkGenerationError) as error:
            if not skip_invalid_recordings:
                raise
            logging.getLogger(__name__).warning(
                "Unable to verify recording for %s: %s", item.line_id, error
            )
            continue
        accepted.add(item.line_id)
    return frozenset(accepted)


def store_approved_audio(output: Path, payload: bytes) -> tuple[Path, str]:
    """Publish immutable audio independently of diagnostics and temporary renders."""
    checksum = hashlib.sha256(payload).hexdigest()
    relative = Path("accepted-audio") / f"{checksum}.wav"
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
    return relative, checksum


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
    review = FailureReview(generation_input, frozenset({failure.queue_id}))
    if failure.audio_status != "available" or not review.matches(failure):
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
