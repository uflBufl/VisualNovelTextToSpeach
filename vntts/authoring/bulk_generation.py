"""Resumable device-independent generation from shared voice queues."""

from __future__ import annotations

import copy
import hashlib
import importlib
import io
import os
import re
import signal
import socket
import stat
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeAlias, TypedDict, TypeGuard

import numpy as np
from numpy.typing import NDArray
from vntts_artifacts.audio import PCM16_MONO_WAV_FORMAT, write_pcm16_wav
from vntts_artifacts.text_utils import slugify
from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
    VoiceGenerationQueueItem,
)
from vntts_artifacts.voice_manifest import (
    VoiceManifestEntry,
    normalize_character_name,
)

from vntts.anecdote_speech import (
    ANECDOTE_SPEECH_FIELD,
    ANECDOTE_SPEECH_VERSION,
    anecdote_parts_for_line,
)
from vntts.audio.events import (
    FISH_AUDIO_EVENTS_TRANSFORM,
    FISH_SPOKEN_TRANSFORM,
    audio_event_plan_for_record,
    fish_audio_event_renderable,
    fish_literal_text,
    fish_story_text,
    requires_audio_event_composition,
    spoken_text_for_tts,
)
from vntts.audio.pcm import pcm16_to_float32
from vntts.audio.playback import announcement_pcm
from vntts.audio.store import SharedAudioStore, SharedAudioStoreError, link_shared_audio
from vntts.authoring.authority import canonical_document_sha256
from vntts.authoring.failed_audio import (
    remove_failed_audio,
    retain_failed_audio,
)
from vntts.authoring.failure_repair import (
    BOUNDED_SEED_RETRY,
    EDGE_SILENCE_TRIM,
    INLINE_PAUSE_MARKER,
    MAX_BOUNDED_TOTAL_ATTEMPTS,
    OFFLINE_FALLBACK_BACKEND,
    SENTENCE_BOUNDARY_SEGMENTATION,
    FailureRepairPolicy,
    FailureRepairPolicyError,
    inline_sentence_pause_prompt,
    render_sentence_segments,
    safe_sentence_segments,
    trim_excess_edge_silence,
)
from vntts.authoring.generation_failures import (
    IncompleteSynthesisError as IncompleteSynthesisError,
)
from vntts.authoring.generation_failures import (
    SpeechContentMismatch,
    failure_kind,
    failure_repair_history,
)
from vntts.authoring.generation_failures import _CohortCount as _CohortCount
from vntts.authoring.generation_failures import (
    _FailureReportRecord as _FailureReportRecord,
)
from vntts.authoring.generation_failures import (
    _GenerationFailureReport as _GenerationFailureReport,
)
from vntts.authoring.generation_failures import edge_silence_only as _edge_silence_only
from vntts.authoring.generation_failures import failure_record as _failure_record
from vntts.authoring.generation_failures import (
    generation_failure_repair_plan as generation_failure_repair_plan,
)
from vntts.authoring.generation_failures import (
    generation_failure_report as generation_failure_report,
)
from vntts.authoring.generation_failures import (
    inline_pause_matches_failure as inline_pause_matches_failure,
)
from vntts.authoring.generation_failures import (
    normalized_failure_record as normalized_failure_record,
)
from vntts.authoring.generation_failures import (
    sentence_repair_matches_failure as sentence_repair_matches_failure,
)
from vntts.authoring.generation_failures import silence_durations as _silence_durations
from vntts.authoring.generation_fallback import (
    authorize_live_fallback as authorize_live_fallback,
)
from vntts.authoring.generation_lease import LEASE_SCHEMA as LEASE_SCHEMA
from vntts.authoring.generation_lease import LEASE_VERSION as LEASE_VERSION
from vntts.authoring.generation_lease import (
    BulkGenerationError,
    GenerationLease,
    archive_interrupted_artifact,
)
from vntts.authoring.generation_lease import (
    BulkGenerationSourceChangedError as BulkGenerationSourceChangedError,
)
from vntts.authoring.generation_manifest import AudioQuality as AudioQuality
from vntts.authoring.generation_manifest import (
    GeneratedAudioUnavailableError,
    GenerationVoiceManifest,
    RetainedVoiceReferences,
    approved_manifest_entries,
    generation_voice_manifest,
    inspect_generated_wav_with_samples,
    snapshot_recorded_voices,
    validate_success_file,
)
from vntts.authoring.generation_manifest import RecordedVoice as RecordedVoice
from vntts.authoring.generation_manifest import (
    inspect_generated_wav as inspect_generated_wav,
)
from vntts.authoring.generation_queue import (
    GenerationQueueIndex,
    generation_item_instruction,
)
from vntts.authoring.generation_review import ReviewAuthority as ReviewAuthority
from vntts.authoring.generation_review import ReviewCommit as ReviewCommit
from vntts.authoring.generation_review import assert_review_authorities
from vntts.authoring.generation_review import (
    generation_review_authorities as generation_review_authorities,
)
from vntts.authoring.generation_review import (
    generation_review_authority as generation_review_authority,
)
from vntts.authoring.generation_review import (
    load_review_audio_bytes as load_review_audio_bytes,
)
from vntts.authoring.generation_review import (
    review_generation_cohort as review_generation_cohort,
)
from vntts.authoring.generation_review import (
    review_generation_item as review_generation_item,
)
from vntts.authoring.generation_state import (
    AUTOMATIC_RECOVERY_LIVE_FALLBACK_EVIDENCE_SCHEMA as AUTOMATIC_RECOVERY_LIVE_FALLBACK_EVIDENCE_SCHEMA,
)
from vntts.authoring.generation_state import (
    FAILURE_KINDS as FAILURE_KINDS,
)
from vntts.authoring.generation_state import (
    LIVE_FALLBACK_AUTOMATIC_RECOVERY_EXHAUSTED as LIVE_FALLBACK_AUTOMATIC_RECOVERY_EXHAUSTED,
)
from vntts.authoring.generation_state import (
    LIVE_FALLBACK_AUTOMATIC_RECOVERY_VERSION as LIVE_FALLBACK_AUTOMATIC_RECOVERY_VERSION,
)
from vntts.authoring.generation_state import (
    LIVE_FALLBACK_EVIDENCE_SCHEMA as LIVE_FALLBACK_EVIDENCE_SCHEMA,
)
from vntts.authoring.generation_state import (
    LIVE_FALLBACK_EVIDENCE_VERSION as LIVE_FALLBACK_EVIDENCE_VERSION,
)
from vntts.authoring.generation_state import (
    LIVE_FALLBACK_HYPOTHESES_EXHAUSTED as LIVE_FALLBACK_HYPOTHESES_EXHAUSTED,
)
from vntts.authoring.generation_state import (
    LIVE_FALLBACK_MISSING_VOICE_EVIDENCE_VERSION as LIVE_FALLBACK_MISSING_VOICE_EVIDENCE_VERSION,
)
from vntts.authoring.generation_state import (
    LIVE_FALLBACK_REASONS as LIVE_FALLBACK_REASONS,
)
from vntts.authoring.generation_state import (
    LIVE_FALLBACK_REVIEW_EVIDENCE_VERSION as LIVE_FALLBACK_REVIEW_EVIDENCE_VERSION,
)
from vntts.authoring.generation_state import (
    LIVE_FALLBACK_SCHEMA as LIVE_FALLBACK_SCHEMA,
)
from vntts.authoring.generation_state import (
    LIVE_FALLBACK_VERSION as LIVE_FALLBACK_VERSION,
)
from vntts.authoring.generation_state import (
    MISSING_VOICE_LIVE_FALLBACK_EVIDENCE_SCHEMA as MISSING_VOICE_LIVE_FALLBACK_EVIDENCE_SCHEMA,
)
from vntts.authoring.generation_state import (
    STATE_SCHEMA as STATE_SCHEMA,
)
from vntts.authoring.generation_state import (
    STATE_VERSION as STATE_VERSION,
)
from vntts.authoring.generation_state import StateItems as StateItems
from vntts.authoring.generation_state import (
    completed_generation_attempts,
    generation_item_status,
    generation_state_file,
    load_generation_state_from_snapshot,
    load_stable_generation_queue,
    validate_success_item,
    write_generation_state,
)
from vntts.authoring.generation_state import (
    contained_state_path as _within,
)
from vntts.authoring.generation_state import (
    control_directory_digest as _control_directory_digest,
)
from vntts.authoring.generation_state import (
    generation_state_items as _state_items,
)
from vntts.authoring.generation_state import (
    load_generation_state as load_generation_state,
)
from vntts.authoring.generation_state import (
    provider_attempts as _provider_attempts,
)
from vntts.authoring.generation_state import (
    required_state_text as _required_text,
)
from vntts.authoring.generation_state import (
    state_integer as _integer,
)
from vntts.authoring.generation_state import (
    state_nonnegative_int as _nonnegative_int,
)
from vntts.authoring.generation_state import (
    validate_generation_state_document as validate_generation_state_document,
)
from vntts.authoring.missing_voice_policy import (
    MissingVoicePolicy,
    MissingVoicePolicyError,
    generation_voice_configured,
)
from vntts.authoring.silence_evidence import (
    SilenceFailureEvidenceError,
    publish_silence_failure_evidence,
)
from vntts.authoring.source_reference_bindings import queue_voice_overrides_sha256
from vntts.authoring.speech_quality import (
    LEGACY_SPEECH_QUALITY_ANALYSIS_VERSION as LEGACY_SPEECH_QUALITY_ANALYSIS_VERSION,
)
from vntts.authoring.speech_quality import (
    MAX_INTERNAL_SILENCE_SECONDS as MAX_INTERNAL_SILENCE_SECONDS,
)
from vntts.authoring.speech_quality import (
    MAX_LEADING_SILENCE_SECONDS as MAX_LEADING_SILENCE_SECONDS,
)
from vntts.authoring.speech_quality import (
    MAX_SILENCE_RATIO as MAX_SILENCE_RATIO,
)
from vntts.authoring.speech_quality import (
    MAX_TRAILING_SILENCE_SECONDS as MAX_TRAILING_SILENCE_SECONDS,
)
from vntts.authoring.speech_quality import (
    NOTABLE_SILENCE_SPAN_SECONDS,
    SpeechSilenceValidationError,
    inspect_generated_speech_samples,
)
from vntts.authoring.speech_quality import (
    SILENCE_DBFS as SILENCE_DBFS,
)
from vntts.authoring.speech_quality import (
    SILENCE_FRAME_MS as SILENCE_FRAME_MS,
)
from vntts.authoring.speech_quality import (
    SPEECH_QUALITY_ANALYSIS_VERSION as SPEECH_QUALITY_ANALYSIS_VERSION,
)
from vntts.authoring.speech_quality import (
    SpeechPauseDiagnosis as SpeechPauseDiagnosis,
)
from vntts.authoring.speech_quality import (
    SpeechQuality as SpeechQuality,
)
from vntts.authoring.speech_quality import (
    SpeechSilenceSpan as SpeechSilenceSpan,
)
from vntts.authoring.speech_quality import (
    inspect_generated_speech as inspect_generated_speech,
)
from vntts.authoring.speech_quality import (
    measure_generated_speech as measure_generated_speech,
)
from vntts.authoring.speech_quality import (
    text_failure_features as _text_failure_features,
)
from vntts.authoring.terminal_conflict_records import (
    TerminalConflictRecordError,
    validate_terminal_conflict_state_binding,
)
from vntts.authoring.workspace_foundation import (
    load_json_object,
)
from vntts.content_revision import (
    SourceSignature,
    can_reuse_stat,
    reusable_file_signature,
)
from vntts.document_identity import file_sha256, sha256_file
from vntts.generation_database import (
    GenerationBatch,
    GenerationProgressCursor,
    GenerationProgressItem,
    measure_generation_phase,
    measure_generation_run,
    read_generation_batch,
    require_registered_output,
)
from vntts.generation_database import state_path as generation_state_path
from vntts.json_types import is_json_object as _is_json_document
from vntts.path_safety import no_replace_destination, read_regular_bytes
from vntts.prepared_audio.live_fallback import (
    AUTOMATIC_RECOVERY_LIVE_FALLBACK_ACTIONS as AUTOMATIC_RECOVERY_LIVE_FALLBACK_ACTIONS,
)
from vntts.prepared_audio.live_fallback import supports_generation_seed
from vntts.process_status import process_is_alive, process_started_at
from vntts.reading_diagnostics import record_diagnostic_event
from vntts.speaker_announcements import announcement_cue, announcement_label
from vntts.speech.backends.fish.batch import (
    FISH_BASE_BATCH_SIZE,
    FISH_MAX_BATCH_SIZE,
    fish_batch_capacity,
)
from vntts.speech.backends.fish.model import (
    fish_gguf_requested,
    fish_supports_scene_instructions,
    is_fish_drama,
)
from vntts.speech.content_advice import (
    is_unrelated_speech_transcript,
    normalize_speech_text,
)
from vntts.speech.errors import TTSError, TTSInputError
from vntts.speech.presentation import speech_runtime_label
from vntts.speech.synthesis import (
    SynthesisCachePolicy,
    SynthesisCancellation,
    SynthesisChunkStream,
    SynthesisCompletion,
    SynthesisDiagnostics,
    SynthesisLimits,
    SynthesisRequest,
    SynthesisResult,
    SynthesisTiming,
)
from vntts.speech.synthesis import (
    normalize_short_trailing_ellipsis as normalize_short_trailing_ellipsis,
)
from vntts.support import record_background_operation
from vntts.voices import is_unattributed_speaker, synthesis_character_for_line

NO_PROMPT_SHA256 = hashlib.sha256(b"").hexdigest()
PURE_SOUND_EFFECT_PATTERN = re.compile(r'^\s*["“”]?\*[^*]+\*["“”]?[.!?]?\s*$')


class _GenerationControl(TypedDict):
    role: str
    path: Path
    sha256: str
    kind: str
    files: list[dict[str, str]]


JsonDocument: TypeAlias = dict[str, object]
GenerationRenderer: TypeAlias = Callable[[SynthesisRequest], SynthesisChunkStream]
PrefetchedRender: TypeAlias = tuple[str, SynthesisRequest, Future[SynthesisResult]]


@dataclass
class _PrefetchedFishBatch:
    queue_sha256: str
    provenance_sha256: str
    queue_ids: tuple[str, ...]
    requests: tuple[SynthesisRequest, ...]
    results: list[SynthesisResult]


@dataclass
class FishBatchPrefetch:
    """Speculative work shared only within a retained Stories session."""

    next_queue_ids: tuple[str, ...] = ()
    priority_pending: Callable[[], bool] | None = None
    ready: _PrefetchedFishBatch | None = None
    prepare_transcription: Callable[[], None] | None = None
    # Only the Stories scheduler can revisit a failed lane after publishing
    # the next group. Ordinary bulk calls finish all retries in place.
    deferred_retries: list[str] | None = None

    def prepare_speech_check(
        self,
        items: Sequence[VoiceGenerationQueueItem],
        *,
        cancellation: SynthesisCancellation = None,
    ) -> None:
        if self.prepare_transcription is None:
            return
        if cancellation is not None and (
            cancellation() if callable(cancellation) else cancellation.is_set()
        ):
            return
        if any(_speech_check_text(item.text) for item in items):
            self.prepare_transcription()
            self.prepare_transcription = None


@dataclass
class _FishGenerationBatch:
    render_batch: Callable[[Sequence[SynthesisRequest]], list[SynthesisResult]] | None
    ready: dict[str, tuple[SynthesisRequest, SynthesisResult, str | None]]
    prefetch: FishBatchPrefetch | None
    upcoming: Sequence[VoiceGenerationQueueItem]
    incoming: _PrefetchedFishBatch | None = None
    attempted: bool = False
    pending: Future[_PrefetchedFishBatch] | None = None

    def retry_queue(self, item_index: int) -> list[str] | None:
        if self.prefetch is None:
            return None
        retries = self.prefetch.deferred_retries
        # Preserve the immediate first-lane retry before prefetch starts.
        # During a drain, also let the rest of the prefetched group through.
        if self.pending is not None or (self.ready and (item_index > 0 or retries)):
            return retries
        return None

    def render(self, requests: Sequence[SynthesisRequest]) -> list[SynthesisResult]:
        assert self.render_batch is not None
        # Keep the planned queue IDs intact if memory pressure rises mid-run.
        if len(requests) > FISH_BASE_BATCH_SIZE and len(requests) > fish_batch_capacity(
            model_loaded=True
        ):
            return self.render_batch(
                requests[:FISH_BASE_BATCH_SIZE]
            ) + self.render_batch(requests[FISH_BASE_BATCH_SIZE:])
        return self.render_batch(requests)

    def finish_prefetch(self) -> None:
        if self.pending is None:
            return
        assert self.prefetch is not None
        with measure_generation_phase("fish-prefetch-wait"):
            try:
                rendered = self.pending.result()
                if not rendered.requests[0].cancellation_requested() and all(
                    result.completion is not SynthesisCompletion.CANCELLED
                    for result in rendered.results
                ):
                    self.prefetch.ready = rendered
            except Exception as error:
                # The next group still has its ordinary first attempt available.
                record_diagnostic_event(
                    "generation", "fish-prefetch-failed", error=str(error)
                )
            finally:
                self.pending = None


class _CapturedSilenceFailure(TypedDict):
    wav_payload: bytes
    queue_id: str
    line_id: str
    text: str
    text_sha256: str
    state_item: JsonDocument


def _is_object_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _is_generation_renderer(value: object) -> TypeGuard[GenerationRenderer]:
    return callable(value)


def _is_text_transform(value: object) -> TypeGuard[Callable[[str], str]]:
    return callable(value)


def _generation_text(value: object, label: str) -> str:
    parsed = _required_text(value, label)
    if not isinstance(parsed, str):
        raise BulkGenerationError(f"{label} must be non-empty text")
    return parsed


def _generation_integer(value: object, label: str) -> int:
    parsed = _integer(value, label)
    if not isinstance(parsed, int) or isinstance(parsed, bool):
        raise BulkGenerationError(f"{label} must be an integer")
    return parsed


class BulkGenerationProvenanceError(BulkGenerationError):
    """Typed render diagnostics contradict declared synthesis provenance."""


@dataclass(frozen=True)
class BulkGenerationResult:
    generated: int
    failed: int
    skipped_existing: int
    skipped_actions: int
    skipped_characters: int
    skipped_items: int
    cancelled: bool
    state: Path

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["state"] = str(self.state)
        return payload


@dataclass(frozen=True)
class _GenerationExecutionResult:
    generated: int
    skipped_existing: int
    cancelled: bool
    captured_silence_failure: _CapturedSilenceFailure | None


@dataclass(frozen=True)
class _GenerationItemExecutionResult:
    generated: bool
    cancelled: bool
    captured_silence_failure: _CapturedSilenceFailure | None
    prefetched_render: PrefetchedRender | None


@dataclass(frozen=True)
class _GenerationFailureResult:
    last_error: str
    cancelled: bool
    captured_silence_failure: _CapturedSilenceFailure | None


@dataclass
class _GenerationAttempt:
    attempts: int
    provider_attempts: int
    attempts_by_provider: dict[str, int]
    run_attempts: int
    attempt_seed: int
    request_seed: int | None
    attempt_repair: JsonDocument | None
    partial: Path
    request: SynthesisRequest
    rendered: SynthesisResult | None = None


@dataclass(frozen=True)
class GenerationProgressEvent:
    """Detached progress data; reset replaces all prior terminal projections."""

    queue_sha256: str
    active: object
    items: tuple[GenerationProgressItem, ...] = ()
    reset: bool = False


@dataclass
class SessionProgressObserver:
    """Opt into continuing the same progress view across selected groups."""

    receive: Callable[[GenerationProgressEvent], None]
    cursor: GenerationProgressCursor | None = None
    track_items: bool = True

    def __call__(self, event: GenerationProgressEvent) -> None:
        self.receive(event)
        if not event.reset and self.cursor is not None and event.items:
            self.cursor.acknowledge(event.items)


def _generation_progress_event(
    state: JsonDocument,
    items: StateItems,
    changed_items: tuple[str, ...] | None,
) -> GenerationProgressEvent:
    projected = []
    for queue_id in items if changed_items is None else changed_items:
        item = items.get(queue_id, {})
        status = generation_item_status(item)
        line_id = item.get("line_id")
        projected.append(
            GenerationProgressItem(
                queue_id,
                status if isinstance(status, str) else None,
                line_id if isinstance(line_id, str) and line_id else None,
            )
        )
    queue_sha256 = state["queue_sha256"]
    assert isinstance(queue_sha256, str)
    return GenerationProgressEvent(
        queue_sha256,
        copy.deepcopy(state.get("active")),
        tuple(projected),
        reset=changed_items is None,
    )


@dataclass(frozen=True)
class _GenerationExecutionContext:
    snapshot: GenerationQueueSnapshot
    state_path: Path
    state: JsonDocument
    _items: StateItems
    output_directory: Path
    output_argument: Path
    audio_store: SharedAudioStore
    workspace_output_identity: object
    candidates: Sequence[VoiceGenerationQueueItem]
    queue_voice_overrides: dict[str, str]
    character_overrides: dict[str, str]
    repair_policy: FailureRepairPolicy
    policy: MissingVoicePolicy
    narrator_character: str | None
    synthesis_configuration: JsonDocument
    text_transform: Callable[[str], str] | None
    text_transform_id: str | None
    provider: str
    model: str
    generation_profile: str
    provenance_sha256: str
    backend: object
    render: GenerationRenderer
    lease: GenerationLease
    render_prefetch: ThreadPoolExecutor
    seed: int
    retries: int
    cancellation: SynthesisCancellation
    synthesis_cache_policy: SynthesisCachePolicy
    recorded_voices: dict[str, RecordedVoice]
    evidence_directory: Path | None
    regenerate_existing: bool
    approve_validated_audio: bool
    transcribe_fish_batch: Callable[[bytes], str | None] | None
    progress_callback: Callable[[JsonDocument], None] | None
    progress_observer: Callable[[GenerationProgressEvent], None] | None

    @property
    def items(self) -> StateItems:
        # Callbacks can retain, mutate or replace the live collection.
        return (
            self._items if self.progress_callback is None else _state_items(self.state)
        )


@dataclass(frozen=True)
class _GenerationConfiguration:
    limit: int | None
    retries: int
    seed: int
    provider: str
    model: str
    generation_profile: str
    synthesis_cache_policy: SynthesisCachePolicy
    policy: MissingVoicePolicy
    character_overrides: dict[str, str]
    projection_queue_ids: tuple[str, ...]
    repair_policy: FailureRepairPolicy
    text_transform: Callable[[str], str] | None
    text_transform_id: str | None
    render: GenerationRenderer


def _queue_stamp(path: Path) -> SourceSignature | None:
    try:
        return reusable_file_signature(path)
    except OSError as error:
        raise BulkGenerationSourceChangedError(
            f"Generation queue is unavailable: {error}"
        ) from error


@dataclass(frozen=True)
class GenerationQueueSnapshot:
    """Bind the policy and renderer to the same admitted queue rows."""

    source: Path
    index: GenerationQueueIndex
    sha256: str
    _stamp: SourceSignature | None

    @property
    def queue(self) -> VoiceGenerationQueue:
        return self.index.queue

    @classmethod
    def capture(
        cls,
        path: str | Path,
        *,
        expected_sha256: str | None = None,
        checked_queue: Callable[[], VoiceGenerationQueue | GenerationQueueIndex]
        | None = None,
    ) -> GenerationQueueSnapshot:
        source = Path(path).expanduser().absolute()
        stamp = _queue_stamp(source)
        if checked_queue is None:
            queue, digest = load_stable_generation_queue(
                source, expected_sha256=expected_sha256
            )
            index = GenerationQueueIndex(queue)
        else:
            checked = checked_queue()
            index = (
                checked
                if isinstance(checked, GenerationQueueIndex)
                else GenerationQueueIndex(checked)
            )
            if expected_sha256 is None or index.queue.path != source.resolve():
                raise BulkGenerationSourceChangedError(
                    "Generation queue identity changed"
                )
            digest = expected_sha256
        return cls(source, index, digest, stamp)

    def assert_current(self, *, verify_digest: bool = False) -> None:
        # Backend startup can run arbitrary external code. Once admitted, avoid
        # hashing the full queue for each publication when the file is unchanged.
        if (
            not verify_digest
            and self._stamp is not None
            and _queue_stamp(self.source) == self._stamp
        ):
            return
        try:
            current = self.source.resolve()
        except OSError as error:
            raise BulkGenerationSourceChangedError(
                f"Generation queue is unavailable: {error}"
            ) from error
        if (
            current != self.queue.path
            or file_sha256(current, error_type=BulkGenerationSourceChangedError)
            != self.sha256
        ):
            raise BulkGenerationSourceChangedError(
                "Generation queue changed during the run"
            )


@dataclass(frozen=True)
class _GenerationInputs:
    snapshot: GenerationQueueSnapshot
    output_argument: Path
    output_directory: Path
    queue_voice_overrides: dict[str, str]
    selected_queue_ids: set[str] | None
    evidence_directory: Path | None


@dataclass
class _PreparedGenerationItem:
    item: VoiceGenerationQueueItem
    existing: JsonDocument
    queue_id: str
    repair_strategy: str | None
    repair_document: JsonDocument | None
    requested_voice: str
    voice: str
    synthesis_fallback: JsonDocument | None
    source_reference_binding: JsonDocument | None
    queue_annotations_sha256: str
    prompt_sha256: str
    instruction: str | None
    synthesis_text: str
    synthesis_text_sha256: str
    anecdote_parts: tuple[tuple[str, str], ...]
    relative: Path
    destination: Path
    previous_take: Path | None
    attempts: int
    attempts_by_provider: dict[str, int]
    provider_attempts: int
    attempt_limit: int
    last_error: str | None
    resuming_fish_retry: bool


def sha256_control_path(path: str | Path) -> str:
    """Hash one immutable synthesis control file or complete directory tree."""
    try:
        path = Path(path).expanduser().resolve()
        if path.is_file():
            return file_sha256(path, error_type=OSError)
        if not path.is_dir():
            raise BulkGenerationError(f"Generation control does not exist: {path}")
        return _control_directory_digest(
            _control_directory_files(path, verify_stability=False)
        )
    except BulkGenerationError:
        raise
    except OSError as error:
        raise BulkGenerationError(
            f"Unable to read generation control {path}: {error}"
        ) from error


def is_spoken_queue_item(
    item: VoiceGenerationQueueItem | JsonDocument, *, backend: str | None = None
) -> bool:
    """Admit speech and Fish cues that do not duplicate authoritative native audio."""
    document: object = item.document if hasattr(item, "document") else item
    if not _is_json_document(document):
        raise BulkGenerationError("Queue item document must be an object")
    if document.get("speakable") is False:
        return False
    text = str(document.get("text") or "")
    try:
        requires_composition = requires_audio_event_composition(document)
    except ValueError as error:
        raise BulkGenerationError(str(error)) from error
    if backend == "fish-s2-pro" and fish_audio_event_renderable(document):
        return True
    return (
        not requires_composition and PURE_SOUND_EFFECT_PATTERN.fullmatch(text) is None
    )


def fish_generation_text(text: str) -> str:
    """Translate inline directions before the existing Fish text normalization."""
    return normalize_short_trailing_ellipsis(fish_story_text(text))


def _fish_spoken_projection(text: str) -> str:
    """Keep the words when native game audio already supplies the cues."""
    return fish_literal_text(spoken_text_for_tts(text))


def generation_text_transform(
    backend: str, *, project_events: bool
) -> tuple[Callable[[str], str] | None, str | None]:
    """Use the same spoken text and identity for generation and carry-forward."""
    if backend == "fish-s2-pro":
        if project_events:
            return _fish_spoken_projection, FISH_SPOKEN_TRANSFORM
        return fish_generation_text, FISH_AUDIO_EVENTS_TRANSFORM
    if project_events:
        return audio_event_spoken_projection, "audio-event-spoken-projection-v1"
    if backend in {"moss-tts", "qwen-tts", "zonos3-mini"}:
        return normalize_short_trailing_ellipsis, "short-trailing-ellipsis-v1"
    return None, None


def audio_event_spoken_projection(text: str) -> str:
    """Remove typed inline events while preserving the record's spoken text."""
    try:
        plan = audio_event_plan_for_record({"text": text})
    except ValueError as error:
        raise BulkGenerationError(str(error)) from error
    spoken_text = plan.get("spoken_text") if isinstance(plan, dict) else None
    if (
        not isinstance(plan, dict)
        or not plan.get("requires_composition")
        or not isinstance(spoken_text, str)
        or not spoken_text.strip()
        or spoken_text == text
    ):
        raise BulkGenerationError(
            "Audio-event spoken projection requires mixed speech and events"
        )
    if not isinstance(spoken_text, str):
        raise BulkGenerationError(
            "Audio-event spoken projection requires mixed speech and events"
        )
    return spoken_text


def _generation_voice_overrides(
    policy_document: object,
    synthesis_character_overrides: object,
    *,
    narrator_character: str | None,
) -> tuple[MissingVoicePolicy, dict[str, str]]:
    policy = _missing_voice_policy(policy_document)
    overrides = (
        {} if synthesis_character_overrides is None else synthesis_character_overrides
    )
    if not isinstance(overrides, dict):
        raise BulkGenerationError("Synthesis character overrides must be an object")
    normalized = _normalized_narrator_overrides(overrides, policy)
    if normalized or narrator_character is not None:
        _required_text(narrator_character, "Narrator character")
    return policy, normalized


def _missing_voice_policy(policy_document: object) -> MissingVoicePolicy:
    try:
        return (
            policy_document
            if isinstance(policy_document, MissingVoicePolicy)
            else MissingVoicePolicy.from_document(policy_document)
        )
    except MissingVoicePolicyError as error:
        raise BulkGenerationError(str(error)) from error


def _normalized_narrator_overrides(
    overrides: Mapping[object, object], policy: MissingVoicePolicy
) -> dict[str, str]:
    normalized: dict[str, str] = {}
    source_names: dict[str, str] = {}
    for requested, effective in overrides.items():
        requested = _required_text(requested, "Requested synthesis character")
        effective = _required_text(effective, "Effective synthesis character")
        key = normalize_character_name(requested)
        if not key or key == "narrator":
            raise BulkGenerationError(
                "Narrator fallback overrides require a named non-Narrator role"
            )
        if normalize_character_name(effective) != "narrator":
            raise BulkGenerationError(
                "Missing-voice synthesis overrides may target only Narrator"
            )
        previous = source_names.get(key)
        if previous is not None and previous != requested:
            raise BulkGenerationError(
                "Synthesis override roles collide after normalization: "
                f"{previous!r}, {requested!r}"
            )
        if not policy.applies_to(requested):
            raise BulkGenerationError(
                f"Missing-voice policy does not authorize role {requested!r}"
            )
        source_names[key] = requested
        normalized[key] = "Narrator"
    return normalized


def _validated_queue_voice_overrides(
    value: object, known: frozenset[str]
) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise BulkGenerationError("Queue voice overrides must be an object")
    parsed: dict[str, str] = {}
    for queue_id, character in value.items():
        queue_id = _required_text(queue_id, "Queue voice override ID")
        character = _required_text(character, f"Queue voice override {queue_id!r}")
        if queue_id not in known:
            raise BulkGenerationError(
                f"Queue voice override is absent from the bound queue: {queue_id}"
            )
        if normalize_character_name(character) == "narrator":
            raise BulkGenerationError(
                "Narrator routing must use the explicit missing-voice policy"
            )
        parsed[queue_id] = character
    return dict(sorted(parsed.items()))


def _synthesis_fallback_document(
    requested_voice: str,
    effective_voice: str,
    *,
    policy: MissingVoicePolicy,
    narrator_character: str | None,
) -> JsonDocument | None:
    if normalize_character_name(requested_voice) == normalize_character_name(
        effective_voice
    ):
        return None
    if normalize_character_name(effective_voice) != "narrator":
        raise BulkGenerationError("Only Narrator synthesis fallback is supported")
    if not policy.applies_to(requested_voice):
        raise BulkGenerationError(
            f"Missing-voice policy does not authorize role {requested_voice!r}"
        )
    return {
        "schema_version": 1,
        "kind": "missing_voice_to_narrator",
        "policy": policy.to_document(),
        "source_voice_character": requested_voice,
        "synthesis_voice_character": "Narrator",
        "narrator_character": _required_text(narrator_character, "Narrator character"),
    }


def _assert_missing_voice_overrides_match_manifest(
    manifest: GenerationVoiceManifest | None,
    character_overrides: Mapping[str, str],
    narrator_character: str | None,
    provider: str,
    model: str,
) -> None:
    if not character_overrides:
        return
    assert manifest is not None
    indexed = _voice_manifest_entries_by_name(manifest.entries)
    _assert_fallback_roles_are_unconfigured(
        character_overrides, indexed, provider, model
    )
    _assert_fallback_narrator_has_reference(
        narrator_character, provider, indexed, model
    )


def _voice_manifest_entries_by_name(
    entries: Sequence[VoiceManifestEntry],
) -> dict[str, VoiceManifestEntry]:
    indexed = {}
    for entry in entries:
        for name in (entry.character, entry.speaker, *entry.aliases):
            key = normalize_character_name(name)
            if key:
                indexed[key] = entry
    return indexed


def _assert_fallback_roles_are_unconfigured(
    character_overrides: Mapping[str, str],
    indexed: Mapping[str, VoiceManifestEntry],
    provider: str,
    model: str,
) -> None:
    for requested in character_overrides:
        entry = indexed.get(requested)
        if entry is not None and generation_voice_configured(
            provider, entry.speaker, entry.references, model_name=model
        ):
            configured = "references" if entry.references else "built-in preset"
            raise BulkGenerationError(
                f"Narrator fallback role {requested!r} still has configured {configured}"
            )


def _assert_fallback_narrator_has_reference(
    narrator_character: str | None,
    provider: str,
    indexed: Mapping[str, VoiceManifestEntry],
    model: str,
) -> None:
    narrator = indexed.get(normalize_character_name(narrator_character))
    if narrator is None or not generation_voice_configured(
        provider, narrator.speaker, narrator.references, model_name=model
    ):
        raise BulkGenerationError(
            f"Narrator character {narrator_character!r} has no configured reference"
        )


def _validate_failure_repair_selection(
    policy: FailureRepairPolicy,
    selected_queue_ids: set[str] | None,
    state: JsonDocument,
    index: GenerationQueueIndex,
    *,
    provider: str,
) -> None:
    if policy.is_empty:
        return
    expected = set(policy.queue_ids)
    if selected_queue_ids != expected:
        raise BulkGenerationError("Failure-repair selection changed unexpectedly")
    for queue_id in policy.queue_ids:
        _validate_failure_repair_item(
            _generation_text(policy.strategy_for(queue_id), "Failure-repair strategy"),
            queue_id,
            _failed_repair_result(state, queue_id),
            index.by_id[queue_id],
            provider,
        )


def _failed_repair_result(state: JsonDocument, queue_id: str) -> JsonDocument:
    result = _state_items(state).get(queue_id)
    if result is None or result.get("status") != "failed":
        raise BulkGenerationError(
            f"Failure repair requires a current failed outcome for {queue_id!r}"
        )
    if not isinstance(result.get("failure"), dict):
        raise BulkGenerationError(
            f"Failure repair requires typed failure provenance for {queue_id!r}"
        )
    return result


def _validate_failure_repair_item(
    strategy: str,
    queue_id: str,
    result: JsonDocument,
    item: VoiceGenerationQueueItem,
    provider: str,
) -> None:
    if ANECDOTE_SPEECH_FIELD in item.document and strategy in {
        SENTENCE_BOUNDARY_SEGMENTATION,
        INLINE_PAUSE_MARKER,
    }:
        raise BulkGenerationError(
            f"{strategy} is not supported for voice composition in {queue_id!r}"
        )
    failure = normalized_failure_record(result, text=item.text)
    previous_repair = result.get("failure_repair")
    if generation_item_status(result) == "cancelled":
        if (
            not isinstance(previous_repair, dict)
            or previous_repair.get("strategy") != strategy
            or result.get("provider") != provider
            or _provider_repair_attempts(result, queue_id, provider)
            >= (
                1
                if strategy == OFFLINE_FALLBACK_BACKEND
                else MAX_BOUNDED_TOTAL_ATTEMPTS
            )
        ):
            raise BulkGenerationError(
                f"Cancelled repair cannot resume under changed or exhausted controls for {queue_id!r}"
            )
        return
    validators = {
        SENTENCE_BOUNDARY_SEGMENTATION: _validate_sentence_repair,
        EDGE_SILENCE_TRIM: _validate_edge_silence_repair,
        BOUNDED_SEED_RETRY: _validate_bounded_seed_repair,
        OFFLINE_FALLBACK_BACKEND: _validate_offline_fallback_repair,
        INLINE_PAUSE_MARKER: _validate_inline_pause_repair,
    }
    validator = validators.get(strategy)
    if validator is not None:
        validator(queue_id, result, item, failure, provider)


def _validate_sentence_repair(
    queue_id: str,
    result: JsonDocument,
    item: VoiceGenerationQueueItem,
    failure: JsonDocument,
    _provider: str,
) -> None:
    if SENTENCE_BOUNDARY_SEGMENTATION in failure_repair_history(result):
        raise BulkGenerationError(f"Sentence repair already failed for {queue_id!r}")
    if not _sentence_repair_matches_failure(failure, item.text):
        raise BulkGenerationError(
            f"Sentence repair no longer matches failure {queue_id!r}"
        )


def _validate_edge_silence_repair(
    queue_id: str,
    _result: JsonDocument,
    _item: VoiceGenerationQueueItem,
    failure: JsonDocument,
    _provider: str,
) -> None:
    quality = failure.get("speech_quality")
    if not isinstance(quality, dict):
        raise BulkGenerationError(
            f"Edge-silence repair requires typed speech metrics for {queue_id!r}"
        )
    if _silence_durations(failure) is None:
        raise BulkGenerationError(
            f"Edge-silence repair metrics are invalid for {queue_id!r}"
        )
    if not _edge_silence_only(failure):
        raise BulkGenerationError(
            f"Edge-silence repair no longer matches failure {queue_id!r}"
        )


def _provider_repair_attempts(
    result: JsonDocument,
    queue_id: str,
    provider: object,
    *,
    default_provider: object | None = None,
) -> int:
    attempts = _nonnegative_int(
        result.get("attempts", 0), f"State item {queue_id!r} attempts"
    )
    provider_key = _generation_text(provider, f"State item {queue_id!r} provider")
    return _provider_attempts(
        result,
        attempts,
        default_provider=provider if default_provider is None else default_provider,
    ).get(provider_key, 0)


def _validate_bounded_seed_repair(
    queue_id: str,
    result: JsonDocument,
    _item: VoiceGenerationQueueItem,
    failure: JsonDocument,
    provider: str,
) -> None:
    if (
        failure.get("kind") != "missed_eos_audio_limit"
        or result.get("provider") != provider
        or _provider_repair_attempts(result, queue_id, provider)
        >= MAX_BOUNDED_TOTAL_ATTEMPTS
    ):
        raise BulkGenerationError(
            f"Bounded seed repair no longer matches failure {queue_id!r}"
        )


def _validate_offline_fallback_repair(
    queue_id: str,
    result: JsonDocument,
    _item: VoiceGenerationQueueItem,
    _failure: JsonDocument,
    provider: str,
) -> None:
    carry = _offline_fallback_source(result)
    if (
        not isinstance(carry, dict)
        or carry.get("mode") != "failed-outcome"
        or carry.get("source_provider") == provider
        or _provider_repair_attempts(
            result,
            queue_id,
            provider,
            default_provider=result.get("provider"),
        )
        >= 1
    ):
        raise BulkGenerationError(
            "Offline fallback lacks a different bound source backend or its single attempt is exhausted for "
            f"{queue_id!r}"
        )


def _validate_inline_pause_repair(
    queue_id: str,
    result: JsonDocument,
    item: VoiceGenerationQueueItem,
    failure: JsonDocument,
    provider: str,
) -> None:
    if (
        not _inline_pause_matches_failure(failure, item.text)
        or result.get("provider") != provider
        or _provider_repair_attempts(result, queue_id, provider)
        >= MAX_BOUNDED_TOTAL_ATTEMPTS
    ):
        raise BulkGenerationError(
            f"Inline pause repair no longer matches failure {queue_id!r}"
        )


_failure_kind = failure_kind
_failure_repair_history = failure_repair_history
_sentence_repair_matches_failure = sentence_repair_matches_failure


_inline_pause_matches_failure = inline_pause_matches_failure


def _failure_repair_document(
    policy: FailureRepairPolicy,
    queue_id: str,
    text: str,
    *,
    existing: JsonDocument | None = None,
) -> JsonDocument | None:
    strategy = policy.strategy_for(queue_id)
    if strategy is None:
        return None
    document = {"schema_version": 1, "strategy": strategy}
    if strategy == SENTENCE_BOUNDARY_SEGMENTATION:
        segments = safe_sentence_segments(text)
        document.update(
            {
                "segments": list(segments),
                "segment_text_sha256": [
                    hashlib.sha256(value.encode("utf-8")).hexdigest()
                    for value in segments
                ],
                "pause_ms": policy.segment_pause_ms,
            }
        )
    elif strategy == INLINE_PAUSE_MARKER:
        prompt, marker_count = inline_sentence_pause_prompt(
            text, pause_ms=policy.inline_pause_ms
        )
        document.update(
            {
                "source_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "derived_prompt_sha256": hashlib.sha256(
                    prompt.encode("utf-8")
                ).hexdigest(),
                "pause_ms": policy.inline_pause_ms,
                "marker_count": marker_count,
            }
        )
    elif strategy == OFFLINE_FALLBACK_BACKEND:
        carry = _offline_fallback_source(existing)
        if not isinstance(carry, dict) or carry.get("mode") != "failed-outcome":
            raise BulkGenerationError(
                f"Offline fallback lacks source failure provenance for {queue_id!r}"
            )
        document["source_failure"] = copy.deepcopy(carry)
    return document


def _offline_fallback_source(result: object) -> JsonDocument | None:
    if not _is_json_document(result):
        return None
    carry = result.get("carry_forward")
    if _is_json_document(carry) and carry.get("mode") == "failed-outcome":
        return carry
    repair = result.get("failure_repair")
    source_failure = repair.get("source_failure") if _is_json_document(repair) else None
    if (
        _is_json_document(repair)
        and repair.get("strategy") == OFFLINE_FALLBACK_BACKEND
        and _is_json_document(source_failure)
    ):
        return source_failure
    return None


def _select_generation_candidates(
    index: GenerationQueueIndex,
    state: JsonDocument,
    *,
    include_prefer_source: bool,
    include_characters: Sequence[str] | None,
    selected_queue_ids: set[str] | None,
    item_filter: Callable[[VoiceGenerationQueueItem], bool] | None,
    limit: int | None,
    regenerate_existing: bool,
) -> tuple[list[VoiceGenerationQueueItem], int, int, int]:
    eligible_actions = {"generate"}
    if include_prefer_source:
        eligible_actions.add("prefer_source_audio")
    characters = set(include_characters) if include_characters is not None else None
    eligible = index.count(eligible_actions)
    matching = (
        eligible if characters is None else index.count(eligible_actions, characters)
    )
    skipped_actions = len(index.ids) - eligible
    skipped_characters = eligible - matching

    scope = (
        index.queue.items
        if selected_queue_ids is None
        else index.ordered(selected_queue_ids)
    )
    candidates = [
        item
        for item in scope
        if item.action in eligible_actions
        and (
            characters is None
            or synthesis_character_for_line(item.speaker, item.voice_character)
            in characters
        )
        and (item_filter is None or item_filter(item))
    ]
    skipped_items = matching - len(candidates)
    if limit is not None:
        candidates = candidates[:limit]

    if regenerate_existing:
        items = _state_items(state)
        protected = [
            item.queue_id
            for item in candidates
            if items.get(item.queue_id, {}).get("status")
            in {"generated", "approved", "live_fallback", "omitted"}
            and items[item.queue_id].get("review_status") != "pending_review"
        ]
        if protected:
            raise BulkGenerationError(
                "Regeneration cannot overwrite an approved or rejected decision: "
                + ", ".join(protected)
            )

    return candidates, skipped_actions, skipped_characters, skipped_items


def _skip_existing_generation_item(
    run: _GenerationExecutionContext,
    item: VoiceGenerationQueueItem,
    existing: JsonDocument,
) -> bool:
    queue_id = item.queue_id
    if existing.get("status") in {"live_fallback", "omitted"}:
        if run.regenerate_existing:
            raise BulkGenerationError(
                f"Regeneration cannot overwrite a terminal decision for {queue_id!r}"
            )
        return True
    if existing.get("status") in {"generated", "approved"}:
        if not run.regenerate_existing:
            return True
        if existing.get("review_status") != "pending_review":
            raise BulkGenerationError(
                "Regeneration cannot overwrite an approved or rejected "
                f"decision for {queue_id!r}"
            )
    return False


def _generation_item_voice(
    run: _GenerationExecutionContext, item: VoiceGenerationQueueItem
) -> tuple[str, str, JsonDocument | None, JsonDocument | None]:
    queue_id = item.queue_id
    requested_voice = _required_text(
        synthesis_character_for_line(item.speaker, item.voice_character),
        f"Queue item {queue_id!r} voice",
    )
    voice = run.queue_voice_overrides.get(
        queue_id,
        run.character_overrides.get(
            normalize_character_name(requested_voice), requested_voice
        ),
    )
    synthesis_fallback = (
        None
        if queue_id in run.queue_voice_overrides
        else _synthesis_fallback_document(
            requested_voice,
            voice,
            policy=run.policy,
            narrator_character=run.narrator_character,
        )
    )
    source_reference_binding: JsonDocument | None = (
        {
            "schema_version": 1,
            "queue_id": queue_id,
            "source_voice_character": requested_voice,
            "synthesis_voice_character": voice,
            "queue_voice_overrides_sha256": run.synthesis_configuration[
                "queue_voice_overrides_sha256"
            ],
        }
        if queue_id in run.queue_voice_overrides
        else None
    )
    return requested_voice, voice, synthesis_fallback, source_reference_binding


def _generation_item_text(
    run: _GenerationExecutionContext,
    item: VoiceGenerationQueueItem,
    repair_strategy: str | None,
    repair_document: JsonDocument | None,
) -> str:
    queue_id = item.queue_id
    synthesis_text = (
        item.text if run.text_transform is None else run.text_transform(item.text)
    )
    if not isinstance(synthesis_text, str) or not synthesis_text.strip():
        raise BulkGenerationError(
            f"Text transform returned no speech for queue item {queue_id!r}"
        )
    if (
        repair_strategy == SENTENCE_BOUNDARY_SEGMENTATION
        and repair_document is not None
        and list(safe_sentence_segments(synthesis_text))
        != repair_document.get("segments")
    ):
        raise BulkGenerationError(
            "Sentence repair text transform changed authorized segments for "
            f"{queue_id!r}"
        )
    if repair_strategy == INLINE_PAUSE_MARKER and repair_document is not None:
        if synthesis_text != item.text:
            raise BulkGenerationError(
                "Inline pause comparison requires unchanged source text before "
                f"marker insertion for {queue_id!r}"
            )
        synthesis_text, marker_count = inline_sentence_pause_prompt(
            synthesis_text, pause_ms=run.repair_policy.inline_pause_ms
        )
        if (
            repair_document.get("marker_count") != marker_count
            or repair_document.get("derived_prompt_sha256")
            != hashlib.sha256(synthesis_text.encode("utf-8")).hexdigest()
        ):
            raise BulkGenerationError(
                f"Inline pause provenance changed for {queue_id!r}"
            )
    return synthesis_text


def _generation_item_attempts(
    run: _GenerationExecutionContext,
    existing: JsonDocument,
    repair_strategy: str | None,
) -> tuple[int, dict[str, int], int, int]:
    attempts = _nonnegative_int(existing.get("attempts", 0), "Attempts")
    default_attempt_provider = run.provider
    if (
        run.regenerate_existing
        and existing.get("status") == "failed"
        and not existing.get("provider")
        and not existing.get("synthesis_provenance_sha256")
    ):
        default_attempt_provider = "legacy-unbound"
    attempts_by_provider = _provider_attempts(
        existing, attempts, default_provider=default_attempt_provider
    )
    provider_attempts = attempts_by_provider.get(run.provider, 0)
    attempt_limit = run.retries + 1
    if repair_strategy in {BOUNDED_SEED_RETRY, INLINE_PAUSE_MARKER}:
        attempt_limit = min(
            attempt_limit,
            MAX_BOUNDED_TOTAL_ATTEMPTS - provider_attempts,
        )
    return (
        completed_generation_attempts(existing),
        attempts_by_provider,
        provider_attempts,
        attempt_limit,
    )


def _generation_anecdote_parts(
    run: _GenerationExecutionContext, item: VoiceGenerationQueueItem, voice: str
) -> tuple[tuple[str, str], ...]:
    if ANECDOTE_SPEECH_FIELD not in item.document:
        return ()
    version = item.document[ANECDOTE_SPEECH_FIELD]
    parts = anecdote_parts_for_line(item.line_id, item.speaker, item.text)
    if type(version) is not int or version != ANECDOTE_SPEECH_VERSION or not parts:
        raise BulkGenerationError(
            f"Invalid anecdote speech composition for queue item {item.queue_id!r}"
        )
    transform = run.text_transform
    if transform is audio_event_spoken_projection:
        # A part can contain no cue or consist entirely of cues. The full line
        # has already been checked by the strict audio-event projection.
        transform = spoken_text_for_tts
    transformed = []
    for role, text in parts:
        spoken = text if transform is None else transform(text)
        if not isinstance(spoken, str):
            raise BulkGenerationError(
                f"Invalid anecdote speech text for queue item {item.queue_id!r}"
            )
        if spoken.strip():
            transformed.append(("Narrator" if role == "Narrator" else voice, spoken))
    if not transformed:
        raise BulkGenerationError(
            f"Anecdote text transform returned no speech for queue item {item.queue_id!r}"
        )
    return tuple(transformed)


def _prepare_generation_item(
    run: _GenerationExecutionContext, item: VoiceGenerationQueueItem
) -> _PreparedGenerationItem | None:
    queue_id = item.queue_id
    existing = run.items.get(queue_id, {})
    repair_strategy = run.repair_policy.strategy_for(queue_id)
    repair_document = _failure_repair_document(
        run.repair_policy, queue_id, item.text, existing=existing
    )
    if _skip_existing_generation_item(run, item, existing):
        return None
    (
        requested_voice,
        voice,
        synthesis_fallback,
        source_reference_binding,
    ) = _generation_item_voice(run, item)
    synthesis_text = _generation_item_text(run, item, repair_strategy, repair_document)
    anecdote_parts = _generation_anecdote_parts(run, item, voice)
    instruction = generation_item_instruction(item, run.provider, run.model)
    relative, previous = _generation_take_paths(voice, queue_id, existing)
    if run.workspace_output_identity is not None:
        _assert_workspace_output_identity(
            run.output_argument, run.workspace_output_identity
        )
    destination = (
        _within(run.output_directory, relative.parent, "Generated WAV") / relative.name
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        _archive_interrupted_artifact(run.output_directory, destination)
    attempts, attempts_by_provider, provider_attempts, attempt_limit = (
        _generation_item_attempts(run, existing, repair_strategy)
    )
    return _PreparedGenerationItem(
        item=item,
        existing=existing,
        queue_id=queue_id,
        repair_strategy=repair_strategy,
        repair_document=repair_document,
        requested_voice=requested_voice,
        voice=voice,
        synthesis_fallback=synthesis_fallback,
        source_reference_binding=source_reference_binding,
        queue_annotations_sha256=_canonical_sha256(
            item.document.get("prompt_adapters") or {}
        ),
        prompt_sha256=hashlib.sha256((instruction or "").encode("utf-8")).hexdigest(),
        instruction=instruction,
        synthesis_text=synthesis_text,
        synthesis_text_sha256=hashlib.sha256(
            synthesis_text.encode("utf-8")
        ).hexdigest(),
        anecdote_parts=anecdote_parts,
        relative=relative,
        destination=destination,
        previous_take=destination.with_name(previous.name) if previous else None,
        attempts=attempts,
        attempts_by_provider=attempts_by_provider,
        provider_attempts=provider_attempts,
        attempt_limit=attempt_limit,
        last_error=str(existing.get("last_error") or "") or None,
        resuming_fish_retry=(
            run.provider == "fish-s2-pro"
            and run.repair_policy.is_empty
            and not run.regenerate_existing
            and existing.get("fish_retry_pending") is True
        ),
    )


def _next_generation_request(
    run: _GenerationExecutionContext, candidate: VoiceGenerationQueueItem
) -> SynthesisRequest | None:
    if ANECDOTE_SPEECH_FIELD in candidate.document:
        return None
    existing = run.items.get(candidate.queue_id, {})
    if _skip_existing_generation_item(run, candidate, existing):
        return None
    requested = _required_text(
        synthesis_character_for_line(candidate.speaker, candidate.voice_character),
        f"Queue item {candidate.queue_id!r} voice",
    )
    voice = run.queue_voice_overrides.get(
        candidate.queue_id,
        run.character_overrides.get(normalize_character_name(requested), requested),
    )
    attempts = _nonnegative_int(existing.get("attempts", 0), "Attempts")
    provider_attempts = _provider_attempts(
        existing, attempts, default_provider=run.provider
    ).get(run.provider, 0)
    return SynthesisRequest(
        voice=voice,
        text=_generation_item_text(run, candidate, None, None),
        seed=run.seed + provider_attempts,
        generation_profile=run.generation_profile,
        cancellation=run.cancellation,
        cache_policy=run.synthesis_cache_policy,
        instruction=generation_item_instruction(candidate, run.provider, run.model),
        queue_id_sha256=hashlib.sha256(candidate.queue_id.encode()).hexdigest(),
    )


def _archive_replaced_take(
    run: _GenerationExecutionContext, plan: _PreparedGenerationItem
) -> None:
    if plan.previous_take is not None:
        if plan.previous_take.exists():
            _archive_interrupted_artifact(run.output_directory, plan.previous_take)
        plan.previous_take = None


def _anecdote_speech_provenance(
    run: _GenerationExecutionContext, audio_sha256: str
) -> JsonDocument:
    narrator = run.recorded_voices.get("narrator")
    return {
        "schema_version": ANECDOTE_SPEECH_VERSION,
        "narrator": None
        if narrator is None
        else {
            "schema_version": 1,
            **narrator,
            "audio_sha256": audio_sha256,
            "synthesis_provenance_sha256": run.provenance_sha256,
            "provider": run.provider,
            "model": run.model,
            "voice_character": "Narrator",
        },
    }


def _store_successful_generation_attempt(
    run: _GenerationExecutionContext,
    plan: _PreparedGenerationItem,
    *,
    attempts: int,
    attempts_by_provider: Mapping[str, int],
    attempt_seed: int,
    request_seed: int | None,
    attempt_repair: JsonDocument | None,
    file_sha256: str,
    quality: AudioQuality,
    speech_quality: SpeechQuality,
) -> None:
    item = plan.item
    value: JsonDocument = {
        "status": "approved" if run.approve_validated_audio else "generated",
        "review_status": "approved"
        if run.approve_validated_audio
        else "pending_review",
        "attempts": attempts,
        "attempts_by_provider": dict(sorted(attempts_by_provider.items())),
        "path": plan.relative.as_posix(),
        "line_id": item.line_id,
        "text_sha256": item.text_sha256,
        "file_sha256": file_sha256,
        "provider": run.provider,
        "model": run.model,
        "prompt_sha256": plan.prompt_sha256,
        "prompt_applied": plan.instruction is not None,
        "queue_annotations_sha256": plan.queue_annotations_sha256,
        "synthesis_text_sha256": plan.synthesis_text_sha256,
        "text_transform": run.text_transform_id,
        "synthesis_provenance_sha256": run.provenance_sha256,
        "synthesis_configuration": run.synthesis_configuration,
        "seed": attempt_seed,
        "seed_applied": request_seed is not None,
        "generation_profile": run.generation_profile,
        "speaker": item.speaker,
        "requested_voice_character": plan.requested_voice,
        "voice_character": plan.voice,
        "quality": asdict(quality),
        "speech_quality": asdict(speech_quality),
        "updated_at": _now(),
    }
    recorded_voice = run.recorded_voices.get(normalize_character_name(plan.voice))
    if recorded_voice is not None:
        value["vntts.recorded_voice"] = {
            "schema_version": 1,
            **recorded_voice,
            "audio_sha256": file_sha256,
            "synthesis_provenance_sha256": run.provenance_sha256,
            "provider": run.provider,
            "model": run.model,
            "voice_character": plan.voice,
        }
    if plan.anecdote_parts:
        value[ANECDOTE_SPEECH_FIELD] = _anecdote_speech_provenance(run, file_sha256)
    if plan.synthesis_fallback is not None:
        value["synthesis_fallback"] = plan.synthesis_fallback
        value["narrator_character"] = run.narrator_character
    if plan.source_reference_binding is not None:
        value["source_reference_binding"] = plan.source_reference_binding
    if attempt_repair is not None:
        value["failure_repair"] = attempt_repair
    carry_forward = plan.existing.get("carry_forward")
    if (
        plan.repair_strategy
        in {
            SENTENCE_BOUNDARY_SEGMENTATION,
            INLINE_PAUSE_MARKER,
            BOUNDED_SEED_RETRY,
        }
        and _is_json_document(carry_forward)
        and carry_forward.get("mode") == "failed-outcome"
    ):
        value["carry_forward"] = copy.deepcopy(carry_forward)
    run.items[plan.queue_id] = value
    run.state["active"] = None
    run.lease.assert_owned()
    write_generation_state(
        run.state_path,
        run.state,
        changed_items=(plan.queue_id,),
        controls_unchanged=run.progress_callback is None,
    )
    _archive_replaced_take(run, plan)
    remove_failed_audio(run.output_directory, plan.queue_id)


def _retain_previous_failure(failure: JsonDocument, previous: object) -> None:
    if isinstance(previous, dict) and generation_item_status(previous) == "cancelled":
        stored = previous.get("failure")
        previous = stored.get("previous_failure") if isinstance(stored, dict) else None
    if isinstance(previous, dict) and previous.get("status") == "failed":
        failure["previous_failure"] = copy.deepcopy(previous)


def _retain_generation_failure_audio(
    run: _GenerationExecutionContext,
    plan: _PreparedGenerationItem,
    rendered: SynthesisResult | None,
    partial: Path,
    is_cancelled: bool,
) -> JsonDocument:
    diagnostic_source: Path | bytes = partial
    if (
        not is_cancelled
        and rendered is not None
        and type(rendered.sample_rate) is int
        and 0 < rendered.sample_rate <= 0xFFFFFFFF
        and not partial.exists()
        and not partial.is_symlink()
    ):
        try:
            with TemporaryDirectory(prefix="vntts-failed-audio-") as directory:
                diagnostic = Path(directory) / "partial.wav"
                write_pcm16_wav(
                    diagnostic, _generated_mono_pcm(rendered.pcm), rendered.sample_rate
                )
                diagnostic_source = read_regular_bytes(diagnostic)
        except Exception:
            # Optional diagnostics must preserve the synthesis failure.
            pass
    return (
        {"created": False}
        if is_cancelled
        else retain_failed_audio(run.output_directory, plan.queue_id, diagnostic_source)
    )


def _retain_failure_plan_metadata(
    run: _GenerationExecutionContext,
    plan: _PreparedGenerationItem,
    value: JsonDocument,
    attempt_repair: JsonDocument | None,
) -> None:
    if plan.synthesis_fallback is not None:
        value["synthesis_fallback"] = plan.synthesis_fallback
        value["narrator_character"] = run.narrator_character
    if plan.source_reference_binding is not None:
        value["source_reference_binding"] = plan.source_reference_binding
    if attempt_repair is not None:
        value["failure_repair"] = attempt_repair
    carry_forward = plan.existing.get("carry_forward")
    if (
        plan.repair_strategy
        in {
            SENTENCE_BOUNDARY_SEGMENTATION,
            INLINE_PAUSE_MARKER,
            BOUNDED_SEED_RETRY,
        }
        and _is_json_document(carry_forward)
        and carry_forward.get("mode") == "failed-outcome"
    ):
        value["carry_forward"] = copy.deepcopy(carry_forward)


def _store_failed_generation_attempt(
    run: _GenerationExecutionContext,
    plan: _PreparedGenerationItem,
    *,
    error: Exception,
    completion: SynthesisCompletion | None,
    rendered: SynthesisResult | None,
    request: SynthesisRequest,
    partial: Path,
    attempts: int,
    attempts_by_provider: Mapping[str, int],
    attempt_seed: int,
    request_seed: int | None,
    attempt_repair: JsonDocument | None,
    retry_now: bool,
    defer_retry: bool = False,
) -> _GenerationFailureResult:
    captured_partial: bytes | None = None
    is_cancelled = (
        completion is SynthesisCompletion.CANCELLED or request.cancellation_requested()
    )
    if (
        is_cancelled
        and run.items.get(plan.queue_id, {}).get("review_status") == "pending_review"
    ):
        partial.unlink(missing_ok=True)
        run.state["active"] = None
        write_generation_state(
            run.state_path,
            run.state,
            changed_items=(),
            controls_unchanged=run.progress_callback is None,
        )
        return _GenerationFailureResult(
            last_error=str(error), cancelled=True, captured_silence_failure=None
        )
    if (
        not is_cancelled
        and run.provider == "fish-s2-pro"
        and fish_gguf_requested(run.model)
    ):
        record_background_operation(
            "fish-gguf-line-failure",
            0,
            "failed",
            queue_id_sha256=request.queue_id_sha256,
            line_id=plan.item.line_id,
            speaker=plan.item.speaker,
            error_type=type(error).__name__,
        )
    failure_audio = _retain_generation_failure_audio(
        run,
        plan,
        None
        if plan.anecdote_parts and completion is not SynthesisCompletion.COMPLETE
        else rendered,
        partial,
        is_cancelled,
    )
    if (
        run.evidence_directory is not None
        and isinstance(error, SpeechSilenceValidationError)
        and partial.is_file()
        and not partial.is_symlink()
    ):
        try:
            captured_partial = read_regular_bytes(partial)
        except OSError:
            pass
    try:
        partial.unlink(missing_ok=True)
    except OSError:
        pass
    last_error = str(error) or error.__class__.__name__
    if is_cancelled:
        attempts -= 1
        attempts_by_provider = dict(attempts_by_provider)
        attempts_by_provider[run.provider] -= 1
    value: JsonDocument = {
        "status": "failed",
        "line_id": plan.item.line_id,
        "text_sha256": plan.item.text_sha256,
        "failure_audio": failure_audio,
        "attempts": attempts,
        "attempts_by_provider": dict(sorted(attempts_by_provider.items())),
        "seed": attempt_seed,
        "seed_applied": request_seed is not None,
        "last_error": last_error,
        "failure": _failure_record(
            error,
            text=plan.synthesis_text,
            completion=(SynthesisCompletion.CANCELLED if is_cancelled else completion),
            attempt_binding={
                "provider": run.provider,
                "model": run.model,
                "generation_profile": run.generation_profile,
                "seed": attempt_seed,
                "synthesis_provenance_sha256": run.provenance_sha256,
            },
        ),
        "provider": run.provider,
        "model": run.model,
        "generation_profile": run.generation_profile,
        "speaker": plan.item.speaker,
        "requested_voice_character": plan.requested_voice,
        "voice_character": plan.voice,
        "prompt_sha256": plan.prompt_sha256,
        "prompt_applied": plan.instruction is not None,
        "queue_annotations_sha256": plan.queue_annotations_sha256,
        "synthesis_text_sha256": plan.synthesis_text_sha256,
        "text_transform": run.text_transform_id,
        "synthesis_provenance_sha256": run.provenance_sha256,
        "synthesis_configuration": run.synthesis_configuration,
        "updated_at": _now(),
    }
    audio_sha256 = failure_audio.get("sha256")
    if plan.anecdote_parts and isinstance(audio_sha256, str):
        value[ANECDOTE_SPEECH_FIELD] = _anecdote_speech_provenance(run, audio_sha256)
    if defer_retry and not is_cancelled:
        # No active attempt while the owner publishes other lanes. A restart
        # must still resume this retry before considering terminal recovery.
        value["fish_retry_pending"] = True
    if is_cancelled:
        failure = value["failure"]
        assert isinstance(failure, dict)
        failure["attempt_counted"] = False
        _retain_previous_failure(failure, run.items.get(plan.queue_id, plan.existing))
    _retain_failure_plan_metadata(run, plan, value, attempt_repair)
    run.items[plan.queue_id] = value
    if retry_now and not is_cancelled:
        _write_active_phase(
            run.state_path,
            run.state,
            "retrying",
            last_error=last_error,
            changed_items=(plan.queue_id,),
            controls_unchanged=run.progress_callback is None,
        )
    else:
        run.state["active"] = None
        write_generation_state(
            run.state_path,
            run.state,
            changed_items=(plan.queue_id,),
            controls_unchanged=run.progress_callback is None,
        )
    _archive_replaced_take(run, plan)
    if not is_cancelled and "path" not in failure_audio:
        remove_failed_audio(run.output_directory, plan.queue_id)
    captured: _CapturedSilenceFailure | None = None
    if captured_partial is not None:
        captured = {
            "wav_payload": captured_partial,
            "queue_id": plan.queue_id,
            "line_id": plan.item.line_id,
            "text": plan.item.text,
            "text_sha256": plan.item.text_sha256,
            "state_item": copy.deepcopy(value),
        }
    return _GenerationFailureResult(
        last_error=last_error,
        cancelled=is_cancelled,
        captured_silence_failure=captured,
    )


def _begin_generation_attempt(
    run: _GenerationExecutionContext,
    plan: _PreparedGenerationItem,
    *,
    attempts: int,
    provider_attempts: int,
    run_attempts: int,
    last_error: str | None,
) -> _GenerationAttempt:
    attempts += 1
    provider_attempts += 1
    plan.attempts_by_provider[run.provider] = provider_attempts
    run_attempts += 1
    attempt_seed = run.seed + provider_attempts - 1
    request_seed = attempt_seed if supports_generation_seed(run.provider) else None
    attempt_repair: JsonDocument | None = None
    if plan.repair_document is not None:
        attempt_repair = copy.deepcopy(plan.repair_document)
        if plan.repair_strategy == SENTENCE_BOUNDARY_SEGMENTATION:
            segments = attempt_repair.get("segments")
            if not isinstance(segments, list):
                raise BulkGenerationError("Sentence repair segments are malformed")
            attempt_repair["planned_segment_seeds"] = [
                attempt_seed + index for index in range(len(segments))
            ]
    partial = plan.destination.with_suffix(".partial.wav")
    if partial.exists():
        _archive_interrupted_artifact(run.output_directory, partial)
    _write_active(
        run.state_path,
        run.state,
        plan.item,
        provider=run.provider,
        model=run.model,
        generation_profile=run.generation_profile,
        prompt_sha256=plan.prompt_sha256,
        prompt_applied=plan.instruction is not None,
        queue_annotations_sha256=plan.queue_annotations_sha256,
        synthesis_text_sha256=plan.synthesis_text_sha256,
        text_transform_id=run.text_transform_id,
        synthesis_provenance_sha256=run.provenance_sha256,
        synthesis_configuration=run.synthesis_configuration,
        synthesis_voice_character=plan.voice,
        synthesis_fallback=plan.synthesis_fallback,
        source_reference_binding=plan.source_reference_binding,
        failure_repair=attempt_repair,
        phase="generating",
        runtime_status=speech_runtime_label(run.backend),
        runtime_worker_pid=_runtime_worker_pid(run.backend),
        attempt=run_attempts,
        attempt_limit=plan.attempt_limit,
        total_attempts=attempts,
        provider_attempt=provider_attempts,
        attempts_by_provider=plan.attempts_by_provider,
        seed=attempt_seed,
        seed_applied=request_seed is not None,
        started_at=_now(),
        last_error=last_error,
        controls_unchanged=run.progress_callback is None,
    )
    _notify_progress(run)
    return _GenerationAttempt(
        attempts=attempts,
        provider_attempts=provider_attempts,
        attempts_by_provider=plan.attempts_by_provider,
        run_attempts=run_attempts,
        attempt_seed=attempt_seed,
        request_seed=request_seed,
        attempt_repair=attempt_repair,
        partial=partial,
        request=SynthesisRequest(
            voice=plan.voice,
            text=plan.synthesis_text,
            seed=request_seed,
            generation_profile=run.generation_profile,
            cancellation=run.cancellation,
            cache_policy=run.synthesis_cache_policy,
            instruction=plan.instruction,
            queue_id_sha256=hashlib.sha256(plan.queue_id.encode()).hexdigest(),
        ),
    )


def _synthesis_key(
    run: _GenerationExecutionContext, request: SynthesisRequest
) -> str | None:
    identity = getattr(run.backend, "synthesis_key", None)
    if not callable(identity):
        return None
    synthesis_key = identity(request)
    if synthesis_key is None:
        return None
    if not isinstance(synthesis_key, str) or not synthesis_key:
        raise BulkGenerationProvenanceError("Invalid synthesis identity")
    return synthesis_key


def _final_audio_key(
    run: _GenerationExecutionContext,
    request: SynthesisRequest,
    repair: JsonDocument | None = None,
) -> str | None:
    synthesis_key = _synthesis_key(run, request)
    if synthesis_key is None:
        return None
    return _canonical_sha256(
        {
            "final_wav_version": 1,
            "synthesis_key": synthesis_key,
            "text_transform": run.text_transform_id,
            "repair": repair,
        }
    )


def _saved_audio_result(
    run: _GenerationExecutionContext, request: SynthesisRequest, source: Path
) -> SynthesisResult:
    quality, samples = inspect_generated_wav_with_samples(source)
    return SynthesisResult(
        pcm=pcm16_to_float32(samples),
        sample_rate=quality.sample_rate,
        completion=SynthesisCompletion.COMPLETE,
        limits=SynthesisLimits(None, None),
        timing=SynthesisTiming(0.0, 0.0),
        diagnostics=SynthesisDiagnostics(
            backend=run.provider,
            cache_source="shared-wav",
            generation_profile=request.generation_profile,
            seed=request.seed,
            chunk_count=1,
            sample_count=quality.sample_count,
        ),
    )


def _prefetch_next_generation(
    run: _GenerationExecutionContext,
    item_index: int,
    prefetched_render: PrefetchedRender | None,
    current: SynthesisRequest,
) -> PrefetchedRender | None:
    if prefetched_render is not None or item_index + 1 >= len(run.candidates):
        return prefetched_render
    try:
        prepared_next = _next_generation_request(run, run.candidates[item_index + 1])
    except Exception:
        return None
    if prepared_next is None or (
        current.cache_policy is SynthesisCachePolicy.USE and prepared_next == current
    ):
        # The next item can read this WAV after validation and publication.
        return None

    # ponytail: one speculative render may finish after the current WAV fails
    # validation; add per-request cancellation only if waste is measured.
    def collect_prefetched(
        request: SynthesisRequest = prepared_next,
    ) -> SynthesisResult:
        key = _final_audio_key(run, request)
        if key is not None and run.synthesis_cache_policy is SynthesisCachePolicy.USE:
            saved = run.audio_store.get(key)
            if saved is not None:
                return _saved_audio_result(run, request, saved)
        return run.render(request).collect()

    return (
        run.candidates[item_index + 1].queue_id,
        prepared_next,
        run.render_prefetch.submit(collect_prefetched),
    )


def _speech_check_text(text: str) -> str | None:
    expected = spoken_text_for_tts(text)
    return expected if len(normalize_speech_text(expected)) > 1 else None


def _prefetch_fish_batch(
    run: _GenerationExecutionContext,
    batch: _FishGenerationBatch,
    current_key: str | None,
) -> None:
    assert batch.prefetch is not None
    if batch.prefetch.priority_pending and batch.prefetch.priority_pending():
        return
    requests = []
    pending_keys = {current_key, *(key for _, _, key in batch.ready.values())}
    try:
        for item in batch.upcoming:
            request = _next_generation_request(run, item)
            if request is None or request.cancellation_requested():
                return
            if run.synthesis_cache_policy is SynthesisCachePolicy.USE:
                key = _final_audio_key(run, request)
                if key is not None:
                    # Preserve the scheduled group. Its ordinary pass will skip
                    # duplicates once the earlier recordings have been checked.
                    if key in pending_keys or run.audio_store.get(key) is not None:
                        return
                    pending_keys.add(key)
            requests.append(request)
    except Exception as error:
        record_diagnostic_event("generation", "fish-prefetch-skipped", error=str(error))
        return

    # Only the model runs off-thread. The owner retains the lease and performs
    # every cache lookup, content check, retry and publication in queue order.
    queue_sha256 = str(run.state["queue_sha256"])
    queue_ids = tuple(item.queue_id for item in batch.upcoming)
    lanes = tuple(requests)

    def render() -> _PrefetchedFishBatch:
        with measure_generation_phase("fish-prefetch-render"):
            results = (
                [run.render(lanes[0]).collect()]
                if batch.render_batch is None
                else batch.render(lanes)
            )
        return _PrefetchedFishBatch(
            queue_sha256, run.provenance_sha256, queue_ids, lanes, results
        )

    batch.prefetch.prepare_speech_check(batch.upcoming)
    batch.pending = run.render_prefetch.submit(copy_context().run, render)


def _render_fish_batch(
    run: _GenerationExecutionContext,
    item_index: int,
    request: SynthesisRequest,
    batch: _FishGenerationBatch,
    current_key: str | None,
) -> SynthesisResult | None:
    if batch.attempted:
        return None
    batch.attempted = True
    requests = [request]
    items = [run.candidates[item_index]]
    keys = [current_key]
    try:
        for candidate in run.candidates[item_index + 1 :]:
            following = _next_generation_request(run, candidate)
            if following is None:
                continue
            key = None
            if run.synthesis_cache_policy is SynthesisCachePolicy.USE:
                key = _final_audio_key(run, following)
                # Leave repeated occurrences in the queue. They can reuse only a
                # published take, and still need their own attempt if it fails.
                if key is not None and (
                    key in keys or run.audio_store.get(key) is not None
                ):
                    continue
            items.append(candidate)
            requests.append(following)
            keys.append(key)
        if request.cancellation_requested():
            raise BulkGenerationError("Generation cancelled by user")
        prefetched, batch.incoming = batch.incoming, None
        # A priority change, repair, cache hit or new binding can change the
        # lanes. Fish shares RNG state across them, so reuse only a full match.
        if (
            prefetched is not None
            and prefetched.queue_sha256 == run.state["queue_sha256"]
            and prefetched.provenance_sha256 == run.provenance_sha256
            and prefetched.queue_ids == tuple(item.queue_id for item in items)
            and prefetched.requests == tuple(requests)
        ):
            with measure_generation_phase("fish-prefetch-hit"):
                first, *rest = prefetched.results
        else:
            if len(items) == 1:
                return None
            if batch.prefetch is not None and run.transcribe_fish_batch is not None:
                batch.prefetch.prepare_speech_check(items)
            first, *rest = batch.render(requests)
    except TTSError as error:
        if request.cancellation_requested():
            raise
        record_diagnostic_event(
            "generation", "fish-batch-render-failed", error=str(error)
        )
        return None
    for item, following, result, key in zip(
        items[1:], requests[1:], rest, keys[1:], strict=True
    ):
        batch.ready[item.queue_id] = (following, result, key)
    return first


def _render_generation_attempt(
    run: _GenerationExecutionContext,
    plan: _PreparedGenerationItem,
    attempt: _GenerationAttempt,
    prefetched_render: PrefetchedRender | None,
    final_key: str | None,
    item_index: int,
    fish_batch: _FishGenerationBatch | None,
) -> tuple[Path | None, PrefetchedRender | None, str | None]:
    saved = None
    if final_key is not None and run.synthesis_cache_policy is SynthesisCachePolicy.USE:
        with measure_generation_phase("cached-wav-lookup"):
            saved = run.audio_store.get(final_key)
    if saved is not None:
        with measure_generation_phase("saved-wav-reuse"):
            attempt.rendered = _saved_audio_result(run, attempt.request, saved)
            if prefetched_render is not None and prefetched_render[0] == plan.queue_id:
                prefetched_render[2].result()
                prefetched_render = None
    else:
        # Prefetch can overlap publication; this measures caller wait, not GPU compute.
        with measure_generation_phase("render-wait"):
            if prefetched_render is not None and prefetched_render[0] == plan.queue_id:
                prefetched_request, future = prefetched_render[1:]
                prefetched_render = None
                if prefetched_request != attempt.request:
                    raise BulkGenerationError(
                        "OpenMOSS prefetched request identity changed"
                    )
                attempt.rendered = future.result()
            elif plan.anecdote_parts:
                attempt.rendered = _render_anecdote(run, plan, attempt.request)
            elif plan.repair_strategy == SENTENCE_BOUNDARY_SEGMENTATION:
                attempt.rendered = render_sentence_segments(
                    run.render,
                    attempt.request,
                    safe_sentence_segments(plan.synthesis_text),
                    pause_ms=run.repair_policy.segment_pause_ms,
                )
            else:
                if fish_batch is not None and attempt.run_attempts == 1:
                    attempt.rendered = _render_fish_batch(
                        run, item_index, attempt.request, fish_batch, final_key
                    )
                if attempt.rendered is None:
                    attempt.rendered = run.render(attempt.request).collect()
                elif run.synthesis_cache_policy is not SynthesisCachePolicy.USE:
                    final_key = None
    return saved, prefetched_render, final_key


def _render_anecdote(
    run: _GenerationExecutionContext,
    plan: _PreparedGenerationItem,
    request: SynthesisRequest,
) -> SynthesisResult:
    results: list[SynthesisResult] = []
    clips: list[NDArray[np.float32]] = []
    for voice, text in plan.anecdote_parts:
        if request.cancellation_requested():
            raise BulkGenerationError("Generation cancelled by user")
        part = replace(request, voice=voice, text=text)
        rendered = run.render(part).collect()
        if rendered.completion is not SynthesisCompletion.COMPLETE:
            return rendered
        _validate_render_result(rendered, part, run.provider)
        if results and rendered.sample_rate != results[0].sample_rate:
            raise BulkGenerationError("Anecdote voices returned different sample rates")
        pcm = _generated_mono_pcm(rendered.pcm)
        if not np.any(np.abs(pcm) >= 0.001):
            raise BulkGenerationError(
                "Anecdote voice returned an effectively silent fragment"
            )
        results.append(rendered)
        clips.append(pcm)
    first = results[0]
    pcm = np.concatenate(clips)
    cache_sources = {result.diagnostics.cache_source for result in results}
    return replace(
        first,
        pcm=pcm,
        limits=SynthesisLimits(None, None),
        timing=replace(first.timing, total_ms=sum(r.timing.total_ms for r in results)),
        diagnostics=replace(
            first.diagnostics,
            cache_source=first.diagnostics.cache_source
            if len(cache_sources) == 1
            else "mixed",
            chunk_count=sum(r.diagnostics.chunk_count for r in results),
            sample_count=len(pcm),
        ),
    )


def _validate_generation_wav(
    run: _GenerationExecutionContext,
    plan: _PreparedGenerationItem,
    attempt: _GenerationAttempt,
    saved: Path | None,
    *,
    final_key: str | None,
    fish_batch: _FishGenerationBatch | None,
) -> tuple[AudioQuality, SpeechQuality, str]:
    assert attempt.rendered is not None
    with measure_generation_phase("wav-quality"):
        output_pcm = _generated_mono_pcm(attempt.rendered.pcm)
        if plan.repair_strategy == EDGE_SILENCE_TRIM:
            trimmed = trim_excess_edge_silence(
                output_pcm,
                attempt.rendered.sample_rate,
                trigger_seconds=NOTABLE_SILENCE_SPAN_SECONDS,
            )
            output_pcm = trimmed.pcm
            attempt.attempt_repair = {
                **(attempt.attempt_repair or {}),
                "leading_trimmed_samples": trimmed.leading_trimmed_samples,
                "trailing_trimmed_samples": trimmed.trailing_trimmed_samples,
            }
        if saved is None:
            write_pcm16_wav(attempt.partial, output_pcm, attempt.rendered.sample_rate)
        else:
            link_shared_audio(saved, attempt.partial)
        payload = read_regular_bytes(attempt.partial)
        quality, samples = inspect_generated_wav_with_samples(io.BytesIO(payload))
        speech_quality = inspect_generated_speech_samples(
            samples,
            sample_rate=quality.sample_rate,
            duration_seconds=quality.sample_count / quality.sample_rate,
            text=plan.synthesis_text,
        )
        file_sha256 = hashlib.sha256(payload).hexdigest()
    # A seek or the last line of a job can go straight to scalar synthesis.
    # The speech check follows the recording, regardless of how it was rendered.
    if run.transcribe_fish_batch is not None:
        expected = _speech_check_text(plan.item.text)
        # Start only after WAV validation, when a transcript or other lanes
        # can use the owner thread. A retry must not start a second prefetch.
        if (
            fish_batch is not None
            and fish_batch.upcoming
            and (
                fish_batch.ready
                or (fish_batch.render_batch is None and expected is not None)
            )
        ):
            _prefetch_fish_batch(run, fish_batch, final_key)
            fish_batch.upcoming = ()
        if expected is not None:
            with measure_generation_phase("speech-content"):
                observed = run.transcribe_fish_batch(payload)
            if observed is not None and is_unrelated_speech_transcript(
                expected, observed
            ):
                raise SpeechContentMismatch(observed, expected)
    return quality, speech_quality, file_sha256


def _render_and_publish_generation_attempt(
    run: _GenerationExecutionContext,
    item_index: int,
    plan: _PreparedGenerationItem,
    attempt: _GenerationAttempt,
    prefetched_render: PrefetchedRender | None,
    pipeline_enabled: bool,
    fish_batch: _FishGenerationBatch | None,
) -> PrefetchedRender | None:
    staged = (
        fish_batch.ready.pop(plan.queue_id, None) if fish_batch is not None else None
    )
    if staged is not None and staged[0] == attempt.request:
        # A validated recording is reusable even though Fish's batch RNG makes
        # the raw samples unsuitable for the backend's scalar synthesis cache.
        _, attempt.rendered, final_key = staged
        saved = None
    else:
        # A retry's synthesis key uses the same worker lock as the next batch.
        # Measure that wait before the key lookup can absorb it.
        if fish_batch is not None:
            fish_batch.finish_prefetch()
        # The scalar key cannot represent a line composed from multiple voices.
        final_key = (
            None
            if plan.anecdote_parts
            else _final_audio_key(run, attempt.request, plan.repair_document)
        )
        saved, prefetched_render, final_key = _render_generation_attempt(
            run, plan, attempt, prefetched_render, final_key, item_index, fish_batch
        )
    rendered = attempt.rendered
    assert rendered is not None
    worker_pid = _runtime_worker_pid(run.backend)
    record_diagnostic_event(
        "generation",
        "generation-render-result",
        line_id=plan.item.line_id,
        process_id=os.getpid(),
        worker_pid=worker_pid,
        provider=rendered.diagnostics.backend,
        cache_source=rendered.diagnostics.cache_source,
        completion=rendered.completion.value,
        synthesis_ms=rendered.timing.total_ms,
        first_chunk_ms=rendered.timing.first_chunk_ms,
        seed=rendered.diagnostics.seed,
        sample_count=rendered.diagnostics.sample_count,
        chunk_count=rendered.diagnostics.chunk_count,
    )
    active = run.state.get("active")
    if _is_json_document(active):
        active["runtime_status"] = speech_runtime_label(run.backend)
        active["runtime_worker_pid"] = worker_pid
    _validate_render_result(rendered, attempt.request, run.provider)
    if run.workspace_output_identity is not None:
        _assert_workspace_output_identity(
            run.output_argument, run.workspace_output_identity
        )
    run.lease.assert_owned()
    _write_active_phase(
        run.state_path,
        run.state,
        "validating",
        controls_unchanged=run.progress_callback is None,
    )
    _notify_progress(run)
    if pipeline_enabled:
        prefetched_render = _prefetch_next_generation(
            run, item_index, prefetched_render, attempt.request
        )
    quality, speech_quality, file_sha256 = _validate_generation_wav(
        run,
        plan,
        attempt,
        saved,
        final_key=final_key,
        fish_batch=fish_batch,
    )
    _write_active_phase(
        run.state_path,
        run.state,
        "publishing",
        controls_unchanged=run.progress_callback is None,
    )
    _notify_progress(run)
    if run.workspace_output_identity is not None:
        _assert_workspace_output_identity(
            run.output_argument, run.workspace_output_identity
        )
    if attempt.request.cancellation_requested():
        raise BulkGenerationError("Generation cancelled by user")
    run.lease.assert_owned()
    run.snapshot.assert_current()
    with measure_generation_phase("wav-store"):
        stored = run.audio_store.put(
            final_key or "wav-" + file_sha256,
            attempt.partial,
            expected_sha256=file_sha256,
        )
        link_shared_audio(stored, plan.destination, file_sha256)
        attempt.partial.unlink()
    _store_successful_generation_attempt(
        run,
        plan,
        attempts=attempt.attempts,
        attempts_by_provider=attempt.attempts_by_provider,
        attempt_seed=attempt.attempt_seed,
        request_seed=attempt.request_seed,
        attempt_repair=attempt.attempt_repair,
        file_sha256=file_sha256,
        quality=quality,
        speech_quality=speech_quality,
    )
    record_diagnostic_event(
        "generation",
        "generation-published",
        line_id=plan.item.line_id,
        process_id=os.getpid(),
        source_sha256=file_sha256,
        sample_count=quality.sample_count,
        sample_rate=quality.sample_rate,
    )
    return prefetched_render


@measure_generation_phase("progress-observer")
def _notify_progress(
    run: _GenerationExecutionContext, *, changed_items: tuple[str, ...] = ()
) -> None:
    if run.progress_callback is not None:
        run.progress_callback(run.state)
    observer = run.progress_observer
    if isinstance(observer, SessionProgressObserver) and not observer.track_items:
        observer(
            GenerationProgressEvent(
                run.snapshot.sha256, copy.deepcopy(run.state.get("active"))
            )
        )
    elif observer is not None:
        observer(
            _generation_progress_event(
                run.state,
                run.items,
                None if run.progress_callback is not None else changed_items,
            )
        )


def _execute_generation_item(
    run: _GenerationExecutionContext,
    item_index: int,
    plan: _PreparedGenerationItem,
    prefetched_render: PrefetchedRender | None,
    pipeline_enabled: bool,
    fish_batch: _FishGenerationBatch | None,
) -> _GenerationItemExecutionResult:
    attempts = plan.attempts
    provider_attempts = plan.provider_attempts
    # Only the first attempt can yield. Its provider count and seed were
    # committed with the failure, so it also consumes one slot in this run.
    run_attempts = 1 if plan.resuming_fish_retry and run.retries else 0
    last_error = plan.last_error
    captured_silence_failure: _CapturedSilenceFailure | None = None

    while run_attempts < plan.attempt_limit:
        attempt = _begin_generation_attempt(
            run,
            plan,
            attempts=attempts,
            provider_attempts=provider_attempts,
            run_attempts=run_attempts,
            last_error=last_error,
        )
        attempts = attempt.attempts
        provider_attempts = attempt.provider_attempts
        run_attempts = attempt.run_attempts
        try:
            prefetched_render = _render_and_publish_generation_attempt(
                run,
                item_index,
                plan,
                attempt,
                prefetched_render,
                pipeline_enabled,
                fish_batch,
            )
        except (
            BulkGenerationSourceChangedError,
            BulkGenerationProvenanceError,
            SharedAudioStoreError,
        ):
            attempt.partial.unlink(missing_ok=True)
            raise
        except Exception as error:
            if run.state.get("active") is None:
                raise
            try:
                run.lease.assert_owned()
                run.snapshot.assert_current()
            except BulkGenerationError:
                attempt.partial.unlink(missing_ok=True)
                raise
            retry = run_attempts < plan.attempt_limit and not isinstance(
                error, TTSInputError
            )
            defer_to = (
                fish_batch.retry_queue(item_index)
                if retry and fish_batch is not None and run_attempts == 1
                else None
            )
            failure = _store_failed_generation_attempt(
                run,
                plan,
                error=error,
                completion=(
                    attempt.rendered.completion
                    if attempt.rendered is not None
                    else None
                ),
                rendered=attempt.rendered,
                request=attempt.request,
                partial=attempt.partial,
                attempts=attempt.attempts,
                attempts_by_provider=attempt.attempts_by_provider,
                attempt_seed=attempt.attempt_seed,
                request_seed=attempt.request_seed,
                attempt_repair=attempt.attempt_repair,
                retry_now=retry and defer_to is None,
                defer_retry=defer_to is not None,
            )
            last_error = failure.last_error
            if failure.captured_silence_failure is not None:
                captured_silence_failure = failure.captured_silence_failure
            run.lease.assert_owned()
            _notify_progress(run, changed_items=(plan.queue_id,))
            if failure.cancelled:
                return _GenerationItemExecutionResult(
                    generated=False,
                    cancelled=True,
                    captured_silence_failure=captured_silence_failure,
                    prefetched_render=prefetched_render,
                )
            if not retry:
                break
            if defer_to is not None:
                defer_to.append(plan.queue_id)
                break
        else:
            run.lease.assert_owned()
            _notify_progress(run, changed_items=(plan.queue_id,))
            return _GenerationItemExecutionResult(
                generated=True,
                cancelled=False,
                captured_silence_failure=captured_silence_failure,
                prefetched_render=prefetched_render,
            )
    return _GenerationItemExecutionResult(
        generated=False,
        cancelled=False,
        captured_silence_failure=captured_silence_failure,
        prefetched_render=prefetched_render,
    )


def _speaker_recording(
    run: _GenerationExecutionContext, label: str, narrator: RecordedVoice
) -> tuple[Path, JsonDocument] | None:
    from vntts.speech.backends.moss.cpp_installation import moss_cpp_requested

    native = (run.provider == "moss-tts" and moss_cpp_requested(run.model)) or (
        run.provider == "fish-s2-pro"
        and not fish_supports_scene_instructions(run.model)
    )
    cue = announcement_cue(run.provider, label, native=native)
    request = SynthesisRequest(
        voice="Narrator",
        text=cue.text,
        instruction=cue.instruction,
        generation_profile=cue.generation_profile or run.generation_profile,
        seed=run.seed if supports_generation_seed(run.provider) else None,
        cancellation=run.cancellation,
    )
    if request.cancellation_requested():
        return None
    # Keep names separate from untrimmed dialogue and independent of the
    # chapter, cast and scene prompts. Some native engines have no cache key.
    provenance = _canonical_sha256(
        {
            "speaker_announcement": 1,
            "provider": run.provider,
            "model": run.model,
            "language": run.state.get("language"),
            "narrator": narrator,
            "text": request.text,
            "instruction": request.instruction,
            "profile": request.generation_profile,
            "seed": request.seed,
            "synthesis_key": _synthesis_key(run, request),
        }
    )
    saved = run.audio_store.get(provenance)
    if saved is None:
        rendered = run.render(request).collect()
        if (
            request.cancellation_requested()
            or rendered.completion is SynthesisCompletion.CANCELLED
        ):
            return None
        _validate_render_result(rendered, request, run.provider)
        pcm = announcement_pcm(generated_mono_pcm(rendered.pcm), rendered.sample_rate)
        with TemporaryDirectory(dir=run.output_directory) as directory:
            partial = Path(directory) / "name.wav"
            write_pcm16_wav(partial, pcm, rendered.sample_rate)
            quality = inspect_generated_wav(partial)
            saved = run.audio_store.put(provenance, partial)
    else:
        quality = inspect_generated_wav(saved)
    if request.cancellation_requested():
        return None
    digest = saved.stem
    identity = {
        "provider": run.provider,
        "model": run.model,
        "voice_character": "Narrator",
        "audio_sha256": digest,
        "synthesis_provenance_sha256": provenance,
    }
    return saved, {
        **identity,
        "line_id": label,
        "text_sha256": hashlib.sha256(label.encode()).hexdigest(),
        "speaker": "Narrator",
        "audio": f"announcement-{digest}.wav",
        "audio_format": PCM16_MONO_WAV_FORMAT,
        "sample_rate": quality.sample_rate,
        "sample_count": quality.sample_count,
        "updated_at": _now(),
        "vntts.recorded_voice": {"schema_version": 1, **narrator, **identity},
    }


def missing_speaker_announcements(
    candidates: Sequence[VoiceGenerationQueueItem],
    items: Mapping[str, JsonDocument],
    state: JsonDocument,
    mode: str,
) -> dict[str, str]:
    """Select one committed dialogue per missing name, including reused takes."""
    if mode == "off":
        return {}
    recordings = state.get("speaker_announcements", {})
    assert isinstance(recordings, dict)
    labels: dict[str, str] = {}
    for item in candidates:
        result = items.get(item.queue_id)
        if not result or result.get("status") not in {"approved", "generated"}:
            continue
        speaker = item.speaker or "Narrator"
        if mode == "narrator-fallback-roles" and not is_unattributed_speaker(speaker):
            fallback = result.get("synthesis_fallback")
            if not isinstance(fallback, dict):
                continue
            speaker = str(fallback["source_voice_character"])
        label = announcement_label(speaker)
        if (
            label not in recordings
            and label not in labels
            and spoken_text_for_tts(item.text)
        ):
            labels[label] = item.queue_id
    return labels


def _prepare_speaker_announcements(run: _GenerationExecutionContext, mode: str) -> None:
    """Render optional names after the dialogue lanes have released the worker."""
    narrator = run.recorded_voices.get("narrator")
    if narrator is None:
        return
    labels = missing_speaker_announcements(run.candidates, run.items, run.state, mode)
    for label in labels:
        try:
            recording = _speaker_recording(run, label, narrator)
        except Exception as error:
            # A failed optional name must never turn approved dialogue into
            # a failed take. Reading can announce missing names live.
            record_diagnostic_event(
                "generation", "speaker-announcement-failed", error=str(error)
            )
            continue
        if recording is None:
            break
        saved, entry = recording
        run.lease.assert_owned()
        run.snapshot.assert_current()
        if run.workspace_output_identity is not None:
            _assert_workspace_output_identity(
                run.output_argument, run.workspace_output_identity
            )
        link_shared_audio(saved, run.output_directory / str(entry["audio"]), saved.stem)
        recordings = run.state.setdefault("speaker_announcements", {})
        assert isinstance(recordings, dict)
        recordings[label] = entry
        write_generation_state(
            run.state_path, run.state, changed_items=(), controls_unchanged=True
        )


def _prepare_fish_batch(
    run: _GenerationExecutionContext,
    batch_render: bool,
    prefetch: FishBatchPrefetch | None,
    upcoming: Sequence[VoiceGenerationQueueItem],
) -> _FishGenerationBatch | None:
    if (
        run.provider != "fish-s2-pro"
        or is_fish_drama(run.model)
        or not run.repair_policy.is_empty
        or run.regenerate_existing
        or run.progress_callback is not None
    ):
        return None
    if batch_render and 1 < len(run.candidates) <= FISH_MAX_BATCH_SIZE:
        render_batch = getattr(run.backend, "render_batch", None)
        if callable(render_batch):
            batch = _FishGenerationBatch(render_batch, {}, prefetch, upcoming)
            if prefetch is not None:
                batch.incoming, prefetch.ready = prefetch.ready, None
            return batch
    if (
        batch_render
        or len(run.candidates) != 1
        or prefetch is None
        or run.transcribe_fish_batch is None
    ):
        return None
    # Take the scheduled result even on a cache hit, but leave it in the
    # session if Reading jumped to a different line. No batch API is needed.
    incoming = prefetch.ready
    if incoming is not None:
        if incoming.queue_ids != (run.candidates[0].queue_id,):
            return None
        prefetch.ready = None
    if incoming is None and not upcoming:
        return None
    return _FishGenerationBatch(None, {}, prefetch, upcoming, incoming)


def _execute_generation_candidates(
    run: _GenerationExecutionContext,
    *,
    speaker_announcement_mode: str,
    batch_render: bool,
    fish_prefetch: FishBatchPrefetch | None,
    upcoming: Sequence[VoiceGenerationQueueItem],
) -> _GenerationExecutionResult:
    candidates = run.candidates
    generated = 0
    skipped_existing = 0
    cancelled = False
    captured_silence_failure: _CapturedSilenceFailure | None = None
    prefetched_render: PrefetchedRender | None = None
    pipeline_enabled = (
        run.provider == "moss-tts"
        and run.repair_policy.is_empty
        and run.text_transform is None
        and not run.regenerate_existing
    )
    fish_batch = _prepare_fish_batch(run, batch_render, fish_prefetch, upcoming)

    for item_index, item in enumerate(candidates):
        plan = _prepare_generation_item(run, item)
        if plan is None:
            skipped_existing += 1
            continue
        if (
            (fish_batch is None or fish_batch.render_batch is None)
            and fish_prefetch is not None
            and run.transcribe_fish_batch is not None
        ):
            fish_prefetch.prepare_speech_check((item,), cancellation=run.cancellation)
        item_result = _execute_generation_item(
            run, item_index, plan, prefetched_render, pipeline_enabled, fish_batch
        )
        prefetched_render = item_result.prefetched_render
        generated += int(item_result.generated)
        if item_result.captured_silence_failure is not None:
            captured_silence_failure = item_result.captured_silence_failure
        if item_result.cancelled:
            cancelled = True
            break

    if fish_batch is not None:
        fish_batch.finish_prefetch()
    if not cancelled and speaker_announcement_mode != "off":
        _prepare_speaker_announcements(run, speaker_announcement_mode)
    return _GenerationExecutionResult(
        generated=generated,
        skipped_existing=skipped_existing,
        cancelled=cancelled,
        captured_silence_failure=captured_silence_failure,
    )


def _finalize_generation_run(
    *,
    queue_path: Path,
    queue_sha256: str,
    workspace_output_identity: object,
    output_argument: Path,
    lease: GenerationLease,
    batch: GenerationBatch,
    state_path: Path,
    evidence_directory: Path | None,
    provenance_sha256: str,
    execution: _GenerationExecutionResult,
    skipped_actions: int,
    skipped_characters: int,
    skipped_items: int,
) -> BulkGenerationResult:
    if workspace_output_identity is not None:
        _assert_workspace_output_identity(output_argument, workspace_output_identity)
    lease.assert_owned()
    captured = execution.captured_silence_failure
    if captured is not None:
        if evidence_directory is None:
            raise BulkGenerationError("Silence-failure evidence directory is missing")
        try:
            publish_silence_failure_evidence(
                evidence_directory,
                captured["wav_payload"],
                {
                    "queue": str(queue_path),
                    "queue_sha256": queue_sha256,
                    "state": str(state_path),
                    "state_sha256": sha256_file(state_path),
                    "queue_id": captured["queue_id"],
                    "line_id": captured["line_id"],
                    "text": captured["text"],
                    "text_sha256": captured["text_sha256"],
                    "state_item": captured["state_item"],
                    "state_item_sha256": _canonical_sha256(captured["state_item"]),
                    "synthesis_controls_sha256": provenance_sha256,
                },
            )
        except (SilenceFailureEvidenceError, OSError) as error:
            raise BulkGenerationError(str(error)) from error
    failed = batch.unselected_failures + sum(
        generation_item_status(value) == "failed"
        for value in _state_items(batch.state).values()
    )
    return BulkGenerationResult(
        generated=execution.generated,
        failed=failed,
        skipped_existing=execution.skipped_existing,
        skipped_actions=skipped_actions,
        skipped_characters=skipped_characters,
        skipped_items=skipped_items,
        cancelled=execution.cancelled,
        state=state_path,
    )


def _validated_generation_backend(
    backend: object,
    provider: str,
    model: str,
    retries: int,
    repair_policy: FailureRepairPolicy,
) -> GenerationRenderer:
    render = getattr(backend, "render", None)
    if not _is_generation_renderer(render):
        raise BulkGenerationError(
            "Generation backend must implement render(SynthesisRequest)"
        )
    backend_name = _required_text(
        getattr(backend, "name", provider), "Backend identity"
    )
    if repair_policy.offline_fallback_queue_ids and retries != 0:
        raise BulkGenerationError(
            "Offline fallback is a single backend-owned unseeded attempt; set retries to 0"
        )
    if not supports_generation_seed(provider) and retries != 0:
        raise BulkGenerationError(
            "Pocket TTS generation is unseeded and permits exactly one attempt; "
            "set retries to 0"
        )
    if repair_policy.inline_pause_queue_ids and (
        retries != 0 or provider != "moss-tts"
    ):
        raise BulkGenerationError(
            "Inline pause comparison requires moss-tts and exactly one attempt; "
            "set retries to 0"
        )
    if backend_name != provider:
        raise BulkGenerationError(
            f"Configured provider {provider!r} does not match backend {backend_name!r}"
        )
    backend_model = getattr(backend, "model_identity", None) or getattr(
        backend, "model_name", None
    )
    if backend_model is None:
        backend_model = backend_name
    if str(backend_model) != model:
        raise BulkGenerationError(
            f"Configured model {model!r} does not match backend model {backend_model!r}"
        )
    return render


def _prepare_generation_configuration(
    backend: object,
    *,
    provider: object,
    model: object,
    generation_profile: object,
    limit: object,
    retries: object,
    seed: object,
    synthesis_cache_policy: object,
    missing_voice_policy: object,
    synthesis_character_overrides: object,
    narrator_character: str | None,
    audio_event_spoken_projection_queue_ids: Sequence[object] | None,
    failure_repair_policy: object,
    text_transform: object,
    text_transform_id: object,
) -> _GenerationConfiguration:
    limit = _nonnegative_optional_int(limit, "Generation limit")
    retries = _nonnegative_optional_int(retries, "Retry count")
    if retries is None:
        raise BulkGenerationError("Retry count must be nonnegative")
    seed = _generation_integer(seed, "Base seed")
    provider = _generation_text(provider, "Provider")
    model = _generation_text(model, "Model")
    generation_profile = _generation_text(generation_profile, "Generation profile")
    try:
        synthesis_cache_policy = SynthesisCachePolicy(synthesis_cache_policy)
    except ValueError as error:
        raise BulkGenerationError(
            f"Unknown synthesis cache policy {synthesis_cache_policy!r}"
        ) from error
    policy, character_overrides = _generation_voice_overrides(
        missing_voice_policy,
        synthesis_character_overrides,
        narrator_character=narrator_character,
    )
    projection_queue_ids = tuple(
        sorted(
            {
                _generation_text(value, "Audio-event spoken projection queue ID")
                for value in (audio_event_spoken_projection_queue_ids or ())
            }
        )
    )
    try:
        repair_policy = (
            failure_repair_policy
            if isinstance(failure_repair_policy, FailureRepairPolicy)
            else FailureRepairPolicy.from_document(failure_repair_policy)
        )
    except FailureRepairPolicyError as error:
        raise BulkGenerationError(str(error)) from error
    if text_transform is not None and not _is_text_transform(text_transform):
        raise BulkGenerationError("Text transform must be callable")
    if text_transform is not None:
        text_transform_id = _generation_text(
            text_transform_id, "Text transform identity"
        )
    elif text_transform_id is not None:
        raise BulkGenerationError("Text transform identity requires a text transform")
    elif provider == "fish-s2-pro":
        text_transform, text_transform_id = generation_text_transform(
            provider, project_events=bool(projection_queue_ids)
        )
    render = _validated_generation_backend(
        backend, provider, model, retries, repair_policy
    )
    return _GenerationConfiguration(
        limit,
        retries,
        seed,
        provider,
        model,
        generation_profile,
        synthesis_cache_policy,
        policy,
        character_overrides,
        projection_queue_ids,
        repair_policy,
        text_transform,
        text_transform_id,
        render,
    )


def _selected_generation_queue_ids(
    known: frozenset[str], include_queue_ids: Sequence[object] | None
) -> set[str] | None:
    if include_queue_ids is None:
        return None
    selected = {
        _generation_text(value, "Selected queue ID") for value in include_queue_ids
    }
    unknown = selected - known
    if unknown:
        raise BulkGenerationError(
            "Selected queue IDs are absent from the bound queue: "
            + ", ".join(sorted(unknown))
        )
    return selected


def _validate_audio_event_projection(
    index: GenerationQueueIndex,
    selected_queue_ids: set[str] | None,
    configuration: _GenerationConfiguration,
) -> None:
    projection_queue_ids = configuration.projection_queue_ids
    if not projection_queue_ids:
        return
    if (
        selected_queue_ids != set(projection_queue_ids)
        or not configuration.repair_policy.is_empty
        or (configuration.text_transform, configuration.text_transform_id)
        != generation_text_transform(configuration.provider, project_events=True)
    ):
        raise BulkGenerationError(
            "Audio-event spoken projection requires its exact queue-ID scope "
            "and canonical text transform"
        )
    for queue_id in projection_queue_ids:
        item = index.by_id[queue_id]
        if item.action != "generate":
            raise BulkGenerationError(
                f"Audio-event projection item is not generated: {queue_id!r}"
            )
        plan = audio_event_plan_for_record(item)
        if plan is None or plan.get("spoken_text") != audio_event_spoken_projection(
            item.text
        ):
            raise BulkGenerationError(
                f"Audio-event projection plan changed for {queue_id!r}"
            )


def _silence_failure_evidence_directory(
    value: object,
    output_directory: Path,
    selected_queue_ids: set[str] | None,
    retries: int,
) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, (str, Path)):
        raise BulkGenerationError("Silence-failure evidence requires a directory name")
    directory = Path(value).expanduser()
    if not directory.name or directory.name in {".", ".."}:
        raise BulkGenerationError("Silence-failure evidence requires a directory name")
    directory = no_replace_destination(directory)
    if directory.is_relative_to(output_directory):
        raise BulkGenerationError(
            "Silence-failure evidence must stay outside generated output"
        )
    if selected_queue_ids is None or len(selected_queue_ids) != 1 or retries != 0:
        raise BulkGenerationError(
            "Silence-failure evidence requires one exact queue ID and retries=0"
        )
    if directory.exists() or directory.is_symlink():
        raise BulkGenerationError(
            f"Silence-failure evidence destination already exists: {directory}"
        )
    return directory


def _prepare_generation_inputs(
    queue_path: str | Path | GenerationQueueSnapshot,
    output_directory: str | Path,
    *,
    workspace_output_identity: object,
    queue_voice_overrides: object,
    include_queue_ids: Sequence[object] | None,
    include_characters: Sequence[str] | None,
    regenerate_existing: bool,
    silence_failure_evidence: object,
    configuration: _GenerationConfiguration,
) -> _GenerationInputs:
    output_argument = Path(output_directory).expanduser()
    if workspace_output_identity is not None:
        _assert_workspace_output_identity(output_argument, workspace_output_identity)
    output_directory = output_argument.resolve()
    if isinstance(queue_path, GenerationQueueSnapshot):
        snapshot = queue_path
        snapshot.assert_current(verify_digest=True)
    else:
        snapshot = GenerationQueueSnapshot.capture(queue_path)
    index = snapshot.index
    queue_voice_overrides = _validated_queue_voice_overrides(
        queue_voice_overrides, index.ids
    )
    selected_queue_ids = _selected_generation_queue_ids(index.ids, include_queue_ids)
    if not configuration.repair_policy.is_empty and selected_queue_ids != set(
        configuration.repair_policy.queue_ids
    ):
        raise BulkGenerationError(
            "Failure repair requires an exact --queue-id selection matching its policy"
        )
    _validate_audio_event_projection(index, selected_queue_ids, configuration)
    evidence_directory = _silence_failure_evidence_directory(
        silence_failure_evidence,
        output_directory,
        selected_queue_ids,
        configuration.retries,
    )
    if (
        regenerate_existing
        and selected_queue_ids is None
        and include_characters is None
    ):
        raise BulkGenerationError(
            "Regenerating existing outcomes requires explicit queue IDs or characters"
        )
    return _GenerationInputs(
        snapshot,
        output_argument,
        output_directory,
        queue_voice_overrides,
        selected_queue_ids,
        evidence_directory,
    )


def run_bulk_generation(
    queue_path: str | Path | GenerationQueueSnapshot,
    output_directory: str | Path,
    backend: object,
    *,
    provider: object,
    model: object,
    generation_profile: object = "stable",
    limit: object = None,
    retries: object = 2,
    include_prefer_source: bool = False,
    include_characters: Sequence[str] | None = None,
    include_queue_ids: Sequence[object] | None = None,
    regenerate_existing: bool = False,
    item_filter: Callable[[VoiceGenerationQueueItem], bool] | None = None,
    seed: object = 0,
    cancellation: SynthesisCancellation = None,
    control_files: Mapping[str, str | Path | tuple[str | Path, str]] | None = None,
    voice_manifest: GenerationVoiceManifest | None = None,
    retained_references: RetainedVoiceReferences | None = None,
    text_transform: Callable[[str], str] | None = None,
    text_transform_id: object = None,
    process_checker: Callable[[object], bool] | None = None,
    workspace_output_identity: object = None,
    synthesis_character_overrides: object = None,
    queue_voice_overrides: object = None,
    missing_voice_policy: object = None,
    narrator_character: str | None = None,
    failure_repair_policy: object = None,
    silence_failure_evidence: object = None,
    audio_event_spoken_projection_queue_ids: Sequence[object] | None = None,
    synthesis_cache_policy: object = SynthesisCachePolicy.BYPASS,
    audio_store_directory: str | Path | None = None,
    approve_validated_audio: bool = False,
    speaker_announcement_mode: str = "off",
    progress_callback: Callable[[JsonDocument], None] | None = None,
    progress_observer: Callable[[GenerationProgressEvent], None] | None = None,
    batch_render: bool = False,
    transcribe_fish_batch: Callable[[bytes], str | None] | None = None,
    fish_prefetch: FishBatchPrefetch | None = None,
) -> BulkGenerationResult:
    """Render selected queue items with no device playback and resumable state."""
    configuration = _prepare_generation_configuration(
        backend,
        provider=provider,
        model=model,
        generation_profile=generation_profile,
        limit=limit,
        retries=retries,
        seed=seed,
        synthesis_cache_policy=synthesis_cache_policy,
        missing_voice_policy=missing_voice_policy,
        synthesis_character_overrides=synthesis_character_overrides,
        narrator_character=narrator_character,
        audio_event_spoken_projection_queue_ids=(
            audio_event_spoken_projection_queue_ids
        ),
        failure_repair_policy=failure_repair_policy,
        text_transform=text_transform,
        text_transform_id=text_transform_id,
    )
    limit = configuration.limit
    retries = configuration.retries
    seed = configuration.seed
    provider = configuration.provider
    model = configuration.model
    generation_profile = configuration.generation_profile
    synthesis_cache_policy = configuration.synthesis_cache_policy
    policy = configuration.policy
    character_overrides = configuration.character_overrides
    projection_queue_ids = configuration.projection_queue_ids
    repair_policy = configuration.repair_policy
    text_transform = configuration.text_transform
    text_transform_id = configuration.text_transform_id
    render = configuration.render

    inputs = _prepare_generation_inputs(
        queue_path,
        output_directory,
        workspace_output_identity=workspace_output_identity,
        queue_voice_overrides=queue_voice_overrides,
        include_queue_ids=include_queue_ids,
        include_characters=include_characters,
        regenerate_existing=regenerate_existing,
        silence_failure_evidence=silence_failure_evidence,
        configuration=configuration,
    )
    output_argument = inputs.output_argument
    output_directory = inputs.output_directory
    queue_voice_overrides = inputs.queue_voice_overrides
    selected_queue_ids = inputs.selected_queue_ids
    evidence_directory = inputs.evidence_directory
    controls, payload = _snapshot_control_files(
        control_files or {},
        capture_manifest=voice_manifest is None,
        retained_references=retained_references,
    )
    manifest = generation_voice_manifest(
        controls,
        voice_manifest if voice_manifest is not None else payload,
        require_fallback=bool(character_overrides),
    )
    recorded_voices = snapshot_recorded_voices(
        controls,
        manifest,
        narrator_character=narrator_character,
        backend=provider,
        model_name=model,
    )
    _assert_missing_voice_overrides_match_manifest(
        manifest, character_overrides, narrator_character, provider, model
    )
    control_records = [_stored_control(value) for value in controls]
    synthesis_configuration = {
        "missing_voice_policy": policy.to_document(),
        "synthesis_character_overrides": dict(sorted(character_overrides.items())),
        "failure_repair_policy": repair_policy.to_document(),
    }
    if projection_queue_ids:
        synthesis_configuration["audio_event_spoken_projection_queue_ids"] = list(
            projection_queue_ids
        )
    if queue_voice_overrides:
        synthesis_configuration["queue_voice_overrides_sha256"] = (
            queue_voice_overrides_sha256(queue_voice_overrides)
        )
    provenance_sha256 = _canonical_sha256(
        {
            "provider": provider,
            "model": model,
            "generation_profile": generation_profile,
            "text_transform": text_transform_id,
            **synthesis_configuration,
            "controls": [
                {"role": value["role"], "sha256": value["sha256"]} for value in controls
            ],
        }
    )
    state_path = generation_state_path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    return _run_generation_execution(
        output_directory=output_directory,
        snapshot=inputs.snapshot,
        process_checker=process_checker,
        workspace_output_identity=workspace_output_identity,
        output_argument=output_argument,
        state_path=state_path,
        audio_store=SharedAudioStore(
            audio_store_directory or output_directory.parent / "audio-store"
        ),
        repair_policy=repair_policy,
        selected_queue_ids=selected_queue_ids,
        provenance_sha256=provenance_sha256,
        control_records=control_records,
        include_prefer_source=include_prefer_source,
        include_characters=include_characters,
        item_filter=item_filter,
        limit=limit,
        regenerate_existing=regenerate_existing,
        queue_voice_overrides=queue_voice_overrides,
        character_overrides=character_overrides,
        policy=policy,
        narrator_character=narrator_character,
        synthesis_configuration=synthesis_configuration,
        text_transform=text_transform,
        text_transform_id=text_transform_id,
        provider=provider,
        model=model,
        generation_profile=generation_profile,
        backend=backend,
        render=render,
        seed=seed,
        retries=retries,
        cancellation=cancellation,
        synthesis_cache_policy=synthesis_cache_policy,
        recorded_voices=recorded_voices,
        evidence_directory=evidence_directory,
        approve_validated_audio=approve_validated_audio,
        speaker_announcement_mode=speaker_announcement_mode,
        progress_callback=progress_callback,
        progress_observer=progress_observer,
        batch_render=batch_render,
        transcribe_fish_batch=transcribe_fish_batch,
        fish_prefetch=fish_prefetch,
    )


def _run_generation_execution(
    *,
    output_directory: Path,
    snapshot: GenerationQueueSnapshot,
    process_checker: Callable[[object], bool] | None,
    workspace_output_identity: object,
    output_argument: Path,
    state_path: Path,
    audio_store: SharedAudioStore,
    repair_policy: FailureRepairPolicy,
    selected_queue_ids: set[str] | None,
    provenance_sha256: str,
    control_records: list[JsonDocument],
    include_prefer_source: bool,
    include_characters: Sequence[str] | None,
    item_filter: Callable[[VoiceGenerationQueueItem], bool] | None,
    limit: int | None,
    regenerate_existing: bool,
    queue_voice_overrides: dict[str, str],
    character_overrides: dict[str, str],
    policy: MissingVoicePolicy,
    narrator_character: str | None,
    synthesis_configuration: JsonDocument,
    text_transform: Callable[[str], str] | None,
    text_transform_id: str | None,
    provider: str,
    model: str,
    generation_profile: str,
    backend: object,
    render: GenerationRenderer,
    seed: int,
    retries: int,
    cancellation: SynthesisCancellation,
    synthesis_cache_policy: SynthesisCachePolicy,
    recorded_voices: dict[str, RecordedVoice],
    evidence_directory: Path | None,
    approve_validated_audio: bool,
    speaker_announcement_mode: str,
    progress_callback: Callable[[JsonDocument], None] | None,
    progress_observer: Callable[[GenerationProgressEvent], None] | None,
    batch_render: bool,
    transcribe_fish_batch: Callable[[bytes], str | None] | None,
    fish_prefetch: FishBatchPrefetch | None,
) -> BulkGenerationResult:
    queue = snapshot.queue
    queue_sha256 = snapshot.sha256
    with (
        measure_generation_run(
            selected=len(selected_queue_ids) if selected_queue_ids else 0
        ),
        _GenerationLease(
            output_directory,
            queue_sha256,
            process_checker=process_checker or process_is_alive,
        ) as lease,
        ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="generation-prefetch"
        ) as render_prefetch,
    ):
        _assert_generation_workspace_identity(
            workspace_output_identity, output_argument
        )
        lease.assert_owned()
        interrupted_job = lease.interrupted_process
        # No speech check means there is no work to overlap. Avoid even
        # selecting the next line or fetching its attempts in that case.
        if provider != "fish-s2-pro" or queue.metadata.get("language") != "en":
            transcribe_fish_batch = None
        next_ids = (
            fish_prefetch.next_queue_ids
            if fish_prefetch is not None and transcribe_fish_batch is not None
            else ()
        )
        if not batch_render and len(next_ids) > 1:
            next_ids = ()
        evidence_ids = None
        if (
            selected_queue_ids is not None
            and progress_callback is None
            and interrupted_job is None
        ):
            evidence_ids = frozenset(selected_queue_ids).union(next_ids)
        session_observer = (
            progress_observer
            if isinstance(progress_observer, SessionProgressObserver)
            else None
        )
        track_items = session_observer is None or session_observer.track_items
        batch = _load_or_create_state(
            state_path,
            output_directory,
            snapshot.index,
            queue_sha256,
            evidence_ids=evidence_ids,
            include_progress=progress_observer is not None and track_items,
            progress_cursor=session_observer.cursor
            if session_observer is not None
            else None,
        )
        state = batch.state
        _validate_failure_repair_selection(
            repair_policy, selected_queue_ids, state, snapshot.index, provider=provider
        )
        _record_generation_controls(
            state, state_path, provenance_sha256, control_records
        )
        _record_interrupted_generation_job(state, state_path, interrupted_job)
        _reconcile_interrupted_attempt(state_path, state, snapshot.index.ids)
        with measure_generation_phase("progress-observer"):
            if progress_callback is not None:
                progress_callback(state)
            if progress_observer is not None:
                if not track_items:
                    initial = GenerationProgressEvent(
                        queue_sha256, copy.deepcopy(state.get("active"))
                    )
                elif batch.initial_progress is None:
                    initial = _generation_progress_event(
                        state, _state_items(state), None
                    )
                else:
                    initial = GenerationProgressEvent(
                        queue_sha256,
                        None,
                        batch.initial_progress,
                        reset=batch.reset_progress,
                    )
                progress_observer(initial)
                if session_observer is not None:
                    session_observer.cursor = batch.progress_cursor
        state.setdefault("game", queue.metadata.get("game"))
        state.setdefault("language", queue.metadata.get("language"))
        candidates, skipped_actions, skipped_characters, skipped_items = (
            _select_generation_candidates(
                snapshot.index,
                state,
                include_prefer_source=include_prefer_source,
                include_characters=include_characters,
                selected_queue_ids=selected_queue_ids,
                item_filter=item_filter,
                limit=limit,
                regenerate_existing=regenerate_existing,
            )
        )
        upcoming: list[VoiceGenerationQueueItem] = []
        if next_ids:
            upcoming = [
                item
                for item in snapshot.index.ordered(next_ids)
                if item.action == "generate"
                and (item_filter is None or item_filter(item))
            ]
            if tuple(item.queue_id for item in upcoming) != next_ids:
                upcoming = []
        execution = _execute_generation_candidates(
            _GenerationExecutionContext(
                snapshot=snapshot,
                state_path=state_path,
                state=state,
                _items=_state_items(state),
                output_directory=output_directory,
                output_argument=output_argument,
                audio_store=audio_store,
                workspace_output_identity=workspace_output_identity,
                candidates=candidates,
                queue_voice_overrides=queue_voice_overrides,
                character_overrides=character_overrides,
                repair_policy=repair_policy,
                policy=policy,
                narrator_character=narrator_character,
                synthesis_configuration=synthesis_configuration,
                text_transform=text_transform,
                text_transform_id=text_transform_id,
                provider=provider,
                model=model,
                generation_profile=generation_profile,
                provenance_sha256=provenance_sha256,
                backend=backend,
                render=render,
                lease=lease,
                render_prefetch=render_prefetch,
                seed=seed,
                retries=retries,
                cancellation=cancellation,
                synthesis_cache_policy=synthesis_cache_policy,
                recorded_voices=recorded_voices,
                evidence_directory=evidence_directory,
                regenerate_existing=regenerate_existing,
                approve_validated_audio=approve_validated_audio,
                transcribe_fish_batch=transcribe_fish_batch,
                progress_callback=progress_callback,
                progress_observer=progress_observer,
            ),
            batch_render=batch_render,
            speaker_announcement_mode=speaker_announcement_mode,
            fish_prefetch=fish_prefetch,
            upcoming=upcoming,
        )
        return _finalize_generation_run(
            queue_path=queue.path,
            queue_sha256=queue_sha256,
            workspace_output_identity=workspace_output_identity,
            output_argument=output_argument,
            lease=lease,
            batch=batch,
            state_path=state_path,
            evidence_directory=evidence_directory,
            provenance_sha256=provenance_sha256,
            execution=execution,
            skipped_actions=skipped_actions,
            skipped_characters=skipped_characters,
            skipped_items=skipped_items,
        )


def _assert_generation_workspace_identity(
    identity: object, output_argument: Path
) -> None:
    if identity is not None:
        _assert_workspace_output_identity(output_argument, identity)


def _record_generation_controls(
    state: JsonDocument,
    state_path: Path,
    provenance_sha256: str,
    controls: list[JsonDocument],
) -> None:
    registry_value = state.get("synthesis_controls")
    if registry_value is None:
        registry: JsonDocument = {}
        state["synthesis_controls"] = registry
    elif _is_json_document(registry_value):
        registry = registry_value
    else:
        raise BulkGenerationProvenanceError(
            "Stored synthesis controls conflict with this run"
        )
    existing = registry.get(provenance_sha256)
    if existing is not None and existing != controls:
        # Relocated inputs retain their content identity and original evidence paths.
        if (
            not isinstance(existing, list)
            or any(not isinstance(control, dict) for control in existing)
            or [
                {key: value for key, value in control.items() if key != "path"}
                for control in existing
            ]
            != [
                {key: value for key, value in control.items() if key != "path"}
                for control in controls
            ]
        ):
            raise BulkGenerationProvenanceError(
                "Stored synthesis controls conflict with this run"
            )
    if existing is None:
        registry[provenance_sha256] = controls
        write_generation_state(state_path, state, changed_items=())


def _record_interrupted_generation_job(
    state: JsonDocument, state_path: Path, interrupted_job: JsonDocument | None
) -> None:
    if interrupted_job is None:
        return
    value = state.get("interrupted_processes")
    if value is None:
        processes: list[object] = []
        state["interrupted_processes"] = processes
    elif _is_object_list(value):
        processes = value
    else:
        raise BulkGenerationError("Interrupted processes are malformed")
    if not any(
        isinstance(item, dict)
        and item.get("lease_sha256") == interrupted_job["lease_sha256"]
        for item in processes
    ):
        processes.append(interrupted_job)
        write_generation_state(
            state_path, state, changed_items=(), controls_unchanged=True
        )


def validate_generation_output(state_path: str | Path) -> JsonDocument:
    """Validate committed state and its canonical workspace without an export."""
    state_path = generation_state_file(state_path)
    output_directory = state_path.parent
    workspace = output_directory.parent / "workspace.json"
    queue = output_directory.parent / "queue.jsonl"
    if workspace.exists() or workspace.is_symlink():
        if workspace.is_symlink() or not workspace.is_file():
            raise BulkGenerationError(
                "Workspace generation state requires a regular workspace ledger"
            )
        if queue.is_symlink() or not queue.is_file():
            raise BulkGenerationError(
                "Workspace generation state requires its canonical queue"
            )
        state = load_generation_state(state_path, queue, validate_files=False)
    else:
        state = load_generation_state(state_path, validate_files=False)
    validate_generation_publication(state_path, state)
    return state


def validate_generation_publication(state_path: Path, state: JsonDocument) -> None:
    """Check workspace authority and the manifest across all validated rows."""
    validate_authoring_publication_authority(state_path, state)
    approved_manifest_entries(state, state_path.parent, validate_files=False)


def validate_terminal_conflict_publication_authority(
    state_path: str | Path, state: JsonDocument
) -> None:
    """Bind marked state to one fully validated canonical workspace ledger."""
    marked = any(
        isinstance(result, dict) and "terminal_conflict_resolution" in result
        for result in _state_items(state).values()
    )
    if not marked:
        return
    state_path = generation_state_file(state_path)
    workspace_path = state_path.parent.parent / "workspace.json"
    if workspace_path.is_symlink() or not workspace_path.is_file():
        raise BulkGenerationError(
            "Terminal conflict state requires its canonical workspace ledger"
        )
    try:
        workbench = importlib.import_module("vntts.authoring.workbench")
        directory, workspace, _workspace_sha256 = workbench.load_workspace_authority(
            workspace_path.parent
        )
        canonical_state_path = (
            directory / "generated-audio" / "generation-state.sqlite3"
        ).resolve()
        if canonical_state_path != Path(state_path).resolve():
            raise BulkGenerationError(
                "Terminal conflict state is not the canonical workspace state"
            )
        current = load_generation_state(
            canonical_state_path,
            directory / "queue.jsonl",
        )
        if current != state:
            raise BulkGenerationError(
                "Terminal conflict state changed while publication was prepared"
            )
    except workbench.AuthoringWorkbenchError as error:
        raise BulkGenerationError(str(error)) from error
    try:
        validate_terminal_conflict_state_binding(
            state, workspace.get("terminal_conflict_merge")
        )
    except TerminalConflictRecordError as error:
        raise BulkGenerationError(str(error)) from error


def validate_authoring_publication_authority(
    state_path: str | Path, state: JsonDocument
) -> None:
    """Validate every reserved authoring provenance extension before projection."""
    validate_terminal_conflict_publication_authority(state_path, state)
    config_rebase = importlib.import_module("vntts.authoring.config_rebase")
    config_rebase.validate_config_rebase_publication_authority(state_path, state)


_validate_terminal_conflict_manifest_authority = (
    validate_authoring_publication_authority
)


_approved_manifest_entries = approved_manifest_entries


_assert_review_authorities = assert_review_authorities
_review_generation_cohort = review_generation_cohort


_GenerationLease = GenerationLease
_process_started_at = process_started_at


@dataclass(frozen=True)
class GenerationCancellationWitness:
    output: Path
    directory_identity: tuple[int, int]
    queue: Path
    queue_sha256: str
    lease: JsonDocument
    requested_at: str


def capture_generation_cancellation(
    output: Path, queue: Path, queue_sha256: str, process: subprocess.Popen[str]
) -> GenerationCancellationWitness | None:
    """Witness explicit Cancel only while this exact owned child is still live."""
    pid = getattr(process, "pid", None)
    if type(pid) is not int or pid <= 0 or process.poll() is not None:
        return None
    output = output.resolve()
    lease_path = output / ".generation-lease.json"
    if not lease_path.exists():
        return None
    lease = _load_json(lease_path, "generation lease")
    started = process_started_at(process.pid, timeout=0.5)
    if (
        lease.get("schema") != LEASE_SCHEMA
        or type(lease.get("schema_version")) is not int
        or lease.get("schema_version") != LEASE_VERSION
        or lease.get("pid") != process.pid
        or lease.get("hostname") != socket.gethostname()
        or lease.get("queue_sha256") != queue_sha256
        or not isinstance(lease.get("lease_id"), str)
        or re.fullmatch(r"[a-f0-9]{32}", str(lease["lease_id"])) is None
        or started is None
        or lease.get("process_started_at") != started
        or process.poll() is not None
    ):
        return None
    identity = output.stat()
    return GenerationCancellationWitness(
        output,
        (identity.st_dev, identity.st_ino),
        queue.resolve(),
        queue_sha256,
        lease,
        _now(),
    )


def reconcile_generation_cancellation(
    witness: GenerationCancellationWitness, process: subprocess.Popen[str]
) -> bool:
    """Reconcile a confirmed owned exit without taking authority from a new writer."""
    if process.pid != witness.lease["pid"] or process.poll() is None:
        raise BulkGenerationError("Cancelled generation child has not confirmed exit")
    if sys.platform != "win32" and process.returncode not in {
        -signal.SIGTERM,
        -signal.SIGKILL,
    }:
        return False
    identity = witness.output.stat()
    if (identity.st_dev, identity.st_ino) != witness.directory_identity:
        raise BulkGenerationError("Cancelled generation output identity changed")
    if not (witness.output / ".generation-lease.json").exists():
        return False
    with _GenerationLease(
        witness.output,
        witness.queue_sha256,
        process_checker=process_is_alive,
        expected_previous=witness.lease,
    ) as lease:
        identity = witness.output.stat()
        if (identity.st_dev, identity.st_ino) != witness.directory_identity:
            raise BulkGenerationError("Cancelled generation output identity changed")
        snapshot = GenerationQueueSnapshot.capture(
            witness.queue, expected_sha256=witness.queue_sha256
        )
        state_path = generation_state_path(witness.output)
        state = load_generation_state_from_snapshot(
            state_path, snapshot.index, snapshot.sha256
        )
        lease.assert_owned()
        snapshot.assert_current(verify_digest=True)
        active = state.get("active")
        if _is_json_document(active):
            if active.get("generation_owner_pid") != process.pid:
                raise BulkGenerationError("Cancelled generation active owner changed")
            queue_id = _generation_text(active.get("queue_id"), "Cancelled queue ID")
            existing = _state_items(state).get(queue_id, {})
            _archive_cancelled_attempt_audio(witness.output, active, queue_id, existing)
            _reconcile_interrupted_attempt(
                state_path,
                state,
                snapshot.index.ids,
                cancellation={
                    "owner_pid": process.pid,
                    "owner_started_at": witness.lease["process_started_at"],
                    "lease_id": witness.lease["lease_id"],
                    "queue_sha256": witness.queue_sha256,
                    "requested_at": witness.requested_at,
                    "returncode": process.returncode,
                },
            )
        lease.assert_owned()
        validate_generation_output(state_path)
    return True


def _archive_cancelled_attempt_audio(
    output: Path,
    active: JsonDocument,
    queue_id: str,
    existing: JsonDocument,
) -> None:
    if active.get("phase") != "retrying" and existing.get("status") not in {
        "approved",
        "live_fallback",
        "omitted",
    }:
        voice = _generation_text(
            active.get("synthesis_voice_character"), "Cancelled synthesis voice"
        )
        relative, previous = _generation_take_paths(voice, queue_id, existing)
        if existing.get("status") == "generated" and previous is None:
            return
        audio = _within(output, relative.parent, "Cancelled audio") / relative.name
        for artifact in (audio.with_suffix(".partial.wav"), audio):
            if artifact.exists() or artifact.is_symlink():
                _archive_interrupted_artifact(output, artifact)


def _load_or_create_state(
    state_path: Path,
    output_directory: Path,
    index: GenerationQueueIndex,
    queue_sha256: str,
    *,
    evidence_ids: frozenset[str] | None = None,
    include_progress: bool = False,
    progress_cursor: GenerationProgressCursor | None = None,
) -> GenerationBatch:
    queue = index.queue
    try:
        require_registered_output(output_directory)
        saved = state_path.is_file()
        batch = None
        if saved and evidence_ids is not None and len(evidence_ids) < len(queue.items):
            batch = read_generation_batch(
                state_path,
                selected_queue_ids=evidence_ids,
                allowed_queue_ids=index.ids,
                include_progress=include_progress,
                progress_cursor=progress_cursor,
            )
    except (OSError, ValueError) as error:
        raise BulkGenerationError(str(error)) from error
    if saved:
        state = load_generation_state_from_snapshot(
            state_path,
            index,
            queue_sha256,
            state_document=batch.state if batch is not None else None,
            validate_files=False,
        )
        validate_authoring_publication_authority(state_path, state)
        return batch if batch is not None else GenerationBatch(state)
    state = {
        "schema": STATE_SCHEMA,
        "schema_version": STATE_VERSION,
        "queue_sha256": queue_sha256,
        "game": queue.metadata.get("game"),
        "language": queue.metadata.get("language"),
        "items": {},
        "active": None,
        "synthesis_controls": {},
    }
    write_generation_state(state_path, state)
    return GenerationBatch(state)


def recover_unavailable_generation_audio(
    state_path: Path,
    index: GenerationQueueIndex,
    queue_sha256: str,
    *,
    check_cancelled: Callable[[], None],
) -> JsonDocument:
    """Audit the checked queue and return the committed state used to resume."""
    check_cancelled()
    output = state_path.parent
    with _GenerationLease(
        output, queue_sha256, process_checker=process_is_alive
    ) as lease:
        state = _load_or_create_state(state_path, output, index, queue_sha256).state
        items = _state_items(state)
        changed: list[str] = []
        for item in index.queue.items:
            check_cancelled()
            existing = items.get(item.queue_id)
            if existing is None or existing.get("status") not in {
                "generated",
                "approved",
            }:
                continue
            try:
                validate_success_item(item.queue_id, existing, output, item)
            except GeneratedAudioUnavailableError as error:
                failure = _failure_record(error, text=item.text)
                failure["kind"] = "generated_audio_unavailable"
                recovered = dict(existing)
                recovered.update(
                    status="failed", failure=failure, last_error=str(error)
                )
                recovered.pop("review_status", None)
                items[item.queue_id] = recovered
                changed.append(item.queue_id)
        check_cancelled()
        recordings = state.get("speaker_announcements", {})
        assert isinstance(recordings, dict)
        unavailable = [
            label
            for label, name in recordings.items()
            if not (output / name["audio"]).is_file()
        ]
        for label in unavailable:
            del recordings[label]
        _record_interrupted_generation_job(state, state_path, lease.interrupted_process)
        if changed or unavailable:
            lease.assert_owned()
            write_generation_state(
                state_path, state, changed_items=tuple(changed), controls_unchanged=True
            )
        return state


_validate_success_file = validate_success_file


def _refund_cancelled_attempt(
    active: JsonDocument,
    existing: JsonDocument,
    interrupted_result: JsonDocument,
) -> None:
    attempts = _nonnegative_int(active.get("total_attempts"), "Cancelled attempts")
    provider = _generation_text(active.get("provider"), "Cancelled provider")
    providers = _provider_attempts(active, attempts, default_provider=provider)
    if attempts < 1 or providers.get(provider, 0) < 1:
        raise BulkGenerationError("Cancelled generation attempt counts are unavailable")
    attempts -= 1
    providers[provider] -= 1
    previous_total = _nonnegative_int(existing.get("attempts", 0), "Previous attempts")
    previous_providers = _provider_attempts(
        existing, previous_total, default_provider=provider
    )
    if completed_generation_attempts(existing) > attempts or any(
        providers.get(name, 0) < count for name, count in previous_providers.items()
    ):
        raise BulkGenerationError(
            "Cancelled generation cannot refund a completed failure"
        )
    failure: JsonDocument = {
        "schema_version": 1,
        "kind": "cancelled",
        "completion": SynthesisCompletion.CANCELLED.value,
        "error_type": "CancelledGenerationProcess",
        "attempt_counted": False,
        "text_features": _text_failure_features(
            active["text"] if isinstance(active.get("text"), str) else ""
        ),
    }
    _retain_previous_failure(failure, existing)
    interrupted_result.update(
        attempts=attempts,
        attempts_by_provider=providers,
        last_error="Generation cancelled by user",
        failure=failure,
    )
    if _is_json_document(existing.get("carry_forward")):
        interrupted_result["carry_forward"] = copy.deepcopy(existing["carry_forward"])


def _interrupted_generation_result(
    active: JsonDocument,
    existing: JsonDocument,
    cancellation: JsonDocument | None,
) -> JsonDocument:
    attempts = max(
        _nonnegative_int(existing.get("attempts", 0), "Attempts"),
        _nonnegative_int(active.get("total_attempts", 0), "Active attempts"),
    )
    interrupted_result = {
        "status": "failed",
        "attempts": attempts,
        "seed": active.get("seed"),
        "last_error": "Interrupted generation attempt",
        "failure": {
            "schema_version": 1,
            "kind": "interrupted",
            "error_type": "InterruptedGenerationAttempt",
            "text_features": _text_failure_features(
                active["text"] if isinstance(active.get("text"), str) else ""
            ),
        },
        "updated_at": _now(),
    }
    if cancellation is not None:
        _refund_cancelled_attempt(active, existing, interrupted_result)
    for field in (
        "provider",
        "model",
        "generation_profile",
        "requested_voice_character",
        "synthesis_voice_character",
        "synthesis_fallback",
        "narrator_character",
        "prompt_sha256",
        "prompt_applied",
        "queue_annotations_sha256",
        "synthesis_text_sha256",
        "text_transform",
        "synthesis_provenance_sha256",
        "synthesis_configuration",
        "source_reference_binding",
        "failure_repair",
        "seed_applied",
    ):
        if field in active:
            interrupted_result[field] = active[field]
    if "synthesis_voice_character" in interrupted_result:
        interrupted_result["voice_character"] = interrupted_result.pop(
            "synthesis_voice_character"
        )
    return interrupted_result


def _reconcile_interrupted_attempt(
    state_path: Path,
    state: JsonDocument,
    known_ids: frozenset[str],
    *,
    cancellation: JsonDocument | None = None,
) -> None:
    active = state.get("active")
    if not _is_json_document(active):
        return
    queue_id = active.get("queue_id")
    if not isinstance(queue_id, str) or queue_id not in known_ids:
        raise BulkGenerationError(
            "Interrupted attempt references an unknown queue item"
        )
    interrupted = dict(active)
    interrupted["detected_at"] = _now()
    if cancellation is not None:
        interrupted["cancellation"] = cancellation
        interrupted["attempt_counted"] = active.get("phase") == "retrying"
    interrupted_attempts = state.get("interrupted_attempts")
    if interrupted_attempts is None:
        interrupted_attempts = []
        state["interrupted_attempts"] = interrupted_attempts
    if not _is_object_list(interrupted_attempts):
        raise BulkGenerationError("Interrupted generation attempts are malformed")
    interrupted_attempts.append(interrupted)
    items = state.get("items")
    if not _is_json_document(items):
        raise BulkGenerationError("Generation state items are malformed")
    existing_value = items.get(queue_id, {})
    existing = existing_value if _is_json_document(existing_value) else {}
    changed_items: tuple[str, ...] = ()
    if existing.get("status") not in {
        "generated",
        "approved",
        "live_fallback",
        "omitted",
    }:
        if active.get("phase") != "retrying":
            items[queue_id] = _interrupted_generation_result(
                active, existing, cancellation
            )
            changed_items = (queue_id,)
        elif (
            generation_item_status(existing) != "failed"
            or existing.get("attempts") != active.get("total_attempts")
            or any(
                existing.get(field) != active.get(field)
                for field in (
                    "provider",
                    "model",
                    "generation_profile",
                    "seed",
                    "synthesis_provenance_sha256",
                )
            )
        ):
            raise BulkGenerationError(
                "Interrupted retry has no matching completed failure"
            )
    state["active"] = None
    write_generation_state(
        state_path, state, changed_items=changed_items, controls_unchanged=True
    )


def _runtime_worker_pid(backend: object) -> int | None:
    # In-process generation has no separate worker; never label its owner as one.
    try:
        for name in ("process", "server"):
            process = getattr(backend, name, None)
            pid = getattr(process, "pid", None)
            poll = getattr(process, "poll", None)
            if type(pid) is int and pid > 0 and callable(poll) and poll() is None:
                return pid
    except Exception:
        pass
    return None


def _write_active(
    state_path: Path,
    state: JsonDocument,
    item: VoiceGenerationQueueItem,
    *,
    provider: str,
    model: str,
    generation_profile: str,
    prompt_sha256: str,
    prompt_applied: bool = False,
    queue_annotations_sha256: str,
    synthesis_text_sha256: str,
    text_transform_id: str | None,
    synthesis_provenance_sha256: str,
    synthesis_configuration: JsonDocument,
    synthesis_voice_character: str,
    synthesis_fallback: JsonDocument | None,
    source_reference_binding: JsonDocument | None,
    failure_repair: JsonDocument | None,
    phase: str,
    attempt: int,
    attempt_limit: int,
    total_attempts: int,
    provider_attempt: int,
    attempts_by_provider: Mapping[str, int],
    seed: int,
    seed_applied: bool,
    started_at: str,
    last_error: str | None,
    runtime_status: str | None = None,
    runtime_worker_pid: int | None = None,
    controls_unchanged: bool = False,
) -> None:
    active: JsonDocument = {
        "queue_id": item.queue_id,
        "line_id": item.line_id,
        "text_sha256": item.text_sha256,
        "speaker": item.speaker,
        "voice_character": item.voice_character,
        "requested_voice_character": synthesis_character_for_line(
            item.speaker, item.voice_character
        ),
        "synthesis_voice_character": synthesis_voice_character,
        "text": item.text,
        "phase": phase,
        "runtime_status": runtime_status,
        "generation_owner_pid": os.getpid(),
        "runtime_worker_pid": runtime_worker_pid,
        "attempt": attempt,
        "attempt_limit": attempt_limit,
        "total_attempts": total_attempts,
        "provider_attempt": provider_attempt,
        "attempts_by_provider": dict(sorted(attempts_by_provider.items())),
        "seed": seed,
        "seed_applied": seed_applied,
        "provider": provider,
        "model": model,
        "generation_profile": generation_profile,
        "prompt_sha256": prompt_sha256,
        "prompt_applied": prompt_applied,
        "queue_annotations_sha256": queue_annotations_sha256,
        "synthesis_text_sha256": synthesis_text_sha256,
        "text_transform": text_transform_id,
        "synthesis_provenance_sha256": synthesis_provenance_sha256,
        "synthesis_configuration": synthesis_configuration,
        "started_at": started_at,
        "updated_at": _now(),
        "last_error": last_error,
    }
    state["active"] = active
    if synthesis_fallback is not None:
        active["synthesis_fallback"] = synthesis_fallback
        active["narrator_character"] = synthesis_fallback["narrator_character"]
    if source_reference_binding is not None:
        active["source_reference_binding"] = source_reference_binding
    if failure_repair is not None:
        active["failure_repair"] = failure_repair
    write_generation_state(
        state_path, state, changed_items=(), controls_unchanged=controls_unchanged
    )


def _write_active_phase(
    state_path: Path,
    state: JsonDocument,
    phase: str,
    *,
    last_error: str | None = None,
    changed_items: tuple[str, ...] = (),
    controls_unchanged: bool = False,
) -> None:
    active = state.get("active")
    if not _is_json_document(active):
        raise BulkGenerationError("Generation active attempt was lost")
    active["phase"] = phase
    active["updated_at"] = _now()
    if last_error is not None:
        active["last_error"] = last_error
    write_generation_state(
        state_path,
        state,
        changed_items=changed_items,
        controls_unchanged=controls_unchanged,
    )


def _validate_render_result(
    result: SynthesisResult, request: SynthesisRequest, provider: str
) -> None:
    if result.completion is not SynthesisCompletion.COMPLETE:
        raise IncompleteSynthesisError(result)
    if type(result.sample_rate) is not int or result.sample_rate <= 0:
        raise BulkGenerationError("Typed render returned an invalid sample rate")
    if (
        result.diagnostics.seed != request.seed
        or result.diagnostics.generation_profile != request.generation_profile
    ):
        raise BulkGenerationProvenanceError(
            "Typed render diagnostics do not match the request"
        )
    if result.diagnostics.backend != provider:
        raise BulkGenerationProvenanceError(
            "Typed render backend diagnostics do not match the configured provider"
        )


def generated_mono_pcm(pcm: object) -> NDArray[np.float32]:
    """Normalize typed renderer PCM without flattening channels into time."""
    samples = np.asarray(pcm, dtype=np.float32)
    if samples.ndim == 1:
        mono = samples
    elif samples.ndim == 2 and samples.shape[1] in {1, 2}:
        mono = samples[:, 0] if samples.shape[1] == 1 else samples.mean(axis=1)
    else:
        raise BulkGenerationError(
            "Typed render PCM must be frames or frames-by-one/two channels"
        )
    if not np.isfinite(mono).all():
        raise BulkGenerationError("Typed render PCM contains non-finite samples")
    return np.asarray(mono, dtype=np.float32)


_generated_mono_pcm = generated_mono_pcm


def _audio_relative_path(voice: str, queue_id: str) -> Path:
    voice_slug = slugify(voice)
    if not isinstance(voice_slug, str) or not voice_slug:
        raise BulkGenerationError(
            f"Voice cannot form a safe audio directory: {voice!r}"
        )
    digest = hashlib.sha256(queue_id.encode("utf-8")).hexdigest()[:24]
    return Path("audio") / voice_slug / f"{digest}.wav"


def _generation_take_paths(
    voice: str, queue_id: str, existing: JsonDocument
) -> tuple[Path, Path | None]:
    """Keep the live WAV in place until the replacement state commits."""
    audio = _audio_relative_path(voice, queue_id)
    if existing.get("review_status") == "pending_review":
        retake = audio.with_suffix(".retake.wav")
        if existing.get("path") == audio.as_posix():
            return retake, audio
        if existing.get("path") == retake.as_posix():
            return audio, retake
    return audio, None


_archive_interrupted_artifact = archive_interrupted_artifact


def snapshot_generation_control_files(
    control_files: Mapping[str, str | Path | tuple[str | Path, str]],
) -> list[_GenerationControl]:
    controls, _ = _snapshot_control_files(control_files, capture_manifest=False)
    return controls


def _snapshot_control_files(
    control_files: Mapping[str, str | Path | tuple[str | Path, str]],
    *,
    capture_manifest: bool,
    retained_references: RetainedVoiceReferences | None = None,
) -> tuple[list[_GenerationControl], bytes | None]:
    """Retain the hashed bytes only when a direct caller still needs to parse them."""
    if not isinstance(control_files, dict):
        raise BulkGenerationError(
            "Generation control files must be a role/path mapping"
        )
    payload = None
    snapshots: list[_GenerationControl] = []
    file_digests: dict[Path, str] = {}
    for role, configured in sorted(control_files.items()):
        role = _required_text(role, "Control-file role")
        expected = None
        path = configured
        if isinstance(configured, tuple) and len(configured) == 2:
            path, expected = configured
        configured_path = Path(path).expanduser()
        path = configured_path.resolve()
        reference = (
            retained_references
            if role.startswith(("voice_reference:", "narrator_selection:"))
            else None
        )
        if reference is not None and path != configured_path:
            raise BulkGenerationSourceChangedError(
                f"Voice reference must not use symlinks: {configured_path}"
            )
        digest = file_digests.get(path)
        is_directory = False
        directory_files: list[dict[str, str]] = []
        if capture_manifest and role == "voice_manifest" and path.is_file():
            try:
                payload = read_regular_bytes(path)
            except OSError as error:
                raise BulkGenerationError(
                    f"Unable to read voice manifest {path}: {error}"
                ) from error
            captured_digest = hashlib.sha256(payload).hexdigest()
            if digest is not None and digest != captured_digest:
                raise BulkGenerationSourceChangedError(
                    "Voice manifest changed during capture"
                )
            digest = captured_digest
            file_digests[path] = digest
        elif digest is None and reference is not None:
            digest = reference.digest(path)
            file_digests[path] = digest
        elif digest is None:
            is_directory = path.is_dir()
            if is_directory:
                directory_files = _control_directory_files(path)
                digest = _control_directory_digest(directory_files)
            else:
                digest = sha256_control_path(path)
                file_digests[path] = digest
        if expected is not None and digest != expected:
            raise BulkGenerationSourceChangedError(
                f"Generation control {role!r} changed before the run started"
            )
        snapshots.append(
            {
                "role": role,
                "path": path,
                "sha256": digest,
                "kind": "directory" if is_directory else "file",
                "files": directory_files,
            }
        )
    return snapshots, payload


def _control_directory_files(
    path: Path, *, verify_stability: bool = True
) -> list[dict[str, str]]:
    try:
        entries = _control_directory_entries(path)
        records = [
            {"path": name, "sha256": file_sha256(path / name, error_type=OSError)}
            for name, metadata in entries.items()
            if stat.S_ISREG(metadata.st_mode)
        ]
        if verify_stability:
            _assert_control_directory_current(path, entries, records)
    except OSError as error:
        raise BulkGenerationError(
            f"Unable to inventory generation control directory {path}: {error}"
        ) from error
    return records


def _control_directory_entries(path: Path) -> dict[str, os.stat_result]:
    root = path.stat(follow_symlinks=False)
    if not stat.S_ISDIR(root.st_mode):
        raise BulkGenerationSourceChangedError(
            f"Generation control {path} changed while it was inventoried"
        )
    entries = {".": root}
    for candidate in sorted(path.rglob("*"), key=lambda value: value.as_posix()):
        metadata = candidate.stat(follow_symlinks=False)
        if stat.S_ISLNK(metadata.st_mode):
            if not candidate.is_file():
                continue
            metadata = candidate.stat()
        if stat.S_ISREG(metadata.st_mode) or stat.S_ISDIR(metadata.st_mode):
            entries[candidate.relative_to(path).as_posix()] = metadata
    return entries


def _assert_control_directory_current(
    path: Path, entries: dict[str, os.stat_result], records: list[dict[str, str]]
) -> None:
    # Recheck bytes if the filesystem lacks a reliable change time or the file
    # can be redirected through a symlink.
    for record in records:
        name = record["path"]
        candidate = path / name
        if not can_reuse_stat(entries[name]) or candidate.is_symlink():
            if file_sha256(candidate, error_type=OSError) != record["sha256"]:
                raise BulkGenerationSourceChangedError(
                    f"Generation control {candidate} changed while it was inventoried"
                )
    current = _control_directory_entries(path)
    if current.keys() != entries.keys() or any(
        _control_entry_stamp(metadata) != _control_entry_stamp(current[name])
        for name, metadata in entries.items()
    ):
        raise BulkGenerationSourceChangedError(
            f"Generation control {path} changed while it was inventoried"
        )


def _control_entry_stamp(metadata: os.stat_result) -> SourceSignature:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _stored_control(control: _GenerationControl) -> dict[str, object]:
    record: dict[str, object] = {
        "role": control["role"],
        "kind": control["kind"],
        "path": str(control["path"]),
        "sha256": control["sha256"],
    }
    if control["kind"] == "directory":
        record["files"] = list(control["files"])
    return record


def _assert_workspace_output_identity(
    output_directory: str | Path, identity: object
) -> None:
    if not isinstance(identity, dict) or set(identity) != {"path", "device", "inode"}:
        raise BulkGenerationSourceChangedError("Workspace output identity is malformed")
    path = Path(output_directory).expanduser()
    absolute = Path(os.path.abspath(os.fspath(path)))
    expected_path = identity["path"]
    if not isinstance(expected_path, str):
        raise BulkGenerationSourceChangedError("Workspace output identity is malformed")
    expected = Path(expected_path)
    if absolute != expected or path.is_symlink():
        raise BulkGenerationSourceChangedError(
            "Workspace output directory changed or leaves its workspace"
        )
    try:
        metadata = path.stat(follow_symlinks=False)
    except OSError as error:
        raise BulkGenerationSourceChangedError(
            f"Workspace output directory became unavailable: {error}"
        ) from error
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or metadata.st_dev != identity["device"]
        or metadata.st_ino != identity["inode"]
    ):
        raise BulkGenerationSourceChangedError(
            "Workspace output directory identity changed"
        )


def _load_json(path: str | Path, description: str) -> dict[str, object]:
    return load_json_object(
        path,
        description,
        error_type=BulkGenerationError,
        object_label=description.capitalize(),
    )


_canonical_sha256 = canonical_document_sha256


def _nonnegative_optional_int(value: object, label: str) -> int | None:
    if value is None:
        return None
    parsed = _nonnegative_int(value, label)
    if not isinstance(parsed, int) or isinstance(parsed, bool):
        raise BulkGenerationError(f"{label} must be nonnegative")
    return parsed


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
