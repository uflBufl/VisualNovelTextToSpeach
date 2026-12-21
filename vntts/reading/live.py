import logging
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from threading import TIMEOUT_MAX, Condition, Event, Lock, RLock, Timer
from time import monotonic
from typing import ParamSpec, Protocol, TypeAlias, TypeVar
from uuid import uuid4

from vntts.audio.control import (
    PcmAdmission,
    PcmAdmissionRejected,
    PlaybackPause,
    pcm_admission_context,
    playback_pause_context,
    stream_guard_context,
)
from vntts.audio.lifecycle import audio_lifecycle_context
from vntts.audio.observer import observe_playback_start
from vntts.cleanup import attempt_cleanup, cleanup_on_exit
from vntts.dialog import ocr_texts_equivalent
from vntts.dialog_capture import OCRUncertainError
from vntts.numeric_values import optional_finite_number
from vntts.ocr.timeout import OCRPreviewCancelled, check_cancelled
from vntts.reading.documents import ReadingDocument
from vntts.reading.observation import (
    PLAIN_DIALOGUE,
    ReadingObservation,
    observation_for,
)
from vntts.reading.session import ReadingSession
from vntts.reading.tracking import IncrementalDialogTracker, SpeechChunk
from vntts.reading_diagnostics import retain_visual_wait_frames
from vntts.support_timeline_acquisition import CONTINUATION_GATE_REASONS

Frame: TypeAlias = object
FrameFingerprint: TypeAlias = object
Observation: TypeAlias = tuple[str | None, str]
_P = ParamSpec("_P")
_R = TypeVar("_R")


@dataclass(frozen=True)
class RecognizedDialog:
    character: str
    text: str
    line_id: str | None
    exact_match: bool = True
    allow_unheard_replacement: bool = True
    observed_text: str | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class ScreenObservation:
    text: str
    uncertain: bool
    is_active: Callable[[], bool] = field(repr=False, compare=False)
    reader: "LiveDialogReader" = field(repr=False, compare=False)


@dataclass(frozen=True)
class _CanonicalRecognition:
    dialog: RecognizedDialog
    run_id: str
    epoch: int
    is_current: Callable[[int], bool]
    observations: int = 1


class _Executor(Protocol):
    def submit(
        self,
        function: Callable[_P, _R],
        /,
        *arguments: _P.args,
        **keywords: _P.kwargs,
    ) -> Future[_R]: ...


class _CapturePolicy(Protocol):
    fast_interval: float

    def observe(
        self, character: str | None, text: str | None, *, focused: bool = True
    ) -> float: ...


def _frame_capture_evidence(frame: Frame) -> tuple[str | None, float | None]:
    try:
        provenance = getattr(frame, "provenance", None)
        capture_id = getattr(provenance, "capture_id", None)
        captured_at = optional_finite_number(
            getattr(provenance, "completed_monotonic", None)
        )
        return capture_id if isinstance(capture_id, str) else None, captured_at
    except Exception:
        return None, None


class _TrackerAdmissionDiagnostics:
    def __init__(self, report: Callable[..., object]) -> None:
        self.report = report
        self.identity: tuple[str, int, str, str] | None = None
        self.started_at = self.last_at = 0.0
        self.observations = 0
        self.details: dict[str, object] = {}

    def observe(
        self,
        tracker: IncrementalDialogTracker,
        run_id: str,
        route_kind: str,
        frame: Frame,
        frame_version: int,
        reason: str | None = None,
    ) -> None:
        try:
            tracker_reason = getattr(tracker, "admission_reason", None)
            if not isinstance(tracker_reason, str):
                return
            details: dict[str, object] = {
                "capture_id": _frame_capture_evidence(frame)[0],
                "frame_version": frame_version,
                "committed_characters": len(tracker.committed_text),
                "latest_characters": len(tracker.latest_text),
                "stable_characters": len(tracker.stable_text),
                "transition_expected": tracker.transition_expected,
            }
            identity = run_id, tracker.generation, reason or tracker_reason, route_kind
        except Exception:
            return
        now = monotonic()
        changed = identity != self.identity
        if changed:
            self.finish()
            self.identity = identity
            self.started_at = now
        self.last_at = now
        self.observations += 1
        self.details = details
        if changed:
            self._emit("started")

    def _emit(self, phase: str) -> None:
        assert self.identity is not None
        run_id, generation, reason, route_kind = self.identity
        try:
            self.report(
                "tracker-admission",
                generation,
                self.last_at,
                run_id=run_id,
                reason=reason,
                route_kind=route_kind,
                phase=phase,
                observations=self.observations,
                started_monotonic=self.started_at,
                completed_monotonic=self.last_at,
                span_ms=(self.last_at - self.started_at) * 1000,
                **self.details,
            )
        except Exception:
            pass

    def finish(self) -> None:
        if self.identity is not None and self.observations > 1:
            # The summary includes the first observation; it is not another attempt.
            self._emit("summary")
        self.identity = None
        self.observations = 0


@dataclass(frozen=True)
class SilentDialogRoute:
    """A cursor-owned visible dialogue event that intentionally has no speech."""

    event_id: str


@dataclass(frozen=True)
class CanonicalDialogRoute:
    """A cursor-owned line whose text was not established by this frame's OCR."""

    character: str
    text: str


@dataclass(frozen=True)
class AutoAdvanceAttempt:
    """Typed callback result so a safe wait is not mistaken for a hard block."""

    dispatched: bool
    reason: str
    dispatch_id: str | None = None
    retry: Callable[[], object] | None = field(default=None, compare=False, repr=False)
    requires_cursor_confirmation: bool = False
    retryable_before_dispatch: bool = False

    def __bool__(self) -> bool:
        return self.dispatched


@dataclass
class _AdvanceRetry:
    """One opportunity to repeat an input for the original visible line."""

    callback: Callable[[], object]
    dialog: RecognizedDialog
    owner: str | None
    capture_context: tuple[object, ...]
    after: float | None = None
    first_frame: Frame | None = None
    first_source: float | None = None

    @staticmethod
    def context(frame: Frame) -> tuple[object, ...]:
        provenance = getattr(frame, "provenance", None)
        return tuple(
            getattr(provenance, name, None)
            for name in (
                "run_id",
                "session_id",
                "window_id",
                "owner_pid",
                "layout_epoch",
            )
        )

    def observe(self, frame: Frame, captured_at: float | None) -> bool:
        # A capture request can return a cached frame, even with a new capture ID.
        if self.after is None or captured_at is None or captured_at <= self.after:
            return False
        provenance = getattr(frame, "provenance", None)
        source = getattr(provenance, "source_monotonic", None)
        if source is None:
            source = getattr(provenance, "acquired_monotonic", None)
        if source is None:
            source = captured_at
        uncertainty = getattr(provenance, "clock_uncertainty_ms", None) or 0
        if source - uncertainty / 1000 <= self.after:
            return False
        if self.first_source is None:
            self.first_frame = frame
            self.first_source = source
            return False
        previous = getattr(self.first_frame, "provenance", None)
        previous_sequence = getattr(previous, "frame_sequence", None)
        sequence = getattr(provenance, "frame_sequence", None)
        if source <= self.first_source or frame is self.first_frame:
            return False
        if previous_sequence is None or sequence is None:
            return sequence is previous_sequence
        return bool(sequence > previous_sequence)


@dataclass(frozen=True)
class _AdvanceRequest:
    """Evidence accepted before leaving the reader lock for an input callback."""

    reader: "LiveDialogReader"
    generation: int
    run_id: str
    queue_epoch: int
    serial: int
    frame_version: int
    route_epoch: int
    owner: str | None
    retry: _AdvanceRetry | None

    def owns_dialogue_locked(self) -> bool:
        reader = self.reader
        return (
            reader.run_id == self.run_id
            and reader.active_generation == self.generation
            and reader.queue_epoch == self.queue_epoch
            and not reader.stop_event.is_set()
            and not reader.is_shutting_down
            and not reader.emergency_stopped
            and reader.auto_advance is not None
        )

    def current_locked(self) -> bool:
        return (
            self.owns_dialogue_locked()
            and self.serial == self.reader._auto_advance_timer_serial
        )

    def can_send_locked(self) -> bool:
        reader = self.reader
        return (
            self.current_locked()
            and reader.frame_route_epoch == self.route_epoch
            and reader.frame_version == self.frame_version
            and reader._can_dispatch_locked(self.generation, self.retry)
        )


# Input callbacks can enter navigation, which takes the cursor lock before the
# reader lock. Carry the original request across that unlocked handoff.
_advance_request: ContextVar[_AdvanceRequest | None] = ContextVar(
    "advance_request", default=None
)


def advance_request_current_locked(
    reader: "LiveDialogReader | None", event_id: str | None = None
) -> bool:
    request = _advance_request.get()
    return request is None or (
        request.reader is reader
        and (event_id is None or request.owner is None or request.owner == event_id)
        and request.can_send_locked()
    )


@dataclass(frozen=True)
class LivePipelineMetrics:
    captured_frames: int = 0
    replaced_frames: int = 0
    recognized_frames: int = 0
    reused_frames: int = 0
    speech_queue_depth: int = 0
    max_speech_queue_depth: int = 0
    last_capture_at: float | None = None
    last_ocr_at: float | None = None
    last_ocr_capture_at: float | None = None
    last_ocr_capture_id: str | None = None
    last_ocr_frame_version: int | None = None
    last_route_capture_at: float | None = None
    last_route_capture_id: str | None = None
    last_route_frame_version: int | None = None
    last_route_ocr_at: float | None = None
    last_route_kind: str | None = None
    last_sentence_ready_at: float | None = None
    last_synthesis_at: float | None = None
    last_playback_at: float | None = None
    last_auto_advance_at: float | None = None
    last_auto_advance_dispatched_at: float | None = None
    last_text_visible_at: float | None = None
    last_ocr_stable_at: float | None = None
    last_speaker_resolved_at: float | None = None
    last_generation_started_at: float | None = None
    last_first_pcm_at: float | None = None
    last_first_pcm_generation: int | None = None
    last_canonical_full_text_at: float | None = None
    last_canonical_full_text_generation: int | None = None
    last_playback_started_at: float | None = None
    last_playback_completed_at: float | None = None


DialogRoute: TypeAlias = SilentDialogRoute | CanonicalDialogRoute | Observation
DialogObservationDecision: TypeAlias = DialogRoute | bool | None


def _finite_seconds(value: object, name: str) -> float:
    seconds = optional_finite_number(int(value) if isinstance(value, bool) else value)
    if seconds is None:
        raise ValueError(f"{name} must be finite")
    return seconds


def _positive_seconds(value: object, name: str) -> float:
    seconds = _finite_seconds(value, name)
    if seconds <= 0:
        raise ValueError(f"{name} must be positive")
    return seconds


def _nonnegative_seconds(value: object, name: str) -> float:
    seconds = _finite_seconds(value, name)
    if seconds < 0:
        raise ValueError(f"{name} must not be negative")
    return seconds


def _thread_seconds(seconds: float, name: str) -> float:
    if seconds > TIMEOUT_MAX:
        raise ValueError(f"{name} exceeds the thread timeout range")
    return seconds


def _positive_wait_seconds(value: object, name: str) -> float:
    return _thread_seconds(_positive_seconds(value, name), name)


def _wait_timeout_seconds(value: float) -> float:
    try:
        timeout = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("timeout_seconds must be finite") from error
    return _thread_seconds(
        max(0.0, _finite_seconds(timeout, "timeout_seconds")), "timeout_seconds"
    )


def _positive_count(value: object, name: str) -> int:
    if isinstance(value, int):
        count = int(value)
    elif isinstance(value, float) and value.is_integer():
        count = int(value)
    else:
        raise ValueError(f"{name} must be an integer")
    if count < 1:
        raise ValueError(f"{name} must be positive")
    return count


def _drain_reported_worker(
    future: Future[object], wait_for: Callable[[Future[object]], None]
) -> None:
    if future.cancelled():
        return
    try:
        wait_for(future)
    except FutureTimeoutError as error:
        if not future.done() or future.cancelled() or future.exception() is not error:
            raise
    except Exception:
        # Failure was reported by the worker; still drain its paired worker.
        pass


class AdaptiveSpeechBackpressure:
    """Temporarily serialize speech after an output underrun."""

    def __init__(
        self,
        *,
        normal_jobs: int = 2,
        cooldown_seconds: float = 10.0,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.normal_jobs = _positive_count(normal_jobs, "normal_jobs")
        self.cooldown_seconds = _positive_seconds(cooldown_seconds, "cooldown_seconds")
        self.clock = clock
        self.current_jobs = self.normal_jobs
        self.last_underflow_at: float | None = None

    def reset(self) -> int:
        self.current_jobs = self.normal_jobs
        self.last_underflow_at = None
        return self.current_jobs

    def observe_playback(self, *, underflowed: bool) -> tuple[int, bool]:
        previous_jobs = self.current_jobs
        now = self.clock()
        if underflowed:
            self.last_underflow_at = now
            self.current_jobs = 1
        elif (
            self.current_jobs < self.normal_jobs
            and self.last_underflow_at is not None
            and now - self.last_underflow_at >= self.cooldown_seconds
        ):
            self.current_jobs = self.normal_jobs
            self.last_underflow_at = None
        return self.current_jobs, self.current_jobs != previous_jobs


class AdaptiveCapturePolicy:
    def __init__(
        self,
        *,
        base_interval: float = 0.2,
        fast_interval: float | None = None,
        idle_interval: float | None = None,
        unfocused_interval: float | None = None,
        unchanged_frames: int = 3,
    ) -> None:
        self.base_interval = _positive_wait_seconds(base_interval, "base_interval")
        self.fast_interval = _positive_wait_seconds(
            max(0.05, self.base_interval / 2)
            if fast_interval is None
            else fast_interval,
            "fast_interval",
        )
        self.idle_interval = _positive_wait_seconds(
            min(1.5, self.base_interval * 3)
            if idle_interval is None
            else idle_interval,
            "idle_interval",
        )
        self.unfocused_interval = _positive_wait_seconds(
            min(0.5, self.base_interval * 2.5)
            if unfocused_interval is None
            else unfocused_interval,
            "unfocused_interval",
        )
        self.unchanged_frames = _positive_count(unchanged_frames, "unchanged_frames")
        self.last_observation: tuple[str, str] | None = None
        self.unchanged_count = 0
        self.was_focused = True

    def observe(
        self, character: str | None, text: str | None, *, focused: bool = True
    ) -> float:
        if not focused:
            self.was_focused = False
            self.unchanged_count = 0
            return self.unfocused_interval

        observation = (
            (character or "Narrator").strip() or "Narrator",
            " ".join((text or "").split()),
        )
        focus_returned = not self.was_focused
        self.was_focused = True
        if observation == self.last_observation:
            self.unchanged_count += 1
        else:
            self.last_observation = observation
            self.unchanged_count = 0

        if focus_returned or self.unchanged_count == 0:
            return self.fast_interval
        if self.unchanged_count >= self.unchanged_frames:
            return self.idle_interval
        return self.base_interval


class LiveDialogReader:
    def __init__(
        self,
        *,
        capture_executor: _Executor,
        ocr_executor: _Executor,
        speech_executor: _Executor,
        playback_executor: _Executor,
        capture_frame: Callable[[], Frame],
        recognize_frame: Callable[[Frame], Observation | RecognizedDialog],
        ocr_uncertain: Callable[[OCRUncertainError, Callable[[], bool]], object]
        | None = None,
        prepare_chunk: Callable[[SpeechChunk], object],
        play_prepared: Callable[[SpeechChunk, object], object],
        report_error: Callable[[Exception], object],
        accept_chunk: Callable[[SpeechChunk], SpeechChunk | None] | None = None,
        reject_chunk: Callable[[SpeechChunk], object] | None = None,
        frame_fingerprint: Callable[[Frame], FrameFingerprint] | None = None,
        frame_equivalent: Callable[[Frame, Frame], bool] | None = None,
        frame_presence: Callable[[Frame], bool] | None = None,
        frame_completion: Callable[[Frame], bool] | None = None,
        ocr_purpose: Callable[[], str | None] | None = None,
        stable_frame_owner: Callable[[], str | None] | None = None,
        frame_routed: Callable[[Frame, FrameFingerprint, str, str | None, str], None]
        | None = None,
        frame_observed: Callable[[Frame, FrameFingerprint, str], None] | None = None,
        screen_observed: Callable[[ScreenObservation], object] | None = None,
        line_id_resolver: Callable[[str | None, str], str | None] | None = None,
        interrupt_speech: Callable[[], object] | None = None,
        dialog_observed: Callable[[str | None, str], DialogObservationDecision]
        | None = None,
        interval_seconds: float = 0.2,
        tracker_factory: Callable[
            ..., IncrementalDialogTracker
        ] = IncrementalDialogTracker,
        tracker_options: dict[str, object] | None = None,
        focus_probe: Callable[[], bool] | None = None,
        prepare_layout: Callable[[Event], None] | None = None,
        prepare_ocr: Callable[[Event], None] | None = None,
        capture_state_changed: Callable[[bool, float], None] | None = None,
        playback_state_changed: Callable[[], object] | None = None,
        adaptive_policy_factory: Callable[..., _CapturePolicy] = AdaptiveCapturePolicy,
        adaptive_options: dict[str, object] | None = None,
        auto_advance: Callable[[], object] | None = None,
        require_visible_auto_advance: bool = False,
        auto_advance_delay_seconds: float = 0.35,
        auto_advance_confirmation_timeout_seconds: float = 2.0,
        auto_advance_terminal_timeout_seconds: float = 10.0,
        auto_advance_state_changed: Callable[[str, int, int], None] | None = None,
        pipeline_event_handler: Callable[..., object] | None = None,
        max_speech_jobs: int = 2,
        first_pcm_on_prepare: bool = True,
        shutdown_requested: Event | None = None,
    ) -> None:
        self.capture_executor = capture_executor
        self.speech_executor = speech_executor
        self.ocr_executor = ocr_executor
        self.playback_executor = playback_executor
        self.capture_frame = capture_frame
        self._initialize_recognition(recognize_frame, ocr_uncertain, screen_observed)
        self.frame_fingerprint = frame_fingerprint or (lambda _frame: None)
        self.frame_equivalent = frame_equivalent or (lambda _before, _after: False)
        self.frame_presence = frame_presence or (lambda _frame: True)
        self.frame_completion = frame_completion or (lambda _frame: False)
        self.ocr_purpose = ocr_purpose or (lambda: "legacy")
        self.stable_frame_owner = stable_frame_owner or (lambda: None)
        self.frame_routed = frame_routed or (
            lambda _frame, _fingerprint, _route_kind, _character, _text: None
        )
        self.frame_observed = frame_observed or (
            lambda _frame, _fingerprint, _observation_kind: None
        )
        self.line_id_resolver = line_id_resolver or (lambda _character, _text: None)
        self.prepare_chunk = prepare_chunk
        self.play_prepared = play_prepared
        self.accept_chunk = accept_chunk or (lambda chunk: chunk)
        self.reject_chunk = reject_chunk or (lambda _chunk: None)
        self.report_error = report_error
        self.interrupt_speech = interrupt_speech or (lambda: None)
        self.dialog_observed = dialog_observed or (lambda _character, _text: None)
        self.interval_seconds = interval_seconds
        self.tracker_factory = tracker_factory
        self.tracker_options = tracker_options or {}
        self.focus_probe = focus_probe or (lambda: True)
        self.prepare_layout = prepare_layout
        self.prepare_ocr = prepare_ocr
        self.capture_state_changed = capture_state_changed or (
            lambda _focused, _interval: None
        )
        self.playback_state_changed = playback_state_changed or (lambda: None)
        self.adaptive_policy_factory = adaptive_policy_factory
        self.adaptive_options = adaptive_options or {}
        self.auto_advance = auto_advance
        self.require_visible_auto_advance = bool(require_visible_auto_advance)
        self.auto_advance_delay_seconds = auto_advance_delay_seconds
        self.auto_advance_confirmation_timeout_seconds = _positive_wait_seconds(
            auto_advance_confirmation_timeout_seconds,
            "auto_advance_confirmation_timeout_seconds",
        )
        auto_advance_terminal_timeout_seconds = _finite_seconds(
            auto_advance_terminal_timeout_seconds,
            "auto_advance_terminal_timeout_seconds",
        )
        if (
            auto_advance_terminal_timeout_seconds
            <= self.auto_advance_confirmation_timeout_seconds
        ):
            raise ValueError(
                "auto_advance_terminal_timeout_seconds must be greater than "
                "auto_advance_confirmation_timeout_seconds"
            )
        _thread_seconds(
            auto_advance_terminal_timeout_seconds
            - self.auto_advance_confirmation_timeout_seconds,
            "auto_advance_terminal_timeout_seconds",
        )
        self.auto_advance_terminal_timeout_seconds = (
            auto_advance_terminal_timeout_seconds
        )
        self.auto_advance_state_changed = auto_advance_state_changed or (
            lambda _state, _generation, _attempt: None
        )
        self.pipeline_event_handler = pipeline_event_handler or (
            lambda _stage, _generation, _occurred_at, **_details: None
        )
        self.max_speech_jobs = max_speech_jobs
        self.first_pcm_on_prepare = bool(first_pcm_on_prepare)
        self._initialize_worker_state(shutdown_requested)
        self.run_id = uuid4().hex
        self.run_started_at = monotonic()
        self.active_generation = 0
        self._explicit_generation_offset = 0
        self.suppressed_generation: int | None = None
        self._initialize_speech_queue()
        self.paused = False
        self.playback_pause = PlaybackPause()
        self.emergency_stopped = False
        self.last_observation: Observation | None = None
        self.last_accepted_observation: DialogRoute | None = None
        self.deferred_observation: Observation | None = None
        self.dialog_ready_generation: int | None = None
        self.last_auto_advance_dispatched_generation: int | None = None
        self.pending_auto_advance_generation: int | None = None
        self._requires_cursor_confirmation = False
        self._confirmed_advance_origin_generation: int | None = None
        self.failed_auto_advance_generation: int | None = None
        self._click_recheck_generation: int | None = None
        self.auto_advance_attempts = 0
        self.auto_advance_blocked_generation: int | None = None
        self.auto_advance_block_reason: str | None = None
        self.auto_advance_focus_wait_generation: int | None = None
        self.auto_advance_visual_wait_generation: int | None = None
        self.auto_advance_timer: Timer | None = None
        self._auto_advance_timer_serial = 0
        self._advance_requested_generation: int | None = None
        self._advance_requested_at: float | None = None
        self._advance_requested_frame: Frame | None = None
        self._advance_retry: _AdvanceRetry | None = None
        self._advance_input_origin = "automatic"
        self._last_input_dispatch: tuple[int, str] | None = None
        self._auto_advance_gate_reports: dict[str, tuple[object, int, float]] = {}
        self.focus_probe_failed = False
        self.ocr_worker_stage = "not-started"
        self.ocr_worker_progress_at = monotonic()
        self._reset_pending_transition()
        self._reset_frame_observations()
        self.frame_route_epoch = 0
        self.frame_version = 0
        self.processed_frame_version = 0
        self.next_capture_interval = self.interval_seconds
        self.pipeline_metrics = LivePipelineMetrics()

    def _initialize_speech_queue(self) -> None:
        self.speech_futures: dict[
            Future[object | None] | Future[None], SpeechChunk
        ] = {}
        self.paused_chunks: list[SpeechChunk] = []
        self.deferred_chunks: deque[SpeechChunk] = deque()
        self.accepted_chunks: dict[str, SpeechChunk] = {}
        self.queue_epoch = 0
        self.pending_admission_ids: set[str] = set()
        self.scheduled_playback_ids: set[str] = set()
        self.completed_playback_ids: set[str] = set()
        self.prepared_results: dict[Future, object] = {}
        self.playback_future: Future | None = None
        self.current_chunk: SpeechChunk | None = None
        self._audible_playback: tuple[SpeechChunk, str, str] | None = None
        self.unheard_candidate: SpeechChunk | None = None
        self.pcm_admitted_generations: set[int] = set()
        self.current_chunk_pipeline_origins: dict[str, float | None] | None = None
        self.last_spoken_chunk: SpeechChunk | None = None
        self.last_completed_chunk: SpeechChunk | None = None
        self._playback_audio: tuple[str, str, str] = ("", "", "")
        self.reading_notice: tuple[str, int, int, str] | None = None
        self._notice_future: Future[None] | None = None
        self._notice_interrupted = False
        self._open_document: tuple[str, int, int, ReadingDocument] | None = None
        self._document_observation_missing = False
        self._document_playback_attempted = False
        self.output_interrupted_chunk: SpeechChunk | None = None
        self.output_interrupted_generation: int | None = None
        self.cancelled_chunk_ids: set[str] = set()
        self.prepared_chunk_ids: set[str] = set()
        self.sealed_generations: set[int] = set()

    def _initialize_recognition(
        self,
        recognize_frame: Callable[[Frame], Observation | RecognizedDialog],
        ocr_uncertain: Callable[[OCRUncertainError, Callable[[], bool]], object] | None,
        screen_observed: Callable[[ScreenObservation], object] | None,
    ) -> None:
        self.screen_observed = screen_observed or (lambda _observation: None)
        self.recognize_frame = recognize_frame
        self.ocr_uncertain = ocr_uncertain or (lambda _error, _is_current: None)

    def _reset_pending_transition(self, origin: Observation | None = None) -> None:
        self._transition_origin = origin
        self.pending_transition_progress_at: float | None = None
        self.pending_transition_seen = False
        self.pending_transition_typing = False
        self.pending_transition_text = ""
        self.pending_transition_hidden = False

    def _reset_frame_observations(self) -> None:
        self._screen_observation_serial = 0
        self._fully_observed_dialog: RecognizedDialog | None = None
        self._late_ocr_identity: SpeechChunk | None = None
        self._layout_context = PLAIN_DIALOGUE.routing_context
        self.reading_session: ReadingSession | None = None
        self.observation_uncertain = False
        self.observation_frame: Frame | None = None
        self.latest_frame_captured_at: float | None = None
        self.latest_frame: Frame | None = None
        self.latest_frame_fingerprint: FrameFingerprint | None = None
        self.latest_frame_visible = False
        self.latest_frame_complete = False
        self.routed_frame: Frame | None = None
        self.routed_frame_fingerprint: FrameFingerprint | None = None

    def _observe_frame_layout_locked(self, frame: Frame) -> ReadingObservation:
        screen = observation_for(frame)
        context = screen.routing_context
        if context == self._layout_context:
            return screen
        self._layout_context = context
        self._fully_observed_dialog = None
        self._late_ocr_identity = None
        self.frame_route_epoch += 1
        self.dialog_ready_generation = None
        self.routed_frame = None
        self.routed_frame_fingerprint = None
        self.last_observation = None
        self.last_accepted_observation = None
        self.deferred_observation = None
        if self.pending_auto_advance_generation is None:
            self._cancel_auto_advance_locked()
        return screen

    def _layout_navigation_allowed_locked(self) -> bool:
        return observation_for(self.latest_frame).can_advance_from(
            observation_for(self.routed_frame)
        )

    def layout_navigation_allowed(self) -> bool:
        with self.state_lock:
            return self._layout_navigation_allowed_locked()

    def _frame_ocr_purpose(self) -> str | None:
        with self.state_lock:
            screen = observation_for(self.latest_frame)
        return screen.ocr_purpose(self.ocr_purpose)

    @property
    def interval_seconds(self) -> float:
        return self._interval_seconds

    @interval_seconds.setter
    def interval_seconds(self, value: float) -> None:
        self._interval_seconds = _positive_wait_seconds(value, "interval_seconds")

    @property
    def auto_advance_delay_seconds(self) -> float:
        return self._auto_advance_delay_seconds

    @auto_advance_delay_seconds.setter
    def auto_advance_delay_seconds(self, value: float) -> None:
        self._auto_advance_delay_seconds = _thread_seconds(
            _nonnegative_seconds(value, "auto_advance_delay_seconds"),
            "auto_advance_delay_seconds",
        )

    @property
    def max_speech_jobs(self) -> int:
        return self._max_speech_jobs

    @max_speech_jobs.setter
    def max_speech_jobs(self, value: int) -> None:
        self._max_speech_jobs = _positive_count(value, "max_speech_jobs")

    def _initialize_worker_state(self, shutdown_requested: Event | None) -> None:
        self.state_lock = RLock()
        self.start_lock = Lock()
        self.pause_condition = Condition(self.state_lock)
        self.stop_event = Event()
        self.shutdown_requested = shutdown_requested or Event()
        self.shutdown_started = False
        self.capture_future: Future[object] | None = None
        self.ocr_future: Future[object] | None = None

    @property
    def is_shutting_down(self) -> bool:
        return self.shutdown_started or self.shutdown_requested.is_set()

    @property
    def is_running(self) -> bool:
        with self.state_lock:
            return self.capture_future is not None and not self.capture_future.done()

    def runtime_control_snapshot(self) -> dict[str, bool | str]:
        """Return the lock-consistent reading state used by all UI transports."""
        with self.state_lock:
            active_futures = any(not future.done() for future in self.speech_futures)
            queued = bool(
                active_futures or self.paused_chunks or bool(self.deferred_chunks)
            )
            chunk = self.current_chunk
            if chunk is not None and not self.is_playback_current(chunk):
                chunk = None
            audible = self._audible_playback
            if audible is not None and audible[0] is not chunk:
                audible = None
            interrupted = self._can_replay_output_interruption_locked()
            if audible is None and interrupted:
                chunk = self.output_interrupted_chunk
            elif audible is None and (chunk is not None or self.current_chunk is None):
                # Preparing a new line must not replace the last spoken one.
                chunk = self.last_completed_chunk
            playback_id, source, voice = self._playback_audio
            has_audio = chunk is not None and chunk.playback_id == playback_id
            document = self.open_document
            reading_document = (
                document is not None
                and self._notice_future is not None
                and not self._notice_interrupted
                and not self.paused
            )
            if document is not None:
                speaker, text = document.speaker, document.text
                has_audio = False
            elif audible is not None:
                _, speaker, text = audible
            elif chunk is not None:
                speaker, text = chunk.character, chunk.text
            else:
                speaker, text = "", ""
            return {
                "paused": self.paused,
                "speaking": audible is not None or reading_document,
                "document_title": document.title if document else "",
                "speaking_character": speaker,
                "speaking_text": text,
                "audio_source": source if has_audio else "",
                "playback_voice": voice if has_audio else "",
                "anecdote_active": (
                    not self.stop_event.is_set()
                    and observation_for(self.latest_frame).anecdote_active
                ),
                "reading_notice": (
                    self.reading_notice[3]
                    if self.reading_notice is not None
                    and self._notice_current_locked(self.reading_notice[:3])
                    else ""
                ),
                "queued": queued,
                "output_interrupted": interrupted,
            }

    def record_playback_start(
        self,
        chunk: SpeechChunk,
        *,
        character: str | None = None,
        text: str | None = None,
    ) -> bool:
        """Publish audible speech without changing the chunk that owns playback."""
        with self.state_lock:
            if self.current_chunk is not chunk or not self.is_playback_current(chunk):
                return False
            self._audible_playback = (
                chunk,
                chunk.character if character is None else character,
                chunk.text if text is None else text,
            )
        self.playback_state_changed()
        return True

    def finish_audible_playback(self, chunk: SpeechChunk) -> None:
        with self.state_lock:
            if self._audible_playback is None or self._audible_playback[0] is not chunk:
                return
            self._audible_playback = None
        self.playback_state_changed()

    def set_playback_audio(self, chunk: SpeechChunk, source: str, voice: str) -> None:
        with self.state_lock:
            if self.current_chunk is chunk and self.is_playback_current(chunk):
                self._playback_audio = (chunk.playback_id, source, voice)

    def _notice_current_locked(self, scope: tuple[str, int, int]) -> bool:
        return (
            scope == (self.run_id, self.queue_epoch, self.active_generation)
            and self.active_generation != self.suppressed_generation
            and not self.stop_event.is_set()
            and not self.emergency_stopped
            and not self.is_shutting_down
        )

    def set_reading_notice(
        self,
        generation: int,
        message: str,
        *,
        announce: Callable[[Callable[[], bool]], object] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        with self.state_lock:
            check_cancelled(cancelled)
            scope = (self.run_id, self.queue_epoch, generation)
            if not self._notice_current_locked(scope):
                return
            if self._open_document is not None and self._open_document[:3] == scope:
                return
            previous = self.reading_notice
            self.reading_notice = (*scope, message)
            # Dispatch, modal detection and confirmation timeouts can all
            # describe the same interaction. Only the first one gets audio.
            if (
                announce is None
                or (previous is not None and previous[:3] == scope)
                or self.paused
                or self._notice_future is not None
                or self.speech_futures
                or self.deferred_chunks
            ):
                return
            self._queue_notice_locked(self.reading_notice, announce)

    def show_document(
        self,
        document: ReadingDocument,
        read: Callable[[Callable[[], bool]], object],
        *,
        cancelled: Callable[[], bool],
    ) -> None:
        """Read a manually opened document once, without consuming a story entry."""
        with self.state_lock:
            # A capture may have waited here while a new generation took over.
            # Poll the observation without acquiring the navigation lock.
            check_cancelled(cancelled)
            scope = (self.run_id, self.queue_epoch, self.active_generation)
            identity = (*scope, document)
            if not self._notice_current_locked(scope):
                return
            if self._open_document == identity:
                self._document_observation_missing = False
                if self._document_playback_attempted or self._notice_future is not None:
                    return
            if (
                self.paused
                or self.current_chunk
                or self.speech_futures
                or self.deferred_chunks
            ):
                return
            if self._notice_future is not None:
                # The player opened it while the optional hint was speaking.
                # Wait for the shared output device and confirm on a fresh frame.
                self._notice_interrupted = True
                return
            self._open_document = identity
            self._document_observation_missing = False
            self._document_playback_attempted = False
            self.reading_notice = (
                *scope,
                document.notice,
            )
            self._queue_notice_locked(self.reading_notice, read)

    @property
    def open_document(self) -> ReadingDocument | None:
        with self.state_lock:
            document = self._open_document
            if document is not None and self._notice_current_locked(document[:3]):
                return document[3]
        return None

    def hold_document(self, *, cancelled: Callable[[], bool]) -> bool:
        """Tolerate one inconclusive frame without treating it as dismissal."""
        with self.state_lock:
            check_cancelled(cancelled)
            if self.open_document is None or self._document_observation_missing:
                return False
            self._document_observation_missing = True
            return True

    def dismiss_document(self, *, cancelled: Callable[[], bool]) -> None:
        with self.state_lock:
            check_cancelled(cancelled)
            document = self._open_document
            if document is None:
                return
            self._open_document = None
            if not self._notice_current_locked(document[:3]):
                return
            self.reading_notice = (*document[:3], "")
            self._notice_interrupted = True
            playing = self._notice_future is not None
        if playing:
            self._interrupt_speech()

    def _queue_notice_locked(
        self,
        notice: tuple[str, int, int, str],
        announce: Callable[[Callable[[], bool]], object],
    ) -> None:
        self._notice_interrupted = False
        try:
            future = self.playback_executor.submit(self._play_notice, notice, announce)
        except RuntimeError:
            logging.getLogger(__name__).warning(
                "Could not queue reading notice", exc_info=True
            )
            return
        self._notice_future = future
        future.add_done_callback(self._notice_finished)

    def _play_notice(
        self,
        notice: tuple[str, int, int, str],
        announce: Callable[[Callable[[], bool]], object],
    ) -> None:
        with self.state_lock:
            is_document = (
                self._open_document is not None
                and self._open_document[:3] == notice[:3]
            )

        def current() -> bool:
            with self.state_lock:
                return (
                    not self._notice_interrupted
                    and (not self.paused or is_document)
                    and self.reading_notice == notice
                    and self._notice_current_locked(notice[:3])
                )

        # Share the audio device with dialogue, but never claim a dialogue
        # chunk, record it in History, or trigger advancement on completion.
        if not current() or not self._is_focused():
            return
        admission = PcmAdmission(current)
        token = pcm_admission_context.set(admission)
        guard_token = stream_guard_context.set(current)
        pause_token = playback_pause_context.set(
            self.playback_pause if is_document else None
        )
        try:
            announce(current)
        except PcmAdmissionRejected:
            pass
        except Exception:
            if current():
                logging.getLogger(__name__).warning(
                    "Could not speak reading notice", exc_info=True
                )
        finally:
            playback_pause_context.reset(pause_token)
            stream_guard_context.reset(guard_token)
            pcm_admission_context.reset(token)
            if is_document:
                with self.state_lock:
                    if self.reading_notice == notice and (
                        admission.admitted or current()
                    ):
                        # A focus interruption before PCM leaves the same open
                        # document eligible when fresh capture resumes.
                        self._document_playback_attempted = True

    def _notice_finished(self, future: Future[None]) -> None:
        with self.state_lock:
            self._notice_future = None
        self._schedule_deferred_if_possible()

    def start(self, *, paused: bool = False) -> bool:
        if not self.start_lock.acquire(blocking=False):
            return False
        try:
            return self._start_capture(paused=paused)
        finally:
            self.start_lock.release()

    def _start_capture(self, *, paused: bool) -> bool:
        with self.state_lock:
            if self.is_shutting_down:
                return False
            if self.capture_future is not None and not self.capture_future.done():
                return False
            restarting = self.capture_future is not None or self.ocr_future is not None
        self.clear_queue(reason="start-capture")
        if restarting:
            try:
                self.wait(timeout_seconds=5.0)
            except FutureTimeoutError as error:
                self.report_error(error)
                return False
        with self.state_lock:
            if self.is_shutting_down:
                return False
            self.emergency_stopped = False
            self.paused = paused
            self.playback_pause = PlaybackPause()
            if paused:
                self.playback_pause.set_paused(True)
            self.stop_event = Event()
            self.run_id = uuid4().hex
            self.run_started_at = monotonic()
            self.active_generation = 0
            self._explicit_generation_offset = 0
            self.suppressed_generation = None
            self.last_observation = None
            self.last_accepted_observation = None
            self.deferred_observation = None
            self._reset_speech_history()
            self.dialog_ready_generation = None
            self.last_auto_advance_dispatched_generation = None
            self._last_input_dispatch = None
            self.pending_auto_advance_generation = None
            self.failed_auto_advance_generation = None
            self._click_recheck_generation = None
            self.auto_advance_attempts = 0
            self.auto_advance_blocked_generation = None
            self.auto_advance_block_reason = None
            self.auto_advance_focus_wait_generation = None
            self.auto_advance_visual_wait_generation = None
            self.focus_probe_failed = False
            self._cancel_auto_advance_locked()
            self._reset_pending_transition()
            self._reset_frame_observations()
            self.frame_route_epoch += 1
            self.frame_version = 0
            self.processed_frame_version = 0
            self.next_capture_interval = self.interval_seconds
            self.pipeline_metrics = LivePipelineMetrics()
            self._ocr_progress("queued")
            self._submit_capture_workers()
        return True

    def _reset_speech_history(self) -> None:
        self.output_interrupted_chunk = None
        self.prepared_chunk_ids.clear()
        self.cancelled_chunk_ids.clear()
        self.scheduled_playback_ids.clear()
        self.completed_playback_ids.clear()
        self.prepared_results.clear()
        self.playback_future = None
        self.sealed_generations.clear()
        self.pcm_admitted_generations.clear()

    def _submit_capture_workers(self) -> None:
        """Signal the paired workers on partial submission; retain them for wait."""
        try:
            self.ocr_future = self.ocr_executor.submit(
                self._run_capture_worker,
                self._run_ocr,
                self.stop_event,
            )
            self.capture_future = self.capture_executor.submit(
                self._run_capture_worker,
                self._run_capture,
                self.stop_event,
            )
        except BaseException:
            self.stop_event.set()
            self.pause_condition.notify_all()
            raise

    def _run_capture_worker(
        self, worker: Callable[[Event], None], stop_event: Event
    ) -> None:
        try:
            worker(stop_event)
        except BaseException as error:
            # Setup failures happen outside the workers' per-frame error handlers.
            with self.pause_condition:
                stop_event.set()
                self.pause_condition.notify_all()
            if isinstance(error, Exception):
                attempt_cleanup(
                    partial(self.report_error, error),
                    description="Reading worker failure reporting",
                    primary_error=error,
                )
            raise

    def stop(self) -> bool:
        with self.state_lock:
            if not any(
                future is not None and not future.done()
                for future in (self.capture_future, self.ocr_future)
            ):
                return False
            self.stop_event.set()
            self._fully_observed_dialog = None
            self.frame_route_epoch += 1
            self.paused = False
            self.playback_pause.set_paused(False)
            self.pending_auto_advance_generation = None
            self.auto_advance_attempts = 0
            self.auto_advance_focus_wait_generation = None
            self.auto_advance_visual_wait_generation = None
            self.pause_condition.notify_all()
            self._cancel_auto_advance_locked()
        self._report_pipeline_event(
            "reading-control", self.active_generation, action="stop-capture"
        )
        return True

    def set_auto_advance(self, callback: Callable[[], object] | None) -> bool:
        with self.state_lock:
            if callback != self.auto_advance:
                self._advance_retry = None
            self.auto_advance = callback
            if callback is None:
                self._cancel_auto_advance_locked()
                self.pending_auto_advance_generation = None
                self.failed_auto_advance_generation = None
                self.last_auto_advance_dispatched_generation = None
                self._confirmed_advance_origin_generation = None
                self.auto_advance_attempts = 0
                self.auto_advance_focus_wait_generation = None
                self.auto_advance_visual_wait_generation = None
                return False
        self._maybe_auto_advance()
        return True

    def _block_layout_advance_locked(self, generation: int) -> None:
        if self.reading_session is not None:
            self.reading_session.block_advance(
                generation, current=generation == self.active_generation
            )

    def block_auto_advance_for_generation(
        self, generation: int, reason: object
    ) -> bool:
        with self.state_lock:
            self._block_layout_advance_locked(generation)
            if generation != self.active_generation:
                return False
            self._cancel_auto_advance_locked()
            self.auto_advance_blocked_generation = generation
            self.auto_advance_block_reason = str(reason).strip() or None
        return True

    def confirm_pending_auto_advance(self) -> bool:
        """Confirm one dispatched key from cursor-owned visual evidence."""
        with self.state_lock:
            generation = self.pending_auto_advance_generation
            attempt = self.auto_advance_attempts
            if generation is None or not attempt:
                return False
            self._cancel_auto_advance_locked()
            self.pending_auto_advance_generation = None
            self.auto_advance_attempts = 0
            self.auto_advance_focus_wait_generation = None
            self.auto_advance_visual_wait_generation = None
            self.pipeline_metrics = replace(
                self.pipeline_metrics,
                last_auto_advance_at=monotonic(),
            )
        self._report_pipeline_event(
            "confirmed-next-dialogue",
            generation,
            monotonic(),
            attempt=attempt,
        )
        self._report_auto_advance_state("confirmed", generation, attempt)
        return True

    def toggle(self) -> bool:
        if self.is_running:
            self.stop()
            return False
        return self.start()

    def toggle_pause(self) -> bool:
        with self.pause_condition:
            queue_epoch = self.queue_epoch
            interruption_marker = self.output_interrupted_chunk
            interrupted = (
                self.output_interrupted_chunk
                if self.paused and self._can_replay_output_interruption_locked()
                else None
            )
        replay = None
        if interrupted is not None:
            replay = self._admit_chunk(
                self._new_replay_chunk(
                    interrupted, resumed_part=interrupted.dialogue_part
                )
            )
            if replay is None:
                with self.state_lock:
                    return self.paused
        with ExitStack() as cleanup:
            with self.pause_condition:
                if (
                    self.queue_epoch != queue_epoch
                    or self.output_interrupted_chunk is not interruption_marker
                ) or (
                    interrupted is not None
                    and (
                        not self.paused
                        or not self._can_replay_output_interruption_locked()
                    )
                ):
                    if replay is not None:
                        self.cancelled_chunk_ids.add(replay.playback_id)
                        cleanup.callback(self.reject_chunk, replay)
                    return self.paused
                if replay is not None:
                    self.accepted_chunks = {
                        replay.playback_id: replay,
                        **self.accepted_chunks,
                    }
                self.output_interrupted_chunk = None
                self.paused = not self.paused
                self.playback_pause.set_paused(self.paused)
                if self.paused:
                    if self._open_document is None or not self._notice_current_locked(
                        self._open_document[:3]
                    ):
                        self._notice_interrupted = True
                    self.frame_route_epoch += 1
                    self._cancel_auto_advance_locked()
                else:
                    for chunk in self.paused_chunks:
                        self._defer_chunk_locked(chunk)
                    self.paused_chunks = []
                self.pause_condition.notify_all()
        if replay is not None:
            self._schedule([replay])
        self._schedule_prepared_if_possible()
        self._schedule_deferred_if_possible()
        if not self.paused:
            self._resume_auto_advance_confirmation()
            self._maybe_auto_advance()
        self._report_pipeline_event(
            "reading-control",
            self.active_generation,
            action="pause" if self.paused else "resume",
        )
        return self.paused

    def _explicit_generation(self, auto_advance_block_reason: str | None) -> int | None:
        with self.state_lock:
            if self.is_shutting_down:
                return None
            generation = self.active_generation + 1
            # Explicit lines advance the shared queue without advancing the OCR tracker.
            self._explicit_generation_offset += 1
            self._set_generation(generation)
            self._confirmed_advance_origin_generation = None
            if auto_advance_block_reason is not None:
                self.auto_advance_blocked_generation = generation
                self.auto_advance_block_reason = auto_advance_block_reason
            return generation

    def enqueue_document(self, document: ReadingDocument) -> bool:
        """Keep a one-time map read in order and reuse each paragraph's audio."""
        generation = self._explicit_generation("map")
        if generation is None:
            return False
        self._schedule(
            SpeechChunk(
                generation,
                row.speaker,
                row.text,
                ordinal=ordinal,
                line_id=row.line_id,
                one_shot=True,
            )
            for ordinal, row in enumerate(document.rows, start=1)
        )
        return True

    def enqueue(
        self,
        character: str,
        text: str,
        *,
        line_id: str | None = None,
        auto_advance_block_reason: str | None = None,
        one_shot: bool = False,
        anecdote: bool = False,
    ) -> bool:
        generation = self._explicit_generation(auto_advance_block_reason)
        if generation is None:
            return False
        self._schedule(
            [
                SpeechChunk(
                    generation,
                    character,
                    text,
                    line_id=line_id,
                    one_shot=one_shot,
                    anecdote=anecdote,
                )
            ]
        )
        return True

    def bind_current_frame_route(self) -> bool:
        with self.state_lock:
            fingerprint = self.latest_frame_fingerprint
            if fingerprint is None:
                return False
            self._accept_routed_frame_locked(fingerprint)
        return True

    def frame_route_epoch_is_current(self, epoch: int) -> bool:
        with self.state_lock:
            return epoch == self.frame_route_epoch

    def skip_current(self) -> bool:
        with self.pause_condition:
            current = self.current_chunk
            has_current_speech = current is not None
            if current is not None:
                self.cancelled_chunk_ids.add(current.playback_id)
                self.pause_condition.notify_all()
        if has_current_speech:
            self._interrupt_speech()
        return has_current_speech

    def _can_replay_output_interruption_locked(self) -> bool:
        chunk = self.output_interrupted_chunk
        return (
            chunk is not None
            and self.output_interrupted_generation == self.active_generation
            and chunk.run_id in (None, self.run_id)
            and self.suppressed_generation != self.active_generation
            and chunk.playback_id not in self.cancelled_chunk_ids
            and not self.emergency_stopped
            and not self.is_shutting_down
            and not self.stop_event.is_set()
        )

    def mark_output_interrupted(self, chunk: SpeechChunk) -> bool:
        with self.pause_condition:
            if (
                (
                    chunk.generation != self.active_generation
                    and self.current_chunk is not chunk
                )
                or self.stop_event.is_set()
                or not self.is_playback_current(chunk)
            ):
                return False
            self.output_interrupted_chunk = chunk
            self.output_interrupted_generation = self.active_generation
            self.paused = True
            self.playback_pause.set_paused(True)
            self.frame_route_epoch += 1
            self._cancel_auto_advance_locked()
            self.pause_condition.notify_all()
            return True

    def repeat_last(self) -> bool:
        with self.state_lock:
            chunk = self.last_spoken_chunk
            if (
                chunk is None
                or self._can_replay_output_interruption_locked()
                or self.suppressed_generation == self.active_generation
            ):
                return False
        self._schedule([self._new_replay_chunk(chunk)])
        return True

    def _new_replay_chunk(
        self, chunk: SpeechChunk, *, resumed_part: tuple[int, int | None] | None = None
    ) -> SpeechChunk:
        with self.state_lock:
            return SpeechChunk(
                self.active_generation,
                chunk.character,
                chunk.text,
                line_id=chunk.line_id,
                explicit_replay=True,
                resumed_part=resumed_part,
                prepared_audio=chunk.prepared_audio,
                one_shot=chunk.one_shot,
                anecdote=chunk.anecdote,
            )

    def clear_queue(self, *, reason: str = "clear-queue") -> bool:
        with ExitStack() as cleanup:
            with self.pause_condition:
                return self._clear_queue_locked(cleanup, reason=reason)

    def _clear_queue_locked(
        self, cleanup: ExitStack, *, reason: str = "clear-queue"
    ) -> bool:
        self.last_completed_chunk = None
        if self.reading_session is not None:
            self.reading_session.clear_playback()
        self._confirmed_advance_origin_generation = None
        self.output_interrupted_chunk = None
        chunk = self.current_chunk or next(iter(self.speech_futures.values()), None)
        context = {} if chunk is None else self._chunk_context(chunk)
        context.pop("generation", None)
        cancelled_at = monotonic()
        self.frame_route_epoch += 1
        self.queue_epoch += 1
        self._fully_observed_dialog = None
        self.suppressed_generation = self.active_generation
        self._block_layout_advance_locked(self.active_generation)
        futures = tuple(self.speech_futures)
        for future in self.prepared_results:
            self.speech_futures.pop(future, None)
        self.prepared_results.clear()
        had_paused_chunks = bool(self.paused_chunks)
        had_deferred_chunk = bool(self.deferred_chunks)
        self.paused_chunks = []
        self.deferred_chunks.clear()
        cancelled_chunks = tuple(self.accepted_chunks.values())
        self.cancelled_chunk_ids.update(chunk.playback_id for chunk in cancelled_chunks)
        self.accepted_chunks.clear()
        for cancelled in cancelled_chunks:
            cleanup.enter_context(
                cleanup_on_exit(
                    partial(self.reject_chunk, cancelled),
                    description="Cancelled speech admission release",
                )
            )
        current = self.current_chunk
        has_current_speech = current is not None
        if current is not None:
            self.cancelled_chunk_ids.add(current.playback_id)
        self.pending_auto_advance_generation = None
        self.auto_advance_attempts = 0
        self.auto_advance_blocked_generation = None
        self.auto_advance_block_reason = None
        self.auto_advance_focus_wait_generation = None
        self.auto_advance_visual_wait_generation = None
        self.pause_condition.notify_all()
        # Cancellation cannot stop running synthesis. Interrupt it after
        # attempting every queued future, outside the reader lock.
        had_notice = self._notice_future is not None
        if has_current_speech or futures or had_notice:
            cleanup.enter_context(
                cleanup_on_exit(
                    self._interrupt_speech, description="Speech interruption"
                )
            )
        for future in reversed(futures):
            cleanup.enter_context(
                cleanup_on_exit(future.cancel, description="Queued speech cancellation")
            )
        self._cancel_auto_advance_locked()
        # Capture the cause before cleanup can finish or replace current playback.
        cleanup.callback(
            self._report_pipeline_event,
            "queue-cancelled",
            self.active_generation,
            cancelled_at,
            reason=reason,
            speech_future_count=len(futures),
            current_chunk_present=has_current_speech,
            suppressed_generation=self.suppressed_generation,
            **context,
        )
        return (
            has_current_speech
            or had_notice
            or bool(futures)
            or had_paused_chunks
            or had_deferred_chunk
        )

    def invalidate_observation(self) -> None:
        """Withhold visual continuation until fresh OCR rebinds the current owner."""
        with self.state_lock:
            self.observation_uncertain = True
            self._advance_retry = None
            self.frame_route_epoch += 1
            self.last_observation = None
            self.last_accepted_observation = None
            # Retain navigation intent; dispatch still needs fresh accepted OCR.

    def shutdown(self) -> None:
        """Seal this reader permanently before attempting fallible cancellation."""
        with cleanup_on_exit(self.emergency_stop, description="Reader emergency stop"):
            with self.pause_condition:
                self.shutdown_started = True
                self.stop_event.set()

    def request_emergency_stop(self) -> bool:
        """Revoke playback immediately and keep paused output silent until cleanup."""
        with self.pause_condition:
            was_running = (
                self.capture_future is not None and not self.capture_future.done()
            )
            self.emergency_stopped = True
            self.stop_event.set()
            self.pause_condition.notify_all()
            return was_running

    def emergency_stop(self) -> bool:
        with cleanup_on_exit(self.release_waiters, description="Reader waiter release"):
            was_running = self.request_emergency_stop()
            cleared = self.clear_queue(reason="emergency-stop")
        self._report_pipeline_event(
            "reading-control", self.active_generation, action="emergency-stop"
        )
        return was_running or cleared

    def resume_after_emergency(self) -> bool:
        with self.state_lock:
            if self.is_shutting_down:
                return False
            was_stopped = self.emergency_stopped
            self.emergency_stopped = False
        return was_stopped

    def release_waiters(self) -> None:
        with self.pause_condition:
            self.paused = False
            self.playback_pause.set_paused(False)
            self.pause_condition.notify_all()

    def allow_unheard_replacement(self, chunk: SpeechChunk) -> bool:
        """The route owner has qualified this chunk as raw live/no-match."""
        with self.state_lock:
            if (
                chunk.generation != self.active_generation
                or chunk.run_id != self.run_id
                or chunk.line_id is not None
                or chunk.explicit_replay
                or chunk.generation in self.pcm_admitted_generations
                or chunk.playback_id in self.cancelled_chunk_ids
                or self.suppressed_generation == chunk.generation
                or self.stop_event.is_set()
                or self.is_shutting_down
            ):
                return False
            self.unheard_candidate = chunk
            return True

    def claim_first_pcm(self, chunk: SpeechChunk) -> bool:
        with self.pause_condition:
            if (
                not self.is_playback_current(chunk)
                or self.current_chunk is not chunk
                or chunk.run_id not in (None, self.run_id)
            ):
                return False
            self.pcm_admitted_generations.add(chunk.generation)
            return True

    def _replace_unheard_candidate(
        self,
        tracker: IncrementalDialogTracker,
        recognition: _CanonicalRecognition | None,
        character: str | None,
        text: str,
    ) -> list[SpeechChunk] | None:
        if (
            recognition is None
            or recognition.dialog.line_id is None
            or not recognition.dialog.allow_unheard_replacement
            or (
                not recognition.dialog.exact_match
                and recognition.observations < tracker.stability_frames
            )
            or (character, text)
            != (
                recognition.dialog.character,
                recognition.dialog.text,
            )
        ):
            return None
        with self.state_lock:
            version = self.frame_version
            epoch = self.frame_route_epoch
        if (
            recognition.run_id != self.run_id
            or recognition.epoch != epoch
            or not recognition.is_current(epoch)
        ):
            return None
        with self.pause_condition:
            candidate = self.unheard_candidate
            if (
                candidate is None
                or self.paused
                or self.emergency_stopped
                or self.is_shutting_down
                or self.stop_event.is_set()
                or self.frame_version != version
                or self.frame_route_epoch != epoch
                or self.run_id != recognition.run_id
                or candidate.run_id != self.run_id
                or candidate.generation != self.active_generation
                or self.active_generation
                != tracker.generation + self._explicit_generation_offset
                or self.suppressed_generation == self.active_generation
                or self.active_generation in self.sealed_generations
                or self.active_generation in self.pcm_admitted_generations
                or candidate.playback_id in self.cancelled_chunk_ids
                or tracker.canonical_line_id is not None
                or tracker.committed_text != candidate.text
            ):
                return None
            self.cancelled_chunk_ids.add(candidate.playback_id)
            self.unheard_candidate = None
            superseded = [
                future
                for future, chunk in self.speech_futures.items()
                if chunk is candidate
            ]
            chunks = tracker.observe_canonical(
                recognition.dialog.character,
                recognition.dialog.text,
                recognition.dialog.line_id,
            )
        for future in superseded:
            future.cancel()
        return chunks

    def wait_until_playable(
        self,
        chunk: SpeechChunk,
        *,
        cancellation: Callable[[], bool] | None = None,
    ) -> bool:
        while True:
            if cancellation is not None and cancellation():
                return False
            with self.pause_condition:
                if (
                    self.paused
                    and not self.emergency_stopped
                    and not self.is_shutting_down
                    and self._owns_chunk(chunk)
                    and self.suppressed_generation != chunk.generation
                    and chunk.playback_id not in self.cancelled_chunk_ids
                ):
                    if cancellation is None:
                        self.pause_condition.wait()
                    else:
                        self.pause_condition.wait(0.1)
                    continue
                return self.is_playback_current(chunk)

    def is_playback_current(self, chunk: SpeechChunk) -> bool:
        """Check cancellation without blocking the audio event consumer on Pause."""
        with self.state_lock:
            return (
                not self.emergency_stopped
                and not self.is_shutting_down
                and self._owns_chunk(chunk)
                and (
                    chunk.generation not in self.sealed_generations
                    or self.current_chunk is chunk
                    or chunk.explicit_replay
                )
                and self.suppressed_generation != chunk.generation
                and chunk.playback_id not in self.cancelled_chunk_ids
            )

    def fully_observed_dialog(self) -> RecognizedDialog | None:
        """Return fresh full OCR evidence, independent of early or finished audio."""
        with self.state_lock:
            return self._fully_observed_dialog

    def can_recheck_dialogue(self, line_id: str, text: str) -> bool:
        """Only spend a second OCR pass on a possible repeat before dispatch."""
        with self.state_lock:
            if (
                self.auto_advance is None
                or self.last_auto_advance_dispatched_generation
                == self.active_generation
                or not self._layout_navigation_allowed_locked()
            ):
                return False
            chunk = self.current_canonical_chunk()
        return (
            chunk is not None
            and chunk.line_id == line_id
            and IncrementalDialogTracker._texts_are_related(chunk.text, text)
        )

    def current_canonical_chunk(
        self, *, confirmed_advance_origin: bool = False
    ) -> SpeechChunk | None:
        """Read the current dialogue identity or the confirmed advance's predecessor."""
        with self.state_lock:
            if (
                self.stop_event.is_set()
                or self.paused
                or self.emergency_stopped
                or self.is_shutting_down
                or self.suppressed_generation == self.active_generation
            ):
                return None
            generation = (
                self._confirmed_advance_origin_generation
                if confirmed_advance_origin
                else self.active_generation
            )
            if generation is None:
                return None
            current = {}
            for chunk in self._dialogue_chunks(generation):
                late = self._late_ocr_identity
                if late is not None and late.playback_id == chunk.playback_id:
                    chunk = late
                if chunk.line_id:
                    current[chunk.line_id, chunk.character, chunk.text] = chunk
            return next(iter(current.values())) if len(current) == 1 else None

    def _dialogue_chunks(self, generation: int) -> Iterable[SpeechChunk]:
        return (
            chunk
            for chunk in self.accepted_chunks.values()
            if chunk.generation == generation
            and chunk.run_id == self.run_id
            and not chunk.explicit_replay
            and chunk.playback_id not in self.cancelled_chunk_ids
        )

    def _owns_chunk(self, chunk: SpeechChunk) -> bool:
        return (
            chunk.run_id in (None, self.run_id)
            and chunk.playback_id not in self.completed_playback_ids
            and (
                self.accepted_chunks.get(chunk.playback_id) is chunk
                or chunk.generation == self.active_generation
            )
        )

    def seal_generation(self, generation: int) -> bool:
        """Suppress OCR suffix chunks after an exact full-line route completed."""
        stale_futures = []
        with self.pause_condition:
            if generation != self.active_generation and not any(
                chunk.generation == generation
                for chunk in self.accepted_chunks.values()
            ):
                return False
            self.sealed_generations.add(generation)
            stale_ids = {
                chunk.playback_id
                for chunk in self.accepted_chunks.values()
                if chunk is not self.current_chunk
                and chunk.generation == generation
                and not chunk.explicit_replay
            }
            self.completed_playback_ids.update(stale_ids)
            self.cancelled_chunk_ids.update(stale_ids)
            stale_futures = [
                future
                for future, chunk in self.speech_futures.items()
                if chunk.playback_id in stale_ids
            ]
            self.paused_chunks = [
                chunk
                for chunk in self.paused_chunks
                if chunk.playback_id not in stale_ids
            ]
            self.deferred_chunks = deque(
                chunk
                for chunk in self.deferred_chunks
                if chunk.playback_id not in stale_ids
            )
            self.pause_condition.notify_all()
        for future in stale_futures:
            future.cancel()
        self._schedule_prepared_if_possible()
        self._schedule_deferred_if_possible()
        return True

    def wait(
        self, *, timeout_seconds: float | None = None, include_speech: bool = True
    ) -> None:
        deadline = (
            None
            if timeout_seconds is None
            else monotonic() + _wait_timeout_seconds(timeout_seconds)
        )

        def wait_for(
            future: Future[object] | Future[object | None] | Future[None],
        ) -> None:
            if deadline is None:
                future.result()
                return
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise FutureTimeoutError("Live reader did not quiesce before timeout")
            future.result(timeout=min(remaining, TIMEOUT_MAX))

        with self.state_lock:
            capture_future = self.capture_future
            ocr_future = self.ocr_future
        for worker_future in (capture_future, ocr_future):
            if worker_future is not None:
                _drain_reported_worker(worker_future, wait_for)
        if not include_speech:
            return
        while True:
            with self.state_lock:
                speech_futures = tuple(self.speech_futures)
                if self._notice_future is not None:
                    speech_futures += (self._notice_future,)
            if not speech_futures:
                return
            for future in speech_futures:
                wait_for(future)

    def get_pipeline_metrics(self) -> LivePipelineMetrics:
        with self.state_lock:
            return self.pipeline_metrics

    def observe_one_shot(self, frame: Frame | None) -> None:
        """Publish the capture recognized by this read, even if diagnostics changed."""
        if frame is None:
            with self.state_lock:
                if not self.is_running:
                    self.observation_frame = None
            return
        _, captured_at = _frame_capture_evidence(frame)
        self._publish_frame(frame, captured_at, one_shot=True)

    def _publish_frame(
        self, frame: Frame, captured_at: float | None, *, one_shot: bool
    ) -> None:
        fingerprint = self.frame_fingerprint(frame)
        visible = bool(self.frame_presence(frame))
        complete = bool(self.frame_completion(frame))
        with self.pause_condition:
            if one_shot and self.is_running:
                return
            self._observe_frame_layout_locked(frame)
            self.latest_frame = frame
            self.latest_frame_captured_at = captured_at
            self.latest_frame_fingerprint = fingerprint
            self.latest_frame_visible = visible
            self.latest_frame_complete = complete
            self.frame_version += 1
            if one_shot:
                self._record_ocr_completion(frame, self.frame_version, captured_at)
                self._record_route_observation(
                    frame, self.frame_version, captured_at, "ocr"
                )
                return
            metrics = self.pipeline_metrics
            self.pipeline_metrics = replace(
                metrics,
                captured_frames=metrics.captured_frames + 1,
                last_capture_at=monotonic(),
            )
            self.pause_condition.notify_all()

    def _run_capture(self, stop_event: Event) -> None:
        policy = self.adaptive_policy_factory(
            base_interval=self.interval_seconds,
            **self.adaptive_options,
        )
        prepare_layout = self.prepare_layout
        while not stop_event.is_set():
            cycle_started = monotonic()
            focused = self._is_focused()
            if not focused:
                interval = policy.observe(None, None, focused=False)
                self._notify_capture_state(False, interval)
                if prepare_layout is not None:
                    # Load local models during the initial focus wait. Always
                    # recheck focus after startup before acquiring any pixels.
                    prepare_layout(stop_event)
                    prepare_layout = None
                    continue
                stop_event.wait(interval)
                continue
            prepare_layout = None
            try:
                captured_at = monotonic()
                frame = self.capture_frame()
                self._publish_frame(frame, captured_at, one_shot=False)
                with self.pause_condition:
                    # Keep this capture until OCR, admission and any key finish.
                    while (
                        self.processed_frame_version < self.frame_version
                        and not stop_event.is_set()
                    ):
                        self.pause_condition.wait(timeout=self.interval_seconds)
                    interval = self.next_capture_interval
            except Exception as error:
                if stop_event.is_set() or self.is_shutting_down:
                    break
                with self.state_lock:
                    self._advance_retry = None
                if not isinstance(error, OCRPreviewCancelled):
                    self.report_error(error)
                interval = self.interval_seconds
            self._notify_capture_state(True, interval)
            with self.pause_condition:
                remaining = max(0.0, interval - (monotonic() - cycle_started))
                fresh_request = (
                    self._advance_requested_at is not None
                    and self._advance_requested_at >= cycle_started
                )
                if not fresh_request and not stop_event.is_set():
                    self.pause_condition.wait(timeout=remaining)

    def _notify_capture_state(self, focused: bool, interval: float) -> None:
        if not focused:
            with self.state_lock:
                self._notice_interrupted = True
                self._advance_retry = None
                self.frame_route_epoch += 1
        try:
            self.capture_state_changed(focused, interval)
        except Exception as error:
            self.report_error(error)

    def _record_ocr_completion(
        self,
        frame: Frame | None = None,
        frame_version: int | None = None,
        captured_at: float | None = None,
    ) -> None:
        with self.state_lock:
            metrics = self.pipeline_metrics
            now = monotonic()
            self.pipeline_metrics = replace(
                metrics,
                recognized_frames=metrics.recognized_frames + 1,
                last_ocr_at=now,
                last_ocr_capture_at=captured_at,
                last_ocr_capture_id=getattr(
                    getattr(frame, "provenance", None), "capture_id", None
                ),
                last_ocr_frame_version=frame_version,
                last_speaker_resolved_at=now,
            )

    def _record_route_observation(
        self,
        frame: Frame,
        frame_version: int,
        captured_at: float | None,
        route_kind: str,
    ) -> None:
        with self.state_lock:
            self.observation_frame = frame
            self.pipeline_metrics = replace(
                self.pipeline_metrics,
                last_route_capture_at=captured_at,
                last_route_capture_id=getattr(
                    getattr(frame, "provenance", None), "capture_id", None
                ),
                last_route_frame_version=frame_version,
                last_route_ocr_at=(
                    self.pipeline_metrics.last_ocr_at
                    if route_kind in {"ocr", "cached"}
                    else None
                ),
                last_route_kind=route_kind,
            )

    def _recognition_context_refusal(
        self, purpose: str, recognition_owner: str | None
    ) -> str | None:
        if self._ocr_callback("validating-purpose", self._frame_ocr_purpose) != purpose:
            return "ocr-purpose-changed"
        if recognition_owner != self._ocr_callback(
            "validating-owner", self.stable_frame_owner
        ):
            return "ocr-owner-changed"
        if not self._ocr_callback("validating-focus", self._is_focused):
            return "ocr-focus-lost"
        return None

    def _recognition_state_refusal_locked(
        self,
        epoch: int,
        run_id: str | None,
        visible: bool,
        compared_frame: Frame | None = None,
    ) -> str | None:
        return next(
            (
                reason
                for refused, reason in (
                    (self.stop_event.is_set(), "ocr-stopped"),
                    (self.paused, "ocr-paused"),
                    (self.emergency_stopped, "ocr-emergency-stopped"),
                    (self.is_shutting_down, "ocr-shutting-down"),
                    (
                        compared_frame is not None
                        and compared_frame is not self.latest_frame,
                        "ocr-capture-replaced-during-validation",
                    ),
                    (epoch != self.frame_route_epoch, "ocr-epoch-changed"),
                    (run_id is not None and run_id != self.run_id, "ocr-run-changed"),
                    (visible != self.latest_frame_visible, "ocr-visibility-changed"),
                )
                if refused
            ),
            None,
        )

    def _recognition_is_current(
        self,
        purpose: str,
        recognition_owner: str | None,
        recognition_epoch: int,
        fingerprint: object,
        visible: bool,
        complete: bool,
        frame: Frame | None = None,
        run_id: str | None = None,
        *,
        diagnostics: dict[str, object] | None = None,
    ) -> bool:
        reason = self._recognition_context_refusal(purpose, recognition_owner)
        with self.state_lock:
            reason = reason or self._recognition_state_refusal_locked(
                recognition_epoch, run_id, visible, frame
            )
            if reason is None and not visible:
                reason = "ocr-frame-not-visible"
            if diagnostics is not None:
                diagnostics.update(
                    reason=reason,
                    latest_capture_id=_frame_capture_evidence(self.latest_frame)[0],
                    latest_frame_version=self.frame_version,
                )
        return reason is None

    def worker_health_snapshot(self) -> dict[str, object]:
        with self.state_lock:
            future = self.ocr_future
            error = None
            if future is None:
                state = "not-started"
            elif not future.done():
                state = "running" if future.running() else "queued"
            elif future.cancelled():
                state = "cancelled"
            else:
                error = future.exception()
                state = "failed" if error is not None else "finished"
            return {
                "worker_state": state,
                "worker_stage": self.ocr_worker_stage,
                "worker_error_type": type(error).__name__ if error else None,
                "worker_progress_age_ms": round(
                    (monotonic() - self.ocr_worker_progress_at) * 1000
                ),
                "worker_frame_version": self.processed_frame_version,
                "latest_frame_version": self.frame_version,
            }

    def _ocr_progress(self, stage: str) -> None:
        with self.state_lock:
            self.ocr_worker_stage = stage
            self.ocr_worker_progress_at = monotonic()

    def _ocr_callback(
        self,
        stage: str,
        callback: Callable[_P, _R],
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> _R:
        self._ocr_progress(stage)
        return callback(*args, **kwargs)

    def _run_ocr(self, stop_event: Event) -> None:
        if self.prepare_ocr is not None:
            self._ocr_callback("preparing-ocr", self.prepare_ocr, stop_event)
        tracker = self._ocr_callback(
            "initializing-tracker", self.tracker_factory, **self.tracker_options
        )
        policy = self._ocr_callback(
            "initializing-policy",
            self.adaptive_policy_factory,
            base_interval=self.interval_seconds,
            **self.adaptive_options,
        )
        admission = _TrackerAdmissionDiagnostics(self._report_pipeline_event)
        try:
            self._consume_ocr_frames(stop_event, tracker, policy, admission)
        finally:
            admission.finish()
        self._ocr_progress("flushing")
        if not self.stop_event.is_set() and not self.is_shutting_down:
            tracker = self.reading_session.tracker if self.reading_session else tracker
            self._ocr_callback(
                "scheduling-flush",
                self._schedule_tracked_chunks,
                tracker,
                self._ocr_callback("flushing-tracker", tracker.flush),
            )
        self._ocr_progress("finished")

    def _consume_ocr_frames(
        self,
        stop_event: Event,
        tracker: IncrementalDialogTracker,
        policy: _CapturePolicy,
        admission: _TrackerAdmissionDiagnostics,
    ) -> None:
        session: ReadingSession | None = None
        self.reading_session = None
        cached_canonical: _CanonicalRecognition | None = None
        while True:
            self._ocr_progress("waiting-for-frame")
            with self.pause_condition:
                while (
                    self.processed_frame_version >= self.frame_version
                    and not stop_event.is_set()
                ):
                    self.pause_condition.wait(timeout=self.interval_seconds)
                if stop_event.is_set():
                    break
                frame = self.latest_frame
                fingerprint = self.latest_frame_fingerprint
                visible = self.latest_frame_visible
                complete = self.latest_frame_complete
                recognition_version = self.frame_version
                recognition_capture_at = self.latest_frame_captured_at
                screen = self._observe_frame_layout_locked(frame)
                retry = self._advance_retry
                retry_observed = False
                previous_tracker = tracker
                layout = screen.tracked_layout
                if layout is not None:
                    if session is None:
                        session = ReadingSession(
                            tracker, self.tracker_factory, self.tracker_options
                        )
                        self.reading_session = session
                    tracker = session.select(layout)
                if tracker is not previous_tracker:
                    cached_canonical = None
                    self._set_generation(
                        tracker.generation + self._explicit_generation_offset
                    )
            try:
                with self.state_lock:
                    awaiting_post_advance_dialog = (
                        self.pending_auto_advance_generation is not None
                        or (
                            self.last_auto_advance_dispatched_generation
                            == self.active_generation
                            and self.failed_auto_advance_generation
                            == self.active_generation
                        )
                    )
                purpose = self._ocr_callback(
                    "reading-purpose", screen.ocr_purpose, self.ocr_purpose
                )
                if purpose is None:
                    admission.observe(
                        tracker,
                        self.run_id,
                        "visual",
                        frame,
                        recognition_version,
                        "visual-only",
                    )
                    self._ocr_callback(
                        "observing-frame",
                        self.frame_observed,
                        frame,
                        fingerprint,
                        "locked-visual-only",
                    )
                    continue
                observation = self._recognize_current_frame(
                    frame,
                    purpose,
                    fingerprint,
                    visible,
                    complete,
                    policy,
                    recognition_version,
                    recognition_capture_at,
                )
                if observation is None:
                    continue
                previous_canonical = cached_canonical
                cached_canonical = (
                    observation
                    if isinstance(observation, _CanonicalRecognition)
                    else None
                )
                if (
                    cached_canonical is not None
                    and previous_canonical is not None
                    and cached_canonical.dialog == previous_canonical.dialog
                    and cached_canonical.run_id == previous_canonical.run_id
                    and cached_canonical.epoch == previous_canonical.epoch
                ):
                    cached_canonical = replace(
                        cached_canonical,
                        observations=previous_canonical.observations + 1,
                    )
                character, text = (
                    (observation.dialog.character, observation.dialog.text)
                    if isinstance(observation, _CanonicalRecognition)
                    else observation
                )
                route_kind = "ocr"
                self._record_ocr_completion(
                    frame, recognition_version, recognition_capture_at
                )
                self._record_route_observation(
                    frame, recognition_version, recognition_capture_at, route_kind
                )
                if awaiting_post_advance_dialog:
                    self._ocr_callback("tracking-transition", tracker.expect_new_dialog)
                _, observed_at = _frame_capture_evidence(frame)
                if observed_at is None:
                    observed_at = recognition_capture_at
                if observed_at is None:
                    observed_at = monotonic()
                tracker.record_observation(character or "Narrator", text, observed_at)
                self._ocr_progress("routing")
                if (
                    cached_canonical is not None
                    and not cached_canonical.dialog.exact_match
                    and cached_canonical.observations < tracker.stability_frames
                ):
                    admission.observe(
                        tracker,
                        self.run_id,
                        route_kind,
                        frame,
                        recognition_version,
                        "waiting-stability",
                    )
                    interval = self._ocr_callback(
                        "updating-policy", policy.observe, character, text, focused=True
                    )
                    with self.state_lock:
                        self.next_capture_interval = interval
                    continue
                self._ocr_callback(
                    "observing-transition",
                    self._observe_pending_transition_text,
                    character,
                    text,
                )
                if not text:
                    self._ocr_callback(
                        "tracking-empty", tracker.observe, character or "Narrator", ""
                    )
                    self._update_dialog_ready(tracker, self.active_generation)
                silent_id = screen.silent_event_id
                routed_observation = (
                    SilentDialogRoute(silent_id)
                    if silent_id
                    else self._ocr_callback(
                        "routing-observation", self._report_observation, character, text
                    )
                )
                if routed_observation is None:
                    admission.observe(
                        tracker,
                        self.run_id,
                        route_kind,
                        frame,
                        recognition_version,
                        "routing-held",
                    )
                    interval = self._ocr_callback(
                        "updating-policy", policy.observe, character, text, focused=True
                    )
                    with self.state_lock:
                        self.next_capture_interval = interval
                    continue
                if isinstance(routed_observation, SilentDialogRoute):
                    silent_route = routed_observation
                    character, text = None, ""
                elif isinstance(routed_observation, CanonicalDialogRoute):
                    silent_route = None
                    character = routed_observation.character
                    text = routed_observation.text
                else:
                    silent_route = None
                    character, text = routed_observation
                frame_already_routed, cached_canonical = self._bind_observed_route(
                    tracker,
                    character,
                    text,
                    cached_canonical,
                    frame,
                    fingerprint,
                    route_kind,
                )
                line_id = (
                    self._ocr_callback(
                        "resolving-line", self.line_id_resolver, character, text
                    )
                    if silent_route is None
                    else None
                )
                if (
                    session is not None
                    and session.adjacent_tracker is not None
                    and silent_route is None
                ):
                    canonical_id = line_id
                    if (
                        canonical_id is None
                        and cached_canonical is not None
                        and (character, text)
                        == (
                            cached_canonical.dialog.character,
                            cached_canonical.dialog.text,
                        )
                        and cached_canonical.run_id == self.run_id
                        and cached_canonical.epoch == self.frame_route_epoch
                        and cached_canonical.is_current(self.frame_route_epoch)
                    ):
                        canonical_id = cached_canonical.dialog.line_id
                    previous_tracker = tracker
                    tracker = session.coalesce(text, canonical_id)
                    if tracker is not previous_tracker:
                        character = tracker.character or character
                        tracker.record_observation(
                            character or "Narrator", text, observed_at
                        )
                if not frame_already_routed:
                    self._ocr_callback(
                        "publishing-route",
                        self.frame_routed,
                        frame,
                        fingerprint,
                        route_kind,
                        character,
                        text,
                    )
                replacement = (
                    self._replace_unheard_candidate(
                        tracker, cached_canonical, character, text
                    )
                    if silent_route is None
                    and not isinstance(routed_observation, CanonicalDialogRoute)
                    else None
                )
                if silent_route is not None:
                    self._ocr_callback(
                        "tracking-silent", tracker.observe_silent, silent_route.event_id
                    )
                    chunks: list[SpeechChunk] | None = []
                elif replacement is not None:
                    chunks = replacement
                else:
                    chunks = self._track_routed_dialog(
                        tracker,
                        character,
                        text,
                        cached_canonical,
                        line_id,
                    )
                admission.observe(
                    tracker, self.run_id, route_kind, frame, recognition_version
                )
                if chunks is not None:
                    self._ocr_callback(
                        "scheduling-speech",
                        self._schedule_tracked_chunks,
                        tracker,
                        chunks,
                    )
                interval = self._ocr_callback(
                    "updating-policy", policy.observe, character, text, focused=True
                )
                with self.state_lock:
                    self.next_capture_interval = interval
                    request_generation = self._advance_requested_generation
                    request_at = self._advance_requested_at
                    request_serial = self._auto_advance_timer_serial
                if (
                    request_generation is not None
                    and request_at is not None
                    and recognition_capture_at is not None
                    and recognition_capture_at >= request_at
                ):
                    self._dispatch_auto_advance(
                        request_generation,
                        request_serial,
                        dialog=self._retry_dialog(tracker, observation),
                    )
                elif (
                    retry is not None
                    and visible
                    and retry.context(frame) == retry.capture_context
                    and self._retry_dialog(tracker, observation) == retry.dialog
                ):
                    with self.state_lock:
                        retry_observed = self._advance_retry is retry
                        ready = retry_observed and retry.observe(
                            frame, recognition_capture_at
                        )
                    if ready:
                        retry_observed = False
                        self._dispatch_auto_advance(
                            self.active_generation, request_serial, retry=retry
                        )
            except Exception as error:
                self._ocr_callback("reporting-error", self.report_error, error)
                with self.state_lock:
                    self.next_capture_interval = self.interval_seconds
            finally:
                with self.pause_condition:
                    # Including early exits for hidden, uncertain, incomplete or
                    # stale frames. A later return to the same words cannot rearm it.
                    if not retry_observed and self._advance_retry is retry:
                        self._advance_retry = None
                    self.processed_frame_version = recognition_version
                    self.pause_condition.notify_all()

    @staticmethod
    def _retry_dialog(
        tracker: IncrementalDialogTracker,
        observation: Observation | _CanonicalRecognition,
    ) -> RecognizedDialog | None:
        if not tracker.is_idle_complete():
            return None
        character: str | None
        if isinstance(observation, _CanonicalRecognition):
            dialog = observation.dialog
            if (
                not dialog.exact_match
                or dialog.line_id != tracker.canonical_line_id
                or (
                    dialog.observed_text is not None
                    and " ".join(dialog.observed_text.split()) != dialog.text
                )
            ):
                return None
            character, text = dialog.character, dialog.text
        else:
            character, text = observation
        if (
            not character
            or not text
            or (character, text) != (tracker.character, tracker.committed_text)
        ):
            return None
        return RecognizedDialog(character, text, tracker.canonical_line_id)

    def _bind_observed_route(
        self,
        tracker: IncrementalDialogTracker,
        character: str | None,
        text: str,
        canonical: _CanonicalRecognition | None,
        frame: Frame,
        fingerprint: FrameFingerprint,
        route_kind: str,
    ) -> tuple[bool, _CanonicalRecognition | None]:
        tracker_character = "Narrator" if character is None and text else character
        with self.state_lock:
            already_routed = frame is self.routed_frame
            changed_identity = (
                not (
                    ocr_texts_equivalent(
                        tracker_character or "", tracker.character or ""
                    )
                    and ocr_texts_equivalent(
                        text, tracker.latest_text, punctuation_fallback=True
                    )
                )
                or canonical is not None
                and canonical.dialog.line_id is not None
                and canonical.dialog.line_id != tracker.canonical_line_id
            )
            if changed_identity:
                self.dialog_ready_generation = None
                # Until the tracker accepts a replacement this can be a single
                # noisy frame. A posted key still needs its confirmation timer.
                if self.pending_auto_advance_generation is None:
                    self._cancel_auto_advance_locked()
                else:
                    self._advance_retry = None
            previous_epoch = self.frame_route_epoch
            if (
                canonical is not None
                and (character, text)
                == (canonical.dialog.character, canonical.dialog.text)
                and self._recognition_state_refusal_locked(
                    canonical.epoch, canonical.run_id, True, frame
                )
                is None
            ):
                # Routing may advance the story owner; OCR was validated before it.
                self._fully_observed_dialog = canonical.dialog
            self._accept_routed_frame_locked(fingerprint, frame)
            canonical = (
                replace(canonical, epoch=self.frame_route_epoch)
                if canonical is not None and canonical.epoch == previous_epoch
                else canonical
            )
        return already_routed, canonical

    def _track_routed_dialog(
        self,
        tracker: IncrementalDialogTracker,
        character: str | None,
        text: str,
        canonical: _CanonicalRecognition | None,
        line_id: str | None,
    ) -> list[SpeechChunk] | None:
        if (
            line_id is None
            and canonical is not None
            and (character, text)
            == (
                canonical.dialog.character,
                canonical.dialog.text,
            )
        ):
            with self.state_lock:
                epoch = self.frame_route_epoch
            current_identity = (
                canonical.run_id == self.run_id
                and canonical.epoch == epoch
                and canonical.is_current(epoch)
            )
            with self.state_lock:
                pending_correction = bool(
                    canonical.dialog.line_id is not None
                    and canonical.dialog.allow_unheard_replacement
                    and tracker.canonical_line_id is None
                    and tracker.committed_text
                    and tracker._texts_are_related(tracker.committed_text, text)
                    and self.active_generation not in self.pcm_admitted_generations
                    and any(
                        chunk.generation == self.active_generation
                        and chunk.line_id is None
                        for chunk in self.speech_futures.values()
                    )
                )
            if current_identity and not pending_correction:
                if canonical.dialog.line_id is None:
                    return self._ocr_callback(
                        "tracking-complete",
                        tracker.observe_complete,
                        canonical.dialog.character,
                        text,
                    )
                if (
                    canonical.dialog.line_id in tracker.accepted_line_ids
                    and canonical.dialog.line_id != tracker.canonical_line_id
                ):
                    return None
                previous_id = tracker.canonical_line_id
                chunks = self._ocr_callback(
                    "tracking-identified",
                    tracker.observe_identified,
                    canonical.dialog.character,
                    text,
                    canonical.dialog.line_id,
                    exact=True,
                )
                if (
                    not chunks
                    and previous_id is None
                    and tracker.canonical_line_id == canonical.dialog.line_id
                    and tracker.committed_text == text
                ):
                    # The tracker corrected an already spoken OCR line. Retain
                    # its identity for fresh visual checks only. The playback
                    # and its history must still describe what was heard.
                    with self.state_lock:
                        generation = (
                            tracker.generation + self._explicit_generation_offset
                        )
                        accepted = tuple(self._dialogue_chunks(generation))
                        if (
                            generation == self.active_generation
                            and len(accepted) == 1
                            and accepted[0].line_id is None
                            and accepted[0].character == character
                        ):
                            self._late_ocr_identity = replace(
                                accepted[0], text=text, line_id=canonical.dialog.line_id
                            )
                return chunks
            else:
                return None
        elif line_id is None:
            tracker_character = "Narrator" if character is None else character
            return self._ocr_callback(
                "tracking-dialogue",
                tracker.observe,
                tracker_character,
                text,
            )
        else:
            assert character is not None
            return self._ocr_callback(
                "tracking-canonical",
                tracker.observe_canonical,
                character,
                text,
                line_id,
            )

    def _recognize_current_frame(
        self,
        frame: Frame,
        purpose: str,
        fingerprint: FrameFingerprint,
        visible: bool,
        complete: bool,
        policy: _CapturePolicy,
        frame_version: int,
        captured_at: float | None,
    ) -> Observation | _CanonicalRecognition | None:
        recognition_owner = self._ocr_callback("reading-owner", self.stable_frame_owner)
        with self.state_lock:
            if (
                self._advance_retry is not None
                and self._advance_retry.owner != recognition_owner
            ):
                self._advance_retry = None
            recognition_epoch = self.frame_route_epoch
            recognition_run_id = self.run_id
            recognition_queue_epoch = self.queue_epoch
            generation = self.active_generation
        self._ocr_progress("recognizing")
        started = monotonic()
        capture_id, provenance_time = _frame_capture_evidence(frame)
        captured_at = (
            provenance_time
            if provenance_time is not None
            else optional_finite_number(captured_at)
        )
        outcome, reason, error_type = "error", None, None
        freshness: dict[str, object] = {}
        uncertainty = None
        recognized: Observation | RecognizedDialog = (None, "")
        try:
            try:
                recognized = self.recognize_frame(frame)
                character, text = (
                    (recognized.character, recognized.text)
                    if isinstance(recognized, RecognizedDialog)
                    else recognized
                )
            except OCRPreviewCancelled as error:
                outcome, error_type = "cancelled", type(error).__name__
                return None
            except OCRUncertainError as error:
                uncertainty = error
            finally:
                ocr_call_ms = (monotonic() - started) * 1000
            self._ocr_progress("validating-freshness")

            def is_current_at_epoch(epoch: int) -> bool:
                return self._recognition_is_current(
                    purpose,
                    recognition_owner,
                    epoch,
                    fingerprint,
                    visible,
                    complete,
                    frame,
                    recognition_run_id,
                    diagnostics=freshness,
                )

            is_current = partial(is_current_at_epoch, recognition_epoch)
            if not is_current():
                outcome = "stale"
                return None
            self._publish_screen_observation(
                uncertainty.result.text
                if uncertainty is not None
                else recognized.observed_text
                if isinstance(recognized, RecognizedDialog)
                and recognized.observed_text is not None
                else text,
                uncertainty is not None,
                recognition_run_id,
                recognition_queue_epoch,
            )
            if uncertainty is not None:
                self._ocr_callback(
                    "reporting-uncertainty", self.ocr_uncertain, uncertainty, is_current
                )
                interval = self._ocr_callback(
                    "updating-policy", policy.observe, None, "", focused=True
                )
                with self.state_lock:
                    self.next_capture_interval = interval
                outcome = "uncertain"
                return None
            # Accepted here means current OCR evidence, not tracker/speech admission.
            outcome, reason = "accepted", "ocr-current"
            if isinstance(recognized, RecognizedDialog):
                return _CanonicalRecognition(
                    recognized,
                    recognition_run_id,
                    recognition_epoch,
                    is_current_at_epoch,
                )
            return character, text
        except BaseException as error:
            error_type = type(error).__name__
            raise
        finally:
            completed = monotonic()
            refusal = freshness.pop("reason", None)
            if outcome == "stale":
                reason = refusal if isinstance(refusal, str) else "ocr-not-current"
            self._report_pipeline_event(
                "ocr-attempt",
                generation,
                completed,
                run_id=recognition_run_id,
                capture_id=capture_id,
                frame_version=frame_version,
                started_monotonic=started,
                completed_monotonic=completed,
                frame_age_ms=(started - captured_at) * 1000
                if captured_at is not None
                else None,
                ocr_call_ms=ocr_call_ms,
                attempt_ms=(completed - started) * 1000,
                outcome=outcome,
                reason=reason,
                error_type=error_type,
                ocr_confidence=uncertainty.result.confidence if uncertainty else None,
                minimum_confidence=uncertainty.minimum_confidence
                if uncertainty
                else None,
                **freshness,
            )

    def _publish_screen_observation(
        self, text: str, uncertain: bool, run_id: str, queue_epoch: int
    ) -> None:
        with self.state_lock:
            self._screen_observation_serial += 1
            serial = self._screen_observation_serial

        def is_active() -> bool:
            with self.state_lock:
                return bool(
                    self.run_id == run_id
                    and self.queue_epoch == queue_epoch
                    and self._screen_observation_serial == serial
                    and not self.stop_event.is_set()
                    and not self.paused
                    and not self.emergency_stopped
                    and not self.is_shutting_down
                )

        try:
            self._ocr_callback(
                "publishing-screen-observation",
                self.screen_observed,
                ScreenObservation(text, uncertain, is_active, self),
            )
        except Exception as error:
            try:
                self.report_error(error)
            except Exception:
                # Display feedback must not interrupt recognition or speech.
                pass

    def _accept_routed_frame_locked(
        self, fingerprint: FrameFingerprint, frame: Frame | None = None
    ) -> None:
        self.observation_uncertain = False
        self.routed_frame = self.latest_frame if frame is None else frame
        self.routed_frame_fingerprint = fingerprint
        self.frame_route_epoch += 1

    def _is_focused(self) -> bool:
        try:
            focused = bool(self.focus_probe())
        except Exception as error:
            with self.state_lock:
                report_failure = not self.focus_probe_failed
                self.focus_probe_failed = True
            if report_failure:
                self.report_error(error)
            return False
        with self.state_lock:
            self.focus_probe_failed = False
        return focused

    def _set_generation(self, generation: int) -> None:
        confirmed_advance = None
        with self.pause_condition:
            previous_generation = self.active_generation
            changed = generation != previous_generation
            self.active_generation = generation
            if self.suppressed_generation != generation:
                self.suppressed_generation = None
            if changed:
                self.unheard_candidate = None
                self._confirmed_advance_origin_generation = None
                self.failed_auto_advance_generation = None
                self._click_recheck_generation = None
                self.auto_advance_focus_wait_generation = None
                self.auto_advance_visual_wait_generation = None
                waiting_for_cursor = (
                    self.pending_auto_advance_generation is not None
                    and self._requires_cursor_confirmation
                )
                if waiting_for_cursor:
                    # Layout trackers can change before OCR identifies a successor.
                    # Keep the original confirmation deadline, never repeat its key.
                    self._advance_retry = None
                elif self.pending_auto_advance_generation == previous_generation:
                    # The new frame can change before it yields a usable OCR result.
                    self._confirmed_advance_origin_generation = previous_generation
                    confirmed_advance = (
                        previous_generation,
                        self.auto_advance_attempts,
                    )
                    self.pending_auto_advance_generation = None
                    self.auto_advance_attempts = 0
                    self.pipeline_metrics = replace(
                        self.pipeline_metrics, last_auto_advance_at=monotonic()
                    )
                self.dialog_ready_generation = None
                self.auto_advance_blocked_generation = None
                self.auto_advance_block_reason = None
                if not waiting_for_cursor:
                    self._cancel_auto_advance_locked()
                self.pause_condition.notify_all()
            metrics = self.pipeline_metrics
        if changed and generation > 0:
            for stage, occurred_at in (
                ("capture", metrics.last_route_capture_at or metrics.last_capture_at),
                (
                    "ocr",
                    metrics.last_route_ocr_at
                    if metrics.last_route_kind is not None
                    else metrics.last_ocr_at,
                ),
                ("stable-text", monotonic()),
            ):
                if occurred_at is not None:
                    self._report_pipeline_event(
                        stage,
                        generation,
                        occurred_at,
                        capture_id=(
                            metrics.last_ocr_capture_id
                            if stage == "ocr"
                            else metrics.last_route_capture_id
                        ),
                        frame_version=(
                            metrics.last_ocr_frame_version
                            if stage == "ocr"
                            else metrics.last_route_frame_version
                        ),
                        visibility_provenance=(
                            "canonical-visual-frame"
                            if metrics.last_route_kind == "canonical"
                            else "recognized-captured-frame"
                        ),
                    )
        if confirmed_advance is not None:
            confirmed_generation, attempt = confirmed_advance
            self._report_pipeline_event(
                "confirmed-next-dialogue",
                confirmed_generation,
                monotonic(),
                attempt=attempt,
            )
            self._report_auto_advance_state(
                "confirmed",
                confirmed_generation,
                attempt,
            )

    def _admit_chunk(self, chunk: SpeechChunk) -> SpeechChunk | None:
        with self.state_lock:
            admitted = self.accepted_chunks.get(chunk.playback_id)
            if admitted is not None:
                return admitted
            if (
                chunk.playback_id in self.pending_admission_ids
                or chunk.playback_id in self.cancelled_chunk_ids
                or chunk.run_id not in (None, self.run_id)
                or chunk.generation < self.active_generation
                or self.suppressed_generation == chunk.generation
                or self.emergency_stopped
                or self.is_shutting_down
            ):
                return None
            queue_epoch = self.queue_epoch
            self.pending_admission_ids.add(chunk.playback_id)
            chunk = replace(
                chunk,
                run_id=self.run_id,
                capture_id=chunk.capture_id
                or self.pipeline_metrics.last_route_capture_id,
            )
        # Controller callbacks may acquire the story lock.
        playback_id = chunk.playback_id
        try:
            accepted = self.accept_chunk(chunk)
        except BaseException:
            with self.state_lock:
                self.pending_admission_ids.discard(playback_id)
            raise
        with self.state_lock:
            self.pending_admission_ids.discard(playback_id)
            if accepted is None:
                return None
            chunk = accepted
            rejected = (
                queue_epoch != self.queue_epoch
                or chunk.run_id != self.run_id
                or chunk.generation < self.active_generation
                or self.suppressed_generation == chunk.generation
                or self.emergency_stopped
                or self.is_shutting_down
            )
            if not rejected:
                self.accepted_chunks[chunk.playback_id] = chunk
                self._confirmed_advance_origin_generation = None
        if rejected:
            self.reject_chunk(chunk)
            return None
        return chunk

    def _schedule(self, chunks: Iterable[SpeechChunk]) -> None:
        for candidate in chunks:
            chunk = self._admit_chunk(candidate)
            if chunk is None:
                continue
            with self.pause_condition:
                if (
                    self.emergency_stopped
                    or self.is_shutting_down
                    or chunk.playback_id in self.cancelled_chunk_ids
                    or chunk.playback_id in self.scheduled_playback_ids
                ):
                    continue
                if (
                    chunk.generation in self.sealed_generations
                    and not chunk.explicit_replay
                ):
                    self.completed_playback_ids.add(chunk.playback_id)
                    self._report_pipeline_event(
                        "late-chunk-suppressed",
                        chunk.generation,
                        monotonic(),
                        chunk_id=chunk.chunk_id,
                        chunk_ordinal=chunk.ordinal,
                        chunk_characters=len(chunk.text),
                    )
                    continue
                if self.suppressed_generation == chunk.generation:
                    continue
                if self.paused:
                    if not any(
                        pending.playback_id == chunk.playback_id
                        for pending in self.paused_chunks
                    ):
                        self.paused_chunks.append(chunk)
                else:
                    self._defer_chunk_locked(chunk)
                self._record_speech_metrics_locked(sentence_ready=True)
        self._schedule_prepared_if_possible()
        self._schedule_deferred_if_possible()

    def _speech_finished(self, future: Future[None]) -> None:
        with self.state_lock:
            chunk = self.speech_futures.pop(future, None)
            if self.playback_future is future:
                self.playback_future = None
            if chunk is not None:
                self.completed_playback_ids.add(chunk.playback_id)
            self._record_speech_metrics_locked(playback=True)
        self._schedule_prepared_if_possible()
        self._schedule_deferred_if_possible()
        self._maybe_auto_advance()

    def _prepare_if_current(self, chunk: SpeechChunk) -> object | None:
        token = audio_lifecycle_context.set(self._chunk_context(chunk))
        try:
            return self._prepare_current_chunk(chunk)
        finally:
            audio_lifecycle_context.reset(token)

    def _chunk_context(self, chunk: SpeechChunk) -> dict[str, object]:
        return {
            "run_id": chunk.run_id or self.run_id,
            "playback_id": chunk.playback_id,
            "generation": chunk.generation,
            "chunk_id": chunk.chunk_id,
            "capture_id": chunk.capture_id,
        }

    def _prepare_current_chunk(self, chunk: SpeechChunk) -> object | None:
        if not self.wait_until_playable(chunk):
            return None
        if chunk.chunk_id is not None:
            with self.state_lock:
                if chunk.chunk_id in self.prepared_chunk_ids:
                    duplicate = True
                else:
                    self.prepared_chunk_ids.add(chunk.chunk_id)
                    duplicate = False
            if duplicate:
                self._report_pipeline_event(
                    "duplicate-chunk-suppressed",
                    chunk.generation,
                    monotonic(),
                    chunk_id=chunk.chunk_id,
                    chunk_ordinal=chunk.ordinal,
                    chunk_characters=len(chunk.text),
                )
                return None
        with self.state_lock:
            self._record_speech_metrics_locked(generation_started=True)
        self._report_pipeline_event("generation-start", chunk.generation, monotonic())
        for attempt in (1, 2):
            try:
                return self.prepare_chunk(chunk)
            except Exception as error:
                self.report_error(error)
            if attempt == 1 and self.wait_until_playable(chunk):
                self._report_pipeline_event(
                    "generation-start",
                    chunk.generation,
                    attempt=2,
                    outcome="retrying",
                    chunk_id=chunk.chunk_id,
                )
                continue
            with self.state_lock:
                self.prepared_chunk_ids.discard(chunk.chunk_id)
            reason = (
                "Audio preparation failed after retry; restart reading to retry "
                "this dialogue"
            )
            if attempt == 2 and self.block_auto_advance_for_generation(
                chunk.generation, reason
            ):
                self._report_pipeline_event(
                    "auto-advance-withheld",
                    chunk.generation,
                    attempt=2,
                    outcome="failed",
                    reason="audio-preparation-failed",
                    chunk_id=chunk.chunk_id,
                )
                self._report_auto_advance_state(
                    "preparation-failed", chunk.generation, 2
                )
            return None

        return None

    def _preparation_finished(self, future: Future[object | None]) -> None:
        with self.state_lock:
            chunk = self.speech_futures.get(future)
            self._record_speech_metrics_locked(
                synthesis=True,
                first_pcm=self.first_pcm_on_prepare,
            )
        prepared = None
        try:
            if chunk is not None and not future.cancelled():
                prepared = future.result()
        except Exception as error:
            self.report_error(error)
        with self.state_lock:
            if (
                chunk is not None
                and prepared is not None
                and self._owns_chunk(chunk)
                and chunk.playback_id not in self.cancelled_chunk_ids
                and self.suppressed_generation != chunk.generation
            ):
                self.prepared_results[future] = prepared
            else:
                self.speech_futures.pop(future, None)
                if chunk is not None:
                    self.completed_playback_ids.add(chunk.playback_id)
        self._schedule_prepared_if_possible()
        self._schedule_deferred_if_possible()

    def _schedule_prepared_if_possible(self) -> None:
        with self.pause_condition:
            for future in tuple(self.prepared_results):
                pending = self.speech_futures.get(future)
                if pending is None or (
                    pending.playback_id in self.cancelled_chunk_ids
                    or not self._owns_chunk(pending)
                    or self.suppressed_generation == pending.generation
                    or (
                        pending.generation in self.sealed_generations
                        and not pending.explicit_replay
                    )
                ):
                    self.prepared_results.pop(future, None)
                    self.speech_futures.pop(future, None)
                    if pending is not None:
                        self.completed_playback_ids.add(pending.playback_id)
            if self.paused or self.playback_future is not None:
                return
            chunk = next(
                (
                    pending
                    for pending in self.accepted_chunks.values()
                    if pending.playback_id not in self.completed_playback_ids
                    and pending.playback_id not in self.cancelled_chunk_ids
                ),
                None,
            )
            if chunk is None:
                return
            prepared_future = next(
                (
                    future
                    for future, pending in self.speech_futures.items()
                    if pending is chunk and future in self.prepared_results
                ),
                None,
            )
            if prepared_future is None:
                return
            prepared = self.prepared_results.pop(prepared_future)
            self.speech_futures.pop(prepared_future, None)
            failure = None
            try:
                future = self.playback_executor.submit(
                    self._play_if_current, chunk, prepared
                )
            except Exception as error:
                self.completed_playback_ids.add(chunk.playback_id)
                failure = error
            else:
                self.playback_future = future
                self.speech_futures[future] = chunk
            self._record_speech_metrics_locked()
        if failure is not None:
            self.reject_chunk(chunk)
            self.report_error(failure)
            self._schedule_prepared_if_possible()
            self._schedule_deferred_if_possible()
        else:
            future.add_done_callback(self._speech_finished)

    def _play_if_current(self, chunk: SpeechChunk, prepared: object) -> None:
        token = audio_lifecycle_context.set(self._chunk_context(chunk))
        admission_token = pcm_admission_context.set(
            PcmAdmission(lambda: self.claim_first_pcm(chunk))
        )
        pause_token = playback_pause_context.set(self.playback_pause)
        try:
            self._play_current_chunk(chunk, prepared)
        finally:
            playback_pause_context.reset(pause_token)
            pcm_admission_context.reset(admission_token)
            audio_lifecycle_context.reset(token)

    def _play_current_chunk(self, chunk: SpeechChunk, prepared: object) -> None:
        from vntts.audio.playback import PreparedPlayback
        from vntts.reading.audio_routes import (
            GeneratedAudioRoute,
            LiveFallbackRoute,
            LiveTTSRoute,
            SourceAudioRoute,
        )

        if not self.wait_until_playable(chunk):
            return
        with self.state_lock:
            self.current_chunk = chunk
            self.last_spoken_chunk = chunk
            metrics = self.pipeline_metrics
            self.current_chunk_pipeline_origins = {
                "from_text_visible_ms": metrics.last_text_visible_at,
                "from_ocr_stable_ms": metrics.last_ocr_stable_at,
                "from_generation_started_ms": metrics.last_generation_started_at,
                "from_playback_started_ms": monotonic(),
                "from_canonical_full_text_ms": (
                    metrics.last_canonical_full_text_at
                    if metrics.last_canonical_full_text_generation == chunk.generation
                    else None
                ),
            }
            self._record_speech_metrics_locked(playback_started=True)
        self._report_pipeline_event(
            "playback-start",
            chunk.generation,
            measurement="dispatch",
            timing_provenance="measured",
        )
        if self.first_pcm_on_prepare and not isinstance(
            prepared,
            (
                GeneratedAudioRoute,
                LiveFallbackRoute,
                LiveTTSRoute,
                SourceAudioRoute,
                PreparedPlayback,
            ),
        ):
            self._report_pipeline_event(
                "first-pcm",
                chunk.generation,
                monotonic(),
                chunk_id=chunk.chunk_id,
                chunk_ordinal=chunk.ordinal,
                chunk_characters=len(chunk.text),
            )

        def playback_started() -> None:
            self.record_playback_start(chunk)

        completed = False
        try:
            with observe_playback_start(playback_started):
                completed = self.play_prepared(chunk, prepared) is not False
        except PcmAdmissionRejected:
            pass
        except Exception as error:
            self.report_error(error)
        finally:
            if completed:
                self.wait_until_playable(chunk)
            with self.state_lock:
                self._record_speech_metrics_locked(playback_completed=True)
                if self.current_chunk is chunk:
                    # A short line can finish between two UI refreshes.
                    if completed and self.is_playback_current(chunk):
                        self.last_completed_chunk = chunk
                        if self.reading_session is not None:
                            self.reading_session.finish_part(chunk)
                    self.current_chunk = None
                    self.current_chunk_pipeline_origins = None
            self.finish_audible_playback(chunk)
            self._report_pipeline_event(
                "playback-completion",
                chunk.generation,
                monotonic(),
                chunk_id=chunk.chunk_id,
                chunk_ordinal=chunk.ordinal,
                chunk_characters=len(chunk.text),
            )

    def _report_observation(
        self, character: str | None, text: str
    ) -> DialogRoute | None:
        if character is None and not text:
            if self.last_observation is not None:
                decision = self.dialog_observed("Narrator", "")
                if decision is False:
                    self.deferred_observation = (None, "")
                    self.last_accepted_observation = None
                    return None
            self.last_observation = None
            self.last_accepted_observation = None
            self.deferred_observation = None
            return (None, "")
        observation = (character, " ".join((text or "").split()))
        if (
            observation == self.last_observation
            and observation != self.deferred_observation
        ):
            return self.last_accepted_observation or observation
        self.last_observation = observation
        if text:
            with self.state_lock:
                self._record_speech_metrics_locked(text_visible=True)
        decision = self.dialog_observed(*observation)
        if decision is False:
            self.deferred_observation = observation
            self.last_accepted_observation = None
            return None
        routed: DialogRoute
        if isinstance(decision, (SilentDialogRoute, CanonicalDialogRoute)):
            routed = decision
        elif isinstance(decision, tuple) and len(decision) == 2:
            routed = (decision[0], " ".join((decision[1] or "").split()))
        else:
            routed = observation
        self.deferred_observation = None
        self.last_accepted_observation = routed
        return routed

    def _interrupt_speech(self) -> bool:
        try:
            return bool(self.interrupt_speech())
        except Exception as error:
            self.report_error(error)
            return False

    def _schedule_tracked_chunks(
        self, tracker: IncrementalDialogTracker, chunks: Iterable[SpeechChunk]
    ) -> None:
        with self.state_lock:
            if self.stop_event.is_set() or self.is_shutting_down:
                return
            offset = self._explicit_generation_offset
            generation = tracker.generation + offset
            session = self.reading_session
            if session is not None:
                scheduled = session.bind_chunks(tracker, chunks, offset)
            else:
                scheduled = (
                    replace(chunk, generation=chunk.generation + offset)
                    for chunk in chunks
                )
            self._set_generation(generation)
        self._schedule(scheduled)
        self._update_dialog_ready(tracker, generation)

    def _update_dialog_ready(
        self, tracker: IncrementalDialogTracker, generation: int
    ) -> None:
        with self.state_lock:
            if generation != self.active_generation:
                return
            self.dialog_ready_generation = (
                generation
                if tracker.is_idle_complete()
                and self._layout_navigation_allowed_locked()
                and (
                    self.reading_session is None
                    or self.reading_session.can_advance(
                        tracker,
                        fresh=self._fresh_layout_confirmation_locked(),
                    )
                )
                else None
            )
            if (
                self.dialog_ready_generation is None
                and self.pending_auto_advance_generation is None
            ):
                self._cancel_auto_advance_locked()
        self._maybe_auto_advance()

    def _fresh_layout_confirmation_locked(self) -> bool:
        return bool(
            self.latest_frame is not None
            and self.routed_frame is self.latest_frame
            and self.latest_frame_visible
            and self.latest_frame_complete
            and not self.observation_uncertain
        )

    def _auto_advance_gate_details_locked(
        self, timer_serial: int | None = None
    ) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "active_generation": self.active_generation,
            "dialog_ready_generation": self.dialog_ready_generation,
            "pending_auto_advance_generation": self.pending_auto_advance_generation,
            "failed_auto_advance_generation": self.failed_auto_advance_generation,
            "blocked_generation": self.auto_advance_blocked_generation,
            "suppressed_generation": self.suppressed_generation,
            "auto_advance_enabled": self.auto_advance is not None,
            "already_dispatched": (
                self.last_auto_advance_dispatched_generation == self.active_generation
            ),
            "timer_pending": self.auto_advance_timer is not None,
            "timer_serial": timer_serial,
            "current_timer_serial": self._auto_advance_timer_serial,
            "frame_version": self.frame_version,
            "processed_frame_version": self.processed_frame_version,
            "frame_route_epoch": self.frame_route_epoch,
            "routed_latest_equal": (
                self.routed_frame_fingerprint == self.latest_frame_fingerprint
            ),
            "routed_frame_present": self.routed_frame_fingerprint is not None,
            "latest_frame_present": self.latest_frame_fingerprint is not None,
            "visible": self.latest_frame_visible,
            "completion_cue": self.latest_frame_complete,
            "observation_uncertain": self.observation_uncertain,
            "current_chunk_present": self.current_chunk is not None,
            "speech_future_count": len(self.speech_futures),
            "deferred_chunk_present": bool(self.deferred_chunks),
            "paused": self.paused,
            "emergency_stopped": self.emergency_stopped,
            "shutting_down": self.is_shutting_down,
            "stop_requested": self.stop_event.is_set(),
        }

    def _report_auto_advance_gate(
        self,
        generation: int,
        reason: str,
        details: dict[str, object] | None = None,
        *,
        focused: bool | None = None,
    ) -> None:
        reason = reason if reason in CONTINUATION_GATE_REASONS else "callback-blocked"
        now = monotonic()
        with self.state_lock:
            if details is None:
                details = self._auto_advance_gate_details_locked()
            previous = self._auto_advance_gate_reports.get(reason)
            if (
                previous is not None
                and previous[:2] == (details["run_id"], generation)
                and now - previous[2] < 1.0
            ):
                return
            self._auto_advance_gate_reports[reason] = details["run_id"], generation, now
            if len(self._auto_advance_gate_reports) > 16:
                oldest = next(iter(self._auto_advance_gate_reports))
                del self._auto_advance_gate_reports[oldest]
        self._report_pipeline_event(
            "auto-advance-withheld",
            generation,
            now,
            reason=reason,
            focused=focused,
            **details,
        )

    def _advance_ready_locked(self) -> bool:
        screen = observation_for(self.latest_frame)
        if not screen.can_advance_from(observation_for(self.routed_frame)):
            return False
        if self.reading_session is None:
            return not screen.uses_click
        return self.reading_session.playback_ready(screen, self.active_generation)

    def _maybe_auto_advance(self) -> None:
        with self.state_lock:
            generation = self.active_generation
            if (
                self.auto_advance is None
                or not self._advance_ready_locked()
                or self.dialog_ready_generation != generation
                or self.pending_auto_advance_generation is not None
                or self.failed_auto_advance_generation == generation
                or self.auto_advance_blocked_generation == generation
                or self.auto_advance_timer is not None
                or self._advance_requested_generation is not None
                or self.current_chunk is not None
                or self.speech_futures
                or bool(self.deferred_chunks)
                or self.paused
                or self.suppressed_generation == generation
                or self.observation_uncertain
                or self.stop_event.is_set()
            ):
                details = (
                    self._auto_advance_gate_details_locked()
                    if self.auto_advance is not None
                    else None
                )
                timer = None
            else:
                details = None
                self._auto_advance_timer_serial += 1
                timer = Timer(
                    self.auto_advance_delay_seconds,
                    self._run_auto_advance,
                    args=(generation, self._auto_advance_timer_serial),
                )
                timer.daemon = True
                self.auto_advance_timer = timer
        if timer is None:
            if self.auto_advance is not None:
                self._report_auto_advance_gate(
                    generation, "schedule-precondition", details
                )
            return
        timer.start()

    def _run_auto_advance(
        self,
        generation: int,
        timer_serial: int | None = None,
        *,
        input_origin: str = "automatic",
    ) -> None:
        if input_origin not in {"automatic", "user-diagnostic"}:
            raise ValueError("Unknown input diagnostic origin")
        if not self.require_visible_auto_advance:
            if input_origin != "automatic":
                return
            self._dispatch_auto_advance(generation, timer_serial)
            return
        with self.pause_condition:
            if (
                generation != self.active_generation
                or (input_origin == "user-diagnostic" and generation <= 0)
                or (
                    timer_serial is not None
                    and timer_serial != self._auto_advance_timer_serial
                )
                or self.auto_advance is None
                or not self._advance_ready_locked()
                or self.dialog_ready_generation != generation
                or self.pending_auto_advance_generation is not None
                or self._advance_requested_generation is not None
                or self.last_auto_advance_dispatched_generation == generation
                or self.failed_auto_advance_generation == generation
                or self.auto_advance_blocked_generation == generation
                or self.current_chunk is not None
                or self.speech_futures
                or self.deferred_chunks
                or self.suppressed_generation == generation
                or self.paused
                or self.stop_event.is_set()
            ):
                return
            timer = self.auto_advance_timer
            self.auto_advance_timer = None
            if timer is not None:
                timer.cancel()
            if input_origin == "user-diagnostic":
                self._auto_advance_timer_serial += 1
            self._advance_input_origin = input_origin
            self._advance_requested_generation = generation
            self._advance_requested_at = monotonic()
            self._advance_requested_frame = self.routed_frame
            self.pause_condition.notify_all()

    def _can_dispatch_locked(
        self, generation: int, retry: _AdvanceRetry | None
    ) -> bool:
        if (
            self.auto_advance is None
            or generation != self.active_generation
            or not self._advance_ready_locked()
            or self.failed_auto_advance_generation == generation
            or self.auto_advance_blocked_generation == generation
            or self.suppressed_generation == generation
            or self.paused
            or self.emergency_stopped
            or self.is_shutting_down
            or self.stop_event.is_set()
            or self.observation_uncertain
            or self.current_chunk is not None
            or self.speech_futures
            or self.deferred_chunks
        ):
            return False
        if retry is None:
            return (
                self.dialog_ready_generation == generation
                and self.last_auto_advance_dispatched_generation != generation
            )
        return (
            self._advance_retry is retry
            and self.pending_auto_advance_generation == generation
            and self.auto_advance_attempts == 1
            and self.latest_frame_visible
            and self.routed_frame is self.latest_frame
            and not self.pending_transition_seen
            and not self.pending_transition_hidden
        )

    def _dispatch_auto_advance(
        self,
        generation: int,
        timer_serial: int | None = None,
        *,
        dialog: RecognizedDialog | None = None,
        retry: _AdvanceRetry | None = None,
    ) -> None:
        reason = None
        with self.state_lock:
            if (
                timer_serial is not None
                and timer_serial != self._auto_advance_timer_serial
            ):
                reason = "stale-auto-advance-timer"
            else:
                if retry is None:
                    self.auto_advance_timer = None
                if not self._can_dispatch_locked(generation, retry):
                    reason = "dispatch-precondition"
            details = (
                self._auto_advance_gate_details_locked(timer_serial)
                if reason is not None
                else None
            )
        if reason is not None:
            self._report_auto_advance_gate(generation, reason, details)
            return
        focused = self._is_focused()
        with self.state_lock:
            if (
                (
                    timer_serial is not None
                    and timer_serial != self._auto_advance_timer_serial
                )
                or generation != self.active_generation
                or self.paused
                or self.stop_event.is_set()
            ):
                invalidated = self._auto_advance_gate_details_locked(timer_serial)
            else:
                invalidated = None
        if invalidated is not None:
            self._report_auto_advance_gate(
                generation, "ownership-changed-after-focus", invalidated
            )
            return
        if not focused:
            if retry is not None:
                return
            # A nonmodal voice prompt can own focus exactly when speech ends.
            # Keep a delayed attempt alive so returning to the game cannot
            # strand a ready dialogue forever.
            with self.state_lock:
                report_focus_wait = (
                    self.auto_advance_focus_wait_generation != generation
                )
                self.auto_advance_focus_wait_generation = generation
                focus_details = self._auto_advance_gate_details_locked(timer_serial)
            self._report_auto_advance_gate(
                generation, "game-focus-not-owned", focus_details, focused=False
            )
            if report_focus_wait:
                self._report_auto_advance_state("focus-wait", generation, 0)
            self._maybe_auto_advance()
            return
        owner = self.stable_frame_owner()
        with self.state_lock:
            routed_frame = (
                retry.first_frame
                if retry is not None
                else self._advance_requested_frame or self.routed_frame
            )
            latest_frame = self.latest_frame
            frame_version = self.frame_version
            route_epoch = self.frame_route_epoch
            run_id = self.run_id
            same_routed = False
        same_fingerprint = same_routed
        comparison_started = monotonic()
        # Keep the original route anchor: accepting successive offsets would drift.
        if (
            self.require_visible_auto_advance
            and routed_frame is not None
            and latest_frame is not None
        ):
            try:
                same_routed = self.frame_equivalent(routed_frame, latest_frame)
            except Exception as error:
                self.report_error(error)
        frame_equivalence_ms = (monotonic() - comparison_started) * 1000
        current_owner = self.stable_frame_owner()
        focused = self._is_focused()
        with self.state_lock:
            if (
                (
                    timer_serial is not None
                    and timer_serial != self._auto_advance_timer_serial
                )
                or run_id != self.run_id
                or owner != current_owner
                or (retry is not None and owner != retry.owner)
                or not self._can_dispatch_locked(generation, retry)
            ):
                invalidated = self._auto_advance_gate_details_locked(timer_serial)
            else:
                invalidated = None
            if invalidated is None:
                visual_ready = bool(
                    not self.require_visible_auto_advance
                    or (
                        focused
                        and self.latest_frame_visible
                        and same_routed
                        and frame_version == self.frame_version
                        and route_epoch == self.frame_route_epoch
                        and latest_frame is self.latest_frame
                        and not self.observation_uncertain
                    )
                )
                request = _AdvanceRequest(
                    self,
                    generation,
                    run_id,
                    self.queue_epoch,
                    self._auto_advance_timer_serial,
                    frame_version,
                    route_epoch,
                    owner,
                    retry,
                )
                report_visual_wait = (
                    not visual_ready
                    and self.auto_advance_visual_wait_generation != generation
                )
                if not visual_ready:
                    self.auto_advance_visual_wait_generation = generation
                visual_details = (
                    self._auto_advance_gate_details_locked(timer_serial)
                    if not visual_ready
                    else None
                )
        if invalidated is not None:
            self._report_auto_advance_gate(
                generation, "ownership-changed-after-render", invalidated
            )
            return
        if retry is not None and not visual_ready:
            return
        if not focused:
            self._handle_auto_advance_refusal(request, "focus-wait")
            return
        if not visual_ready:
            with self.state_lock:
                if self._advance_requested_generation == generation and (
                    timer_serial is None
                    or timer_serial == self._auto_advance_timer_serial
                ):
                    self._cancel_auto_advance_locked()
            retain_visual_wait_frames(
                routed_frame,
                latest_frame,
                run_id=run_id,
                generation=generation,
                frame_version=frame_version,
            )
            self._report_auto_advance_gate(
                generation,
                "owned-frame-not-visible-and-stable",
                visual_details,
                focused=True,
            )
            if report_visual_wait:
                self._report_auto_advance_state("visual-wait", generation, 0)
            self._maybe_auto_advance()
            return
        self._send_auto_advance(
            request,
            same_routed,
            same_fingerprint,
            frame_equivalence_ms,
            dialog=dialog,
        )

    def _send_auto_advance(
        self,
        request: _AdvanceRequest,
        same_routed: bool,
        same_fingerprint: bool,
        frame_equivalence_ms: float,
        *,
        dialog: RecognizedDialog | None = None,
    ) -> None:
        generation, retry = request.generation, request.retry
        with self.state_lock:
            if not request.can_send_locked():
                return
            release_advance = (
                self.reading_session.claim_advance(
                    self.reading_session.tracker,
                    fresh=self._fresh_layout_confirmation_locked(),
                    retry=retry is not None,
                )
                if self.reading_session is not None
                else lambda: None
            )
            if release_advance is None:
                return
            callback = retry.callback if retry else self.auto_advance
            assert callback is not None
        token = _advance_request.set(request)
        try:
            response = callback()
        except Exception as error:
            # A failed OS call may already have sent input; never repeat it.
            if retry is None:
                self._handle_auto_advance_refusal(request, "callback-blocked")
            self.report_error(error)
            return
        finally:
            _advance_request.reset(token)
        if isinstance(response, AutoAdvanceAttempt):
            advanced: object = response.dispatched
            refusal_reason = response.reason
            dispatch_id = response.dispatch_id
            retry_callback = response.retry
        else:
            advanced = response
            refusal_reason = None
            dispatch_id = None
            retry_callback = callback
        if advanced is False:
            with self.state_lock:
                if not request.current_locked():
                    release_advance()
                    return
            if retry is not None:
                # The original press still awaits confirmation and owns its lease.
                self._report_auto_advance_gate(
                    generation, refusal_reason or "callback-blocked"
                )
                return
            if (
                isinstance(response, AutoAdvanceAttempt)
                and response.retryable_before_dispatch
            ):
                # The native guard stopped before mouse-down. Re-enter normal
                # capture and OCR once, never replay the old coordinates.
                with self.state_lock:
                    if not request.current_locked():
                        release_advance()
                        return
                    recheck = (
                        self.require_visible_auto_advance
                        and self._advance_input_origin == "automatic"
                        and generation == self.active_generation
                        and self._click_recheck_generation != generation
                        and observation_for(self.latest_frame).uses_click
                    )
                    if recheck:
                        self._click_recheck_generation = generation
                        release_advance()
                        self._cancel_auto_advance_locked()
                if recheck:
                    self._report_auto_advance_gate(generation, response.reason)
                    self._maybe_auto_advance()
                    return
            self._handle_auto_advance_refusal(
                request,
                refusal_reason,
                release_advance=release_advance,
            )
            return
        with self.state_lock:
            if not request.owns_dialogue_locked():
                return
            # A sent key cannot be unsent. If Pause has already been released,
            # a newly scheduled timer still must not press the same key again.
            self.last_auto_advance_dispatched_generation = generation
            if not request.current_locked() and not self.paused:
                return
            self.auto_advance_focus_wait_generation = None
            self.auto_advance_visual_wait_generation = None
            attempt = 2 if retry is not None else 1
            if self.auto_advance_timer is not None:
                self.auto_advance_timer.cancel()
            self.auto_advance_attempts = attempt
            self._last_input_dispatch = (
                (generation, dispatch_id) if dispatch_id is not None else None
            )
            self._advance_requested_generation = None
            self._advance_requested_at = None
            self._advance_requested_frame = None
            self._reset_pending_transition(self.last_observation)
            self._advance_retry = None
            if (
                not self.paused
                and attempt == 1
                and dialog is not None
                and self._advance_input_origin == "automatic"
                and not observation_for(self.latest_frame).uses_click
                and retry_callback is not None
            ):
                self._advance_retry = _AdvanceRetry(
                    retry_callback,
                    dialog,
                    request.owner,
                    _AdvanceRetry.context(self.latest_frame),
                )
            self.pending_auto_advance_generation = generation
            self._requires_cursor_confirmation = (
                isinstance(response, AutoAdvanceAttempt)
                and response.requires_cursor_confirmation
            )
            self.pipeline_metrics = replace(
                self.pipeline_metrics,
                last_auto_advance_dispatched_at=monotonic(),
            )
            if self.paused:
                # Resume monitors the existing press without retrying it.
                return
            self._auto_advance_timer_serial += 1
            timer = Timer(
                self.auto_advance_confirmation_timeout_seconds,
                self._auto_advance_confirmation_expired,
                args=(
                    generation,
                    attempt,
                    False,
                    self._auto_advance_timer_serial,
                ),
            )
            timer.daemon = True
            self.auto_advance_timer = timer
        self._report_pipeline_event(
            "key-dispatch",
            generation,
            monotonic(),
            attempt=attempt,
            routed_frame_equivalent=bool(same_routed and not same_fingerprint),
            frame_equivalence_ms=frame_equivalence_ms,
        )
        self._report_auto_advance_state("dispatched", generation, attempt)
        timer.start()

    def _handle_auto_advance_refusal(
        self,
        request: _AdvanceRequest,
        refusal_reason: str | None,
        *,
        release_advance: Callable[[], None] = lambda: None,
    ) -> None:
        generation = request.generation
        if refusal_reason is None and not self._is_focused():
            refusal_reason = "focus-wait"
        with self.state_lock:
            if not request.current_locked():
                release_advance()
                return
            if refusal_reason == "reading-control-barrier":
                release_advance()
            elif refusal_reason == "focus-wait":
                release_advance()
                report_wait = self.auto_advance_focus_wait_generation != generation
                self.auto_advance_focus_wait_generation = generation
            elif refusal_reason == "visual-wait":
                release_advance()
                report_wait = self.auto_advance_visual_wait_generation != generation
                self.auto_advance_visual_wait_generation = generation
            else:
                self.failed_auto_advance_generation = generation
                self._cancel_auto_advance_locked()

        if refusal_reason == "reading-control-barrier":
            self._report_auto_advance_gate(generation, refusal_reason)
            return
        if refusal_reason == "focus-wait":
            self._report_auto_advance_gate(
                generation, "game-focus-lost-before-dispatch", focused=False
            )
        elif refusal_reason == "visual-wait":
            self._report_auto_advance_gate(
                generation, "canonical-full-text-not-confirmed"
            )
        else:
            self._report_auto_advance_gate(
                generation, refusal_reason or "callback-blocked"
            )
            self._report_auto_advance_state("blocked", generation, 0)
            return
        if report_wait:
            self._report_auto_advance_state(refusal_reason, generation, 0)
        self._maybe_auto_advance()

    def _awaiting_confirmation_locked(self, generation: int) -> bool:
        return self.pending_auto_advance_generation == generation and (
            generation == self.active_generation or self._requires_cursor_confirmation
        )

    def _auto_advance_confirmation_expired(
        self,
        generation: int,
        attempt: int,
        terminal: bool = False,
        timer_serial: int | None = None,
    ) -> None:
        with self.state_lock:
            if (
                timer_serial is not None
                and timer_serial != self._auto_advance_timer_serial
            ):
                return
            self.auto_advance_timer = None
            if (
                not self._awaiting_confirmation_locked(generation)
                or self.auto_advance_attempts != attempt
                or self.stop_event.is_set()
            ):
                return
            paused = self.paused
        focused = False if paused else self._is_focused()
        with self.state_lock:
            if (
                (
                    timer_serial is not None
                    and timer_serial != self._auto_advance_timer_serial
                )
                or not self._awaiting_confirmation_locked(generation)
                or self.auto_advance_attempts != attempt
                or self.stop_event.is_set()
            ):
                return
            paused = self.paused
        if paused or not focused:
            with self.state_lock:
                self._advance_retry = None
            self._schedule_auto_advance_confirmation(
                generation,
                attempt,
                terminal=terminal,
            )
            return
        with self.state_lock:
            visual_transition = self.pending_transition_seen
            typing = self.pending_transition_typing
            progress_at = self.pending_transition_progress_at
            dispatched_at = self.pipeline_metrics.last_auto_advance_dispatched_at
            dialogue_hidden = bool(
                not self.latest_frame_visible
                and self.latest_frame_captured_at is not None
                and dispatched_at is not None
                and self.latest_frame_captured_at > dispatched_at
            )
            # Capture publishes visibility before OCR can confirm the returning
            # line. Give that frame one interval to finish before warning.
            returning = (
                self.pending_transition_hidden
                and self.latest_frame_visible
                and self.processed_frame_version < self.frame_version
            )
            report_hidden = dialogue_hidden and not self.pending_transition_hidden
            self.pending_transition_hidden = dialogue_hidden
            if dialogue_hidden or returning or visual_transition or terminal:
                self._advance_retry = None
            elif self._advance_retry is not None:
                # The timer only opens the observation window. The OCR worker
                # must still admit two distinct captures made after this point.
                self._advance_retry.after = monotonic()
        if dialogue_hidden or returning:
            if report_hidden:
                self._report_auto_advance_state("dialogue-hidden", generation, attempt)
            # Disappearance can be a puzzle or a transient hide, not confirmation.
            self._schedule_auto_advance_confirmation(
                generation,
                attempt,
                delay_seconds=(
                    None
                    if terminal or returning
                    else self.auto_advance_terminal_timeout_seconds
                    - self.auto_advance_confirmation_timeout_seconds
                ),
                terminal=True,
            )
            return
        progress_recent = (
            progress_at is None
            or monotonic() - progress_at < self.auto_advance_terminal_timeout_seconds
        )
        if visual_transition and progress_recent:
            self._report_auto_advance_state(
                "typing" if typing else "recognition-wait", generation, attempt
            )
            self._schedule_auto_advance_confirmation(generation, attempt, terminal=True)
            return
        if not terminal:
            self._report_auto_advance_state("waiting", generation, attempt)
            self._schedule_auto_advance_confirmation(
                generation,
                attempt,
                delay_seconds=(
                    self.auto_advance_terminal_timeout_seconds
                    - self.auto_advance_confirmation_timeout_seconds
                ),
                terminal=True,
            )
            return
        with self.state_lock:
            if (
                not self._awaiting_confirmation_locked(generation)
                or self.auto_advance_attempts != attempt
            ):
                return
            self.failed_auto_advance_generation = self.active_generation
            self.pending_auto_advance_generation = None
            self.auto_advance_attempts = 0
            self.auto_advance_focus_wait_generation = None
            self.auto_advance_visual_wait_generation = None
        self._report_pipeline_event(
            "auto-advance-timeout",
            generation,
            monotonic(),
            attempt=attempt,
        )
        self._report_auto_advance_state(
            "successor-unavailable" if visual_transition else "failed",
            generation,
            attempt,
        )

    def _observe_pending_transition_text(
        self, character: str | None, text: str
    ) -> None:
        with self.state_lock:
            if self.pending_auto_advance_generation is None:
                return
            if not text:
                return
            # Compare to the line that received the key. last_observation
            # also includes tentative OCR results the tracker may discard.
            origin = self._transition_origin
            if origin is not None and (
                ocr_texts_equivalent(character or "", origin[0] or "")
                and ocr_texts_equivalent(text, origin[1], punctuation_fallback=True)
            ):
                self._reset_pending_transition(origin)
                return
            previous = self.pending_transition_text
            self.pending_transition_typing = bool(
                previous and text.startswith(previous) and len(text) > len(previous)
            )
            if text != previous:
                self.pending_transition_progress_at = monotonic()
            self.pending_transition_text = text
            self.pending_transition_seen = True

    def _schedule_auto_advance_confirmation(
        self,
        generation: int,
        attempt: int,
        *,
        delay_seconds: float | None = None,
        terminal: bool = False,
    ) -> None:
        with self.state_lock:
            if (
                not self._awaiting_confirmation_locked(generation)
                or self.auto_advance_timer is not None
                or self.paused
                or self.stop_event.is_set()
            ):
                return
            self._auto_advance_timer_serial += 1
            timer = Timer(
                (
                    self.auto_advance_confirmation_timeout_seconds
                    if delay_seconds is None
                    else delay_seconds
                ),
                self._auto_advance_confirmation_expired,
                args=(generation, attempt, terminal, self._auto_advance_timer_serial),
            )
            timer.daemon = True
            self.auto_advance_timer = timer
        timer.start()

    def _resume_auto_advance_confirmation(self) -> None:
        with self.state_lock:
            generation = self.pending_auto_advance_generation
            attempt = self.auto_advance_attempts
        if generation is not None and attempt:
            self._schedule_auto_advance_confirmation(generation, attempt)

    def _report_auto_advance_state(
        self, state: str, generation: int, attempt: int
    ) -> None:
        try:
            self.auto_advance_state_changed(state, generation, attempt)
        except Exception as error:
            self.report_error(error)

    def _report_pipeline_event(
        self,
        stage: str,
        generation: int,
        occurred_at: float | None = None,
        **details: object,
    ) -> None:
        context = audio_lifecycle_context.get() or {}
        if not context:
            chunk = self.last_spoken_chunk
            if (
                chunk is not None
                and chunk.generation == generation
                and chunk.run_id == self.run_id
                and stage
                in {
                    "key-input",
                    "key-dispatch",
                    "confirmed-next-dialogue",
                    "auto-advance-withheld",
                    "auto-advance-timeout",
                    "reading-control",
                }
            ):
                context = self._chunk_context(chunk)
        if stage in {"key-dispatch", "confirmed-next-dialogue", "auto-advance-timeout"}:
            with self.state_lock:
                last_dispatch = self._last_input_dispatch
            if last_dispatch is not None and last_dispatch[0] == generation:
                details.setdefault("dispatch_id", last_dispatch[1])
        details = {
            "run_id": self.run_id,
            "run_started_at": self.run_started_at,
            **context,
            **details,
        }
        details.pop("generation", None)
        try:
            self.pipeline_event_handler(
                stage,
                generation,
                monotonic() if occurred_at is None else occurred_at,
                **details,
            )
        except Exception as error:
            try:
                self.report_error(error)
            except Exception:
                # Diagnostic sinks must not change reading or mask its failure.
                pass

    def _cancel_auto_advance_locked(self) -> None:
        self._advance_retry = None
        timer = self.auto_advance_timer
        self.auto_advance_timer = None
        self._advance_requested_generation = None
        self._advance_requested_at = None
        self._advance_requested_frame = None
        self._advance_input_origin = "automatic"
        self._auto_advance_timer_serial += 1
        if timer is not None:
            timer.cancel()

    def _record_speech_metrics_locked(
        self,
        *,
        sentence_ready: bool = False,
        synthesis: bool = False,
        playback: bool = False,
        text_visible: bool = False,
        generation_started: bool = False,
        first_pcm: bool = False,
        playback_started: bool = False,
        playback_completed: bool = False,
    ) -> None:
        now = monotonic()
        depth = len(self.speech_futures) + len(self.deferred_chunks)
        metrics = self.pipeline_metrics
        self.pipeline_metrics = replace(
            metrics,
            speech_queue_depth=depth,
            max_speech_queue_depth=max(metrics.max_speech_queue_depth, depth),
            last_sentence_ready_at=(
                now if sentence_ready else metrics.last_sentence_ready_at
            ),
            last_synthesis_at=now if synthesis else metrics.last_synthesis_at,
            last_playback_at=now if playback else metrics.last_playback_at,
            last_text_visible_at=(
                (
                    metrics.last_ocr_capture_at
                    if metrics.last_ocr_capture_at is not None
                    else now
                )
                if text_visible
                else metrics.last_text_visible_at
            ),
            last_speaker_resolved_at=(
                now if text_visible else metrics.last_speaker_resolved_at
            ),
            last_ocr_stable_at=(now if sentence_ready else metrics.last_ocr_stable_at),
            last_generation_started_at=(
                now if generation_started else metrics.last_generation_started_at
            ),
            last_first_pcm_at=now if first_pcm else metrics.last_first_pcm_at,
            last_first_pcm_generation=(
                self.active_generation
                if first_pcm
                else metrics.last_first_pcm_generation
            ),
            last_playback_started_at=(
                now if playback_started else metrics.last_playback_started_at
            ),
            last_playback_completed_at=(
                now if playback_completed else metrics.last_playback_completed_at
            ),
        )

    def record_first_pcm(
        self,
        timestamp: float | None = None,
        *,
        provenance: str = "measured",
        chunk: SpeechChunk | None = None,
    ) -> None:
        occurred_at = monotonic() if timestamp is None else timestamp
        with self.state_lock:
            previous = self.pipeline_metrics
            chunk = chunk or self.current_chunk
            generation = (
                chunk.generation if chunk is not None else self.active_generation
            )
            if provenance == "measured" and generation == self.active_generation:
                self.pipeline_metrics = replace(
                    previous,
                    last_first_pcm_at=occurred_at,
                    last_first_pcm_generation=generation,
                )
            origins = self.current_chunk_pipeline_origins or {
                "from_text_visible_ms": previous.last_text_visible_at,
                "from_ocr_stable_ms": previous.last_ocr_stable_at,
                "from_generation_started_ms": previous.last_generation_started_at,
                "from_playback_started_ms": previous.last_playback_started_at,
            }
            origins = dict(origins)
            if (
                chunk is not None
                and not chunk.explicit_replay
                and chunk.first_observed_at is not None
            ):
                # The last OCR update may already contain the entire typewriter line.
                origins["from_text_visible_ms"] = chunk.first_observed_at
            if previous.last_canonical_full_text_generation == generation:
                origins["from_canonical_full_text_ms"] = (
                    previous.last_canonical_full_text_at
                )
            canonical_full_at = (
                previous.last_canonical_full_text_at
                if previous.last_canonical_full_text_generation == generation
                else None
            )
        details = (
            {
                "run_id": chunk.run_id or self.run_id,
                "playback_id": chunk.playback_id,
                "chunk_id": chunk.chunk_id,
                "chunk_ordinal": chunk.ordinal,
                "chunk_characters": len(chunk.text),
                "explicit_replay": chunk.explicit_replay,
            }
            if chunk is not None
            else {}
        )
        for name, origin in origins.items():
            if origin is not None and origin <= occurred_at:
                details[name] = round((occurred_at - origin) * 1000)
        self._report_pipeline_event(
            "first-pcm" if provenance == "measured" else "audio-onset-estimate",
            generation,
            occurred_at,
            timing_provenance=provenance,
            measurement="first-pcm-write-returned"
            if provenance == "measured"
            else "backend-offset-from-controller-dispatch",
            **details,
        )
        if (
            provenance == "measured"
            and canonical_full_at is not None
            and canonical_full_at > occurred_at
        ):
            self._report_pipeline_event(
                "canonical-full-text",
                generation,
                canonical_full_at,
                first_pcm_before_canonical_full_ms=round(
                    (canonical_full_at - occurred_at) * 1000
                ),
            )

    def record_canonical_full_text(
        self,
        *,
        line_id: str | None = None,
        timestamp: float | None = None,
    ) -> bool:
        """Record full-text confirmation after an early canonical prefix route."""
        occurred_at = monotonic() if timestamp is None else timestamp
        with self.state_lock:
            generation = self.active_generation
            if generation < 1:
                return False
            previous = self.pipeline_metrics
            self.pipeline_metrics = replace(
                previous,
                last_canonical_full_text_at=occurred_at,
                last_canonical_full_text_generation=generation,
            )
            first_pcm_at = (
                previous.last_first_pcm_at
                if previous.last_first_pcm_generation == generation
                else None
            )
        details: dict[str, object] = {"line_id": line_id} if line_id is not None else {}
        if first_pcm_at is not None and first_pcm_at <= occurred_at:
            details["first_pcm_before_canonical_full_ms"] = round(
                (occurred_at - first_pcm_at) * 1000
            )
        self._report_pipeline_event(
            "canonical-full-text",
            generation,
            occurred_at,
            **details,
        )
        return True

    def _defer_chunk_locked(self, chunk: SpeechChunk) -> None:
        if not any(
            pending.playback_id == chunk.playback_id for pending in self.deferred_chunks
        ):
            self.deferred_chunks.append(chunk)
            admission_order = {
                playback_id: index
                for index, playback_id in enumerate(self.accepted_chunks)
            }
            self.deferred_chunks = deque(
                sorted(
                    self.deferred_chunks,
                    key=lambda pending: admission_order[pending.playback_id],
                )
            )

    def _schedule_deferred_if_possible(self) -> None:
        callbacks = []
        rejected = []
        with self.pause_condition:
            while (
                self.deferred_chunks
                and not self.paused
                and len(self.speech_futures) + (self._notice_future is not None)
                < self.max_speech_jobs
            ):
                chunk = self.deferred_chunks.popleft()
                if (
                    chunk.playback_id in self.scheduled_playback_ids
                    or chunk.playback_id in self.cancelled_chunk_ids
                    or not self._owns_chunk(chunk)
                    or self.suppressed_generation == chunk.generation
                    or self.emergency_stopped
                    or self.is_shutting_down
                ):
                    continue
                self.scheduled_playback_ids.add(chunk.playback_id)
                try:
                    future = self.speech_executor.submit(
                        self._prepare_if_current, chunk
                    )
                except Exception as error:
                    self.completed_playback_ids.add(chunk.playback_id)
                    rejected.append((chunk, error))
                else:
                    self.speech_futures[future] = chunk
                    callbacks.append(future)
                self._record_speech_metrics_locked()
        for future in callbacks:
            future.add_done_callback(self._preparation_finished)
        for chunk, rejected_error in rejected:
            self.reject_chunk(chunk)
            self.report_error(rejected_error)
