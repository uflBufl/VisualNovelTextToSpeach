from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import ExitStack
from functools import partial
from threading import TIMEOUT_MAX, Condition, Event, Lock, RLock
from time import monotonic
from typing import NamedTuple, ParamSpec, Protocol, TypeVar
from uuid import uuid4

from vntts.audio.control import PlaybackPause
from vntts.cleanup import attempt_cleanup, cleanup_on_exit
from vntts.dialog_capture import OCRUncertainError
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.advance.coordinator import LiveAdvance
from vntts.reading.controls import PlaybackControls
from vntts.reading.documents import ReadingDocument
from vntts.reading.frames import (
    Frame,
    FrameFingerprint,
    FrameSnapshot,
    ReaderFrames,
)
from vntts.reading.limits import (
    positive_count,
    positive_wait_seconds,
    wait_timeout_seconds,
)
from vntts.reading.live_ocr.contracts import (
    CanonicalDialogRoute,
    CapturePolicy,
    DialogObservationDecision,
    DialogRoute,
    Observation,
    RecognizedDialog,
    ScreenObservation,
    SilentDialogRoute,
)
from vntts.reading.live_ocr.recognition import LiveOCRCheck
from vntts.reading.live_ocr.worker import LiveOCRWorker
from vntts.reading.notices import ReadingNotices
from vntts.reading.observation import (
    ReadingObservation,
    observation_for,
)
from vntts.reading.page_progress import visible_page_text
from vntts.reading.pipeline.ocr import (
    frame_capture_evidence,
)
from vntts.reading.pipeline.recorder import PipelineRecorder
from vntts.reading.session import ReadingSession
from vntts.reading.speech_queue.scheduler import LiveSpeechQueue
from vntts.reading.tracking import IncrementalDialogTracker, SpeechChunk

_P = ParamSpec("_P")
_R = TypeVar("_R")


class _ActivePlayback(NamedTuple):
    chunk: SpeechChunk
    character: str
    text: str
    game_audio: bool


class _Executor(Protocol):
    def submit(
        self,
        function: Callable[_P, _R],
        /,
        *arguments: _P.args,
        **keywords: _P.kwargs,
    ) -> Future[_R]: ...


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
        self.base_interval = positive_wait_seconds(base_interval, "base_interval")
        self.fast_interval = positive_wait_seconds(
            max(0.05, self.base_interval / 2)
            if fast_interval is None
            else fast_interval,
            "fast_interval",
        )
        self.idle_interval = positive_wait_seconds(
            min(1.5, self.base_interval * 3)
            if idle_interval is None
            else idle_interval,
            "idle_interval",
        )
        self.unfocused_interval = positive_wait_seconds(
            min(0.5, self.base_interval * 2.5)
            if unfocused_interval is None
            else unfocused_interval,
            "unfocused_interval",
        )
        self.unchanged_frames = positive_count(unchanged_frames, "unchanged_frames")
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
        ocr_uncertain: Callable[[OCRUncertainError, LiveOCRCheck], object]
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
        frame_routed: Callable[[FrameSnapshot, str, str | None, str], None]
        | None = None,
        frame_observed: Callable[[FrameSnapshot, str], None] | None = None,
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
        adaptive_policy_factory: Callable[..., CapturePolicy] = AdaptiveCapturePolicy,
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
            lambda _snapshot, _route_kind, _character, _text: None
        )
        self.frame_observed = frame_observed or (
            lambda _snapshot, _observation_kind: None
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
        self.advance = LiveAdvance(
            self,
            callback=auto_advance,
            require_visible=require_visible_auto_advance,
            delay_seconds=auto_advance_delay_seconds,
            confirmation_timeout_seconds=auto_advance_confirmation_timeout_seconds,
            terminal_timeout_seconds=auto_advance_terminal_timeout_seconds,
            state_changed=auto_advance_state_changed,
        )
        self.first_pcm_on_prepare = bool(first_pcm_on_prepare)
        self._initialize_worker_state(shutdown_requested)
        self.run_id = uuid4().hex
        self.pipeline = PipelineRecorder(self, pipeline_event_handler)
        self.active_generation = 0
        self._explicit_generation_offset = 0
        self.suppressed_generation: int | None = None
        self.speech = LiveSpeechQueue(self, max_jobs=max_speech_jobs)
        self.current_chunk: SpeechChunk | None = None
        self._active_playback: _ActivePlayback | None = None
        self.last_spoken_chunk: SpeechChunk | None = None
        self.last_completed_chunk: SpeechChunk | None = None
        self._playback_audio: tuple[str, str, str] = ("", "", "")
        self.notices = ReadingNotices(self)
        self.controls = PlaybackControls(self)
        self.focus_probe_failed = False
        self._reset_frame_observations()
        self.frames = ReaderFrames()
        self.next_capture_interval = self.interval_seconds

    def _initialize_recognition(
        self,
        recognize_frame: Callable[[Frame], Observation | RecognizedDialog],
        ocr_uncertain: Callable[[OCRUncertainError, LiveOCRCheck], object] | None,
        screen_observed: Callable[[ScreenObservation], object] | None,
    ) -> None:
        self.screen_observed = screen_observed or (lambda _observation: None)
        self.recognize_frame = recognize_frame
        self.ocr_uncertain = ocr_uncertain or (lambda _error, _is_current: None)

    def _reset_frame_observations(self) -> None:
        self._clear_observation_route()
        self.reading_session: ReadingSession | None = None

    def _observe_frame_layout_locked(self, frame: Frame) -> ReadingObservation:
        screen = observation_for(frame)
        if not self.frames.change_layout_locked(screen):
            return screen
        self.speech.corrections.forget_identity_locked()
        self._clear_observation_route()
        self.advance.invalidate_route_locked()
        return screen

    def _layout_navigation_allowed_locked(self) -> bool:
        return observation_for(self.frames.latest.frame).can_advance_from(
            observation_for(self.frames.routed.frame)
        )

    def layout_navigation_allowed(self) -> bool:
        with self.state_lock:
            return self._layout_navigation_allowed_locked()

    @property
    def interval_seconds(self) -> float:
        return self._interval_seconds

    @interval_seconds.setter
    def interval_seconds(self, value: float) -> None:
        self._interval_seconds = positive_wait_seconds(value, "interval_seconds")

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

    @property
    def paused(self) -> bool:
        return self.controls.pause.is_paused()

    @property
    def playback_pause(self) -> PlaybackPause:
        return self.controls.pause

    @property
    def emergency_stopped(self) -> bool:
        return self.controls.emergency_stopped

    def runtime_control_snapshot(self) -> dict[str, bool | str]:
        """Return the lock-consistent reading state used by all UI transports."""
        with self.state_lock:
            queued = self.speech.queued_locked()
            chunk = self.current_chunk
            if chunk is not None and not self.is_playback_current(chunk):
                chunk = None
            active = self._active_playback
            if active is not None and active.chunk is not chunk:
                active = None
            interruption = self.controls.replay_state_locked().interrupted
            if active is None and interruption is not None:
                chunk = interruption
            elif active is None and (chunk is not None or self.current_chunk is None):
                # Preparing a new line must not replace the last spoken one.
                chunk = self.last_completed_chunk
            playback_id, source, voice = self._playback_audio
            has_audio = chunk is not None and chunk.playback_id == playback_id
            message, document, reading_document = self.notices.snapshot_locked()
            if document is not None:
                speaker, text = document.speaker, document.text
                has_audio = False
            elif active is not None:
                speaker, text = active.character, active.text
            elif chunk is not None:
                speaker, text = chunk.character, chunk.text
            else:
                speaker, text = "", ""
            return {
                "paused": self.paused,
                "speaking": (active is not None and not active.game_audio)
                or reading_document,
                "game_audio": active is not None and active.game_audio,
                "document_title": document.title if document else "",
                "speaking_character": speaker,
                "speaking_text": text,
                "audio_source": source if has_audio else "",
                "playback_voice": voice if has_audio else "",
                "anecdote_active": (
                    not self.stop_event.is_set()
                    and observation_for(self.frames.latest.frame).anecdote_active
                ),
                "reading_notice": message,
                "queued": queued,
                "output_interrupted": interruption is not None,
            }

    def record_playback_start(
        self,
        chunk: SpeechChunk,
        *,
        character: str | None = None,
        text: str | None = None,
        game_audio: bool = False,
    ) -> bool:
        """Publish the current line at local audio onset or game audio dispatch."""
        with self.state_lock:
            if self.current_chunk is not chunk or not self.is_playback_current(chunk):
                return False
            self._active_playback = _ActivePlayback(
                chunk,
                chunk.character if character is None else character,
                chunk.text if text is None else text,
                game_audio,
            )
        self.playback_state_changed()
        return True

    def finish_playback(self, chunk: SpeechChunk) -> None:
        with self.state_lock:
            if (
                self._active_playback is None
                or self._active_playback.chunk is not chunk
            ):
                return
            self._active_playback = None
        self.playback_state_changed()

    def set_playback_audio(self, chunk: SpeechChunk, source: str, voice: str) -> None:
        with self.state_lock:
            if self.current_chunk is chunk and self.is_playback_current(chunk):
                self._playback_audio = (chunk.playback_id, source, voice)

    def start(self, *, paused: bool = False) -> bool:
        if not self.start_lock.acquire(blocking=False):
            return False
        try:
            return self._start_capture(paused=paused)
        finally:
            self.start_lock.release()

    def _start_capture(self, *, paused: bool) -> bool:
        with self.state_lock:
            if self.is_shutting_down or self.controls.stop_pending:
                return False
            stop_serial = self.controls.stop_serial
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
            if self.is_shutting_down or not self.controls.restart_locked(
                stop_serial, paused=paused
            ):
                return False
            self.stop_event = Event()
            self.run_id = uuid4().hex
            self.active_generation = 0
            self._explicit_generation_offset = 0
            self.suppressed_generation = None
            self._reset_speech_history()
            self.focus_probe_failed = False
            self.advance.restart_locked()
            self._reset_frame_observations()
            self.frames = ReaderFrames(epoch=self.frames.epoch + 1)
            self.next_capture_interval = self.interval_seconds
            self.pipeline.restart_locked()
            self._submit_capture_workers()
        return True

    def _reset_speech_history(self) -> None:
        self.last_spoken_chunk = None
        self.speech.restart_locked()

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
                self._report_worker_error(error)
            raise

    def _report_worker_error(self, error: Exception) -> None:
        attempt_cleanup(
            partial(self.report_error, error),
            description="Reading worker failure reporting",
            primary_error=error,
        )

    def stop(self) -> bool:
        return self.controls.stop_capture()

    def toggle(self) -> bool:
        if self.is_running:
            self.stop()
            return False
        return self.start()

    def toggle_pause(self) -> bool:
        self.controls.change_pause()
        return self.paused

    def skip_current(self) -> bool:
        return self.controls.skip_current()

    def mark_output_interrupted(self, chunk: SpeechChunk) -> bool:
        return self.controls.mark_output_interrupted(chunk)

    def repeat_last(self) -> bool:
        return self.controls.repeat_last()

    def shutdown(self) -> None:
        """Seal this reader permanently before attempting fallible cancellation."""
        with cleanup_on_exit(self.emergency_stop, description="Reader emergency stop"):
            with self.pause_condition:
                self.shutdown_started = True
                self.controls.request_emergency_stop()

    def request_emergency_stop(self, *, reuse: bool = False) -> bool:
        return self.controls.request_emergency_stop(reuse=reuse)

    def emergency_stop(self) -> bool:
        return self.controls.emergency_stop()

    def resume_after_emergency(self) -> bool:
        return self.controls.resume_after_emergency()

    def release_waiters(self) -> None:
        with self.pause_condition:
            self.controls.release_waiters_locked()

    def _explicit_generation(self, auto_advance_block_reason: str | None) -> int | None:
        with ExitStack() as reports, self.state_lock:
            if self.is_shutting_down:
                return None
            return self._explicit_generation_locked(auto_advance_block_reason, reports)

    def _explicit_generation_locked(
        self, auto_advance_block_reason: str | None, reports: ExitStack
    ) -> int:
        generation = self.active_generation + 1
        # Explicit lines advance the shared queue without advancing the OCR tracker.
        self._explicit_generation_offset += 1
        self._set_generation_locked(generation, reports)
        self.advance.explicit_line_locked(generation, auto_advance_block_reason)
        return generation

    def enqueue_page(self, frame: Frame) -> bool:
        """Read one snapshot without advancing the live document position."""
        texts = visible_page_text(observation_for(frame).page_lines)
        capture_id, _ = frame_capture_evidence(frame)
        with ExitStack() as reports, self.state_lock:
            if (
                not texts
                or self.emergency_stopped
                or self.is_shutting_down
                or self.is_running
            ):
                return False
            self._enqueue_page_locked(
                texts, reports, one_shot=True, capture_id=capture_id
            )
        self.speech.dispatch()
        return True

    def _enqueue_page_locked(
        self,
        texts: tuple[str, ...],
        reports: ExitStack,
        *,
        one_shot: bool = False,
        capture_id: str | None = None,
    ) -> None:
        # A page cannot confirm a previously submitted dialogue input.
        self.advance.stop_locked()
        generation = self._explicit_generation_locked(
            "screen-page" if one_shot else None, reports
        )
        self.speech.admit_page_locked(
            SpeechChunk(
                generation,
                "Narrator",
                text,
                ordinal=ordinal,
                run_id=self.run_id,
                capture_id=capture_id,
                one_shot=one_shot,
                screen_page=True,
            )
            for ordinal, text in enumerate(texts, start=1)
        )

    def enqueue_document(self, document: ReadingDocument) -> bool:
        """Keep a one-time map read in order and reuse each paragraph's audio."""
        generation = self._explicit_generation("map")
        if generation is None:
            return False
        self.speech.schedule(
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
        self.speech.schedule(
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
            if self.frames.latest.fingerprint is None:
                return False
            self.frames.accept_locked(self.frames.latest)
            return True

    def frame_route_epoch_is_current(self, epoch: int) -> bool:
        with self.state_lock:
            return epoch == self.frames.epoch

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
        self.controls.discard_interruption_locked()
        cancelled_at = monotonic()
        self.discard_observed_dialog_locked()
        self.notices.clear_locked()
        self.suppressed_generation = self.active_generation
        self.advance.block_layout_locked(self.active_generation)
        context = self.speech.diagnostic_context_locked()
        cleared = self.speech.clear_locked(cleanup)
        self.advance.clear_locked()
        # Capture the cause before cleanup can finish or replace current playback.
        cleanup.callback(
            self.pipeline.event_locked(
                "queue-cancelled",
                self.active_generation,
                cancelled_at,
                reason=reason,
                **context,
            )
        )
        return cleared

    def discard_observed_dialog_locked(self) -> None:
        self.frames.fully_observed = None
        self.frames.invalidate_locked()

    def invalidate_observation(self) -> None:
        """Withhold visual continuation until fresh OCR rebinds the current owner."""
        with self.state_lock:
            self.frames.mark_uncertain_locked()
            self.advance.discard_retry_locked()
            self._clear_observation_route()
            # Retain navigation intent; dispatch still needs fresh accepted OCR.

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
                if self.paused and self.is_playback_current(chunk):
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
                and self.speech.owns_locked(chunk)
                and (
                    chunk.generation not in self.speech.sealed
                    or self.current_chunk is chunk
                    or not chunk.tracks_dialogue
                )
                and self.suppressed_generation != chunk.generation
            )

    def fully_observed_dialog(self) -> RecognizedDialog | None:
        """Return fresh full OCR evidence, independent of early or finished audio."""
        with self.state_lock:
            return self.frames.fully_observed

    def can_recheck_dialogue(self, line_id: str, text: str) -> bool:
        """Only spend a second OCR pass on a possible repeat before dispatch."""
        with self.state_lock:
            if (
                self.advance.callback is None
                or self.advance.last_dispatched_generation == self.active_generation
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
                self.advance.confirmed_origin_generation
                if confirmed_advance_origin
                else self.active_generation
            )
            if generation is None:
                return None
            current = {}
            for chunk in self.speech.dialogue_locked(generation):
                chunk = self.speech.corrections.identity_for_locked(chunk)
                if chunk.line_id:
                    current[chunk.line_id, chunk.character, chunk.text] = chunk
            return next(iter(current.values())) if len(current) == 1 else None

    def wait(
        self, *, timeout_seconds: float | None = None, include_speech: bool = True
    ) -> None:
        deadline = (
            None
            if timeout_seconds is None
            else monotonic() + wait_timeout_seconds(timeout_seconds)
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
        if include_speech:
            self.speech.wait_until_idle(deadline)

    def observe_one_shot(self, frame: Frame | None) -> None:
        """Publish the capture recognized by this read, even if diagnostics changed."""
        if frame is None:
            with self.state_lock:
                if not self.is_running:
                    self.frames.observed = FrameSnapshot()
            return
        _, captured_at = frame_capture_evidence(frame)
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
            snapshot = self.frames.publish_locked(
                frame,
                fingerprint=fingerprint,
                captured_at=captured_at,
                visible=visible,
                complete=complete,
            )
            if one_shot:
                self._record_route_observation(snapshot, "ocr")
                return
            self.pipeline.captured_locked()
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
                    while self.frames.pending and not stop_event.is_set():
                        self.pause_condition.wait(timeout=self.interval_seconds)
                    interval = self.next_capture_interval
            except Exception as error:
                if stop_event.is_set() or self.is_shutting_down:
                    break
                with self.state_lock:
                    self.advance.discard_retry_locked()
                if not isinstance(error, OCRPreviewCancelled):
                    self.report_error(error)
                interval = self.interval_seconds
            self._notify_capture_state(True, interval)
            with self.pause_condition:
                remaining = max(0.0, interval - (monotonic() - cycle_started))
                request = self.advance.frame_request
                fresh_request = (
                    request is not None and request.requested_at >= cycle_started
                )
                if not fresh_request and not stop_event.is_set():
                    self.pause_condition.wait(timeout=remaining)

    def _notify_capture_state(self, focused: bool, interval: float) -> None:
        if not focused:
            with self.state_lock:
                self.notices.interrupt_locked()
                self.advance.discard_retry_locked()
                self.frames.invalidate_locked()
        try:
            self.capture_state_changed(focused, interval)
        except Exception as error:
            self.report_error(error)

    def _record_route_observation(
        self, snapshot: FrameSnapshot, route_kind: str
    ) -> None:
        with self.state_lock:
            self.frames.observed = snapshot
            self.pipeline.routed_locked(snapshot, route_kind)

    def _run_ocr(self, stop_event: Event) -> None:
        if self.prepare_ocr is not None:
            self.pipeline.ocr.call("preparing-ocr", self.prepare_ocr, stop_event)
        tracker = self.pipeline.ocr.call(
            "initializing-tracker", self.tracker_factory, **self.tracker_options
        )
        policy = self.pipeline.ocr.call(
            "initializing-policy",
            self.adaptive_policy_factory,
            base_interval=self.interval_seconds,
            **self.adaptive_options,
        )
        tracker = LiveOCRWorker(self, tracker, policy).consume_frames(stop_event)
        self.pipeline.ocr.progress("flushing")
        if not self.stop_event.is_set() and not self.is_shutting_down:
            self.pipeline.ocr.call(
                "scheduling-flush",
                self.speech.schedule_tracked,
                tracker,
                self.pipeline.ocr.call("flushing-tracker", tracker.flush),
            )
        self.pipeline.ocr.progress("finished")

    def _update_capture_policy(
        self, policy: CapturePolicy, observation: Observation
    ) -> None:
        interval = self.pipeline.ocr.call(
            "updating-policy", policy.observe, *observation, focused=True
        )
        with self.state_lock:
            self.next_capture_interval = interval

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
        with ExitStack() as reports, self.pause_condition:
            self._set_generation_locked(generation, reports)

    def _set_generation_locked(self, generation: int, reports: ExitStack) -> None:
        previous = self.active_generation
        self.active_generation = generation
        if self.suppressed_generation != generation:
            self.suppressed_generation = None
        if generation == previous:
            return
        self.notices.clear_locked()
        self.speech.corrections.discard_locked()
        # State listeners can enter navigation, which takes its lock before
        # the reader lock. Finish the whole tracker update before reporting.
        self.advance.generation_changed_locked(previous, reports)
        self.pause_condition.notify_all()
        if generation > 0:
            self.pipeline.generation_locked(generation, reports)

    def _clear_observation_route(self) -> None:
        self.last_observation: Observation | None = None
        self.last_accepted_observation: DialogRoute | None = None

    def _report_observation(
        self, character: str | None, text: str
    ) -> DialogRoute | None:
        if character is None and not text:
            if self.last_observation is not None:
                self.last_accepted_observation = None
                if self.dialog_observed("Narrator", "") is False:
                    return None
            self._clear_observation_route()
            return (None, "")
        observation = (character, " ".join((text or "").split()))
        if (
            observation == self.last_observation
            and self.last_accepted_observation is not None
        ):
            return self.last_accepted_observation
        # A deferred or failed callback must be retried even for identical OCR.
        self.last_observation = observation
        self.last_accepted_observation = None
        if text:
            with self.state_lock:
                self.pipeline.text_visible_locked()
        decision = self.dialog_observed(*observation)
        if decision is False:
            return None
        routed: DialogRoute
        if isinstance(decision, (SilentDialogRoute, CanonicalDialogRoute)):
            routed = decision
        elif isinstance(decision, tuple) and len(decision) == 2:
            routed = (decision[0], " ".join((decision[1] or "").split()))
        else:
            routed = observation
        self.last_accepted_observation = routed
        return routed
