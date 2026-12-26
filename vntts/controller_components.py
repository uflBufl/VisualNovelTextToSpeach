"""Explicit coordination boundaries behind :class:`AppController`."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from threading import Event, Lock, Thread
from typing import TYPE_CHECKING, Callable, Protocol
from uuid import uuid4

if TYPE_CHECKING:
    from vntts.controller import (
        AppController,
        _Executor,
    )

from vntts.audio.playback import PlaybackOutcome
from vntts.capture.screenshot import get_screenshot_directory
from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import WindowGeometry, WindowInfo
from vntts.cleanup import cleanup_on_exit
from vntts.diagnostics import DiagnosticSnapshot
from vntts.dialog import is_empty
from vntts.dialog_capture import (
    DialogRead,
    OCRError,
    dialog_completion_cue_visible,
    dialog_glyphs_visible,
    fingerprint_dialog_frame,
)
from vntts.ocr.regions import DialogRegion
from vntts.ocr.timeout import CancellationSignal, OCRPreviewCancelled, check_cancelled
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routes import (
    AudioEventOmissionRoute,
    LiveSpeechRequired,
    PendingGeneratedAudioRoute,
    RouteDecision,
)
from vntts.reading.commands import ReadingCommandTarget
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.snapshot import SnapshotSource
from vntts.reading.speech import raise_playback_failure
from vntts.reading.tracking import IncrementalDialogTracker
from vntts.runtime_config import get_auto_advance_delay_seconds
from vntts.settings import (
    AppSettings,
    capture_target_identity,
    preserve_loaded_runtime_settings,
)


class _Cancellation(Protocol):
    def is_set(self) -> bool: ...
    def set(self) -> None: ...


class _RuntimeSettingsApplyGuard:
    def __init__(self) -> None:
        self.lock = Lock()
        self.cancellation: _Cancellation | None = None
        self.finished: _Cancellation | None = None
        self.target: ReadingCommandTarget | None = None
        self.committed = False

    def begin(
        self, cancellation: _Cancellation | None, target: ReadingCommandTarget
    ) -> None:
        if cancellation is None:
            return
        with self.lock:
            if self.cancellation is not None:
                raise RuntimeError("Runtime settings are already being applied")
            self.cancellation = cancellation
            self.target = target
            self.committed = False

    def finish(self, cancellation: _Cancellation | None) -> None:
        if cancellation is None:
            return
        with self.lock:
            if self.cancellation is cancellation:
                self.finished = cancellation
                self.cancellation = None
                self.target = None
                self.committed = False

    def commit(self, cancellation: _Cancellation | None) -> bool:
        if cancellation is None:
            return True
        with self.lock:
            if self.cancellation is not cancellation or cancellation.is_set():
                return False
            self.committed = True
            return True

    def cancel(
        self,
        cancellation: _Cancellation,
        *,
        allow_pending: bool,
    ) -> bool:
        with self.lock:
            # The owner can publish this operation just before begin(), or
            # still hold its token just after finish(). Only the former cancels.
            if (
                allow_pending
                and self.cancellation is None
                and self.finished is not cancellation
            ):
                cancellation.set()
                return True
            if self.cancellation is not cancellation or self.committed:
                return False
            cancellation.set()
            target = self.target
        if target is not None and target.reader is not None and target.current():
            target.reader.release_waiters()
        return True


@dataclass(frozen=True)
class RuntimeLifecycleComponent:
    controller: AppController
    settings_apply_guard: _RuntimeSettingsApplyGuard = field(
        default_factory=_RuntimeSettingsApplyGuard,
        compare=False,
        repr=False,
    )
    _shutdown_lock: Lock = field(default_factory=Lock, compare=False, repr=False)
    _shutdown_started: Event = field(default_factory=Event, compare=False, repr=False)
    _applying_settings: Event = field(default_factory=Event, compare=False, repr=False)

    def prepare_startup(self) -> None:
        with self._shutdown_lock:
            if self._shutdown_started.is_set():
                if not self.controller.shutdown_complete.is_set():
                    return
                self._shutdown_started.clear()
                self.controller.shutdown_complete.clear()
                self.controller.reading_content.reopen()
            self.controller.shutdown_requested.clear()
            self.controller.ocr.open()

    def start(self) -> bool:
        controller = self.controller
        with self._shutdown_lock:
            if controller.shutdown_requested.is_set():
                return False
            self.controller.ocr.open()
        if controller.is_ready:
            return True
        try:
            if not controller.speech_startup.start():
                if controller.tts is not None:
                    self._stop_backend()
                return False
            screenshot_directory = self._construct_live_runtime()
        except Exception as error:
            controller.error_handler(error)
            self.shutdown()
            return False

        if controller.shutdown_requested.is_set():
            self.shutdown()
            return False
        if not controller.settings.warm_up_voices:
            controller.status_handler("Reading is ready; voice warm-up skipped")
        logging.getLogger(__name__).info(
            "Screenshot directory for saved diagnostics: %s", screenshot_directory
        )
        return True

    def prepare_reading_recognition(
        self, settings: AppSettings, *, cancellation: Event
    ) -> None:
        """Overlap recognition startup with this reading request's content loading."""
        with self._shutdown_lock:
            self.controller.ocr.prepare(settings, cancellation)

    def _construct_live_runtime(self) -> Path:
        controller = self.controller
        controller.ocr.configure_native(controller.settings)
        executor_specs = (
            ("capture_executor", "dialog-capture"),
            ("ocr_executor", "dialog-ocr"),
            ("speech_executor", "dialog-synthesis"),
            ("playback_executor", "dialog-playback"),
        )
        for attribute, thread_name_prefix in executor_specs:
            setattr(
                controller,
                attribute,
                controller.thread_pool_executor_factory(
                    max_workers=1,
                    thread_name_prefix=thread_name_prefix,
                ),
            )
        backend = controller.speech_backend
        backend_capabilities = backend.capabilities if backend is not None else None
        can_prepare_during_playback = (
            backend_capabilities.concurrent_prepare_and_play
            if backend_capabilities is not None
            else True
        )
        max_speech_jobs = 2 if can_prepare_during_playback else 1
        controller.live_speech_backpressure = controller.speech_backpressure_factory(
            normal_jobs=max_speech_jobs,
        )
        screenshot_directory = get_screenshot_directory(controller.settings)
        session_id = uuid4().hex
        controller.live_reader_session_id = session_id
        live_reader = controller.live_reader_factory(
            capture_executor=controller.capture_executor,
            ocr_executor=controller.ocr_executor,
            speech_executor=controller.speech_executor,
            playback_executor=controller.playback_executor,
            capture_frame=controller._capture_live_frame,
            recognize_frame=controller.recognition.recognize_frame,
            frame_routed=controller.recognition.evidence.bind_route,
            screen_observed=controller.screen_observation_handler,
            ocr_uncertain=controller.recognition.evidence.admit_uncertain,
            frame_fingerprint=fingerprint_dialog_frame,
            frame_equivalent=controller.recognition.evidence.new_comparison(),
            frame_presence=dialog_glyphs_visible,
            frame_completion=dialog_completion_cue_visible,
            ocr_purpose=controller.navigation.transitions.ocr_purpose,
            stable_frame_owner=controller.navigation.transitions.stable_frame_owner,
            line_id_resolver=controller.navigation.playback.line_id,
            accept_chunk=controller.navigation.playback.accept_chunk,
            reject_chunk=controller.navigation.playback.reject_chunk,
            prepare_chunk=controller.audio_routing.prepare_chunk,
            play_prepared=controller.dialogue_playback.play,
            report_error=controller.error_handler,
            shutdown_requested=controller.shutdown_requested,
            interrupt_speech=controller._interrupt_speech,
            dialog_observed=controller._dialog_observed,
            focus_probe=controller._is_live_capture_available,
            prepare_layout=controller.ocr.prepare_scene,
            prepare_ocr=controller.ocr.prepare_native,
            capture_state_changed=partial(
                controller.reading_feedback.capture_changed, session_id=session_id
            ),
            playback_state_changed=controller.playback_state_handler,
            tracker_factory=IncrementalDialogTracker,
            auto_advance=controller.navigation.advance.callback(),
            require_visible_auto_advance=True,
            auto_advance_delay_seconds=get_auto_advance_delay_seconds(
                controller.settings
            ),
            auto_advance_state_changed=partial(
                controller.reading_feedback.advance_changed, session_id=session_id
            ),
            pipeline_event_handler=partial(
                controller.pipeline_event_handler,
                session_id=session_id,
            ),
            max_speech_jobs=max_speech_jobs,
            first_pcm_on_prepare=False,
            **controller._get_live_configuration(),
        )
        controller.live_reader = live_reader
        self._configure_dialog_read()
        return screenshot_directory

    def apply_settings(
        self,
        settings: AppSettings,
        *,
        cancellation: _Cancellation | None = None,
        for_reading_start: bool = False,
    ) -> bool | None:
        target = ReadingCommandTarget(self.controller)
        self.settings_apply_guard.begin(cancellation, target)
        self._applying_settings.set()
        try:
            if cancellation is not None and cancellation.is_set():
                return False
            return self._apply_settings(
                settings,
                target=target,
                commit=lambda: self.settings_apply_guard.commit(cancellation),
                for_reading_start=for_reading_start,
            )
        finally:
            self.settings_apply_guard.finish(cancellation)
            self._applying_settings.clear()

    def _apply_settings(
        self,
        settings: AppSettings,
        *,
        target: ReadingCommandTarget,
        commit: Callable[[], bool],
        for_reading_start: bool,
    ) -> bool | None:
        controller = self.controller
        if controller.tts is not None or controller.speech_backend is not None:
            settings = preserve_loaded_runtime_settings(controller.settings, settings)
        was_live = controller.is_live_running
        if not controller.live_session.stop_for_settings(
            target, preserve_idle_voice=for_reading_start and not was_live
        ):
            return False

        committed = commit()
        if committed:
            if target.reader is None and not target.run_while_current(
                controller._close_capture_source
            ):
                return False
            self._refresh_runtime_settings(settings)
            if not target.current():
                return False
            reader_update = self._refresh_live_reader_settings()
            if reader_update is not True:
                return reader_update
        # A cancelled apply resumes the previous settings. A warm start
        # supplies its own Start command once recognition is ready.
        if was_live and not for_reading_start and target.same_run():
            controller.live_session.toggle()
        return committed

    def _refresh_runtime_settings(self, settings: AppSettings) -> None:
        controller = self.controller
        previous_source = controller.diagnostic_tools.capture_identity()
        previous_language = controller.settings.ocr_language
        controller.settings = settings
        if previous_language.casefold() != settings.ocr_language.casefold():
            controller.ocr.configure_native(controller.settings)
        controller.speaker_announcements.reset_speaker()
        controller.dialogue_matcher = DialogueMatcher.load_optional(
            settings.reading_story_index
        )
        controller.navigation.load_plan()
        controller._load_live_speaker_corpus()
        controller.audio_routing.configure_backend()
        controller.refresh_corrections()
        controller.capture_target = controller._create_capture_target()
        if previous_source != controller.diagnostic_tools.capture_identity():
            controller.diagnostics.clear()
        controller.uncertain_frame_recorder = (
            controller._create_uncertain_frame_recorder()
        )
        self._apply_runtime_audio_settings()

    def _apply_runtime_audio_settings(self) -> None:
        controller = self.controller
        tts = controller.tts
        backend = controller.speech_backend
        volume = controller.settings.output_volume_percent / 100
        speed = controller.settings.speech_rate_percent / 100
        if isinstance(backend, GeneratedAudioFallbackBackend):
            backend.set_volume(volume, delegate=False)
            backend.set_speed(speed, delegate=False)
            backend = backend.live_backend
        audio_owners = (tts,) if backend is tts else (tts, backend)
        for owner in audio_owners:
            set_volume = getattr(owner, "set_volume", None)
            set_speed = getattr(owner, "set_speed", None)
            if callable(set_volume):
                set_volume(volume)
            if callable(set_speed):
                set_speed(speed)
        set_generation_profile = getattr(backend, "set_generation_profile", None)
        if callable(set_generation_profile):
            set_generation_profile(controller.settings.tts_profile)

    def _refresh_live_reader_settings(self) -> bool | None:
        controller = self.controller
        # Detection models do not depend on the selected story or capture region.
        # Preserve the worker, including a reading request's in-flight warm-up.
        controller.ocr.retry_scene()
        controller.anecdotes.script = None
        reader = controller.live_reader
        if reader is None:
            return None
        live_configuration = controller._get_live_configuration()
        interval_seconds = live_configuration["interval_seconds"]
        tracker_options = live_configuration["tracker_options"]
        reader.capture.interval_seconds = interval_seconds
        reader.ocr.tracker_options = dict(tracker_options)
        reader.frame_equivalent = controller.recognition.evidence.new_comparison()
        reader.advance.require_visible = True
        reader.advance.delay_seconds = get_auto_advance_delay_seconds(
            controller.settings
        )
        reader.advance.set_callback(controller.navigation.advance.callback())
        # The reader and executor survive settings changes. Each accepted
        # shortcut samples the current window, settings and corrections together.
        if controller.schedule_dialog_read is None:
            return self._configure_dialog_read()
        return True

    def _prepare_dialog_read(self, stop: CancellationSignal) -> DialogRead:
        if self._applying_settings.is_set():
            raise OCRPreviewCancelled("Reading settings are changing")
        return SnapshotSource.current(self.controller).prepare("one-shot", stop=stop)

    def _configure_dialog_read(self) -> bool | None:
        controller = self.controller
        capture_executor = controller.capture_executor
        if capture_executor is None or controller.voice_router is None:
            return None
        controller.schedule_dialog_read = controller.dialog_read_scheduler_factory(
            capture_executor,
            self._prepare_dialog_read,
            live_reader=controller.live_reader,
            error_handler=controller.error_handler,
            observation_handler=controller._enqueue_dialog,
            shutdown_requested=controller.shutdown_requested,
        )
        return True

    def cancel_settings_apply(
        self, cancellation: _Cancellation, *, allow_pending: bool = False
    ) -> bool:
        return self.settings_apply_guard.cancel(
            cancellation, allow_pending=allow_pending
        )

    def shutdown(self) -> None:
        controller = self.controller
        with self._shutdown_lock:
            if self._shutdown_started.is_set():
                return
            self._shutdown_started.set()
            controller.shutdown_requested.set()
        reader = controller.live_reader
        reader_stop_confirmed = reader is None
        cancellations_succeeded = False

        def stop_reader() -> None:
            nonlocal reader_stop_confirmed
            if reader is None:
                return
            try:
                reader.shutdown()
            except BaseException:
                reader_stop_confirmed = (
                    reader.shutdown_started is True
                    and reader.stop_event.is_set() is True
                )
                raise
            reader_stop_confirmed = True

        def drain() -> None:
            self._drain_shutdown(
                reader_stop_confirmed=reader_stop_confirmed,
                defer=not cancellations_succeeded,
            )

        with cleanup_on_exit(drain, description="Controller pipeline drain"):
            self._cancel_pending_work(stop_reader)
            cancellations_succeeded = True

    def _cancel_pending_work(self, stop_reader: Callable[[], None]) -> None:
        controller = self.controller
        with ExitStack() as cleanup:
            for release, description in (
                (controller.ocr.begin_shutdown, "OCR worker shutdown"),
                (controller._close_capture_source, "Native capture shutdown"),
                (stop_reader, "Reader shutdown"),
                (
                    partial(controller._set_backend_live_mode, False),
                    "Backend live mode",
                ),
                (controller._interrupt_speech, "Speech interruption"),
                (controller.reading_content.close, "Game-content preparation shutdown"),
            ):
                cleanup.enter_context(cleanup_on_exit(release, description=description))
            schedule = controller.schedule_dialog_read
            if schedule is not None:
                cleanup.enter_context(
                    cleanup_on_exit(
                        schedule.cancel, description="Scheduled read cancellation"
                    )
                )
            for future in reversed(controller.voice_warmup.pending()):
                cleanup.enter_context(
                    cleanup_on_exit(
                        future.cancel, description="Voice prime cancellation"
                    )
                )

    def _drain_shutdown(self, *, reader_stop_confirmed: bool, defer: bool) -> None:
        controller = self.controller
        defer = (
            defer
            or not reader_stop_confirmed
            or not controller.reading_content.is_stopped
            or controller.ocr.preparing
        )

        def finish() -> None:
            if defer:
                with cleanup_on_exit(
                    partial(
                        self._start_shutdown_drain,
                        reader_stop_confirmed=reader_stop_confirmed,
                    ),
                    description="Background shutdown drain",
                ):
                    self._shutdown_executors(wait=False)
            else:
                self._finish_shutdown(reader_stop_confirmed=reader_stop_confirmed)

        with cleanup_on_exit(finish, description="Executor and backend drain"):
            if controller.live_reader is not None:
                try:
                    controller.live_reader.wait(timeout_seconds=5.0)
                except BaseException as error:
                    defer = True
                    if isinstance(error, Exception):
                        controller.error_handler(error)
                    else:
                        raise

    def _start_shutdown_drain(self, *, reader_stop_confirmed: bool) -> None:
        Thread(
            target=partial(
                self._finish_shutdown_async, reader_stop_confirmed=reader_stop_confirmed
            ),
            name="tts-shutdown-drain",
            daemon=True,
        ).start()

    def _finish_shutdown_async(self, *, reader_stop_confirmed: bool) -> None:
        try:
            self._finish_shutdown(reader_stop_confirmed=reader_stop_confirmed)
        except Exception as error:
            self.controller.error_handler(error)

    def _finish_shutdown(self, *, reader_stop_confirmed: bool) -> None:
        controller = self.controller
        self._shutdown_executors(wait=True)
        controller.anecdotes.script = None
        if reader_stop_confirmed and self._stop_backend():
            controller.live_reader = None
            controller.shutdown_complete.set()

    def _stop_backend(self) -> bool:
        controller = self.controller
        released = False
        try:
            with ExitStack() as cleanup:
                for operation in ("shutdown", "stop"):
                    release = getattr(controller.tts, operation, None)
                    if callable(release):
                        cleanup.enter_context(
                            cleanup_on_exit(
                                release, description=f"Speech backend {operation}"
                            )
                        )
            released = True
        except Exception as error:
            controller.error_handler(error)
        finally:
            if not released:
                with self._shutdown_lock:
                    self._shutdown_started.set()
                    controller.shutdown_requested.set()
        if released:
            controller.tts = None
            controller.voice_router = None
            controller.speech_backend = None
        return released

    def _shutdown_executors(self, *, wait: bool) -> None:
        with ExitStack() as cleanup:
            if wait:
                cleanup.enter_context(
                    cleanup_on_exit(
                        self.controller.reading_content.wait,
                        description="Game-content preparation drain",
                    )
                )
            for attribute in reversed(
                (
                    "capture_executor",
                    "ocr_executor",
                    "speech_executor",
                    "playback_executor",
                )
            ):
                cleanup.enter_context(
                    cleanup_on_exit(
                        partial(self._shutdown_executor, attribute, wait=wait),
                        description=f"{attribute} shutdown",
                    )
                )
            cleanup.enter_context(
                cleanup_on_exit(
                    partial(self.controller.ocr.drain, wait=wait),
                    description="OCR shutdown drain",
                )
            )
        self.controller.schedule_dialog_read = None

    def _shutdown_executor(self, attribute: str, *, wait: bool) -> None:
        executor: _Executor | None = getattr(self.controller, attribute)
        if executor is not None:
            executor.shutdown(wait=wait, cancel_futures=not wait)
            # A nonblocking shutdown only requests release. Keep the owner until
            # its blocking drain succeeds, including when that drain raises.
            if wait:
                setattr(self.controller, attribute, None)


@dataclass(frozen=True)
class DiagnosticTools:
    controller: AppController

    def capture_geometry(self) -> WindowGeometry | None:
        target = self.controller.capture_target
        return None if target is None else target.get_geometry()

    def capture_identity(
        self,
    ) -> tuple[str | None, tuple[str, str | None], tuple[int, int, str] | None]:
        settings = self.controller.settings
        target = self.controller.capture_target
        window = (
            target.selected_window if isinstance(target, WindowCaptureTarget) else None
        )
        return (
            settings.active_profile_id,
            capture_target_identity(settings.capture_mode, settings.game_window_title),
            window.identity if window is not None else None,
        )

    def inspect_current_dialog(
        self, *, notify: bool = True, publish: bool = True, cancel: Event | None = None
    ) -> DiagnosticSnapshot:
        controller = self.controller
        snapshots: list[DiagnosticSnapshot] = []
        read = SnapshotSource.current(controller).prepare(
            "inspect", diagnostic_handler=snapshots.append, stop=cancel
        )
        read.analyze()
        check_cancelled(read.cancelled)
        snapshot = snapshots[-1]
        return (
            controller.diagnostics.publish(snapshot, notify=notify)
            if publish
            else snapshot
        )

    def test_current_dialog(
        self,
        *,
        capture_context: Callable[[], AbstractContextManager[None]] | None = None,
        prepare_live: Callable[[], None] | None = None,
        region: DialogRegion | None = None,
        story_region: DialogRegion | None = None,
        window: WindowInfo | None = None,
        cancel: Event | None = None,
    ) -> tuple[str, str]:
        controller = self.controller
        if prepare_live is None and not controller.is_ready:
            raise RuntimeError("The speech engine is not ready")
        source = SnapshotSource.current(controller)
        with ExitStack() as scope:
            selected = None
            if window is not None:
                selected = WindowCaptureTarget(window.title)
                scope.callback(selected.close)
                selected.bind_window(window)
            read = source.prepare(
                "preview",
                region=region,
                story_region=story_region,
                stop=cancel,
                draft_target=selected,
            )
            result = read.recognize(capture_context=capture_context)
        check_cancelled(read.cancelled)
        character, text = result.character, result.text
        if is_empty(text):
            raise OCRError("No dialogue text was detected in the dialogue box")
        self.test_dialog_audio(character, text, prepare_live, cancel=cancel)
        return character, text

    def test_dialog_audio(
        self,
        character: str,
        text: str,
        prepare_live: Callable[[], None] | None,
        *,
        cancel: Event | None = None,
    ) -> None:
        controller = self.controller
        if cancel is not None:
            check_cancelled(cancel.is_set)
        controller.status_handler(f"Testing OCR and speech with {character}")
        try:
            self._test_audio_route(character, text, prepare_live, cancel=cancel)
        finally:
            controller.diagnostics.refresh()

    def _test_audio_route(
        self,
        character: str,
        text: str,
        prepare_live: Callable[[], None] | None,
        *,
        cancel: Event | None = None,
    ) -> None:
        controller = self.controller
        backend = (
            controller.audio_routing.create_backend(None)
            if prepare_live is not None
            else controller.speech_backend
        )

        def guard() -> bool:
            return not (
                controller.shutdown_requested.is_set()
                or (cancel is not None and cancel.is_set())
            )

        previous_match = controller.dialogue_matcher.current_match
        try:
            if not guard():
                raise RuntimeError("OCR-to-speech test cancelled.")
            if isinstance(backend, GeneratedAudioFallbackBackend):
                backend.set_live_mode_active(True)
                try:
                    route = backend.prepare_route(character, text)
                except LiveSpeechRequired as error:
                    if prepare_live is None:
                        raise
                    if not guard():
                        raise OCRPreviewCancelled(
                            "OCR-to-speech test cancelled."
                        ) from error
                    controller.status_handler(str(error))
                    controller.dialogue_matcher.current_match = previous_match
                    prepare_live()
                    if not guard():
                        raise OCRPreviewCancelled(
                            "OCR-to-speech test cancelled."
                        ) from error
                    backend = controller.speech_backend
                    if not isinstance(backend, GeneratedAudioFallbackBackend):
                        raise RuntimeError(
                            "The selected audio route is no longer available"
                        ) from error
                    backend.set_live_mode_active(True)
                    route = backend.prepare_route(character, text)
                self._play_test_generated_route(backend, route, guard)
            else:
                self._play_test_live_route(character, text, prepare_live, guard)
        finally:
            if isinstance(backend, GeneratedAudioFallbackBackend):
                backend.set_live_mode_active(False)
                if backend.live_backend is None:
                    backend.stop()

    def _play_test_live_route(
        self,
        character: str,
        text: str,
        prepare_live: Callable[[], None] | None,
        guard: Callable[[], bool],
    ) -> None:
        controller = self.controller
        if prepare_live is not None:
            prepare_live()
        with self._interruptible_test_output(
            controller.speech_backend or controller.voice_router, guard
        ):
            if not guard() or not controller._speak_with_live_backend(
                character, text, guard
            ):
                raise RuntimeError(
                    "Audio playback did not complete. Read the line again."
                )
        controller.diagnostics.record_route(
            controller.audio_diagnostics.describe_source(None), None
        )

    def _play_test_generated_route(
        self,
        backend: GeneratedAudioFallbackBackend,
        route: RouteDecision,
        guard: Callable[[], bool],
    ) -> None:
        controller = self.controller
        if not guard():
            raise RuntimeError("OCR-to-speech test cancelled.")
        if isinstance(route, PendingGeneratedAudioRoute):
            raise RuntimeError(
                "This line is still being prepared. Finish offline preparation "
                "and read the line again."
            )
        if isinstance(route, AudioEventOmissionRoute):
            raise RuntimeError(
                "This story line intentionally has no speech. Show another line "
                "to test audio output."
            )
        controller.diagnostics.record_route(
            controller.audio_diagnostics.describe_source(route), route.trace
        )
        with self._interruptible_test_output(backend, guard):
            outcome = backend.play_route(route, playback_guard=guard)
        if not isinstance(outcome, PlaybackOutcome):
            raise TypeError("Speech backend returned an untyped playback outcome")
        raise_playback_failure(outcome)
        if not guard() or not outcome.successful:
            raise RuntimeError("Audio playback did not complete. Read the line again.")

    @contextmanager
    def _interruptible_test_output(
        self, backend: object, guard: Callable[[], bool]
    ) -> Iterator[None]:
        # A buffered stream can wait inside its native drain after the last guard.
        stop = getattr(backend, "stop", None)
        if not callable(stop):
            yield
            return
        finished = Event()

        def watch() -> None:
            while not finished.wait(0.025):
                if not guard():
                    try:
                        stop()
                    except Exception:
                        logging.getLogger(__name__).exception(
                            "Unable to stop test playback"
                        )
                    return

        watcher = Thread(target=watch, name="vntts-reading-test-stop", daemon=True)
        watcher.start()
        try:
            yield
        finally:
            finished.set()
            watcher.join()
