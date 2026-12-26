"""Coordinate reading commands across capture, playback and the current story."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

from vntts.audio.system import system_output_available
from vntts.capture.screenshot import ScreenCaptureError
from vntts.reading.auto_advance_policy import auto_advance_control_state
from vntts.reading.status import READING_PAUSED, READING_RESUMED, READING_STOPPED_STATUS

if TYPE_CHECKING:
    from threading import Event

    from vntts.controller import AppController
    from vntts.reading.live import LiveDialogReader


class ReadingCommandTarget:
    """Callbacks can install a different reader or restart the same one."""

    def __init__(self, app: AppController) -> None:
        self.app = app
        self.reader = app.live_reader
        self.schedule = app.schedule_dialog_read
        self._session = app.live_reader_session_id
        self._run = self.reader.run_id if self.reader is not None else None
        self.request: Event | None = None

    def same_run(self) -> bool:
        if (
            self.app.live_reader is not self.reader
            or self.app.live_reader_session_id != self._session
        ):
            return False
        # A successful start changes the run ID and installs its own stop event.
        return (
            self.reader is None
            or self.reader.run_id == self._run
            or (self.request is not None and self.reader.stop_event is self.request)
        )

    def current(self) -> bool:
        return self.same_run() and self.app.schedule_dialog_read is self.schedule

    def run_while_current(self, *steps: Callable[[], object]) -> bool:
        """Each cancellation or wait can synchronously hand off to another run."""
        for step in steps:
            if not self.current():
                return False
            step()
        return self.current()

    def wait(
        self, *, timeout_seconds: float = 5.0, include_speech: bool = True
    ) -> bool:
        """Drain previously cancelled work without cancelling another request."""
        if self.schedule is not None:
            self.schedule.wait(timeout_seconds)
        if not self.current():
            return False
        if self.reader is not None:
            self.reader.wait(
                timeout_seconds=timeout_seconds, include_speech=include_speech
            )
        return self.current()

    def confirm_start(self) -> bool:
        if self.current():
            return self.request is None or not self.request.is_set()
        # Submission and backend activation can both run callbacks. Wake only
        # our workers, even if the same reader has already been restarted.
        if self.request is not None:
            self.request.set()
        return False

    def report(self, message: str) -> None:
        if self.current():
            self.app.status_handler(message)


class LiveSessionCommands:
    def __init__(self, app: AppController) -> None:
        self._app = app

    def _speech_busy(self) -> bool:
        facts = self._app.runtime_control_snapshot()
        return any(
            facts.get(name) is True for name in ("starting", "speaking", "queued")
        )

    def read_once(self) -> bool:
        app = self._app
        target = ReadingCommandTarget(app)
        reader, schedule = target.reader, target.schedule
        if (
            app.shutdown_requested.is_set() is True
            or reader is None
            or schedule is None
            or reader.is_running
            or app.runtime_settings.applying
            or self._speech_busy()
            or not target.current()
        ):
            return False
        if reader.emergency_stopped is True and not reader.resume_after_emergency():
            return False
        accepted = schedule()
        if accepted:
            target.report("Reading current dialog")
        return bool(accepted)

    def can_start_from_ocr(self) -> bool:
        app = self._app
        return app.settings.read_screen_pages or (
            not app.navigation.audio_active() and not app.settings.live_speaker_corpus
        )

    def start_from_ocr(self, *, paused: bool) -> bool:
        if not self.can_start_from_ocr():
            return False
        target = ReadingCommandTarget(self._app)
        self._app.allow_unscoped_live_reading = True
        running = False
        try:
            running = self._change_live(target, paused=paused)
            return running
        finally:
            if not running and target.current():
                self._app.allow_unscoped_live_reading = False

    def toggle(self) -> bool:
        return self._change_live(ReadingCommandTarget(self._app), paused=False)

    def resume_paused(self) -> bool:
        """Restore the current story position only for an accepted restart."""
        return self._change_live(ReadingCommandTarget(self._app), paused=True)

    def _change_live(self, target: ReadingCommandTarget, *, paused: bool) -> bool:
        app, reader = self._app, target.reader
        if reader is None or app.shutdown_requested.is_set() is True:
            return False
        if not paused:
            if reader.is_running:
                self.stop()
                return False
            busy = self._speech_busy()
            if not target.current():
                return False
            if busy:
                self.emergency_stop()
                return False

        def prepare(stop: Event) -> bool:
            target.request = stop
            return self._prepare_start(reader, stop, paused=paused)

        if (
            not reader.start(paused=paused, prepare=prepare)
            or not target.confirm_start()
        ):
            return False
        if not paused:
            app.next_live_narrator_fallback_names.clear()
            reader.speech.max_jobs = app.live_speech_backpressure.reset()
        app._set_backend_live_mode(True)
        if not target.confirm_start():
            return False
        app.status_handler(READING_PAUSED if paused else "Live reading started")
        return True

    def _prepare_start(
        self, reader: LiveDialogReader, stop: Event, *, paused: bool
    ) -> bool:
        app = self._app
        with app.navigation.lock:
            if app.live_reader is not reader or stop.is_set():
                return False
            if paused:
                app.navigation.start_session(preserve_position=True)
                return True
            target = app.capture_target
            lease = app.recognition.lease_locked()
            lease.request_cancelled = stop.is_set
        if (
            not self._voice_preflight_allows_start()
            or app.recognition.observation_cancelled(lease)
        ):
            return False
        if target is not None:
            failure = None
            try:
                target.get_geometry()
            except Exception as error:
                failure = ScreenCaptureError(str(error))
                failure.__cause__ = error
            if app.recognition.observation_cancelled(lease):
                return False
            if failure is not None:
                app.status_handler("Live reading could not start")
                app.error_handler(failure)
                return False
        # A speaker announcement can still be preparing audio under its own lock.
        app.speaker_announcements.reset_speaker()
        with app.navigation.lock:
            if app.recognition.lease_locked(lease).stale:
                return False
            self._start_session_locked()
            return True

    def _start_session_locked(self) -> None:
        app = self._app
        # Unknown-speaker prompts are deduplicated within one live session.
        app.reported_unknown_speakers.clear()
        app.pending_unknown_speakers.clear()
        app.narrator_fallback_speakers.clear()
        app.narrator_fallback_names.clear()
        app.narrator_fallback_speakers.update(app.next_live_narrator_fallback_names)
        app.narrator_fallback_names.update(app.next_live_narrator_fallback_names)
        app.navigation.start_session()

    def _voice_preflight_allows_start(self) -> bool:
        app = self._app
        if app.settings.read_screen_pages:
            return True
        valid = (
            app.dialogue_matcher.has_dialogue or app._revalidate_live_speaker_corpus()
        )
        if valid and app.voice_assignments.unresolved_live_speakers() is not None:
            return True
        if not valid or app.live_speaker_corpus_error:
            reason = (
                f"configured speaker corpus is invalid: {app.live_speaker_corpus_error}"
            )
        else:
            reason = "read the current dialog once to identify the story chapter"
        app.status_handler(f"Live reading could not start: {reason}")
        return False

    def stop(self) -> bool:
        """End live capture, allowing speech already accepted to finish."""
        app = self._app
        target = ReadingCommandTarget(app)
        app.reading_content.cancel_pending()
        if not target.current():
            return False
        app.navigation.stop_session()
        if target.reader is None:
            return False
        stopped = target.reader.stop()
        if target.run_while_current(app._close_capture_source, app.ocr.cancel_pending):
            app.narrator_fallback_speakers.clear()
            app.narrator_fallback_names.clear()
            self._deactivate(target, "Live reading stopping")
        return bool(stopped)

    def emergency_stop(self) -> bool:
        """Cancel one-shot work and interrupt playback, including paused audio."""
        app = self._app
        target = ReadingCommandTarget(app)
        app.reading_content.cancel_pending()
        if not target.current():
            return False
        app.navigation.revoke_dispatch()
        schedule = target.schedule
        cancelled = schedule is not None and schedule.cancel() is True
        if (
            not target.run_while_current(app.ocr.cancel_pending)
            or target.reader is None
        ):
            return cancelled
        stopped = target.reader.emergency_stop()
        if target.run_while_current(app._close_capture_source):
            self._deactivate(target, READING_STOPPED_STATUS)
        return bool(stopped or cancelled)

    def stop_for_settings(
        self, target: ReadingCommandTarget, *, preserve_idle_voice: bool
    ) -> bool:
        """Quiesce this run before settings commit, keeping its story position."""
        app, reader = self._app, target.reader
        if target.schedule is not None and not target.run_while_current(
            target.schedule.cancel
        ):
            return False
        if reader is None:
            return target.wait()
        if not target.run_while_current(app.reading_content.cancel_pending):
            return False
        # Deactivating an idle deferred backend cancels its pending voice load.
        if not (
            preserve_idle_voice and getattr(app.tts, "startup_pending", False) is True
        ):
            app._set_backend_live_mode(False)
        return (
            target.run_while_current(
                reader.stop, app._close_capture_source, app.ocr.cancel_pending
            )
            and target.wait()
        )

    def _deactivate(self, target: ReadingCommandTarget, message: str) -> None:
        self._app.allow_unscoped_live_reading = False
        self._app._set_backend_live_mode(False)
        target.report(message)

    def _playback_target(self) -> ReadingCommandTarget:
        self._app.navigation.revoke_dispatch()
        return ReadingCommandTarget(self._app)

    def toggle_speech_pause(self) -> bool:
        target = self._playback_target()
        reader = target.reader
        if reader is None:
            return False
        if reader.paused is True:
            self._resume_speech(target, reader, interrupted_only=False)
        elif reader.controls.change_pause(pause_only=True) and reader.paused:
            target.report(READING_PAUSED)
        # The tray displays the result. A callback can have opened another run.
        current = self._app.live_reader
        return current is not None and current.paused

    def _resume_speech(
        self,
        target: ReadingCommandTarget,
        reader: LiveDialogReader,
        *,
        interrupted_only: bool,
    ) -> bool:
        def check_output() -> bool:
            available = system_output_available()
            return available and target.current()

        def unavailable() -> None:
            target.report(
                "No audio output available. Connect an output to resume reading."
            )

        resumed = reader.controls.resume(
            check_output, interrupted_only=interrupted_only, on_unavailable=unavailable
        )
        if resumed and not reader.paused and not reader.emergency_stopped:
            target.report(READING_RESUMED)
            return True
        return False

    def skip_current_speech(self) -> bool:
        target = self._playback_target()
        if target.reader is None:
            return False
        skipped = target.reader.skip_current()
        target.report(
            "Skipped current speech" if skipped else "Nothing is currently speaking"
        )
        return bool(skipped)

    def repeat_last_speech(self) -> bool:
        target = self._playback_target()
        reader = target.reader
        if reader is None or self._app.shutdown_requested.is_set() is True:
            return False
        if reader.runtime_control_snapshot().get("output_interrupted") is True:
            return self._resume_speech(target, reader, interrupted_only=True)
        repeated = reader.repeat_last()
        target.report(
            "Repeating last speech" if repeated else "No previous speech to repeat"
        )
        return bool(repeated)

    def clear_speech_queue(self) -> bool:
        target = self._playback_target()
        if target.reader is None:
            return False
        cleared = target.reader.clear_queue()
        target.report("Speech queue cleared")
        return bool(cleared)

    def set_auto_advance_enabled(self, enabled: bool) -> bool:
        app = self._app
        app.navigation.revoke_dispatch()
        allowed, effective, reason = auto_advance_control_state(
            app.settings.capture_mode,
            app.settings.live_sequence_mode,
            enabled,
            read_screen_pages=app.settings.read_screen_pages,
        )
        app.settings = app.settings.updated(auto_advance_enabled=effective)
        if app.live_reader is not None:
            app.live_reader.advance.set_callback(app.navigation.advance.callback())
        if enabled and not allowed:
            app.status_handler(reason)
        return bool(effective)


class _LiveToggle(Protocol):
    def toggle(self) -> bool: ...


def create_live_toggle(live_reader: _LiveToggle) -> Callable[[], None]:
    def toggle_live_reading() -> None:
        if live_reader.toggle():
            print("Live reading started")
        else:
            print("Live reading stopping")

    return toggle_live_reading
