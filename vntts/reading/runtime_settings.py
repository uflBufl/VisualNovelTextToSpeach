"""Apply settings to the current reading run without rebuilding its workers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from threading import Lock
from typing import TYPE_CHECKING

from vntts.ocr.timeout import CancellationSignal, OCRPreviewCancelled
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.commands import ReadingCommandTarget
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.snapshot import SnapshotSource
from vntts.runtime_config import (
    LiveConfiguration,
    LiveTrackerOptions,
    get_auto_advance_delay_seconds,
    get_live_configuration,
)
from vntts.settings import AppSettings, preserve_loaded_runtime_settings

if TYPE_CHECKING:
    from vntts.controller import AppController, _Cancellation
    from vntts.dialog_capture import DialogRead


@dataclass
class _SettingsApply:
    target: ReadingCommandTarget
    cancellation: _Cancellation | None
    committed: bool = False

    def cancelled(self) -> bool:
        return self.cancellation is not None and self.cancellation.is_set()


class ReadingRuntimeSettings:
    """Own the settings commit point and admission of one-shot snapshots."""

    def __init__(self, app: AppController) -> None:
        self._app = app
        self._lock = Lock()
        self._active: _SettingsApply | None = None
        self._finished: _Cancellation | None = None

    @property
    def applying(self) -> bool:
        with self._lock:
            return self._active is not None

    def apply(
        self,
        settings: AppSettings,
        *,
        cancellation: _Cancellation | None = None,
        for_reading_start: bool = False,
    ) -> bool | None:
        with self._lock:
            if self._active is not None:
                raise RuntimeError("Runtime settings are already being applied")
            change = _SettingsApply(ReadingCommandTarget(self._app), cancellation)
            self._active = change
        try:
            if change.cancelled():
                return False
            return self._apply(settings, change, for_reading_start=for_reading_start)
        finally:
            with self._lock:
                if cancellation is not None:
                    self._finished = cancellation
                self._active = None

    def cancel(
        self, cancellation: _Cancellation, *, allow_pending: bool = False
    ) -> bool:
        with self._lock:
            change = self._active
            if change is None:
                # The UI owner registers just before apply and unregisters just
                # after it. Only the gap before registration can be cancelled.
                if not allow_pending or self._finished is cancellation:
                    return False
                cancellation.set()
                return True
            if change.cancellation is not cancellation or change.committed:
                return False
            cancellation.set()
        target = change.target
        if target.reader is not None and target.current():
            target.reader.release_waiters()
        return True

    def _apply(
        self,
        settings: AppSettings,
        change: _SettingsApply,
        *,
        for_reading_start: bool,
    ) -> bool | None:
        app, target = self._app, change.target
        if app.tts is not None or app.speech_backend is not None:
            settings = preserve_loaded_runtime_settings(app.settings, settings)
        was_live = app.is_live_running
        if not app.live_session.stop_for_settings(
            target, preserve_idle_voice=for_reading_start and not was_live
        ):
            return False

        with self._lock:
            change.committed = not change.cancelled()
        if change.committed:
            if target.reader is None and not target.run_while_current(
                app._close_capture_source
            ):
                return False
            if not self._refresh_runtime(settings, target):
                return False
            updated = self._refresh_reader(target)
            if updated is not True:
                return updated
        # A cancelled update resumes the old settings. A warm start supplies
        # its own Start command once recognition is ready.
        if was_live and not for_reading_start and target.same_run():
            app.live_session.toggle()
        return change.committed

    def _refresh_runtime(
        self, settings: AppSettings, target: ReadingCommandTarget
    ) -> bool:
        app = self._app
        previous_source = app.diagnostic_tools.capture_identity()
        previous_language = app.settings.ocr_language
        app.settings = settings
        if previous_language.casefold() != settings.ocr_language.casefold():
            app.ocr.configure_native(settings)
            if not target.current():
                return False
        app.speaker_announcements.reset_speaker()
        matcher = DialogueMatcher.load_optional(settings.reading_story_index)
        if not target.current():
            return False
        app.dialogue_matcher = matcher
        if not target.run_while_current(
            app.navigation.load_plan,
            app._load_live_speaker_corpus,
            app.audio_routing.configure_backend,
            app.refresh_corrections,
        ):
            return False

        capture = app._create_capture_target()
        if not target.current():
            return False
        app.capture_target = capture
        if previous_source != app.diagnostic_tools.capture_identity():
            app.diagnostics.clear()
        recorder = app._create_uncertain_frame_recorder()
        if not target.current():
            return False
        app.uncertain_frame_recorder = recorder
        return self._apply_audio(target)

    def _apply_audio(self, target: ReadingCommandTarget) -> bool:
        app = self._app
        tts, backend = app.tts, app.speech_backend
        volume = app.settings.output_volume_percent / 100
        speed = app.settings.speech_rate_percent / 100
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
                if not target.current():
                    return False
            if callable(set_speed):
                set_speed(speed)
                if not target.current():
                    return False
        set_generation_profile = getattr(backend, "set_generation_profile", None)
        if callable(set_generation_profile):
            set_generation_profile(app.settings.tts_profile)
        return target.current()

    def _refresh_reader(self, target: ReadingCommandTarget) -> bool | None:
        app = self._app
        # Preserve the detection worker, including a reading request's warm-up.
        if not target.run_while_current(app.ocr.retry_scene):
            return False
        app.anecdotes.script = None
        reader = target.reader
        if reader is None:
            return None
        configuration = self.live_configuration()
        comparison = app.recognition.evidence.new_comparison()
        advance = app.navigation.advance.callback()
        if not target.current():
            return False
        reader.capture.interval_seconds = configuration["interval_seconds"]
        reader.ocr.tracker_options = dict(configuration["tracker_options"])
        reader.frame_equivalent = comparison
        reader.advance.require_visible = True
        reader.advance.delay_seconds = get_auto_advance_delay_seconds(app.settings)
        reader.advance.set_callback(advance)
        if not target.current():
            return False
        if target.schedule is None:
            return self.configure_one_shot(target)
        return True

    def configure_one_shot(
        self, target: ReadingCommandTarget | None = None
    ) -> bool | None:
        """Bind the scheduler once. Each read samples the current capture settings."""
        app = self._app
        executor = app.capture_executor
        if executor is None or app.voice_router is None:
            return None
        if target is None:
            target = ReadingCommandTarget(app)
        schedule = app.dialog_read_scheduler_factory(
            executor,
            self._prepare_one_shot,
            live_reader=target.reader,
            error_handler=app.error_handler,
            observation_handler=app._enqueue_dialog,
            shutdown_requested=app.shutdown_requested,
        )
        if not target.current():
            return False
        app.schedule_dialog_read = schedule
        return True

    def _prepare_one_shot(self, stop: CancellationSignal) -> DialogRead:
        if self.applying:
            raise OCRPreviewCancelled("Reading settings are changing")
        return SnapshotSource.current(self._app).prepare("one-shot", stop=stop)

    def live_configuration(self) -> LiveConfiguration:
        """Share interval and tracking options across startup, replay and hot changes."""
        app = self._app
        configuration = get_live_configuration(app.settings)
        tracker_options: LiveTrackerOptions = {
            **configuration["tracker_options"],
            "complete_dialogue_only": (
                app.settings.audio_source_policy != "live-tts-only"
                or app.dialogue_matcher.has_original_speech
                or app.navigation.audio_active()
                or app.prepared_audio.active
            ),
        }
        if tracker_options["complete_dialogue_only"] and (
            app.dialogue_matcher.has_dialogue or app.prepared_audio.active
        ):
            tracker_options["incomplete_dialogue_probe"] = lambda character, text: (
                app.dialogue_matcher.is_unique_incomplete_prefix(character, text)
            )
        if (
            isinstance(app.speech_backend, GeneratedAudioFallbackBackend)
            and app.speech_backend.library is not None
        ):
            tracker_options["early_dialogue_resolver"] = partial(
                app.recognition.resolve_early_dialogue, stable=True
            )
        return {
            "interval_seconds": configuration["interval_seconds"],
            "tracker_options": tracker_options,
        }
