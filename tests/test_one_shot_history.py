"""History follows actual manual playback, independently of live capture."""

import unittest
from functools import partial
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from tests.reading.test_live import QueuedExecutor
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.controller import (
    AppController,
    PreparedLiveChunkRoutes,
    create_dialog_read_scheduler,
)
from vntts.generated_audio import (
    AudioRouteTrace,
    GeneratedAudioRoute,
    LiveTTSRoute,
    PreparedGeneratedAudio,
)
from vntts.ocr.result import OCRResult
from vntts.reading.live import LiveDialogReader
from vntts.settings import AppSettings


class ManualExecutor(QueuedExecutor):
    def submit(self, function, *args, **kwargs):
        return super().submit(partial(function, *args, **kwargs))


class ManualPlaybackBackend:
    name = "manual-test"

    def __init__(self, *, generated=False, starts=True, interrupted=False):
        self.generated = generated
        self.starts = starts
        self.interrupted = interrupted
        self.on_started = lambda: None
        self.before_start = lambda _prepared: None

    def prepare_playback(self, character, text):
        return PreparedPlayback((character, text), 0, None, None, "live:manual-test")

    def prepare_route(self, character, text):
        if self.generated:
            return GeneratedAudioRoute(
                PreparedGeneratedAudio(
                    "story:1", "a" * 64, np.zeros(100, dtype=np.float32), 24000
                ),
                AudioRouteTrace(
                    None, "generated", "exact", None, None, "story:1", "verified"
                ),
            )
        return self.prepare_playback(character, text)

    def play_route(self, route, *, playback_guard=None):
        return self.play_prepared(route.prepared, playback_guard=playback_guard)

    def play_prepared(self, _prepared, *, playback_guard=None):
        from vntts.audio.observer import playback_started_context

        if playback_guard is not None and not playback_guard():
            return PlaybackOutcome(PlaybackStatus.INTERRUPTED, None)
        self.before_start(_prepared)
        if self.starts:
            started = playback_started_context.get()
            if started is not None:
                started()
            self.on_started()
        return PlaybackOutcome(
            PlaybackStatus.INTERRUPTED
            if self.interrupted
            else PlaybackStatus.COMPLETED,
            1,
            first_audio_ms=0 if self.starts else None,
        )


class OneShotHistoryTests(unittest.TestCase):
    def controller(self, backend):
        capture = ManualExecutor()
        speech = ManualExecutor()
        playback = ManualExecutor()
        errors = []
        dialogs = []
        controller = AppController(
            AppSettings(speaker_announcement_mode="off"),
            tts_factory=Mock(),
            error_handler=errors.append,
            dialog_handler=lambda character, text: dialogs.append((character, text)),
        )
        controller.speech_backend = backend
        controller.live_reader = LiveDialogReader(
            capture_executor=capture,
            ocr_executor=ManualExecutor(),
            speech_executor=speech,
            playback_executor=playback,
            capture_frame=Mock(),
            recognize_frame=Mock(),
            prepare_chunk=controller._prepare_live_chunk,
            play_prepared=controller._play_live_chunk,
            report_error=errors.append,
            first_pcm_on_prepare=False,
            playback_state_changed=lambda: controller.playback_state_handler(),
        )
        controller.schedule_dialog_read = create_dialog_read_scheduler(
            capture,
            Mock(),
            Path("captures"),
            live_reader=controller.live_reader,
            speech_handler=controller._enqueue_dialog,
            shutdown_requested=controller.shutdown_requested,
            error_handler=errors.append,
        )
        return controller, capture, speech, playback, errors, dialogs

    def capture_read(self, controller, capture, text):
        self.assertTrue(controller.read_once())
        with patch(
            "vntts.dialog_capture.analyze_dialog_snapshot",
            return_value=(
                Image.new("RGB", (1, 1)),
                None,
                OCRResult("Marcus", text, 99, "test", 1),
            ),
        ):
            capture.run_next()

    def test_manual_live_and_generated_reads_enter_history_only_at_playback_onset(self):
        text = "The complete dialogue line is ready."
        for generated in (False, True):
            with self.subTest(generated=generated):
                backend = ManualPlaybackBackend(generated=generated)
                controller, capture, speech, playback, errors, dialogs = (
                    self.controller(backend)
                )
                self.capture_read(controller, capture, text)
                self.assertEqual(dialogs, [("Marcus", text)])
                self.assertEqual(controller.history.snapshot(), [])
                speech.run_next()
                self.assertEqual(controller.history.snapshot(), [])
                observed_at_start = []
                backend.on_started = lambda: observed_at_start.extend(
                    controller.history.snapshot()
                )
                playback.run_next()
                self.assertEqual(
                    [(row.character, row.text) for row in observed_at_start],
                    [("Marcus", text)],
                )
                self.assertEqual(controller.history.snapshot(), observed_at_start)
                self.assertEqual(errors, [])
                self.assertFalse(controller.is_live_running)

    def test_canceling_manual_read_before_playback_leaves_no_history(self):
        controller, capture, speech, playback, errors, _dialogs = self.controller(
            ManualPlaybackBackend()
        )
        self.capture_read(controller, capture, "Queued but never spoken.")
        speech.run_next()
        controller.live_reader.clear_queue(reason="cancel-manual-read")
        playback.run_next()
        self.assertEqual(controller.history.snapshot(), [])
        self.assertEqual(errors, [])

    def test_speaking_signal_refreshes_ui_at_pcm_and_completion(self):
        backend = ManualPlaybackBackend()
        controller, capture, speech, playback, errors, _dialogs = self.controller(
            backend
        )
        updates = []
        controller.playback_state_handler = lambda: updates.append(
            controller.runtime_control_snapshot()["speaking"]
        )
        backend.before_start = lambda _prepared: self.assertFalse(
            controller.runtime_control_snapshot()["speaking"]
        )

        def at_onset():
            self.assertTrue(updates[-1])
            self.assertTrue(controller.runtime_control_snapshot()["queued"])

        backend.on_started = at_onset
        self.capture_read(controller, capture, "Starts when PCM reaches output.")
        speech.run_next()
        playback.run_next()
        self.assertEqual(updates, [True, False])
        self.assertEqual(errors, [])

    def test_completion_refresh_preserves_playback_warning(self):
        backend = ManualPlaybackBackend(interrupted=True)
        controller, capture, speech, playback, errors, _dialogs = self.controller(
            backend
        )
        statuses = []
        updates = []
        controller.status_handler = statuses.append
        controller.playback_state_handler = lambda: updates.append(
            controller.runtime_control_snapshot()["speaking"]
        )
        backend.on_started = lambda: controller.status_handler(
            "Playback interrupted; retry this dialogue."
        )
        self.capture_read(controller, capture, "Keep the interruption visible.")
        speech.run_next()
        playback.run_next()
        self.assertEqual(statuses[-1], "Playback interrupted; retry this dialogue.")
        self.assertEqual(updates, [True, False])
        self.assertEqual(errors, [])

    def test_repeat_waits_for_its_own_pcm_and_does_not_duplicate_history(self):
        backend = ManualPlaybackBackend()
        controller, capture, speech, playback, errors, _dialogs = self.controller(
            backend
        )
        reader = controller.live_reader
        updates = []
        controller.playback_state_handler = lambda: updates.append(
            reader.runtime_control_snapshot()["speaking"]
        )
        backend.before_start = lambda _prepared: self.assertFalse(
            reader.runtime_control_snapshot()["speaking"]
        )
        text = "Repeat the audible line."
        self.capture_read(controller, capture, text)
        speech.run_next()
        playback.run_next()
        self.assertTrue(reader.repeat_last())
        speech.run_next()
        playback.run_next()
        self.assertEqual(updates, [True, False, True, False])
        self.assertEqual([row.text for row in controller.history.snapshot()], [text])
        self.assertEqual(errors, [])

    def test_announcement_has_its_own_speaking_text_and_no_dialogue_history(self):
        backend = ManualPlaybackBackend()
        controller, capture, speech, playback, errors, _dialogs = self.controller(
            backend
        )
        reader = controller.live_reader
        text = "Only this dialogue belongs in history."
        announcement = LiveTTSRoute(
            backend.prepare_playback("Narrator", "Marcus:"),
            AudioRouteTrace(
                None,
                "live-accessibility-announcement",
                "speaker-change",
                None,
                None,
                None,
                "not-applicable",
            ),
            None,
            None,
        )
        reader.prepare_chunk = lambda _chunk: PreparedLiveChunkRoutes(
            backend.prepare_playback("Marcus", text), announcement, "Marcus"
        )
        before = []
        spoken = []
        statuses = []
        controller.status_handler = statuses.append
        backend.before_start = lambda prepared: before.append(
            (
                prepared.payload,
                reader.runtime_control_snapshot()["speaking"],
                controller.history.snapshot(),
            )
        )

        def at_onset():
            snapshot = reader.runtime_control_snapshot()
            self.assertEqual(
                snapshot["audio_source"] == "Speaker announcement",
                snapshot["speaking_character"] == "Narrator",
            )
            spoken.append(
                (
                    snapshot["speaking"],
                    snapshot["speaking_character"],
                    snapshot["speaking_text"],
                    [row.text for row in controller.history.snapshot()],
                )
            )

        backend.on_started = at_onset
        self.capture_read(controller, capture, text)
        speech.run_next()
        playback.run_next()
        self.assertEqual(
            before,
            [(("Narrator", "Marcus:"), False, []), (("Marcus", text), False, [])],
        )
        self.assertEqual(
            spoken,
            [(True, "Narrator", "Marcus.", []), (True, "Marcus", text, [text])],
        )
        self.assertIn("Announcing speaker: Marcus", statuses)
        self.assertTrue(statuses[-1].startswith("Audio source for Marcus:"))
        self.assertFalse(reader.runtime_control_snapshot()["speaking"])
        self.assertEqual(errors, [])

    def test_manual_read_interruption_records_only_audio_that_started(self):
        for starts in (False, True):
            with self.subTest(starts=starts):
                backend = ManualPlaybackBackend(starts=starts, interrupted=True)
                controller, capture, speech, playback, errors, _dialogs = (
                    self.controller(backend)
                )
                self.capture_read(controller, capture, "An interrupted dialogue.")
                speech.run_next()
                playback.run_next()
                self.assertEqual(
                    [row.text for row in controller.history.snapshot()],
                    ["An interrupted dialogue."] if starts else [],
                )
                self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
