"""History follows actual manual playback, independently of live capture."""

import unittest
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from tests.reading.test_live import QueuedExecutor
from vntts.application_lifecycle import ApplicationLifecycle
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.capture.provenance import CaptureProvenance
from vntts.controller import (
    AppController,
    create_dialog_read_scheduler,
)
from vntts.diagnostics import DiagnosticSnapshot
from vntts.generated_audio import PreparedGeneratedAudio
from vntts.ocr.corrections import OCRCorrectionDictionary
from vntts.ocr.regions import DialogRegion
from vntts.ocr.result import OCRResult
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.player_session import PlayerSessionOwner
from vntts.reading.areas import CaptureCalibration
from vntts.reading.audio_routes import (
    AudioRouteTrace,
    GeneratedAudioRoute,
    LiveTTSRoute,
)
from vntts.reading.audio_routing import PreparedLiveChunkRoutes
from vntts.reading.live import LiveDialogReader
from vntts.reading.stop import ReadingStopCoordinator, stop_reading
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
    def controller(self, backend, *, frame_selector=None, prefer_dialogue=True):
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
            prepare_chunk=controller.audio_routing.prepare_chunk,
            play_prepared=controller.dialogue_playback.play,
            report_error=errors.append,
            first_pcm_on_prepare=False,
            playback_state_changed=lambda: controller.playback_state_handler(),
        )
        controller.schedule_dialog_read = create_dialog_read_scheduler(
            capture,
            Mock(),
            Path("captures"),
            live_reader=controller.live_reader,
            observation_handler=controller.dialogues.enqueue,
            frame_selector=frame_selector,
            prefer_dialogue=prefer_dialogue,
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

    def test_each_submission_keeps_its_calibration_and_corrections_until_delivery(self):
        executor = ManualExecutor()
        first = CaptureCalibration(
            ("screen", None), DialogRegion(0, 0.6, 1, 0.4), None, None
        )
        second = replace(first, dialogue=DialogRegion(0, 0.7, 1, 0.3))
        calibration = first
        corrections = OCRCorrectionDictionary({"Mrcus": "Marcus"})
        errors, selected, spoken = [], [], []

        def select(frame, settings, *, cancel_event):
            selected.append(settings)
            return frame

        schedule = create_dialog_read_scheduler(
            executor,
            Mock(),
            Path("captures"),
            speech_handler=lambda speaker, text: spoken.append(speaker),
            error_handler=errors.append,
            calibration_provider=lambda: calibration,
            correction_dictionary_provider=lambda: corrections,
            frame_selector=select,
            prefer_dialogue=False,
        )
        with (
            patch(
                "vntts.dialog_capture.capture_dialog",
                return_value=(Image.new("RGB", (300, 100)), None),
            ) as capture,
            patch(
                "vntts.dialog_capture.recognize_dialog_image_result",
                return_value=OCRResult("Mrcus", "Hello.", 97, "test", 1),
            ),
        ):
            self.assertTrue(schedule())
            calibration = second
            corrections = OCRCorrectionDictionary({"Mrcus": "Marcus Aurelius"})
            executor.run_next().result()
            self.assertTrue(schedule())
            executor.run_next().result()

        self.assertEqual(errors, [])
        self.assertEqual(selected, [first, second])
        self.assertEqual(
            [call.kwargs["region"] for call in capture.call_args_list],
            [first.dialogue, second.dialogue],
        )
        self.assertEqual(spoken, ["Marcus", "Marcus Aurelius"])

    def test_stop_reaches_active_ocr_before_drain_and_allows_a_fresh_manual_read(self):
        controller, capture, speech, _, errors, dialogs = self.controller(
            ManualPlaybackBackend()
        )
        stop = ReadingStopCoordinator(
            ApplicationLifecycle(PlayerSessionOwner(controller))
        )
        image = Image.new("RGB", (300, 100))
        observed = []

        def recognize(*args, cancelled, **kwargs):
            self.assertFalse(cancelled())
            observed.append(cancelled)
            if len(observed) == 1:
                stop.interrupt()
                self.assertTrue(cancelled())
                return OCRResult("Marcus", "Stale", 99, "test", 1)
            return OCRResult("Marcus", "Fresh", 99, "test", 1)

        with (
            patch("vntts.dialog_capture.capture_dialog", return_value=(image, None)),
            patch(
                "vntts.dialog_capture.recognize_dialog_image_result",
                side_effect=recognize,
            ),
        ):
            self.assertTrue(controller.read_once())
            capture.run_next().result()
            self.assertEqual(errors, [])
            self.assertEqual(dialogs, [])
            self.assertFalse(speech.jobs)
            self.assertEqual(controller.history.snapshot(), [])
            self.assertFalse(controller.read_once())
            request = stop.running
            self.assertIsNotNone(request)
            self.assertTrue(
                stop_reading(
                    stop.lifecycle.session, request.generation, request.include_speech
                )
            )
            stop.finish(True, None)
            self.assertTrue(controller.live_reader.stop_event.is_set())
            self.assertTrue(controller.read_once())
            capture.run_next().result()
        self.assertTrue(observed[0]())
        self.assertEqual(errors, [])
        self.assertEqual(dialogs, [("Marcus", "Fresh")])
        self.assertTrue(speech.jobs)

    def test_cancelled_scene_detection_does_not_fall_back_to_dialogue(self):
        def select(frame, calibration, *, cancel_event):
            self.assertFalse(cancel_event.is_set())
            controller.schedule_dialog_read.cancel()
            self.assertTrue(controller.runtime_control_snapshot()["queued"])
            self.assertTrue(cancel_event.is_set())
            raise OCRPreviewCancelled("Stopped")

        controller, capture, speech, _, errors, dialogs = self.controller(
            ManualPlaybackBackend(), frame_selector=select, prefer_dialogue=False
        )
        with (
            patch(
                "vntts.dialog_capture.capture_dialog",
                return_value=(Image.new("RGB", (300, 100)), None),
            ),
            patch("vntts.dialog_capture.recognize_dialog_image_result") as ocr,
        ):
            self.assertTrue(controller.read_once())
            capture.run_next().result()
        self.assertFalse(controller.runtime_control_snapshot()["queued"])
        ocr.assert_not_called()
        self.assertEqual(errors, [])
        self.assertEqual(dialogs, [])
        self.assertFalse(speech.jobs)

    def test_one_shot_routes_its_own_capture_even_with_a_matching_old_diagnostic(self):
        text = "The complete dialogue line is ready."
        result = OCRResult("Marcus", text, 99, "test", 1)
        canonical = Image.new("RGB", (400, 300))
        dialogue = canonical.crop((0, 200, 400, 300))
        caption = canonical.crop((50, 50, 350, 80))
        provenance = CaptureProvenance(
            capture_id="fresh-capture",
            run_id=None,
            started_monotonic=1,
            completed_monotonic=2,
            requested_window_title=None,
            window_id=None,
            window_title=None,
            owner_pid=None,
            window_bounds=None,
            capture_bounds=None,
            output_dimensions=dialogue.size,
            success=True,
        )

        def capture_frame(_directory, *, canonical_handler, provenance_handler, **_):
            canonical_handler(canonical)
            provenance_handler(provenance)
            return dialogue, None

        for layout_kind in ("dialogue", "caption", "anecdote"):
            with self.subTest(layout=layout_kind):
                continue_point = (0.5, 0.2) if layout_kind == "anecdote" else None
                selected_provenance = replace(
                    provenance, output_dimensions=caption.size
                )

                def select_frame(frame, _calibration, *, cancel_event):
                    self.assertFalse(cancel_event.is_set())
                    self.assertIs(frame.canonical_image, canonical)
                    return replace(
                        frame,
                        image=caption,
                        provenance=selected_provenance,
                        layout_id=layout_kind,
                        layout_kind=layout_kind,
                        recognized_result=result,
                        continue_point=continue_point,
                        navigation_allowed=continue_point is not None,
                    )

                selector = Mock(side_effect=select_frame)
                controller, capture, _, _, errors, _ = self.controller(
                    ManualPlaybackBackend(),
                    frame_selector=selector,
                    prefer_dialogue=layout_kind == "dialogue",
                )
                controller.commit_diagnostic_snapshot(
                    DiagnosticSnapshot(
                        Image.new("RGB", dialogue.size),
                        character=result.character,
                        text=text,
                    )
                )
                self.assertTrue(controller.read_once())
                with (
                    patch(
                        "vntts.dialog_capture.capture_dialog",
                        side_effect=capture_frame,
                    ),
                    patch(
                        "vntts.dialog_capture.recognize_screenshot_result",
                        return_value=result,
                    ),
                ):
                    capture.run_next()

                reader = controller.live_reader
                self.assertIs(reader.frames.observed, reader.frames.latest)
                observed = reader.frames.observed.frame
                self.assertEqual(observed.layout_kind, layout_kind)
                self.assertEqual(observed.continue_point, continue_point)
                self.assertIsNone(observed.canonical_image)
                if layout_kind == "dialogue":
                    selector.assert_not_called()
                    self.assertIs(observed.image, dialogue)
                    self.assertIs(observed.provenance, provenance)
                else:
                    selector.assert_called_once()
                    self.assertIs(observed.image, caption)
                    self.assertIs(observed.provenance, selected_provenance)
                self.assertEqual(
                    reader.pipeline.snapshot().last_route_capture_id,
                    provenance.capture_id,
                )
                (chunk,) = reader.speech.accepted.values()
                self.assertEqual(chunk.anecdote, layout_kind == "anecdote")
                self.assertEqual(errors, [])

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
