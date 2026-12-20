import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from vntts.anecdote_speech import anecdote_voice_parts
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.controller import AppController
from vntts.ocr.detection import ScreenTextDetection, TextLine
from vntts.ocr.regions import DialogRegion
from vntts.ocr.result import OCRResult
from vntts.reading.areas import CaptureCalibration
from vntts.reading.tracking import SpeechChunk
from vntts.settings import AppSettings


class AnecdoteSpeechTest(unittest.TestCase):
    def test_read_once_prefers_the_full_sheet_and_keeps_unindexed_asides(self):
        controller = AppController(
            AppSettings(
                capture_mode="window",
                game_window_title="Reverse: 1999",
                audio_source_policy="live-tts-only",
            )
        )
        controller.capture_executor = Mock()
        controller.live_reader = Mock(is_running=False)
        controller.voice_router = Mock()
        controller.error_handler = Mock()
        controller._dialog_observed = Mock(return_value=None)
        controller._resolve_voice_label = Mock(return_value="X")
        controller._capture_calibration = Mock(
            return_value=CaptureCalibration(
                ("window", "reverse: 1999"),
                DialogRegion(0, 0.7, 1, 0.3),
                None,
                DialogRegion(0, 0, 1, 1),
            )
        )
        text = '"All clear." He looks around. "Wait!"'
        detector = controller.ocr._scene_worker = Mock()
        detector.detect.return_value = ScreenTextDetection(
            (
                TextLine(DialogRegion(0.1, 0.3, 0.1, 0.1), "X", 99),
                TextLine(DialogRegion(0.1, 0.5, 0.8, 0.1), text, 99),
            ),
            anecdote="dialogue",
        )
        image = Image.new("RGB", (800, 600))

        def capture(*args, canonical_handler, **kwargs):
            canonical_handler(image)
            return image.crop((0, 420, 800, 600)), None

        controller.runtime_lifecycle._configure_dialog_read(Path("captures"))
        self.assertTrue(controller.schedule_dialog_read())
        job = controller.capture_executor.submit.call_args
        read, *args = job.args
        with (
            patch("vntts.dialog_capture.capture_dialog", side_effect=capture),
            patch(
                "vntts.dialog_capture.recognize_screenshot_result",
                return_value=OCRResult("X", "Wait!", 99, "lower", 1),
            ) as lower,
        ):
            read(*args, **job.kwargs)
        controller.error_handler.assert_not_called()
        lower.assert_not_called()
        call = controller.live_reader.enqueue.call_args
        self.assertEqual(call.args, ("X", text))
        self.assertTrue(call.kwargs["one_shot"])
        self.assertTrue(call.kwargs["anecdote"])

    def test_role_changes_keep_apostrophes_and_embedded_single_quotes(self):
        self.assertEqual(
            anecdote_voice_parts("X", '''"It's the 'Storm'." He pauses. "Ready?"'''),
            [("X", "It's the 'Storm'."), ("Narrator", "He pauses."), ("X", "Ready?")],
        )
        self.assertEqual(
            anecdote_voice_parts("Ada", "She smiles. “Hello!”"),
            [("Narrator", "She smiles."), ("Ada", "Hello!")],
        )
        self.assertEqual(
            anecdote_voice_parts("Ada", "«Да». Она кивает."),
            [("Ada", "Да."), ("Narrator", "Она кивает.")],
        )

    def test_plain_narration_and_incomplete_quotes_keep_the_original_route(self):
        for speaker, text in (
            ("Narrator", 'She called it "home".'),
            ("X", '"A quote without an aside."'),
            ("X", '"A line that continues'),
            ("X", '"A." He pauses. "B'),
            ("X", "An ordinary line."),
        ):
            with self.subTest(text=text):
                self.assertEqual(anecdote_voice_parts(speaker, text), [])

    def test_aside_does_not_trigger_a_missing_voice_prompt_for_the_actor(self):
        controller = AppController(AppSettings())
        backend = SimpleNamespace(
            name="test",
            prepare_playback=lambda role, text: PreparedPlayback(
                SimpleNamespace(voice_reference_id=f"voice:{role.lower()}:1"),
                None,
                None,
                None,
                "live:test",
            ),
        )
        audio = controller.audio_routing.prepare_live_dialogue(
            backend, "X", 'He smiles. "Hello."', "reverse1999:hero-story-plot:1"
        )
        self.assertTrue(controller.audio_routing.has_resolved_voice(audio))

    def test_live_voice_parts_play_in_order_and_stop_on_interrupted_aside(self):
        controller = AppController(AppSettings())
        backend = SimpleNamespace(
            name="test",
            prepare_playback=lambda role, text: PreparedPlayback(
                (role, text), None, None, None, "live:test"
            ),
            play_prepared=Mock(
                side_effect=[
                    PlaybackOutcome(PlaybackStatus.COMPLETED, 20),
                    PlaybackOutcome(PlaybackStatus.INTERRUPTED, 10),
                ]
            ),
        )
        controller.speech_backend = backend
        text = '"All clear." He looks around. "Wait!"'
        chunk = SpeechChunk(1, "X", text, line_id="reverse1999:hero-story-plot:1")
        audio = controller.audio_routing.prepare_live_dialogue(
            backend, "X", text, chunk.line_id
        )
        reader = Mock()
        reader.is_playback_current.return_value = True
        controller._resolve_voice_label = Mock(return_value="voice")
        result = controller.dialogue_playback.dispatch(reader, chunk, audio)
        self.assertFalse(result.successful)
        self.assertEqual(
            [call.args[0].payload for call in backend.play_prepared.call_args_list],
            [("X", "All clear."), ("Narrator", "He looks around.")],
        )
        plain = controller.audio_routing.prepare_live_dialogue(
            backend, "X", text, "other"
        )
        self.assertEqual(plain.payload, ("X", text))
