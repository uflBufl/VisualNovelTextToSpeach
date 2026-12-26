import unittest
from dataclasses import replace
from threading import Event
from unittest.mock import Mock, patch

from PIL import Image

from tests.reading.test_live import QueuedExecutor
from vntts.controller import AppController
from vntts.dialog_capture import CapturedDialogFrame
from vntts.ocr.regions import DialogRegion
from vntts.ocr.screen_text import ScreenTextDetection, TextLine
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.areas import CaptureCalibration
from vntts.reading.live import LiveDialogReader
from vntts.reading.one_shot import DialogReadScheduler
from vntts.reading.page_progress import PageProgress
from vntts.reading.screen_page import select_page
from vntts.reading.snapshot import SnapshotSource
from vntts.settings import AppSettings
from vntts.voices import CharacterVoiceRegistry


def row(text, y, x=0.36, w=0.48, h=0.025, confidence=98):
    return TextLine(DialogRegion(x, y, w, h), text, confidence)


class ScreenPageTests(unittest.TestCase):
    def setUp(self):
        self.window = Image.new("RGB", (800, 480))
        self.region = DialogRegion(0, 0, 1, 1)
        self.dialogue = DialogRegion(0, 0.7, 1, 0.3)
        self.frame = CapturedDialogFrame(
            self.dialogue.crop(self.window),
            0,
            canonical_image=self.window,
            capture_region=self.dialogue,
        )

    def page(self, *rows):
        return select_page(self.frame, ScreenTextDetection(rows), self.region, 60)

    def test_centered_location_then_typing_prose_ignores_duplicate_sidebar(self):
        labels = (
            row("Port", 0.16, 0.04, 0.1),
            row("North Pier", 0.2, 0.04, 0.14),
            row("Evening", 0.24, 0.04, 0.09),
            row("Next", 0.08, 0.88, 0.06),
        )
        heading = row("North Pier (Evening)", 0.2, 0.46, 0.32)
        first = self.page(*labels, heading)
        p = PageProgress()
        self.assertEqual(p.observe(first.page_lines), ())
        self.assertEqual(p.observe(first.page_lines), (heading.text,))
        appearing = self.page(row("The wind was s", 0.62, w=0.27), *labels, heading)
        self.assertEqual(p.observe(appearing.page_lines), ())
        full = self.page(
            row("across the bay.", 0.53, w=0.23),
            *labels,
            row("The wind was sweeping", 0.5),
            heading,
        )
        self.assertEqual(
            p.observe(full.page_lines), ("The wind was sweeping across the bay.",)
        )
        self.assertEqual(p.observe(first.page_lines), ())
        self.assertEqual(p.observe(full.page_lines), ())

    def test_pinned_title_and_clipped_fragment_do_not_end_a_sentence(self):
        title = row("A message", 0.12, w=0.2, h=0.032)
        a = row("This was only the beginning.", 0.21)
        b = row("We crossed the empty field and", 0.24)
        first = self.page(title, a, b, row("nersh", 0.269, x=0.57, w=0.05, h=0.012))
        second = self.page(
            title, row(b.text, 0.18), row("reached the door.", 0.21, w=0.25)
        )
        p = PageProgress()
        p.observe(first.page_lines)
        self.assertEqual(p.observe(first.page_lines), (title.text, a.text))
        self.assertEqual(
            p.observe(second.page_lines),
            ("We crossed the empty field and reached the door.",),
        )
        self.assertEqual(p.observe(first.page_lines), ())
        self.assertEqual(p.observe(second.page_lines), ())
        self.assertFalse(second.as_pending().page_lines)

    def test_speaker_changes_are_announced_but_repeated_quotes_are_read(self):
        rows = []
        for i, speaker in enumerate(("Mira", "Mira", "Kai", "Mira")):
            top = 0.1 + 0.15 * i
            rows.extend([row(speaker, top, w=0.1), row('"Is that you?"', top + 0.036)])
        page = self.page(*rows)
        expected = (
            "Mira",
            '"Is that you?"',
            '"Is that you?"',
            "Kai",
            '"Is that you?"',
            "Mira",
            '"Is that you?"',
        )
        self.assertEqual(page.recognized_result.text, "\n".join(expected))
        p = PageProgress()
        first = self.page(*rows[:4])
        p.observe(first.page_lines)
        self.assertEqual(p.observe(first.page_lines), expected[:3])
        self.assertEqual(p.observe(page.page_lines), expected[3:])
        self.assertEqual(p.observe(first.page_lines), ())

    def test_unrelated_body_under_same_title_cannot_establish_position(self):
        title = row("The log of a very long journey", 0.12)
        a = self.page(title, row("Sailed all morning.", 0.2))
        b = self.page(title, row("A blizzard struck at night.", 0.2))
        p = PageProgress()
        p.observe(a.page_lines)
        self.assertEqual(p.observe(a.page_lines), (title.text, "Sailed all morning."))
        self.assertFalse(p.observe(b.page_lines))
        self.assertFalse(p.observe(b.page_lines))

    def setup_controller(self):
        app = AppController(
            AppSettings(
                read_screen_pages=True,
                discover_text_layouts=True,
                auto_advance_enabled=True,
                capture_mode="window",
                game_window_title="Example",
                live_sequence_mode="audio-auto",
                live_speaker_corpus="missing",
                live_sequence_plan="missing",
            )
        )
        self.app = app
        app.live_reader = LiveDialogReader(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=QueuedExecutor(),
            playback_executor=QueuedExecutor(),
            capture_frame=Mock(),
            recognize_frame=Mock(),
            prepare_chunk=Mock(),
            play_prepared=Mock(),
            report_error=Mock(),
        )
        self.calibration = CaptureCalibration(
            ("window", "Example"), self.dialogue, None, self.region
        )
        self.enterContext(
            patch.object(app.capture, "calibration", return_value=self.calibration)
        )
        self.detector = Mock()
        self.enterContext(patch.object(app.ocr, "_worker", return_value=self.detector))
        self.detector.detect.return_value = ScreenTextDetection(
            (
                row("A sentence in the dialogue area.", 0.75),
                row("A tail still being", 0.78),
            ),
            dialogue_text_present=True,
        )
        self.enterContext(
            patch.object(app.recognition, "resolve_text", side_effect=AssertionError)
        )
        self.enterContext(
            patch.object(
                app.scene.anecdotes, "pending_documents", side_effect=AssertionError
            )
        )
        self.enterContext(
            patch.object(app.scene.anecdotes, "observe", side_effect=AssertionError)
        )

    def test_page_precedes_game_routes_and_cannot_advance(self):
        self.setup_controller()
        app = self.app
        self.assertTrue(app.can_start_live_from_ocr())
        self.assertIsNone(app.navigation.advance.callback())
        self.assertIsNone(app.navigation.cursor)
        self.assertFalse(app.live_speaker_corpus_error)
        self.assertTrue(app.live_session._voice_preflight_allows_start())
        selected = app.scene.live(self.frame, self.calibration, app.scene.begin())
        self.assertEqual(selected.layout_id, "screen-page")
        self.assertTrue(selected.layout.page)
        self.assertIsNone(selected.ocr_purpose(Mock()))
        self.assertIsNone(selected.document)
        self.assertFalse(selected.navigation_allowed)
        self.assertFalse(selected.recognized_result.source_text_confirmed)
        self.assertEqual(
            selected.recognized_result.text, "A sentence in the dialogue area."
        )
        options = self.detector.detect.call_args.kwargs
        self.assertIsNone(options["covered_region"])
        self.assertFalse(options["detect_anecdotes"])
        self.assertTrue(options["detailed"])

    def test_page_startup_preserves_story_preferences_but_loads_the_live_model(self):
        saved = AppSettings(
            story_index="saved.jsonl",
            live_sequence_plan="saved.json",
            live_sequence_mode="audio-auto",
            audio_source_policy="prefer-game-audio",
        )
        settings = saved.updated(read_screen_pages=True)
        factory = Mock(supports_deferred_startup=True)
        app = AppController(
            settings.updated(speech_backend="chatterbox-nano"),
            chatterbox_backend_factory=factory,
            model_asset_manager_factory=Mock(),
        )
        app.voice_registry_initializer = Mock(return_value=CharacterVoiceRegistry())
        self.assertTrue(app.speech_startup.initialize())
        self.assertNotIn("defer_startup", factory.call_args.kwargs)
        self.assertFalse(settings.show_sequence_controls)
        self.assertIsNone(settings.reading_story_index)
        self.assertTrue(saved.show_sequence_controls)
        self.assertEqual(settings.updated(read_screen_pages=False), saved)

    def test_stale_capture_cannot_publish_page_after_stop(self):
        self.setup_controller()
        stop = Event()
        self.detector.detect.side_effect = lambda *a, **kw: stop.set()
        with self.assertRaises(OCRPreviewCancelled):
            self.app.scene.live(
                self.frame, self.calibration, self.app.scene.begin(stop)
            )

    def test_no_scene_does_not_fall_back_to_dialogue(self):
        self.setup_controller()
        selected = self.app.scene.live(
            self.frame, replace(self.calibration, scene=None), self.app.scene.begin()
        )
        self.assertEqual(selected.layout_id, "screen-page")
        self.assertFalse(selected.page_lines)
        self.assertFalse(selected.navigation_allowed)
        self.detector.detect.assert_not_called()

    def test_preview_and_one_shot_read_visible_sentences_without_story_or_clicks(self):
        self.setup_controller()
        app = self.app
        reader = app.live_reader
        app.settings = app.settings.updated(read_screen_pages=False)
        with (
            patch.object(app.capture, "calibration", side_effect=AssertionError),
            patch(
                "vntts.dialog_capture.resolve_ocr_regions", side_effect=AssertionError
            ),
        ):
            preview = app.preview_story_area(
                self.window, self.region, self.dialogue, Event(), read_screen_pages=True
            )
        self.assertEqual(preview.text, "A sentence in the dialogue area.")
        self.assertEqual(
            self.detector.detect.call_args.kwargs["allowed_region"], self.region
        )
        self.assertFalse(reader.speech.accepted)
        app.settings = app.settings.updated(read_screen_pages=True)
        executor = Mock()
        diagnostic = Mock()
        schedule = DialogReadScheduler(
            executor,
            lambda stop: SnapshotSource.current(app).prepare(
                "one-shot", stop=stop, diagnostic_handler=diagnostic
            ),
            live_reader=reader,
            observation_handler=app._enqueue_dialog,
        )
        self.assertTrue(schedule())
        read, *args = executor.submit.call_args.args

        def capture(_directory, *, canonical_handler, provenance_handler, **_kwargs):
            provenance_handler(Mock(capture_id="snapshot-1", completed_monotonic=2.0))
            canonical_handler(self.window)
            return self.frame.image, None

        with (
            patch("vntts.dialog_capture.capture_dialog", side_effect=capture),
            patch(
                "vntts.dialog_capture.recognize_screenshot_result",
                side_effect=AssertionError,
            ),
        ):
            read(*args, **executor.submit.call_args.kwargs)
        (chunk,) = reader.speech.accepted.values()
        self.assertTrue(chunk.one_shot and chunk.screen_page)
        self.assertEqual(chunk.text, preview.text)
        self.assertEqual(chunk.capture_id, "snapshot-1")
        self.assertEqual(chunk.character, "Narrator")
        self.assertIsNone(chunk.line_id)
        self.assertEqual(reader.active_generation, reader.advance.blocked_generation)
