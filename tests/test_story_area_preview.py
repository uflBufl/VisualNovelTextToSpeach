import unittest
from dataclasses import asdict, replace
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from tests.ocr.anecdote_fixtures import dialogue as anecdote_dialogue
from vntts.capture.targets import DisplayCaptureTarget, WindowCaptureTarget
from vntts.capture.window import WindowInfo
from vntts.controller import AppController
from vntts.dialog_capture import CapturedDialogFrame
from vntts.model_assets import ModelDownloadCancelled
from vntts.ocr.assets import RecognitionFilesUnavailable
from vntts.ocr.detection import ScreenTextDetector
from vntts.ocr.regions import CaptureRegionNeedsCalibration, DialogRegion, OCRRegions
from vntts.ocr.screen_text import ScreenTextDetection, TextLine
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.areas import CaptureCalibration
from vntts.settings import AppSettings


class StoryAreaPreviewTest(unittest.TestCase):
    def setUp(self):
        self.controller = AppController(AppSettings(discover_text_layouts=False))
        self.image = Image.new("RGB", (400, 300), "navy")
        self.story = DialogRegion(0, 0.2, 1, 0.8)
        self.dialogue = DialogRegion(0, 0.7, 1, 0.3)
        self.cancel = Event()
        self.worker = Mock()
        self.controller.ocr._scene_worker = self.worker

    def line(self, text="Frozen story caption", top=0.3, confidence=95):
        return TextLine(DialogRegion(0.1, top, 0.8, 0.04), text, confidence)

    def preview(self, **kwargs):
        return self.controller.preview_story_area(
            self.image, self.story, self.dialogue, self.cancel, **kwargs
        )

    def use_detector(self, detector):
        def detect(image, *, cancel_event, **scope):
            self.assertIs(cancel_event, self.cancel)
            return detector.detect(image, **scope)

        self.worker.detect.side_effect = detect

    def test_preview_uses_draft_anecdote_preference_without_changing_live_settings(
        self,
    ):
        self.worker.detect.return_value = ScreenTextDetection((self.line(),))
        self.assertEqual(self.preview(detect_anecdotes=False).profile, "caption-ppocr")
        self.assertFalse(self.worker.detect.call_args.kwargs["detect_anecdotes"])
        self.preview()
        self.assertTrue(self.worker.detect.call_args.kwargs["detect_anecdotes"])

    def test_sheet_detection_follows_the_preview_area_and_toggle_on_any_source(self):
        detector = ScreenTextDetector()
        detector._detector = Mock(return_value=SimpleNamespace(boxes=[]))
        detector._crop_line = Mock()
        detector._recognizer = Mock(
            return_value=SimpleNamespace(
                txts=("Ada", "A new line that wraps", "onto the next row."),
                scores=(0.99, 0.99, 0.99),
            )
        )

        self.use_detector(detector)
        self.image = anecdote_dialogue("#d78b64")
        self.story = DialogRegion(0, 0, 1, 1)
        for target in (DisplayCaptureTarget(), WindowCaptureTarget("Novel")):
            with self.subTest(source=type(target).__name__):
                detected = self.preview(target=target)
                self.assertEqual(detected.profile, "anecdote-ppocr")
                self.assertEqual(detected.character, "Ada")
                self.assertEqual(
                    detected.text, "A new line that wraps onto the next row."
                )
                disabled = self.preview(target=target, detect_anecdotes=False)
                self.assertEqual(disabled.profile, "story-area-empty")

    def test_returns_selected_production_crop_without_touching_live_state(self):
        first = self.line()
        second = self.line("Second caption line", top=0.36)
        self.worker.detect.return_value = ScreenTextDetection((first, second))
        settings = asdict(self.controller.settings)
        profile_state = tuple(self.controller.profile_store.profiles)
        live_layout_state = vars(self.controller.capture.layout).copy()
        with (
            patch.object(self.controller.capture, "create_target") as capture,
            patch.object(self.controller.recognition, "resolve_result") as resolve,
            patch.object(self.controller.capture, "story_region") as permission,
        ):
            result = self.preview()
        self.assertEqual(result.text, "Frozen story caption Second caption line")
        self.assertEqual(result.profile, "caption-ppocr")
        expected = DialogRegion(0.1, 0.3, 0.8, 0.1).crop(self.image)
        self.assertEqual(result.processed_image.size, expected.size)
        self.assertEqual(result.processed_image.tobytes(), expected.tobytes())
        self.worker.detect.assert_called_once_with(
            self.image,
            allowed_region=self.story,
            covered_region=self.dialogue,
            dialogue_region=self.dialogue,
            detect_anecdotes=True,
            cancel_event=self.cancel,
            detailed=False,
        )
        self.assertEqual(asdict(self.controller.settings), settings)
        self.assertEqual(tuple(self.controller.profile_store.profiles), profile_state)
        self.assertEqual(vars(self.controller.capture.layout), live_layout_state)
        capture.assert_not_called()
        resolve.assert_not_called()
        permission.assert_not_called()

    def test_production_detector_preserves_body_presence_before_caption_recognition(
        self,
    ):
        detector = ScreenTextDetector()
        detector._load_models = Mock()
        detector._detector = Mock(
            return_value=SimpleNamespace(
                boxes=[
                    [[40, 15], [360, 15], [360, 27], [40, 27]],
                    [[40, 90], [360, 90], [360, 102], [40, 102]],
                    [[40, 240], [360, 240], [360, 252], [40, 252]],
                ]
            )
        )
        detector._recognizer = Mock(
            return_value=SimpleNamespace(txts=("Permitted caption",), scores=(0.95,))
        )
        detector._crop_line = Mock(return_value=np.zeros((12, 320, 3), dtype=np.uint8))
        self.use_detector(detector)
        result = self.preview()
        self.assertEqual(result.profile, "dialogue-active")
        self.assertEqual(result.text, "")
        detector._crop_line.assert_not_called()
        detector._recognizer.assert_not_called()

    def test_absent_and_covered_text_differ_from_ambiguous_and_uncertain_text(self):
        for lines, profile in (
            ((), "story-area-empty"),
            ((self.line(top=0.8),), "story-area-empty"),
            ((self.line(), self.line("Other block", top=0.55)), "layout-pending"),
            ((self.line(confidence=20),), "layout-pending"),
        ):
            with self.subTest(lines=lines):
                self.worker.detect.return_value = ScreenTextDetection(lines)
                result = self.preview()
                self.assertEqual(result.profile, profile)
                self.assertEqual(result.text, "")
                self.assertIsNone(result.processed_image)

    def test_nameplate_does_not_hide_caption_when_configured_dialogue_body_is_empty(
        self,
    ):
        regions = OCRRegions(DialogRegion(0, 0, 1, 0.25), DialogRegion(0, 0.4, 1, 0.6))
        detector = ScreenTextDetector()
        detector._load_models = Mock()
        detector._detector = Mock(
            return_value=SimpleNamespace(
                boxes=[
                    [[40, 192], [360, 192], [360, 204], [40, 204]],
                    [[40, 218], [100, 218], [100, 230], [40, 230]],
                ]
            )
        )
        detector._recognizer = Mock(
            return_value=SimpleNamespace(txts=("A central phrase.",), scores=(0.95,))
        )
        detector._crop_line = Mock(return_value=np.zeros((12, 320, 3), dtype=np.uint8))
        self.worker.detect.side_effect = lambda image, *, cancel_event, **scope: (
            detector.detect(image, **scope)
        )
        with patch.object(
            self.controller.capture,
            "calibration",
            return_value=CaptureCalibration(
                ("screen", None), self.dialogue, regions, None
            ),
        ):
            result = self.preview()
        self.assertEqual(result.text, "A central phrase.")
        self.assertEqual(result.profile, "caption-ppocr")
        detector._crop_line.assert_called_once()
        self.assertEqual(
            self.worker.detect.call_args.kwargs["dialogue_region"],
            DialogRegion(0, 0.82, 1, 0.18),
        )

    def test_changed_draft_does_not_reuse_another_crop_body_split(self):
        self.worker.detect.return_value = ScreenTextDetection((), True)
        regions = OCRRegions(DialogRegion(0, 0, 1, 0.25), DialogRegion(0, 0.4, 1, 0.6))
        saved = CaptureCalibration(
            ("screen", None), DialogRegion(0, 0.5, 1, 0.5), regions, None
        )
        for calibration in (saved, CaptureRegionNeedsCalibration()):
            with (
                self.subTest(calibration=calibration),
                patch.object(
                    self.controller.capture, "calibration", side_effect=[calibration]
                ) as resolve,
            ):
                result = self.preview()
                self.assertEqual(result.profile, "dialogue-active")
                self.assertEqual(
                    self.worker.detect.call_args.kwargs["dialogue_region"],
                    self.dialogue,
                )
                resolve.assert_called_once()

    def test_equal_draft_crop_uses_split_only_for_the_same_capture_target(self):
        self.worker.detect.return_value = ScreenTextDetection((), True)
        regions = OCRRegions(DialogRegion(0, 0, 1, 0.25), DialogRegion(0, 0.4, 1, 0.6))
        current = WindowCaptureTarget("Game")
        current.bind_window(WindowInfo(11, "Game", 42))
        other_instance = WindowCaptureTarget("Game")
        other_instance.bind_window(WindowInfo(12, "Game", 42))
        self.controller.capture_target = current
        self.controller.settings = self.controller.settings.updated(
            capture_mode="window", game_window_title="Game"
        )
        with patch.object(
            self.controller.capture,
            "calibration",
            return_value=CaptureCalibration(
                ("window", "game"), self.dialogue, regions, None
            ),
        ) as resolve:
            self.preview(target=current)
            self.assertEqual(
                self.worker.detect.call_args.kwargs["dialogue_region"],
                DialogRegion(0, 0.82, 1, 0.18),
            )
            for other in (
                other_instance,
                WindowCaptureTarget("Other game"),
                DisplayCaptureTarget(),
            ):
                with self.subTest(target=other):
                    self.preview(target=other)
                    self.assertEqual(
                        self.worker.detect.call_args.kwargs["dialogue_region"],
                        self.dialogue,
                    )
            resolve.assert_called_once()

            self.controller.capture_target = WindowCaptureTarget("Game")
            self.preview(target=other_instance)
            self.assertEqual(
                self.worker.detect.call_args.kwargs["dialogue_region"],
                self.dialogue,
            )
            resolve.assert_called_once()

    def test_draft_confidence_applies_only_to_preview(self):
        self.worker.detect.return_value = ScreenTextDetection(
            (self.line(confidence=70),)
        )
        self.controller.ocr.scene_unavailable = True
        self.assertEqual(self.preview(minimum_confidence=80).profile, "layout-pending")
        self.assertEqual(self.preview().profile, "caption-ppocr")
        self.assertEqual(self.controller.settings.ocr_minimum_confidence, 60)
        self.assertFalse(self.controller.ocr.scene_unavailable)

    def test_successful_preview_recovers_live_worker_but_does_not_grant_permission(
        self,
    ):
        self.controller.ocr.scene_unavailable = True
        self.controller.settings = replace(
            self.controller.settings, discover_text_layouts=True
        )
        self.worker.detect.return_value = ScreenTextDetection((self.line(),))
        self.assertEqual(self.preview().profile, "caption-ppocr")
        self.assertFalse(self.controller.ocr.scene_unavailable)
        frame = CapturedDialogFrame(
            self.dialogue.crop(self.image),
            0,
            canonical_image=self.image,
            capture_region=self.dialogue,
        )
        with patch.object(self.controller.capture, "story_region", return_value=None):
            self.assertIs(self.controller.scene.select(frame), frame)
        self.assertEqual(self.worker.detect.call_count, 1)
        with patch.object(
            self.controller.capture, "story_region", return_value=self.story
        ):
            selected = self.controller.scene.select(frame)
        self.assertEqual(selected.layout_kind, "caption")
        self.assertIs(self.controller.ocr._scene_worker, self.worker)

    def test_old_preview_cannot_clear_failure_of_replacement_worker(self):
        replacement = Mock()
        self.controller.ocr.scene_unavailable = True

        def detect(*_args, **_kwargs):
            with self.controller.ocr._scene_lock:
                self.controller.ocr._scene_worker = replacement
            return ScreenTextDetection((self.line(),))

        self.worker.detect.side_effect = detect
        self.assertEqual(self.preview().profile, "caption-ppocr")
        self.assertTrue(self.controller.ocr.scene_unavailable)
        self.assertIs(self.controller.ocr._scene_worker, replacement)

    def test_invalid_scope_and_threshold_fail_before_model_preparation(self):
        self.controller.ocr._scene_worker = None
        with patch("vntts.reading.ocr_runtime.cached_text_detection_models") as prepare:
            for minimum in (-1, 101, True, float("nan")):
                with self.subTest(minimum=minimum), self.assertRaises(ValueError):
                    self.preview(minimum_confidence=minimum)
            with self.assertRaisesRegex(ValueError, "contain the dialogue"):
                self.controller.preview_story_area(
                    self.image,
                    DialogRegion(0, 0, 1, 0.5),
                    self.dialogue,
                    self.cancel,
                )
            prepare.assert_not_called()

    def test_cancellation_before_and_during_detection_cannot_publish_text(self):
        self.controller.ocr.scene_unavailable = True
        self.cancel.set()
        with self.assertRaises(OCRPreviewCancelled):
            self.preview()
        self.worker.detect.assert_not_called()
        self.cancel.clear()

        def detect(*_args, **_kwargs):
            self.cancel.set()
            return ScreenTextDetection((self.line(),))

        self.worker.detect.side_effect = detect
        with self.assertRaises(OCRPreviewCancelled):
            self.preview()
        self.assertTrue(self.controller.ocr.scene_unavailable)

    def test_replaced_source_discards_preview_without_disabling_the_worker(self):
        def detect(*args, **kwargs):
            self.controller.capture_target = WindowCaptureTarget("New source")
            return ScreenTextDetection((self.line(),))

        with (
            patch.object(self.worker, "detect", side_effect=detect),
            self.assertRaises(OCRPreviewCancelled),
        ):
            self.preview(read_map_content=False)
        self.assertFalse(self.controller.ocr.scene_unavailable)
        self.worker.detect.return_value = ScreenTextDetection((self.line(),))
        self.assertEqual(self.preview(read_map_content=False).profile, "caption-ppocr")

    def test_worker_closing_before_detection_is_cancellation(self):
        def detect(*args, **kwargs):
            self.controller.request_shutdown()
            self.controller.ocr._close_scene()
            raise RuntimeError("Screen text worker is closed")

        self.worker.detect.side_effect = detect
        with self.assertRaises(OCRPreviewCancelled):
            self.preview()
        self.worker.close.assert_called_once()
        self.assertFalse(self.controller.ocr.scene_unavailable)

    def test_cancelled_scene_setup_does_not_disable_the_next_live_read(self):
        self.controller.ocr._scene_worker = None
        self.controller.error_handler = Mock()
        self.controller.settings = replace(
            self.controller.settings, discover_text_layouts=True
        )
        frame = CapturedDialogFrame(
            self.dialogue.crop(self.image),
            0,
            canonical_image=self.image,
            capture_region=self.dialogue,
        )

        def lookup():
            self.cancel.set()
            raise RecognitionFilesUnavailable("unavailable")

        with (
            patch(
                "vntts.reading.ocr_runtime.cached_text_detection_models",
                side_effect=lookup,
            ),
            self.assertRaises(OCRPreviewCancelled),
        ):
            self.controller.scene.select(
                frame, story_region=self.story, cancel_event=self.cancel
            )
        self.controller.error_handler.assert_not_called()
        self.assertFalse(self.controller.ocr.scene_unavailable)
        self.worker.detect.return_value = ScreenTextDetection((self.line(),))
        with (
            patch(
                "vntts.reading.ocr_runtime.cached_text_detection_models",
                return_value=("det", "rec"),
            ),
            patch(
                "vntts.reading.ocr_runtime.TextDetectionWorker",
                return_value=self.worker,
            ),
        ):
            selected = self.controller.scene.select(frame, story_region=self.story)
        self.assertEqual(selected.layout_kind, "caption")

    def test_missing_scene_files_fall_back_once_but_diagnostics_still_check(self):
        self.controller.ocr._scene_worker = None
        self.controller.error_handler = Mock()
        self.controller.settings = replace(
            self.controller.settings, discover_text_layouts=True
        )
        frame = CapturedDialogFrame(
            self.dialogue.crop(self.image),
            0,
            canonical_image=self.image,
            capture_region=self.dialogue,
        )
        error = RecognitionFilesUnavailable("missing")
        with patch(
            "vntts.reading.ocr_runtime.cached_text_detection_models", side_effect=error
        ) as lookup:
            for _ in range(2):
                self.assertIs(
                    self.controller.scene.select(frame, story_region=self.story), frame
                )
            lookup.assert_called_once()
            with self.assertRaises(RecognitionFilesUnavailable):
                self.controller.scene.select(
                    frame, story_region=self.story, require_model=True
                )
            self.controller.ocr.retry_scene()
            self.assertIs(
                self.controller.scene.select(frame, story_region=self.story), frame
            )
            self.assertEqual(lookup.call_count, 3)
        self.assertEqual(self.controller.error_handler.call_count, 2)

    def test_preparation_and_detection_errors_propagate_without_disabling_live(self):
        self.controller.ocr._scene_worker = None
        for error in (
            RuntimeError("Run `uv sync` to install screen text models"),
            ModelDownloadCancelled("Preparation cancelled"),
        ):
            with (
                self.subTest(error=error),
                patch(
                    "vntts.reading.ocr_runtime.cached_text_detection_models",
                    side_effect=error,
                ),
                self.assertRaises(type(error)) as caught,
            ):
                self.preview()
            self.assertIs(caught.exception, error)
            self.assertFalse(self.controller.ocr.scene_unavailable)
        self.controller.ocr._scene_worker = self.worker
        error = TimeoutError("Screen text detection timed out")
        self.worker.detect.side_effect = error
        with self.assertRaises(TimeoutError) as caught:
            self.preview()
        self.assertIs(caught.exception, error)
        self.assertFalse(self.controller.ocr.scene_unavailable)

    def test_failed_preview_preserves_earlier_model_unavailability(self):
        self.controller.ocr.scene_unavailable = True
        self.controller.ocr._scene_worker = None
        with (
            patch(
                "vntts.reading.ocr_runtime.cached_text_detection_models",
                side_effect=RuntimeError("Model unavailable"),
            ),
            self.assertRaises(RuntimeError),
        ):
            self.preview()
        self.assertTrue(self.controller.ocr.scene_unavailable)
        self.controller.ocr._scene_worker = self.worker
        self.worker.detect.side_effect = TimeoutError("Screen text detection timed out")
        with self.assertRaises(TimeoutError):
            self.preview()
        self.assertTrue(self.controller.ocr.scene_unavailable)

    def test_preview_and_live_reuse_one_worker_but_live_still_requires_permission(self):
        self.controller.ocr._scene_worker = None
        entered, release = Event(), Event()
        errors, results = [], []

        def prepare(*_args, **_kwargs):
            entered.set()
            self.assertTrue(release.wait(2))
            return "detector", "recognizer"

        def preview():
            try:
                results.append(self.preview())
            except Exception as error:
                errors.append(error)

        self.worker.detect.return_value = ScreenTextDetection((self.line(),))
        with (
            patch(
                "vntts.reading.ocr_runtime.cached_text_detection_models",
                side_effect=prepare,
            ) as preparation,
            patch(
                "vntts.reading.ocr_runtime.TextDetectionWorker",
                return_value=self.worker,
            ) as factory,
        ):
            first, second = Thread(target=preview), Thread(target=preview)
            first.start()
            self.assertTrue(entered.wait(2))
            second.start()
            release.set()
            first.join(2)
            second.join(2)
            self.assertFalse(first.is_alive() or second.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(
                [result.profile for result in results], ["caption-ppocr"] * 2
            )
            frame = CapturedDialogFrame(
                self.dialogue.crop(self.image),
                0,
                canonical_image=self.image,
                capture_region=self.dialogue,
            )
            self.assertIs(self.controller.scene.select(frame), frame)
            self.controller.settings = replace(
                self.controller.settings, discover_text_layouts=True
            )
            with patch.object(
                self.controller.capture, "story_region", return_value=None
            ):
                self.assertIs(self.controller.scene.select(frame), frame)
            with patch.object(
                self.controller.capture, "story_region", return_value=self.story
            ):
                selected = self.controller.scene.select(frame)
            self.assertEqual(selected.layout_kind, "caption")
            preparation.assert_called_once()
            factory.assert_called_once()


if __name__ == "__main__":
    unittest.main()
