import io
import json
import unittest
from contextlib import contextmanager, redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from tests.capture.native_fixtures import native_frame
from vntts.capture.native import CaptureError
from vntts.capture.screenshot import ScreenCaptureError, capture_dialog
from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import (
    WindowCaptureError,
    WindowCaptureUnavailableError,
    WindowGeometry,
    WindowInfo,
    WindowMinimizedError,
    WindowNotFoundError,
)
from vntts.dialog_capture import (
    CapturedDialogFrame,
    OCRError,
    ShortDialogueModelRequired,
    analyze_dialog_snapshot,
    capture_live_frame,
    format_runtime_error,
    read_dialog,
    read_dialog_safely,
    recognize_live_frame,
    recognize_screenshot_result,
)
from vntts.ocr.regions import DialogRegion, OCRRegions
from vntts.ocr.result import OCRResult
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.ocr.worker import PersistentOCR


class ScreenshotRecognitionTest(unittest.TestCase):
    def test_cancelled_custom_backend_never_publishes_a_late_result(self):
        stopped = Event()
        backend, observe, resolve = Mock(), Mock(), Mock()
        image = Image.new("RGB", (20, 20))

        def recognize(*args, **kwargs):
            stopped.set()
            return OCRResult("Narrator", "Late", 95, "test", 1)

        backend.recognize.side_effect = recognize
        for cancel in (stopped, stopped.is_set):
            with self.assertRaises(OCRPreviewCancelled):
                recognize_screenshot_result(
                    image,
                    ocr_backend=backend,
                    cancel=cancel,
                    raw_result_observer=observe,
                    result_resolver=resolve,
                )
        backend.recognize.assert_called_once()
        observe.assert_not_called()
        resolve.assert_not_called()

    def test_precomputed_frame_cancelled_during_voice_lookup_skips_diagnostics(self):
        stopped = Event()
        frame = CapturedDialogFrame(
            Image.new("RGB", (300, 100)),
            0,
            recognized_result=OCRResult("Narrator", "Late", 20, "test", 1),
        )
        publish, recorder, uncertain = Mock(), Mock(), Mock()
        with self.assertRaises(OCRPreviewCancelled):
            recognize_live_frame(
                frame,
                cancelled=stopped.is_set,
                voice_resolver=lambda _: stopped.set(),
                diagnostic_handler=publish,
                uncertain_frame_recorder=recorder,
                uncertain_handler=uncertain,
            )
        publish.assert_not_called()
        self.assertFalse(recorder.mock_calls)
        uncertain.assert_not_called()

    def test_cancellation_keeps_its_type_and_identity(self):
        for regions in (
            None,
            OCRRegions(DialogRegion(0, 0, 1, 0.3), DialogRegion(0, 0.4, 1, 0.6)),
        ):
            with self.subTest(regions=regions):
                cancelled = OCRPreviewCancelled("OCR preview cancelled")
                backend = Mock()
                backend.recognize.side_effect = cancelled
                with self.assertRaises(OCRPreviewCancelled) as caught:
                    recognize_screenshot_result(
                        Image.new("RGB", (20, 20)),
                        ocr_backend=backend,
                        ocr_regions=regions,
                    )
                self.assertIs(caught.exception, cancelled)

    def test_recognition_failures_keep_ocr_stage_and_cause(self):
        for failure in (TimeoutError("OCR timed out"), RuntimeError("worker died")):
            with self.subTest(error=type(failure).__name__):
                backend = Mock()
                backend.recognize.side_effect = failure
                with self.assertRaises(OCRError) as caught:
                    recognize_screenshot_result(
                        Image.new("RGB", (20, 20)), ocr_backend=backend
                    )
                self.assertIs(caught.exception.__cause__, failure)
                self.assertEqual(str(caught.exception), str(failure))


class CaptureProvenanceTest(unittest.TestCase):
    def setUp(self):
        self.window = WindowInfo(100, "Selected game", 42)
        self.backend = Mock()
        self.backend.list_windows.return_value = [self.window]
        self.backend.get_window.return_value = self.window
        self.backend.get_client_geometry.return_value = WindowGeometry(40, 50, 200, 100)
        self.target = WindowCaptureTarget("Selected game", self.backend)
        self.source = Mock(clock_offset=0.0, clock_uncertainty=0.001)
        self.source.capture.return_value = native_frame()
        factory = patch(
            "vntts.capture.targets.NativeCaptureSession", return_value=self.source
        )
        self.factory = factory.start()
        self.addCleanup(factory.stop)
        process = patch("vntts.capture.targets.psutil.Process")
        process.start()
        self.addCleanup(process.stop)
        fingerprint = patch(
            "vntts.capture.targets.process_fingerprint",
            return_value={"scheme": "test", "token": "selected-process"},
        )
        fingerprint.start()
        self.addCleanup(fingerprint.stop)
        self.addCleanup(self.target.close)
        self.region = DialogRegion(0, 0.5, 1, 0.5)

    def test_saved_capture_embeds_and_saves_truthful_scope_and_identity(self):
        records = []
        with TemporaryDirectory() as directory:
            image, output = capture_dialog(
                directory,
                capture_target=self.target,
                region=self.region,
                run_id="reading-run",
                provenance_handler=records.append,
            )
            saved = json.loads(output.with_suffix(".capture.json").read_text())
            with Image.open(output) as png:
                self.assertEqual(json.loads(png.info["capture_provenance"]), saved)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertNotEqual(record.capture_id, record.run_id)
        self.assertEqual(record.run_id, "reading-run")
        self.assertEqual(
            (record.window_id, record.owner_pid, record.window_title),
            (100, 42, "Selected game"),
        )
        self.assertEqual(
            record.window_bounds, {"left": 40, "top": 50, "width": 200, "height": 100}
        )
        self.assertEqual(
            record.capture_bounds, {"left": 0, "top": 50, "width": 200, "height": 50}
        )
        self.assertEqual(record.output_dimensions, (200, 50))
        self.assertEqual(
            (record.scope, record.mechanism),
            ("selected_window", "macos_screencapturekit"),
        )
        self.assertTrue(record.success)
        self.assertGreaterEqual(record.completed_monotonic, record.started_monotonic)
        self.assertEqual(image.info["capture_provenance"], record.as_dict())
        self.backend.list_windows.assert_called_once_with()

    def test_live_capture_has_unique_attempt_ids_and_run_correlation(self):
        records = []
        first = capture_live_frame(
            "unused",
            self.target,
            region=self.region,
            run_id="run",
            provenance_handler=records.append,
        )
        second = capture_live_frame(
            "unused", self.target, region=self.region, run_id="run"
        )
        self.assertIs(first.provenance, records[0])
        self.assertNotEqual(first.provenance.capture_id, second.provenance.capture_id)
        self.assertEqual(first.provenance.run_id, second.provenance.run_id)

    def test_dialogue_only_live_capture_preserves_pixels_and_bounds(self):
        full = capture_live_frame(
            "unused",
            self.target,
            region=self.region,
            scene_region=DialogRegion(0, 0, 1, 1),
        )
        dialogue = capture_live_frame("unused", self.target, region=self.region)
        self.assertEqual(full.canonical_image.size, (200, 100))
        self.assertIsNone(dialogue.canonical_image)
        self.assertEqual(dialogue.image.size, full.image.size)
        self.assertEqual(dialogue.image.tobytes(), full.image.tobytes())
        self.assertEqual(dialogue.capture_region, full.capture_region)
        self.assertEqual(
            dialogue.provenance.capture_bounds, full.provenance.capture_bounds
        )

    def test_snapshot_releases_idle_capture_before_ocr_and_preserves_live_capture(self):
        def recognize(*args, **kwargs):
            self.source.close.assert_called_once()
            return OCRResult("Ada", "Hello.", 99, "balanced", 1)

        with patch("vntts.dialog_capture.recognize_screenshot_result", recognize):
            analyze_dialog_snapshot("unused", capture_target=self.target)
        capture_live_frame("unused", self.target)
        capture_dialog("unused", capture_target=self.target, save_screenshot=False)
        capture_live_frame("unused", self.target)
        self.assertEqual(self.factory.call_count, 2)
        self.source.close.assert_called_once()
        self.target.close()
        self.assertEqual(self.source.close.call_count, 2)

    def test_one_time_capture_cancellation_is_silent_and_capture_errors_are_reported(
        self,
    ):
        with patch("vntts.dialog_capture.recognize_screenshot_result") as recognize:
            for failure in (
                CaptureError("Cancelled", code="cancelled"),
                CaptureError("Lost connection"),
            ):
                with self.subTest(code=failure.code):
                    stopped, errors = Event(), []

                    def capture(*, cancel):
                        self.assertFalse(cancel())
                        stopped.set()
                        self.assertTrue(cancel())
                        raise failure

                    self.source.capture.side_effect = capture
                    read_dialog_safely(
                        Mock(),
                        ".",
                        errors.append,
                        self.target,
                        region=self.region,
                        cancelled=stopped.is_set,
                    )
                    self.assertTrue(stopped.is_set())
                    if failure.code == "cancelled":
                        self.assertEqual(errors, [])
                    else:
                        (error,) = errors
                        self.assertIsInstance(error, ScreenCaptureError)
                        self.assertIs(error.__cause__, failure)
        recognize.assert_not_called()

    def test_one_time_read_keeps_capture_and_diagnostics_in_memory(self):
        for text in (
            "Hello.",
            "",
            "I remember this station from the summer we met.",
            "| remember this station from the summer we met.",
        ):
            with self.subTest(text=text), TemporaryDirectory() as directory:
                blocked = Path(directory) / "not-a-directory"
                blocked.write_text("existing file")
                voice_router, speech = Mock(), Mock()
                snapshots = []
                output = io.StringIO()
                result = OCRResult("Ada", text, 98, "standard", 1)
                with (
                    patch(
                        "vntts.dialog_capture.recognize_screenshot_result",
                        return_value=result,
                    ),
                    patch.object(
                        Image.Image, "save", side_effect=AssertionError("image saved")
                    ),
                    redirect_stdout(output),
                ):
                    read_dialog(
                        voice_router,
                        blocked / "screenshots",
                        capture_target=self.target,
                        speech_handler=speech,
                        diagnostic_handler=snapshots.append,
                        region=self.region,
                    )
                self.assertEqual(blocked.read_text(), "existing file")
                self.assertEqual(list(Path(directory).iterdir()), [blocked])
                self.assertEqual(snapshots[0].text, text)
                self.assertEqual(snapshots[0].image.size, (200, 50))
                self.assertEqual(snapshots[0].capture_provenance["window_id"], 100)
                self.assertNotIn("Screenshot", output.getvalue())
                self.assertNotIn("None", output.getvalue())
                if text:
                    speech.assert_called_once_with("Ada", text)
                else:
                    speech.assert_not_called()
                voice_router.speak.assert_not_called()

    def test_standard_dialogue_skips_story_detection_and_resolves_the_line_once(self):
        raw = OCRResult("Ada", "Hello.", 98, "standard", 1)
        story, resolve = Mock(), Mock(side_effect=lambda result: result)
        with patch(
            "vntts.dialog_capture.recognize_screenshot_result", return_value=raw
        ) as recognize:
            _, _, result = analyze_dialog_snapshot(
                "unused",
                capture_target=self.target,
                region=self.region,
                prefer_dialogue=True,
                frame_selector=story,
                result_resolver=resolve,
            )
        self.assertIs(result, raw)
        recognize.assert_called_once()
        self.assertTrue(recognize.call_args.kwargs["diagnose_missing_sparse_model"])
        resolve.assert_called_once_with(raw)
        story.assert_not_called()

    def test_empty_dialogue_checks_the_same_frame_for_a_story_caption(self):
        empty = OCRResult("Narrator", "", 0, "standard", 1)
        caption = OCRResult("Narrator", "Evening.", 97, "caption", 1)
        story = Mock(
            side_effect=lambda frame: replace(frame, recognized_result=caption)
        )
        with patch(
            "vntts.dialog_capture.recognize_screenshot_result", return_value=empty
        ) as recognize:
            _, _, result = analyze_dialog_snapshot(
                "unused",
                capture_target=self.target,
                region=self.region,
                prefer_dialogue=True,
                frame_selector=story,
            )
        self.assertIs(result, caption)
        recognize.assert_called_once()
        story.assert_called_once()
        self.source.capture.assert_called_once()

    def test_unread_short_dialogue_requests_its_recognizer_before_story_detection(self):
        short = OCRResult("Narrator", "", 0, "standard", 1, sparse_model_needed=True)
        story = Mock()
        with (
            patch(
                "vntts.dialog_capture.recognize_screenshot_result", return_value=short
            ),
            self.assertRaises(ShortDialogueModelRequired),
        ):
            analyze_dialog_snapshot(
                "unused",
                capture_target=self.target,
                region=self.region,
                prefer_dialogue=True,
                frame_selector=story,
            )
        story.assert_not_called()

    def test_missing_or_minimized_target_records_failure_without_desktop_fallback(self):
        for windows, error_type in (
            ([], "WindowNotFoundError"),
            ([WindowInfo(100, "Selected game", 42, True)], "WindowMinimizedError"),
        ):
            with self.subTest(error_type=error_type):
                self.backend.list_windows.return_value = windows
                target = WindowCaptureTarget("Selected game", self.backend)
                records = []
                with self.assertRaises(ScreenCaptureError) as caught:
                    capture_dialog(
                        "unused",
                        save_screenshot=False,
                        capture_target=target,
                        provenance_handler=records.append,
                    )
                self.assertIs(caught.exception.provenance, records[0])
                self.assertFalse(records[0].success)
                self.assertEqual(records[0].error_type, error_type)
                self.assertEqual(records[0].requested_window_title, "Selected game")
                self.source.capture.assert_not_called()

    def test_handle_reuse_requires_explicit_new_selection(self):
        capture_live_frame("unused", self.target)
        replacement = WindowInfo(100, "Selected game", 84)
        self.backend.get_window.return_value = replacement
        self.backend.list_windows.return_value = [replacement]
        records = []
        with self.assertRaises(ScreenCaptureError):
            capture_live_frame("unused", self.target, provenance_handler=records.append)
        self.assertFalse(records[0].success)
        self.assertEqual(records[0].owner_pid, 42)
        self.source.capture.return_value = native_frame(pid=84)
        selected = WindowCaptureTarget("Selected game", self.backend)
        self.addCleanup(selected.close)
        next_frame = capture_live_frame("unused", selected)
        self.assertTrue(next_frame.provenance.success)
        self.assertEqual(next_frame.provenance.owner_pid, 84)

    def test_sidecar_failure_preserves_embedded_successful_capture(self):
        with TemporaryDirectory() as directory:
            with patch.object(
                Path, "write_text", side_effect=PermissionError("private details")
            ):
                with self.assertWarnsRegex(RuntimeWarning, "PermissionError"):
                    image, output = capture_dialog(directory, region=self.region)
            self.assertTrue(image.info["capture_provenance"]["success"])
            with Image.open(output) as png:
                self.assertTrue(json.loads(png.info["capture_provenance"])["success"])

    def test_snapshot_capture_context_restores_controls_before_ocr_or_capture_error(
        self,
    ):
        for fail in (False, True):
            events = []

            @contextmanager
            def capture_context():
                events.append("hide")
                try:
                    yield
                finally:
                    events.append("restore")

            def pixels(*_args, **_kwargs):
                events.append("pixels")
                if fail:
                    raise RuntimeError("capture failed")
                return Image.new("RGB", (20, 20)), None

            def recognize(*_args, **_kwargs):
                events.append("ocr")
                return OCRResult("Ada", "Full dialogue.", 99, "balanced", 1)

            with (
                self.subTest(fail=fail),
                patch("vntts.dialog_capture.capture_dialog", side_effect=pixels),
                patch(
                    "vntts.dialog_capture.recognize_screenshot_result",
                    side_effect=recognize,
                ),
            ):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "capture failed"):
                        analyze_dialog_snapshot(
                            "unused", capture_context=capture_context
                        )
                else:
                    analyze_dialog_snapshot("unused", capture_context=capture_context)
                self.assertEqual(
                    events, ["hide", "pixels", "restore"] + ([] if fail else ["ocr"])
                )

    def test_diagnostic_snapshot_receives_capture_provenance(self):
        snapshots = []
        with patch(
            "vntts.dialog_capture.recognize_screenshot_result",
            return_value=OCRResult("Name", "Dialogue", 99, "balanced", 1),
        ):
            analyze_dialog_snapshot(
                "unused",
                capture_target=self.target,
                diagnostic_handler=snapshots.append,
            )
        self.assertEqual(snapshots[0].capture_provenance["window_id"], 100)

    def test_telemetry_failure_cannot_change_capture_success_or_primary_error(self):
        broken = Mock(side_effect=RuntimeError("telemetry failed"))
        with self.assertWarnsRegex(RuntimeWarning, "record capture provenance"):
            frame = capture_live_frame("unused", self.target, provenance_handler=broken)
        self.assertTrue(frame.provenance.success)
        self.backend.get_window.return_value = None
        self.backend.list_windows.return_value = []
        with self.assertWarnsRegex(RuntimeWarning, "record capture provenance"):
            with self.assertRaises(ScreenCaptureError) as caught:
                capture_live_frame("unused", self.target, provenance_handler=broken)
        self.assertIsInstance(caught.exception.__cause__, WindowNotFoundError)

    def test_native_layout_failure_records_failed_attempt(self):
        self.source.capture.side_effect = CaptureError(
            "Native layout changed", code="layout_changed"
        )
        records = []
        with self.assertRaises(ScreenCaptureError):
            capture_live_frame("unused", self.target, provenance_handler=records.append)
        self.assertFalse(records[0].success)
        self.assertEqual(records[0].error_type, "CaptureError")
        self.source.close.assert_called_once()

    def test_image_write_failure_is_reported_once_with_attempt_provenance(self):
        records = []
        with TemporaryDirectory() as directory:
            with patch.object(Image.Image, "save", side_effect=OSError("disk full")):
                with self.assertRaises(ScreenCaptureError) as caught:
                    capture_dialog(directory, provenance_handler=records.append)
        self.assertEqual(len(records), 1)
        self.assertFalse(records[0].success)
        self.assertEqual(records[0].error_type, "OSError")
        self.assertIs(caught.exception.provenance, records[0])

    def test_window_errors_are_expected_but_unrelated_errors_remain_unexpected(self):
        for kind in (
            WindowCaptureError,
            WindowCaptureUnavailableError,
            WindowNotFoundError,
            WindowMinimizedError,
        ):
            self.assertTrue(
                format_runtime_error(kind("closed")).startswith(
                    "Screen capture unavailable:"
                )
            )
        self.assertTrue(
            format_runtime_error(ValueError("bad data")).startswith(
                "Unexpected dialog processing failure:"
            )
        )
        wrapped = ScreenCaptureError("closed")
        wrapped.__cause__ = WindowNotFoundError("closed")
        self.assertTrue(
            format_runtime_error(wrapped).startswith("Screen capture unavailable:")
        )


def glyph_frame(
    text="Ouch", speaker="Name", *, brightness=230, shift=(0, 0), cue=False
):
    """Binary glyph fixtures isolate identity from antialiasing and camera noise."""
    image = Image.new("RGB", (256, 100), (25, 25, 25))
    mask = Image.new("1", image.size)
    draw = ImageDraw.Draw(mask)
    dx, dy = shift
    draw.text((3 + dx, 3 + dy), speaker, fill=1)
    draw.text((3 + dx, 50 + dy), text, fill=1)
    image.paste((brightness,) * 3, mask=mask)
    if cue:
        ImageDraw.Draw(image).polygon(((246, 84), (250, 84), (248, 88)), fill="white")
    return CapturedDialogFrame(image, 0)


def ridge_frame(text="A complete dialogue line.", speaker="Cornerstone"):
    image = Image.new("RGB", (1600, 324), (25,) * 3)
    draw = ImageDraw.Draw(image)
    # Three antialiased pixels produce five contiguous strong ridge rows.
    for y, brightness in ((163, 80), (164, 110), (165, 80)):
        draw.line((55, y, 1494, y), fill=(brightness,) * 3)
    draw.text((60, 111), speaker, fill="white", font_size=30)
    draw.text((60, 190), text, fill="white", font_size=30)
    return CapturedDialogFrame(image, 0)


class DialogFrameRegionsTest(unittest.TestCase):
    def test_snapshot_uses_the_effective_split_for_ocr_diagnostics_and_history(self):
        image = ridge_frame().image
        configured = OCRRegions(
            DialogRegion(0.01, 0.1, 0.85, 0.3),
            DialogRegion(0.02, 0.6, 0.93, 0.36),
        )
        result = OCRResult("Cornerstone", "A complete dialogue line.", 98, "test", 1)

        def capture(*args, canonical_handler, **kwargs):
            canonical_handler(image)
            return image, None

        for split in (None, configured):
            for prefer_dialogue in (True, False):
                snapshots, observed = [], []
                scene = Mock(side_effect=lambda frame: frame)
                with (
                    self.subTest(split=split, prefer_dialogue=prefer_dialogue),
                    patch("vntts.dialog_capture.capture_dialog", side_effect=capture),
                    patch(
                        "vntts.dialog_capture.recognize_dialog_image_result",
                        return_value=result,
                    ) as recognize,
                ):
                    analyze_dialog_snapshot(
                        "unused",
                        region=DialogRegion(0, 0, 1, 1),
                        ocr_regions=split,
                        prefer_dialogue=prefer_dialogue,
                        frame_selector=scene,
                        diagnostic_handler=snapshots.append,
                        frame_observer=observed.append,
                    )
                effective = recognize.call_args.kwargs["ocr_regions"]
                self.assertNotEqual(effective, split)
                self.assertEqual(effective.dialogue._pixel_box(*image.size)[1], 167)
                self.assertIs(snapshots[0].ocr_regions, effective)
                self.assertIs(observed[0].ocr_regions, effective)
                self.assertIsNone(observed[0].canonical_image)
                recognize.assert_called_once()
                if prefer_dialogue:
                    scene.assert_not_called()
                else:
                    self.assertIs(scene.call_args.args[0].ocr_regions, effective)

    def test_missing_divider_is_checked_once_per_frame_including_ocr_and_history(self):
        image = Image.new("RGB", (480, 120), "black")
        configured = OCRRegions(
            DialogRegion(0, 0, 1, 0.3), DialogRegion(0, 0.4, 1, 0.6)
        )
        result = OCRResult("Marcus", "Hello.", 98, "test", 1)
        worker = PersistentOCR()
        self.addCleanup(worker.close)

        def capture(*args, canonical_handler, **kwargs):
            canonical_handler(image)
            return image, None

        for split in (None, configured):
            observed = []
            with (
                self.subTest(split=split),
                patch("vntts.dialog_capture.capture_dialog", side_effect=capture),
                patch(
                    "vntts.ocr.layout._dialogue_divider", return_value=None
                ) as detect,
                patch("vntts.ocr.worker._shared_service", return_value=worker),
                patch(
                    "vntts.ocr.pipeline._recognize_preprocessed_dialog",
                    return_value=result,
                ),
                patch(
                    "vntts.ocr.pipeline._recognize_isolated_region", return_value=result
                ),
            ):
                analyze_dialog_snapshot(
                    "unused",
                    region=DialogRegion(0, 0, 1, 1),
                    ocr_regions=split,
                    prefer_dialogue=True,
                    frame_selector=lambda frame: frame,
                    frame_observer=observed.append,
                )
                self.assertIs(observed[0].ocr_regions, split)
                self.assertIsNone(observed[0].canonical_image)
                detect.assert_called_once()
                detect.reset_mock()
                recognize_live_frame(CapturedDialogFrame(image, 0, split))
                detect.assert_called_once()
                detect.reset_mock()
                recognize_live_frame(
                    SimpleNamespace(image=image, capture_ms=0, ocr_regions=split)
                )
                detect.assert_called_once()

    def test_copying_frame_metadata_preserves_layout_only_for_the_same_image(self):
        image = ridge_frame().image
        blank = Image.new("RGB", image.size, "black")
        configured = OCRRegions(
            DialogRegion(0.01, 0.1, 0.85, 0.3),
            DialogRegion(0.02, 0.6, 0.93, 0.36),
        )
        for split in (None, configured):
            with self.subTest(split=split):
                frame = CapturedDialogFrame(blank, 0, split)
                with patch("vntts.ocr.layout._dialogue_divider") as detect:
                    copy = replace(frame, layout_detection_ms=1)
                    detect.assert_not_called()
                detected = replace(copy, image=image)
                self.assertNotEqual(detected.ocr_regions, split)
                self.assertIs(replace(detected, image=blank).ocr_regions, split)
                self.assertIs(
                    replace(copy, ocr_regions=configured).ocr_regions, configured
                )

    def test_image_callbacks_and_uncropped_caption_fallback_share_effective_regions(
        self,
    ):
        original = ridge_frame()
        for frame in (
            SimpleNamespace(image=original.image, capture_ms=0),
            CapturedDialogFrame(original.image, 0, layout_kind="caption"),
        ):
            snapshots = []
            with (
                self.subTest(frame=type(frame).__name__),
                patch(
                    "vntts.dialog_capture.recognize_dialog_image_result",
                    return_value=OCRResult(
                        "Cornerstone", "A complete dialogue line.", 98, "test", 1
                    ),
                ) as ocr,
            ):
                recognize_live_frame(frame, diagnostic_handler=snapshots.append)
            self.assertEqual(ocr.call_args.kwargs["ocr_regions"], original.ocr_regions)
            self.assertEqual(snapshots[0].ocr_regions, original.ocr_regions)

    def test_five_row_divider_preserves_complete_speaker_and_dialogue(self):
        frame = ridge_frame()
        self.assertIsNotNone(frame.ocr_regions)
        regions = frame.ocr_regions
        self.assertEqual(regions.dialogue._pixel_box(*frame.image.size)[1], 167)
        draw = ImageDraw.Draw(frame.image)
        for region, position, text in (
            (regions.speaker, (60, 111), "Cornerstone"),
            (regions.dialogue, (60, 190), "A complete dialogue line."),
        ):
            with self.subTest(text=text):
                left, top, right, bottom = region._pixel_box(*frame.image.size)
                ink_left, ink_top, ink_right, ink_bottom = draw.textbbox(
                    position, text, font_size=30
                )
                self.assertLessEqual(left, ink_left)
                self.assertLessEqual(top, ink_top)
                self.assertGreaterEqual(right, ink_right)
                self.assertGreaterEqual(bottom, ink_bottom)


if __name__ == "__main__":
    unittest.main()
