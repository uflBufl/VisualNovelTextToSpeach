import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtWidgets import QApplication

from tests.ocr import test_adaptive as test_adaptive_ocr
from vntts.capture.targets import DisplayCaptureTarget, WindowCaptureTarget
from vntts.controller import AppController
from vntts.ocr.regions import (
    CAPTURE_COORDINATE_SPACE,
    DialogRegion,
    OCRRegions,
    get_dialog_region,
    load_dialog_region,
    save_dialog_region,
    save_story_region,
)
from vntts.ocr.result import OCRResult
from vntts.ocr.screen_text import ScreenTextDetection
from vntts.path_safety import read_regular_text
from vntts.profiles import GameProfileStore
from vntts.profiles_ui import GameProfilesDialog
from vntts.reading.snapshot import SnapshotSource
from vntts.settings import AppSettings


class ProfileCaptureRegionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def test_active_profile_and_calibration_drive_runtime_capture(self):
        with TemporaryDirectory() as directory:
            store = GameProfileStore(Path(directory) / "profiles.json")
            first_region = DialogRegion(0.1, 0.5, 0.8, 0.3)
            second_region = DialogRegion(0.2, 0.4, 0.7, 0.4)
            first = store.create("First", AppSettings(), region=first_region)
            second = store.create("Second", AppSettings(), region=second_region)
            self.assertEqual(
                second.updated_from_settings(AppSettings()).dialog_region,
                second_region,
            )
            controller = AppController(first.apply(AppSettings()), profile_store=store)
            with patch("vntts.reading.capture.capture_live_frame") as capture:
                controller.capture.live_frame()
                self.assertEqual(capture.call_args.kwargs["region"], first_region)

                controller.settings = second.apply(AppSettings())
                controller.capture.live_frame()
                self.assertEqual(capture.call_args.kwargs["region"], second_region)

                calibrated = DialogRegion(0.3, 0.3, 0.6, 0.5)
                store.update_region(second.id, calibrated)
                controller.capture.live_frame()
                self.assertEqual(capture.call_args.kwargs["region"], calibrated)

    def test_environment_override_precedes_active_profile(self):
        profile_region = DialogRegion(0.1, 0.5, 0.8, 0.3)
        override = DialogRegion(0.2, 0.4, 0.7, 0.4)
        with patch.dict(os.environ, {"VNTTS_DIALOG_REGION": "0.2,0.4,0.7,0.4"}):
            self.assertEqual(get_dialog_region(profile_region), override)

    def test_controller_geometry_resets_with_profile_run_and_calibration(self):
        with TemporaryDirectory() as directory:
            store = GameProfileStore(Path(directory) / "profiles.json")
            region = DialogRegion(0, 0.6, 1, 0.4)
            first = store.create("First", AppSettings(), region=region)
            second = store.create("Second", AppSettings(), region=region)
            controller = AppController(first.apply(AppSettings()), profile_store=store)
            controller.live_reader = SimpleNamespace(run_id="first-run")
            detected, _ = test_adaptive_ocr.AdaptiveOCRTest.frame()
            blank = Image.new("RGB", detected.size)
            configured = OCRRegions(
                DialogRegion(0.1, 0.1, 0.3, 0.2),
                DialogRegion(0.1, 0.4, 0.7, 0.5),
            )
            with patch("vntts.dialog_capture.capture_dialog") as capture:
                capture.return_value = (detected, None)
                learned = controller.capture.live_frame()
                self.assertIsNotNone(learned.ocr_regions)
                capture.return_value = (blank, None)
                self.assertEqual(
                    controller.capture.live_frame().ocr_regions, learned.ocr_regions
                )

                controller.settings = second.apply(AppSettings())
                self.assertIsNone(controller.capture.live_frame().ocr_regions)

                capture.return_value = (detected, None)
                self.assertIsNotNone(controller.capture.live_frame().ocr_regions)
                capture.return_value = (blank, None)
                controller.live_reader.run_id = "second-run"
                self.assertIsNone(controller.capture.live_frame().ocr_regions)

                capture.return_value = (detected, None)
                self.assertIsNotNone(controller.capture.live_frame().ocr_regions)
                capture.return_value = (blank, None)
                calibrated = DialogRegion(0, 0.5, 1, 0.5)
                store.update_region(second.id, calibrated)
                self.assertIsNone(controller.capture.live_frame().ocr_regions)

                capture.return_value = (detected, None)
                self.assertIsNotNone(controller.capture.live_frame().ocr_regions)
                capture.return_value = (blank, None)
                store.update_capture_regions(second.id, calibrated, configured)
                self.assertEqual(
                    controller.capture.live_frame().ocr_regions, configured
                )

    def test_configured_layout_is_captured_with_its_profile_and_manual_diagnostics(
        self,
    ):
        with TemporaryDirectory() as directory:
            store = GameProfileStore(Path(directory) / "profiles.json")
            regions = OCRRegions(
                DialogRegion(0.1, 0.1, 0.3, 0.2), DialogRegion(0.1, 0.4, 0.8, 0.4)
            )
            first = store.create(
                "First",
                AppSettings(),
                region=DialogRegion(0, 0.6, 1, 0.4),
                ocr_regions=regions,
            )
            second = store.create(
                "Second", AppSettings(), region=DialogRegion(0, 0.5, 1, 0.5)
            )
            controller = AppController(first.apply(AppSettings()), profile_store=store)
            with patch("vntts.reading.capture.capture_live_frame") as capture:
                controller.capture.live_frame()
                self.assertEqual(capture.call_args.kwargs["ocr_regions"], regions)
                controller.settings = second.apply(AppSettings())
                controller.capture.live_frame()
                self.assertIsNone(capture.call_args.kwargs["ocr_regions"])
            controller.settings = first.apply(AppSettings())
            with patch.dict(os.environ, {"VNTTS_DIALOG_REGION": "0,0.5,1,0.5"}):
                self.assertIsNone(controller.capture.calibration().ocr_regions)
            with patch("vntts.dialog_capture.analyze_dialog_snapshot") as analyze:
                from vntts.diagnostics import DiagnosticSnapshot

                analyze.side_effect = lambda *args, **kwargs: kwargs[
                    "diagnostic_handler"
                ](DiagnosticSnapshot(None))
                controller.diagnostic_tools.inspect_current_dialog(
                    notify=False, publish=False
                )
                self.assertEqual(analyze.call_args.kwargs["ocr_regions"], regions)

    def test_global_layout_is_used_without_a_profile(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "dialog-region.json"
            regions = OCRRegions(
                DialogRegion(0.1, 0.1, 0.3, 0.2), DialogRegion(0.1, 0.4, 0.8, 0.4)
            )
            save_dialog_region(DialogRegion(0, 0.6, 1, 0.4), path, ocr_regions=regions)
            controller = AppController(
                AppSettings(),
                profile_store=GameProfileStore(Path(directory) / "profiles.json"),
            )
            with patch.dict(os.environ, {"VNTTS_DIALOG_REGION_FILE": str(path)}):
                self.assertEqual(controller.capture.calibration().ocr_regions, regions)

    def test_live_and_manual_captures_pin_geometry_to_one_global_revision(self):
        first_dialogue = DialogRegion(0, 0.7, 1, 0.3)
        next_dialogue = DialogRegion(0, 0.6, 1, 0.4)
        first_split = OCRRegions(
            DialogRegion(0.1, 0, 0.5, 0.3), DialogRegion(0.1, 0.4, 0.8, 0.5)
        )
        next_split = OCRRegions(
            DialogRegion(0.2, 0, 0.5, 0.3), DialogRegion(0.2, 0.4, 0.7, 0.5)
        )
        first_scene = DialogRegion(0, 0.1, 1, 0.9)
        next_scene = DialogRegion(0, 0.2, 1, 0.8)
        image = Image.new("RGB", (200, 100), "navy")

        def revision(dialogue, split, scene):
            return json.dumps(
                {
                    **dialogue.to_json(),
                    "coordinate_space": CAPTURE_COORDINATE_SPACE,
                    "ocr_regions": split.to_json(),
                    "story_region": scene.to_json(),
                    "story_binding": {
                        "capture_mode": "screen",
                        "game_window_title": None,
                    },
                }
            )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "dialog-region.json"
            original = revision(first_dialogue, first_split, first_scene)
            updated = revision(next_dialogue, next_split, next_scene)
            controller = AppController(
                AppSettings(capture_mode="screen", discover_text_layouts=True),
                profile_store=GameProfileStore(root / "profiles.json"),
            )
            worker = controller.ocr._scene_worker = Mock()
            worker.detect.return_value = ScreenTextDetection((), True)
            controller.capture_executor = Mock()
            controller.voice_router = Mock()
            controller.runtime_settings.configure_one_shot()

            def replace_after_read(source, **options):
                result = read_regular_text(source, **options)
                path.write_text(updated, encoding="utf-8")
                return result

            def capture(_directory, *, region, canonical_handler, **_kwargs):
                if canonical_handler is not None:
                    canonical_handler(image)
                return region.crop(image), None

            def inspect():
                return controller.diagnostic_tools.inspect_current_dialog(publish=False)

            def read_once():
                self.assertTrue(controller.schedule_dialog_read())
                job = controller.capture_executor.submit.call_args
                read, *args = job.args
                read(*args, **job.kwargs)
                return controller.get_latest_diagnostic()

            with (
                patch.dict(
                    os.environ,
                    {"VNTTS_DIALOG_REGION_FILE": str(path), "VNTTS_DIALOG_REGION": ""},
                ),
                patch(
                    "vntts.dialog_capture.capture_dialog", side_effect=capture
                ) as grab,
                patch(
                    "vntts.dialog_capture.recognize_screenshot_result",
                    return_value=OCRResult("Narrator", "", 0, "dialogue", 1),
                ),
            ):
                for request in (controller.capture.live_frame, inspect, read_once):
                    with self.subTest(request=request.__name__):
                        path.write_text(original, encoding="utf-8")
                        with patch(
                            "vntts.ocr.regions.read_regular_text",
                            side_effect=replace_after_read,
                        ) as read:
                            frame = request()
                        read.assert_called_once_with(path, encoding="utf-8")
                        self.assertEqual(
                            grab.call_args.kwargs["region"], first_dialogue
                        )
                        self.assertIsNotNone(grab.call_args.kwargs["canonical_handler"])
                        self.assertEqual(frame.ocr_regions, first_split)
                        self.assertEqual(
                            worker.detect.call_args.kwargs["allowed_region"],
                            first_scene,
                        )

                frame = controller.capture.live_frame()
                self.assertEqual(frame.capture_region, next_dialogue)
                self.assertEqual(frame.ocr_regions, next_split)
                self.assertEqual(
                    worker.detect.call_args.kwargs["allowed_region"], next_scene
                )
                worker.detect.reset_mock()
                controller.settings = controller.settings.updated(
                    discover_text_layouts=False
                )
                dialogue_only = controller.capture.live_frame()
                self.assertIsNone(grab.call_args.kwargs["canonical_handler"])
                self.assertIsNone(dialogue_only.canonical_image)
                self.assertEqual(
                    dialogue_only.image.size, next_dialogue.crop(image).size
                )
                self.assertEqual(dialogue_only.ocr_regions, next_split)
                worker.detect.assert_not_called()

    def test_actual_window_does_not_inherit_the_previous_targets_profile_split(self):
        region = DialogRegion(0, 0.7, 1, 0.3)
        split = OCRRegions(
            DialogRegion(0.1, 0.1, 0.3, 0.2), DialogRegion(0.1, 0.4, 0.8, 0.4)
        )
        settings = AppSettings(capture_mode="window", game_window_title="First game")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "dialog-region.json"
            save_dialog_region(region, path, ocr_regions=split)
            store = GameProfileStore(root / "profiles.json")
            profile = store.create("First", settings, region=region, ocr_regions=split)
            controller = AppController(profile.apply(settings), profile_store=store)
            second = controller.capture_target = WindowCaptureTarget("Second game")
            with (
                patch.dict(
                    os.environ,
                    {"VNTTS_DIALOG_REGION_FILE": str(path), "VNTTS_DIALOG_REGION": ""},
                ),
                patch("vntts.reading.capture.capture_live_frame") as capture,
            ):
                controller.capture.live_frame()
            self.assertIs(capture.call_args.args[1], second)
            self.assertEqual(capture.call_args.kwargs["region"], region)
            self.assertIsNone(capture.call_args.kwargs["ocr_regions"])

    def test_one_shot_uses_the_layout_of_the_calibrated_source(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / "dialog-region.json"
        self.enterContext(
            patch.dict(
                os.environ,
                {"VNTTS_DIALOG_REGION_FILE": str(path), "VNTTS_DIALOG_REGION": ""},
            )
        )
        game = "Reverse: 1999"
        save_dialog_region(DialogRegion(0, 0.7, 1, 0.3), path)
        save_story_region(
            DialogRegion(0, 0, 1, 1),
            path,
            capture_mode="window",
            game_window_title=game,
        )
        controller = AppController(
            AppSettings(
                capture_mode="screen", detect_anecdotes=True, discover_text_layouts=True
            ),
            profile_store=GameProfileStore(root / "profiles.json"),
        )
        controller.capture_target = WindowCaptureTarget(game)
        source = SnapshotSource.current(controller)
        self.assertFalse(source.prepare("one-shot").prefer_dialogue)
        draft = source.prepare("preview", region=DialogRegion(0, 0.7, 1, 0.3))
        self.assertTrue(draft.prefer_dialogue)
        self.assertIsNone(draft.frame_selector)

        controller.settings = controller.settings.updated(
            capture_mode="window", game_window_title=game
        )
        controller.capture_target = DisplayCaptureTarget()
        source = SnapshotSource.current(controller)
        self.assertIsNone(source.prepare("one-shot").frame_selector)
        save_story_region(
            DialogRegion(0, 0, 1, 1),
            path,
            capture_mode="screen",
            game_window_title=None,
        )
        manual = source.prepare("one-shot")
        self.assertIsNotNone(manual.frame_selector)
        self.assertTrue(manual.prefer_dialogue)
        self.assertFalse(source.prepare("inspect").prefer_dialogue)
        self.assertFalse(source.prepare("scope").prefer_dialogue)

    def test_profile_selection_preserves_global_region_file(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            region_file = root / "dialog-region.json"
            global_region = DialogRegion(0.1, 0.5, 0.8, 0.3)
            profile_region = DialogRegion(0.2, 0.4, 0.7, 0.4)
            save_dialog_region(global_region, region_file)
            store = GameProfileStore(root / "profiles.json")
            profile = store.create(
                "Game",
                AppSettings(game_window_title="Game"),
                region=profile_region,
            )
            with patch.dict(
                os.environ,
                {"VNTTS_DIALOG_REGION_FILE": str(region_file)},
            ):
                dialog = GameProfilesDialog(AppSettings(), store)
                dialog.refresh_profiles(profile.id)
                dialog.use_profile()

            selected = dialog.settings()
            self.assertEqual(load_dialog_region(region_file), global_region)

        self.assertEqual(selected.active_profile_id, profile.id)
        self.assertEqual(store.get(profile.id).dialog_region, profile_region)


if __name__ == "__main__":
    unittest.main()
