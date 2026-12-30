import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import call, patch

from PIL import Image

from vntts import live_replay_capture
from vntts.capture.window import WindowInfo, WindowMinimizedError, WindowNotFoundError
from vntts.ocr.regions import DialogRegion, OCRRegions
from vntts.reading.areas import CaptureCalibration
from vntts.settings import AppSettings
from vntts.window_replay import capture as window_capture
from vntts.window_replay.recording import WindowRecorder, load_recording


class PageCaptureTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.root / "recording"
        self.timeline = self.output / "timeline.json"
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))
        self.settings = AppSettings(
            capture_mode="window",
            game_window_title="Configured game",
            screenshot_directory=str(self.root / "screenshots"),
            story_index=str(self.root / "unavailable-story.jsonl"),
            discover_text_layouts=False,
            ocr_minimum_confidence=73,
            live_interval_ms=175,
            live_idle_flush_ms=250,
        )
        self.calibration = CaptureCalibration(
            ("window", self.settings.game_window_title),
            DialogRegion(0, 0.7, 1, 0.3),
            None,
            DialogRegion(0, 0.2, 1, 0.8),
        )
        self.canonical = Image.new("RGB", (20, 10), "white")
        self.frame = SimpleNamespace(
            image=self.calibration.dialogue.crop(self.canonical),
            canonical_image=self.canonical,
            page_buffer_id=None,
        )
        self.load_settings = self.enterContext(
            patch.object(
                live_replay_capture, "load_app_settings", return_value=self.settings
            )
        )
        self.profiles = self.enterContext(
            patch.object(window_capture.GameProfileStore, "load")
        )
        self.calibrate = self.enterContext(
            patch.object(
                window_capture,
                "resolve_capture_calibration",
                return_value=self.calibration,
            )
        )
        self.open_window = self.enterContext(
            patch.object(window_capture, "WindowCaptureTarget")
        )
        self.target = self.open_window.return_value
        self.window = WindowInfo(27, "Configured game", 81)
        self.target.list_windows.return_value = [self.window]
        self.target.is_focused.return_value = True
        self.capture = self.enterContext(
            patch.object(window_capture, "capture_live_frame", return_value=self.frame)
        )
        self.open_recorder = self.enterContext(
            patch.object(window_capture, "WindowRecorder")
        )
        self.recorder = self.open_recorder.return_value
        self.recorder.append.return_value = True
        self.recorder.finish.return_value = self.timeline
        self.clock = self.enterContext(
            patch.object(window_capture, "monotonic_ns", return_value=0)
        )
        self.sleep = self.enterContext(
            patch.object(
                window_capture, "sleep", side_effect=AssertionError("Unexpected wait")
            )
        )
        self.load_story = self.enterContext(
            patch.object(live_replay_capture, "_load_capture_story")
        )
        self.load_corrections = self.enterContext(
            patch.object(live_replay_capture.OCRCorrectionStore, "load")
        )
        self.start_worker = self.enterContext(
            patch.object(live_replay_capture, "TextDetectionWorker")
        )
        self.open_display = self.enterContext(
            patch.object(live_replay_capture, "DisplayCaptureTarget")
        )

    def run_capture(self, *args):
        return live_replay_capture.main(["--pages", str(self.output), *args])

    def test_records_full_window_samples_that_keep_focus_even_with_repeated_times(self):
        self.target.is_focused.side_effect = [
            False,
            True,
            False,
            True,
            True,
            True,
            True,
        ]
        self.sleep.side_effect = [None, None, None]
        self.capture.side_effect = [
            SimpleNamespace(
                canonical_image=Image.new("RGB", (20, 10), "black"),
                page_buffer_id=None,
            ),
            self.frame,
            self.frame,
        ]

        self.assertEqual(
            self.run_capture("--interval-ms", "120", "--max-accepted-frames", "2"), 0
        )

        self.calibrate.assert_called_once_with(
            self.settings, self.profiles.return_value, include_scene=True
        )
        self.open_window.assert_called_once_with(self.settings.game_window_title)
        self.target.bind_window.assert_called_once_with(self.window)
        self.open_recorder.assert_called_once_with(
            self.output,
            region=self.calibration.scene,
            dialogue=None,
            minimum=self.settings.ocr_minimum_confidence,
            max_bytes=512 * 1024**2,
            interval_ms=self.settings.live_interval_ms,
            idle_flush_ms=self.settings.live_idle_flush_ms,
        )
        self.assertEqual(
            self.capture.call_args_list,
            [
                call(
                    self.root / "screenshots",
                    self.target,
                    region=self.calibration.dialogue,
                    scene_region=self.calibration.scene,
                    ocr_regions=None,
                    read_screen_pages=True,
                )
            ]
            * 3,
        )
        self.assertEqual(self.sleep.call_args_list, [call(0.12)] * 3)
        self.assertEqual(
            self.recorder.append.call_args_list,
            [call(self.canonical, 0, buffer_id=None)] * 2,
        )
        self.recorder.finish.assert_called_once_with()
        self.target.close.assert_called_once_with()
        self.assertIn(str(self.timeline), self.stdout.getvalue())
        self.load_story.assert_not_called()
        self.load_corrections.assert_not_called()
        self.start_worker.assert_not_called()
        self.open_display.assert_not_called()

    def test_records_the_first_loss_of_focus_without_saving_unfocused_images(self):
        self.open_recorder.side_effect = WindowRecorder
        self.target.is_focused.side_effect = [
            True,
            True,
            True,
            False,
            False,
            True,
            True,
        ]

        def advance_clock(seconds):
            self.clock.return_value += round(seconds * 1_000_000_000)

        self.sleep.side_effect = advance_clock
        self.assertEqual(
            self.run_capture("--interval-ms", "100", "--max-accepted-frames", "2"), 0
        )
        first, returned = load_recording(self.output).samples
        self.assertEqual((first.at_ms, first.focus_lost_ms), (0, 100))
        self.assertEqual((returned.at_ms, returned.focus_lost_ms), (300, None))
        self.assertEqual(self.capture.call_count, 3)

    def test_records_only_the_relative_identity_of_native_buffers(self):
        self.open_recorder.side_effect = WindowRecorder
        first_buffer = ("native-session", 1, 23)
        second_buffer = ("native-session", 1, 24)
        self.capture.side_effect = [
            SimpleNamespace(canonical_image=self.canonical, page_buffer_id=buffer_id)
            for buffer_id in (first_buffer, first_buffer, second_buffer)
        ]
        self.sleep.side_effect = [None, None]

        self.assertEqual(self.run_capture("--max-accepted-frames", "3"), 0)

        settings = json.loads((self.output / "settings.json").read_bytes())
        self.assertEqual(settings["live_interval_ms"], self.settings.live_interval_ms)
        self.assertEqual(load_recording(self.output).interval_seconds, 0.175)
        self.assertEqual(
            settings["live_idle_flush_ms"], self.settings.live_idle_flush_ms
        )
        rows = json.loads(self.timeline.read_bytes())["samples"]
        self.assertEqual(
            [set(row) for row in rows],
            [
                {"at_ms", "path", "sha256"},
                {"at_ms", "path", "sha256", "same_buffer"},
                {"at_ms", "path", "sha256"},
            ],
        )
        self.assertIs(rows[1]["same_buffer"], True)
        samples = load_recording(self.output).samples
        self.assertEqual([sample.buffer_id for sample in samples], [1, 1, 3])
        self.assertEqual(len({sample.path for sample in samples}), 1)

    def test_default_output_is_unique_and_ignores_labels(self):
        with patch.object(
            window_capture, "get_local_data_directory", return_value=self.root
        ):
            arguments = [
                "--pages",
                "--name",
                "a/custom-name",
                "--max-accepted-frames",
                "1",
            ]
            self.assertEqual(live_replay_capture.main(arguments), 0)
            self.assertEqual(live_replay_capture.main(arguments), 0)
        directories = [item.args[0] for item in self.open_recorder.call_args_list]
        self.assertNotEqual(*directories)
        for directory in directories:
            self.assertEqual(directory.parent, self.root / "replays")
            self.assertRegex(directory.name, r"^\d{4}(?:-\d{2}){5}-[0-9a-f]{32}$")

    def test_stops_at_byte_budget_and_finishes_previous_samples(self):
        self.recorder.append.side_effect = [True, False]
        self.sleep.side_effect = [None]

        self.assertEqual(self.run_capture("--max-mib", "3"), 0)

        self.assertEqual(self.open_recorder.call_args.kwargs["max_bytes"], 3 * 1024**2)
        self.assertIn("Reached the page recording budget.", self.stdout.getvalue())
        self.recorder.finish.assert_called_once_with()
        self.target.close.assert_called_once_with()

    def test_duration_limits_the_wait_before_the_next_capture(self):
        def advance_clock(seconds):
            self.clock.return_value += round(seconds * 1_000_000_000)

        self.sleep.side_effect = advance_clock
        self.assertEqual(
            self.run_capture("--interval-ms", "200", "--duration-seconds", "0.5"), 0
        )

        self.assertEqual(self.sleep.call_count, 3)
        self.assertAlmostEqual(self.sleep.call_args.args[0], 0.1)
        self.assertEqual(
            self.recorder.append.call_args_list,
            [
                call(self.canonical, milliseconds, buffer_id=None)
                for milliseconds in (0, 200, 400)
            ],
        )
        self.recorder.finish.assert_called_once_with()

    def test_ctrl_c_flushes_accepted_samples_and_closes_capture(self):
        self.sleep.side_effect = KeyboardInterrupt

        self.assertEqual(self.run_capture(), 0)

        self.recorder.append.assert_called_once_with(self.canonical, 0, buffer_id=None)
        self.recorder.finish.assert_called_once_with()
        self.target.close.assert_called_once_with()

    def test_ctrl_c_at_sample_commit_includes_that_frame_in_review(self):
        class InterruptAfterAppend(list):
            def append(self, sample):
                super().append(sample)
                raise KeyboardInterrupt

        def interruptible_recorder(*args, **kwargs):
            recorder = WindowRecorder(*args, **kwargs)
            recorder._samples = InterruptAfterAppend()
            return recorder

        self.open_recorder.side_effect = interruptible_recorder
        self.assertEqual(self.run_capture(), 0)
        self.assertEqual(len(load_recording(self.output).samples), 1)
        template = json.loads((self.output / "expected.json").read_bytes())
        self.assertEqual(template["checkpoints"], [{"frame": 1, "say": None}])
        self.target.close.assert_called_once_with()

    def test_waits_for_the_bound_game_to_become_visible_on_its_space(self):
        parked = replace(self.window, minimized=True)
        self.target.list_windows.return_value = [parked]
        self.capture.side_effect = [WindowMinimizedError("Switching Space"), self.frame]
        self.sleep.side_effect = [None]

        self.assertEqual(self.run_capture("--max-accepted-frames", "1"), 0)

        self.target.list_windows.assert_called_once_with(include_hidden=True)
        self.target.bind_window.assert_called_once_with(parked)
        self.recorder.mark_unfocused.assert_called_once()
        self.recorder.append.assert_called_once()

    def test_ambiguous_or_partial_title_never_records_a_different_window(self):
        for windows in (
            [replace(self.window, title="Configured game notes")],
            [self.window, replace(self.window, handle=28)],
        ):
            self.target.list_windows.return_value = windows
            self.assertEqual(self.run_capture("--max-accepted-frames", "1"), 1)
            self.target.bind_window.assert_not_called()
            self.capture.assert_not_called()

    def test_missing_window_closes_target_without_publishing(self):
        self.target.is_focused.side_effect = WindowNotFoundError(
            "Game window is unavailable"
        )

        self.assertEqual(self.run_capture(), 1)

        self.capture.assert_not_called()
        self.recorder.finish.assert_not_called()
        self.target.close.assert_called_once_with()

    def test_capture_error_closes_target_without_publishing(self):
        self.capture.side_effect = OSError("Native capture failed")

        self.assertEqual(self.run_capture(), 1)

        self.recorder.append.assert_not_called()
        self.recorder.finish.assert_not_called()
        self.target.close.assert_called_once_with()

    def test_closed_game_preserves_completed_samples_and_reports_failure(self):
        self.open_recorder.side_effect = WindowRecorder
        self.capture.side_effect = [self.frame, WindowNotFoundError("Window closed")]
        self.sleep.side_effect = [None]

        self.assertEqual(self.run_capture(), 1)

        recording = load_recording(self.output)
        self.assertTrue(recording.interrupted)
        self.assertEqual(len(recording.samples), 1)
        self.assertEqual(recording.samples[0].image().size, self.canonical.size)
        self.assertIn(str(self.timeline), self.stderr.getvalue())
        self.target.close.assert_called_once_with()

    def test_requires_window_mode_and_a_configured_title(self):
        for settings in (
            replace(self.settings, capture_mode="screen"),
            replace(self.settings, game_window_title=None),
        ):
            with self.subTest(settings=settings):
                self.load_settings.return_value = settings
                self.assertEqual(self.run_capture(), 1)
        self.open_window.assert_not_called()
        self.open_display.assert_not_called()
        self.open_recorder.assert_not_called()

    def test_requires_a_configured_scene_area(self):
        self.calibrate.return_value = replace(self.calibration, scene=None)

        self.assertEqual(self.run_capture(), 1)

        self.open_window.assert_not_called()
        self.open_recorder.assert_not_called()

    def test_missing_canonical_window_image_does_not_save_dialogue_crop(self):
        self.frame.canonical_image = None

        self.assertEqual(self.run_capture(), 1)

        self.recorder.append.assert_not_called()
        self.target.close.assert_called_once_with()

    def test_dialogue_records_only_the_crop_and_its_live_settings(self):
        split = OCRRegions(DialogRegion(0, 0, 0.4, 0.25), DialogRegion(0, 0.3, 1, 0.7))
        self.calibrate.return_value = replace(self.calibration, ocr_regions=split)
        settings = replace(
            self.settings,
            ocr_language="fra",
            live_stability_frames=3,
            live_min_chunk_characters=31,
            audio_source_policy="live-tts-only",
        )
        self.load_settings.return_value = settings
        self.open_recorder.side_effect = WindowRecorder
        self.sleep.side_effect = [None]
        self.frame.page_buffer_id = 17
        self.assertEqual(
            live_replay_capture.main(
                ["--dialogue", str(self.output), "--max-accepted-frames", "2"]
            ),
            0,
        )
        self.calibrate.assert_called_once_with(
            settings, self.profiles.return_value, include_scene=False
        )
        self.capture.assert_called_with(
            self.root / "screenshots",
            self.target,
            region=self.calibration.dialogue,
            ocr_regions=split,
            scene_region=None,
            read_screen_pages=False,
        )
        recording = load_recording(self.output)
        self.assertEqual(recording.region, self.calibration.dialogue)
        self.assertEqual(recording.dialogue.regions, split)
        self.assertEqual(recording.dialogue.language, "fra")
        self.assertEqual(recording.dialogue.stability_frames, 3)
        self.assertEqual(recording.dialogue.min_chunk_characters, 31)
        self.assertFalse(recording.dialogue.complete_dialogue_only)
        first, second = recording.samples
        self.assertEqual(first.image().size, self.frame.image.size)
        self.assertEqual(first.path, second.path)
        self.assertNotEqual(first.buffer_id, second.buffer_id)
        self.load_story.assert_not_called()
        self.load_corrections.assert_not_called()
        self.start_worker.assert_not_called()
        self.target.close.assert_called_once_with()

    def test_dialogue_excludes_page_and_story_modes_before_opening_window(self):
        for args in (["--pages"], ["--story-index", "index.jsonl"]):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                live_replay_capture.main(["--dialogue", *args])
        self.open_window.assert_not_called()

    def test_validates_page_options_before_starting_capture(self):
        with self.assertRaises(SystemExit) as exited:
            self.run_capture("--story-index", "story.jsonl")
        self.assertEqual(exited.exception.code, 2)
        self.assertEqual(self.run_capture("--max-mib", "0"), 1)
        self.load_settings.assert_not_called()
        self.open_recorder.assert_not_called()

    def test_legacy_cli_requires_output_and_dispatches_to_dialogue_capture(self):
        with self.assertRaises(SystemExit) as exited:
            live_replay_capture.main([])
        self.assertEqual(exited.exception.code, 2)
        self.load_settings.assert_not_called()

        self.load_settings.return_value = replace(self.settings, story_index=None)
        result = SimpleNamespace(
            dialogue_count=1,
            frame_count=1,
            boundary_review_count=0,
            corpus=self.output / "corpus.json",
            report=self.output / "report.json",
        )

        def capture_legacy(_session, *, capture_frame, **_kwargs):
            self.assertIs(capture_frame(), self.frame)
            return result

        with (
            patch.object(live_replay_capture, "LiveReplayCaptureSession") as session,
            patch.object(
                live_replay_capture, "WindowCaptureTarget", return_value=self.target
            ),
            patch.object(
                live_replay_capture,
                "resolve_capture_calibration",
                return_value=replace(self.calibration, scene=None),
            ),
            patch.object(
                live_replay_capture, "capture_live_frame", return_value=self.frame
            ),
            patch.object(
                live_replay_capture,
                "capture_replay_session",
                side_effect=capture_legacy,
            ),
        ):
            self.assertEqual(live_replay_capture.main([str(self.output)]), 0)
        self.assertEqual(session.call_args.args[0], self.output)
        self.load_corrections.assert_called_once_with()
        self.open_recorder.assert_not_called()
        self.target.close.assert_called_once_with()
