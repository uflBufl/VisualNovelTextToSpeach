"""Reading command behavior at the controller and live reader boundary."""

import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch

from tests.reading.test_live import AutoAdvanceFakeFrameHarness
from tests.reading.test_shutdown import create_reader
from vntts.controller import AppController
from vntts.reading.commands import LiveSessionCommands
from vntts.reading.dialogue import ChapterMatch
from vntts.reading.tracking import SpeechChunk
from vntts.settings import AppSettings


class LiveSessionCommandsTest(unittest.TestCase):
    def test_restoring_paused_reading_keeps_the_current_story_position(self):
        controller = AppController(AppSettings())
        reader = controller.live_reader = AutoAdvanceFakeFrameHarness().reader
        reader.workers.ocr_executor.submit.return_value = Future()
        reader.workers.capture_executor.submit.return_value = Future()
        controller.navigation.cursor = Mock()
        controller.speech_backend = Mock()
        with patch.object(controller.navigation, "publish_status"):
            self.assertTrue(controller.resume_paused_live())

        self.assertTrue(reader.paused)
        self.assertTrue(reader.is_running)
        controller.navigation.cursor.reset.assert_not_called()
        controller.speech_backend.set_live_mode_active.assert_called_once_with(True)

    def test_restoring_paused_ocr_reading_keeps_the_visible_dialogue_mode(self):
        controller = AppController(AppSettings())
        reader = Mock()
        controller.live_reader = reader

        def start(*, paused, prepare):
            self.assertTrue(paused)
            self.assertTrue(prepare(Event()))
            self.assertTrue(controller.allow_unscoped_live_reading)
            return reader.is_running

        reader.start.side_effect = start
        for running in (True, False):
            with self.subTest(running=running):
                reader.is_running = running
                self.assertEqual(controller.start_live_from_ocr(paused=True), running)
                self.assertEqual(controller.allow_unscoped_live_reading, running)

    def test_keyboard_resume_waits_for_available_output(self):
        for available in (False, True):
            with self.subTest(available=available):
                controller = AppController(AppSettings())
                reader = controller.live_reader = AutoAdvanceFakeFrameHarness().reader
                reader.toggle_pause()
                controller.status_handler = Mock()
                with patch(
                    "vntts.reading.commands.system_output_available",
                    return_value=available,
                ) as probe:
                    self.assertEqual(controller.toggle_speech_pause(), not available)
                probe.assert_called_once_with()
                self.assertEqual(reader.playback_pause.is_paused(), not available)
                self.assertFalse(reader.speech.accepted)
                self.assertEqual(
                    controller.status_handler.call_args.args,
                    ("Reading resumed",)
                    if available
                    else (
                        "No audio output available. Connect an output to resume reading.",
                    ),
                )

    def test_failed_worker_submission_releases_visible_dialogue_mode(self):
        app = AppController(AppSettings())
        reader = app.live_reader = create_reader()
        reader.workers.ocr_executor.submit.side_effect = RuntimeError("offline")
        previous = reader.run_id
        with self.assertRaisesRegex(RuntimeError, "offline"):
            app.start_live_from_ocr(paused=True)
        self.assertNotEqual(previous, reader.run_id)
        self.assertTrue(reader.stop_event.is_set())
        self.assertFalse(app.allow_unscoped_live_reading)

    def test_late_missing_output_does_not_warn_about_a_different_pause(self):
        for repause in (False, True):
            with self.subTest(repause=repause):
                statuses = []
                app = AppController(AppSettings(), status_handler=statuses.append)
                reader = app.live_reader = create_reader()
                self.assertTrue(reader.toggle_pause())

                def probe():
                    self.assertFalse(reader.state_lock._is_owned())
                    self.assertFalse(reader.toggle_pause())
                    if repause:
                        self.assertTrue(reader.toggle_pause())
                    return False

                with patch("vntts.reading.commands.system_output_available", probe):
                    self.assertIs(app.toggle_speech_pause(), repause)

                self.assertEqual(statuses, [])

    def test_pause_reports_do_not_overwrite_a_replacement_session(self):
        for resume in (False, True):
            with self.subTest(resume=resume):
                statuses = []
                app = AppController(AppSettings(), status_handler=statuses.append)
                reader = app.live_reader = create_reader()
                if resume:
                    self.assertTrue(reader.toggle_pause())

                def replace(stage, *_args, **_details):
                    if stage == "reading-control":
                        app.live_reader = create_reader()
                        if resume:
                            app.live_reader.toggle_pause()
                        app.status_handler("Replacement reading started")

                reader.pipeline.handler = replace
                with patch(
                    "vntts.reading.commands.system_output_available", return_value=True
                ):
                    self.assertIs(app.toggle_speech_pause(), resume)

                self.assertIsNot(app.live_reader, reader)
                self.assertEqual(statuses, ["Replacement reading started"])

    def test_late_pause_request_cannot_resume_an_output_interruption(self):
        reader = create_reader()
        self.assertTrue(
            reader.mark_output_interrupted(SpeechChunk(0, "Ada", "Paused."))
        )
        self.assertFalse(reader.controls.change_pause(pause_only=True))
        self.assertTrue(reader.paused)
        self.assertTrue(reader.runtime_control_snapshot()["output_interrupted"])
        self.assertFalse(reader.speech.accepted)

    def test_superseded_start_wakes_only_its_own_workers(self):
        for paused in (False, True):
            for during in ("capture", "backend"):
                with self.subTest(paused=paused, during=during):
                    statuses = []
                    app = AppController(AppSettings(), status_handler=statuses.append)
                    reader = app.live_reader = create_reader()
                    reader.workers.ocr_executor.submit.return_value = Future()
                    reader.workers.capture_executor.submit.return_value = Future()

                    def replace(*_args):
                        app.live_reader = create_reader()
                        app.speech_backend = Mock()
                        app.allow_unscoped_live_reading = True
                        app.status_handler("Replacement reading started")
                        return Future()

                    if during == "capture":
                        reader.workers.capture_executor.submit.side_effect = replace
                    else:
                        app.speech_backend = Mock()
                        app.speech_backend.set_live_mode_active.side_effect = replace

                    self.assertFalse(app.start_live_from_ocr(paused=paused))

                    self.assertIsNot(app.live_reader, reader)
                    self.assertTrue(reader.stop_event.is_set())
                    self.assertFalse(app.live_reader.stop_event.is_set())
                    self.assertTrue(app.allow_unscoped_live_reading)
                    app.speech_backend.set_live_mode_active.assert_not_called()
                    self.assertEqual(statuses, ["Replacement reading started"])

    def test_ordinary_pause_does_not_check_output_availability(self):
        controller = AppController(AppSettings())
        controller.live_reader = create_reader()
        with patch("vntts.reading.commands.system_output_available") as available:
            self.assertTrue(controller.toggle_speech_pause())
        available.assert_not_called()

    def test_interrupted_repeat_hotkey_uses_guarded_resume_without_a_duplicate(self):
        for available in (False, True):
            with self.subTest(available=available):
                controller = AppController(AppSettings())
                reader = controller.live_reader = AutoAdvanceFakeFrameHarness().reader
                chunk = SpeechChunk(0, "Ada", "Interrupted.")
                reader.playback.last_dispatched = chunk
                self.assertTrue(reader.mark_output_interrupted(chunk))
                controller.status_handler = Mock()
                with patch(
                    "vntts.reading.commands.system_output_available",
                    return_value=available,
                ) as probe:
                    self.assertEqual(controller.repeat_last_speech(), available)
                probe.assert_called_once_with()
                self.assertEqual(reader.paused, not available)
                if available:
                    (replay,) = reader.speech.accepted.values()
                    self.assertTrue(replay.explicit_replay)
                    self.assertEqual(replay.resumed_part, chunk.dialogue_part)
                else:
                    self.assertFalse(reader.speech.accepted)

    def test_output_probe_cannot_resume_a_stopped_or_replaced_interruption(self):
        for change in ("stop", "replace"):
            for action in ("toggle_speech_pause", "repeat_last_speech"):
                with self.subTest(change=change, action=action):
                    controller = AppController(AppSettings())
                    reader = controller.live_reader = (
                        AutoAdvanceFakeFrameHarness().reader
                    )
                    self.assertTrue(
                        reader.mark_output_interrupted(SpeechChunk(0, "Ada", "Old."))
                    )
                    controller.status_handler = Mock()

                    def check_output():
                        self.assertFalse(reader.state_lock._is_owned())
                        if change == "stop":
                            reader.emergency_stop()
                        else:
                            self.assertTrue(
                                reader.mark_output_interrupted(
                                    SpeechChunk(0, "Ada", "New.")
                                )
                            )
                        return True

                    with patch(
                        "vntts.reading.commands.system_output_available",
                        side_effect=check_output,
                    ) as probe:
                        result = getattr(controller, action)()
                    probe.assert_called_once_with()
                    self.assertIs(
                        result, action == "toggle_speech_pause" and change == "replace"
                    )
                    self.assertFalse(reader.speech.accepted)
                    self.assertIs(reader.paused, change == "replace")
                    controller.status_handler.assert_not_called()

    def test_read_once_does_not_resume_emergency_during_live_shutdown(self):
        controller = Mock()
        controller.live_reader.is_running = True

        self.assertFalse(LiveSessionCommands(controller).read_once())

        controller.live_reader.resume_after_emergency.assert_not_called()
        controller.schedule_dialog_read.assert_not_called()

    def test_stop_during_window_preflight_cannot_reopen_live_reading(self):
        for emergency in (False, True):
            with self.subTest(emergency=emergency):
                controller = AppController(AppSettings())
                controller.prepared_audio = Mock(active=True)
                previous = ChapterMatch("chapter", 1, 1.0)
                controller.dialogue_matcher.current_match = previous
                reader = controller.live_reader = AutoAdvanceFakeFrameHarness().reader
                stop = controller.emergency_stop if emergency else controller.stop_live
                stopped = []

                def geometry():
                    stopped.append((controller.is_live_running, stop()))

                target = controller.capture_target = Mock()
                target.get_geometry.side_effect = geometry
                with patch.object(controller.navigation, "start_session") as begin:
                    self.assertFalse(controller.toggle_live())
                    begin.assert_not_called()
                self.assertEqual(stopped, [(True, True)])
                self.assertIs(controller.dialogue_matcher.current_match, previous)
                self.assertFalse(controller.is_live_running)
                self.assertTrue(reader.stop_event.is_set())
                reader.workers.ocr_executor.submit.assert_not_called()
                reader.workers.capture_executor.submit.assert_not_called()

    def test_stop_can_cancel_start_while_speaker_announcement_is_draining(self):
        controller = AppController(AppSettings())
        reader = controller.live_reader = AutoAdvanceFakeFrameHarness().reader
        controller.prepared_audio = Mock(active=True)
        previous = ChapterMatch("chapter", 1, 1.0)
        controller.dialogue_matcher.current_match = previous
        controller.capture_target = Mock()
        entered, release = Event(), Event()

        def wait_for_announcement():
            entered.set()
            release.wait()

        with (
            patch.object(
                controller.speaker_announcements, "reset_speaker", wait_for_announcement
            ),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            start = pool.submit(controller.toggle_live)
            try:
                self.assertTrue(entered.wait(2))
                self.assertTrue(pool.submit(controller.stop_live).result(timeout=2))
            finally:
                release.set()
            self.assertFalse(start.result(timeout=2))
        self.assertIs(controller.dialogue_matcher.current_match, previous)
        reader.workers.capture_executor.submit.assert_not_called()

    def test_ocr_alone_keeps_live_reading_busy_until_it_finishes(self):
        controller = AppController(AppSettings())
        reader = controller.live_reader = AutoAdvanceFakeFrameHarness().reader
        controller.schedule_dialog_read = Mock(is_running=False, return_value=True)
        reader.workers.capture_future = Future()
        reader.workers.capture_future.set_result(None)
        reader.workers.ocr_future = Future()
        with patch.object(reader, "clear_queue") as clear:
            self.assertTrue(controller.is_live_running)
            self.assertFalse(controller.read_once())
            self.assertFalse(reader.start())
            self.assertFalse(reader.toggle())
            clear.assert_not_called()
        self.assertTrue(reader.stop_event.is_set())
        self.assertFalse(controller.read_once())
        controller.schedule_dialog_read.assert_not_called()
        reader.workers.ocr_future.set_result(None)
        self.assertFalse(controller.is_live_running)
        self.assertTrue(controller.read_once())
        controller.schedule_dialog_read.assert_called_once_with()

    def test_read_once_waits_for_emergency_output_cleanup(self):
        controller = AppController(AppSettings())
        reader = controller.live_reader = AutoAdvanceFakeFrameHarness().reader
        controller.schedule_dialog_read = Mock(is_running=False, return_value=True)
        reader.request_emergency_stop()

        self.assertFalse(controller.read_once())
        controller.schedule_dialog_read.assert_not_called()
        self.assertTrue(reader.emergency_stopped)

        reader.emergency_stop()
        reader.request_emergency_stop()
        self.assertFalse(controller.read_once())
        controller.schedule_dialog_read.assert_not_called()
        reader.emergency_stop()
        self.assertTrue(controller.read_once())
        controller.schedule_dialog_read.assert_called_once_with()
        self.assertFalse(reader.emergency_stopped)
        self.assertTrue(reader.stop_event.is_set())

    def test_emergency_stop_cancels_pending_one_time_read(self):
        controller = Mock()
        controller.schedule_dialog_read.cancel.return_value = True
        controller.live_reader.emergency_stop.return_value = False

        self.assertTrue(LiveSessionCommands(controller).emergency_stop())

        controller.schedule_dialog_read.cancel.assert_called_once_with()
        controller.live_reader.emergency_stop.assert_called_once_with()

    def test_stop_live_never_starts_a_reader_that_finished_before_the_worker(self):
        controller = AppController(AppSettings())
        reader = Mock(is_running=False)
        reader.stop.return_value = False
        controller.live_reader = reader
        controller.narrator_fallback_speakers.add("A")
        controller.narrator_fallback_names["A"] = "A"
        controller.allow_unscoped_live_reading = True
        controller._set_backend_live_mode = Mock()

        self.assertFalse(controller.stop_live())

        reader.stop.assert_called_once_with()
        reader.toggle.assert_not_called()
        reader.start.assert_not_called()
        self.assertFalse(controller.narrator_fallback_speakers)
        self.assertFalse(controller.narrator_fallback_names)
        self.assertFalse(controller.allow_unscoped_live_reading)
        controller._set_backend_live_mode.assert_called_once_with(False)

    def test_auto_advance_toggle_does_not_report_routine_status(self):
        controller = Mock()
        controller.settings = AppSettings(
            capture_mode="window", live_sequence_mode="off"
        )
        controller.live_reader = Mock()
        component = LiveSessionCommands(controller)

        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                self.assertEqual(component.set_auto_advance_enabled(enabled), enabled)
                self.assertEqual(controller.settings.auto_advance_enabled, enabled)

        controller.status_handler.assert_not_called()
        self.assertEqual(controller.live_reader.advance.set_callback.call_count, 2)

    def test_auto_advance_enable_fails_closed_without_capture_authority(self):
        for capture_mode, sequence_mode, expected_reason in (
            ("screen", "off", "selected game window"),
            ("window", "audio-manual", "never sends advance keys"),
        ):
            with self.subTest(capture_mode=capture_mode, sequence_mode=sequence_mode):
                controller = Mock()
                controller.settings = AppSettings(
                    capture_mode=capture_mode,
                    live_sequence_mode=sequence_mode,
                    auto_advance_enabled=False,
                )
                controller.speech_backend = None
                controller.live_reader = Mock()
                component = LiveSessionCommands(controller)

                self.assertFalse(component.set_auto_advance_enabled(True))

                self.assertFalse(controller.settings.auto_advance_enabled)
                controller.live_reader.advance.set_callback.assert_called_once_with(
                    controller.navigation.advance.callback.return_value
                )
                self.assertIn(
                    expected_reason,
                    controller.status_handler.call_args.args[0],
                )
