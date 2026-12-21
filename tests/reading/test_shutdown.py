"""Real reader workers must wake even when cancellation callbacks fail."""

import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

from vntts.reading.live import LiveDialogReader
from vntts.reading.tracking import SpeechChunk


def create_reader(executor=None, **options):
    arguments = {
        "capture_executor": executor or Mock(),
        "ocr_executor": executor or Mock(),
        "speech_executor": executor or Mock(),
        "playback_executor": executor or Mock(),
        "capture_frame": lambda: object(),
        "recognize_frame": lambda frame: (None, ""),
        "prepare_chunk": lambda chunk: chunk,
        "play_prepared": Mock(),
        "report_error": Mock(),
        "interval_seconds": 0.001,
    }
    arguments.update(options)
    return LiveDialogReader(**arguments)


class LiveShutdownTest(unittest.TestCase):
    def test_emergency_timer_failure_wakes_real_capture_ocr_and_paused_speech(self):
        captured, release_capture, waiting = (Event() for _ in range(3))
        primary = OSError("timer cancellation")
        interrupt, advance = Mock(), Mock()

        def capture():
            captured.set()
            release_capture.wait()
            return object()

        with ThreadPoolExecutor(max_workers=3) as executor:
            reader = create_reader(
                executor,
                capture_frame=capture,
                interrupt_speech=interrupt,
                auto_advance=advance,
            )
            try:
                reader.start()
                self.assertTrue(captured.wait(1))
                with reader.pause_condition:
                    reader.playback_pause.set_paused(True)
                    reader.active_generation = 3
                    reader.current_chunk = chunk = SpeechChunk(3, "Ada", "line")
                    reader.advance.timer = Mock()
                    reader.advance.timer.cancel.side_effect = primary
                    serial = reader.advance.timer_serial

                def paused_playback():
                    with reader.pause_condition:
                        waiting.set()
                        return reader.wait_until_playable(chunk)

                playback = executor.submit(paused_playback)
                self.assertTrue(waiting.wait(1))
                with reader.pause_condition:
                    reader.speech.futures[playback] = chunk
                    playback.add_done_callback(reader.speech._playback_finished)
                with self.assertRaises(OSError) as caught:
                    reader.emergency_stop()
                self.assertIs(caught.exception, primary)
                self.assertFalse(playback.result(timeout=1))
                self.assertFalse(reader.paused)
                self.assertTrue(reader.stop_event.is_set())
                interrupt.assert_called_once_with()
                reader.advance.request(3, serial)
                advance.assert_not_called()
                release_capture.set()
                reader.wait(timeout_seconds=1)
            finally:
                release_capture.set()
                reader.stop_event.set()
                reader.release_waiters()

    def test_queue_cleanup_preserves_timer_error_and_attempts_all_cancellations(self):
        for primary in (OSError("timer cancellation"), KeyboardInterrupt("timer")):
            with self.subTest(primary=type(primary).__name__):
                interrupt = Mock(side_effect=KeyboardInterrupt("speech interruption"))
                reader = create_reader(interrupt_speech=interrupt)
                reader.advance.timer = Mock()
                reader.advance.timer.cancel.side_effect = primary
                first, second = Future(), Future()
                first.cancel = Mock(side_effect=RuntimeError("first future"))
                chunk = SpeechChunk(3, "Ada", "line")
                reader.speech.futures = {first: chunk, second: chunk}

                with self.assertRaises(type(primary)) as caught:
                    reader.emergency_stop()

                self.assertIs(caught.exception, primary)
                self.assertEqual(
                    primary.__notes__,
                    [
                        "Queued speech cancellation failed: first future",
                        "Speech interruption failed: speech interruption",
                    ],
                )
                self.assertTrue(second.cancelled())
                self.assertIsNone(reader.advance.timer)
                self.assertTrue(reader.emergency_stopped)
                self.assertFalse(reader.paused)
                interrupt.assert_called_once_with()

    def test_graceful_timer_failure_still_wakes_real_paused_waiter(self):
        waiting = Event()
        with ThreadPoolExecutor(max_workers=1) as executor:
            reader = create_reader()
            chunk = SpeechChunk(0, "Ada", "line")
            reader.playback_pause.set_paused(True)
            reader.advance.timer = Mock()
            reader.advance.timer.cancel.side_effect = OSError("timer cancellation")

            def paused_playback():
                with reader.pause_condition:
                    waiting.set()
                    return reader.wait_until_playable(chunk)

            reader.ocr_future = executor.submit(paused_playback)
            try:
                self.assertTrue(waiting.wait(1))
                with self.assertRaisesRegex(OSError, "timer cancellation"):
                    reader.stop()
                self.assertTrue(reader.ocr_future.result(timeout=1))
                self.assertTrue(reader.stop_event.is_set())
            finally:
                reader.release_waiters()

    def test_controls_keep_playback_paused_until_emergency_interruption(self):
        for control in (
            "stop",
            "toggle_pause",
            "release_waiters",
            "resume_after_emergency",
        ):
            with self.subTest(control=control):
                pauses_at_interruption = []
                interrupt = Mock()
                reader = create_reader(interrupt_speech=interrupt)
                reader.capture_executor.submit.return_value = Future()
                reader.ocr_executor.submit.return_value = Future()
                self.assertTrue(reader.start())
                chunk = SpeechChunk(reader.active_generation, "Ada", "line")
                reader.current_chunk = chunk
                self.assertTrue(reader.record_playback_start(chunk))
                self.assertTrue(reader.toggle_pause())
                pause = reader.playback_pause
                interrupt.side_effect = lambda: pauses_at_interruption.append(
                    pause.is_paused()
                )

                self.assertTrue(reader.request_emergency_stop())
                getattr(reader, control)()

                self.assertTrue(reader.emergency_stopped)
                self.assertFalse(reader.is_playback_current(chunk))
                self.assertTrue(reader.paused)
                self.assertTrue(pause.is_paused())
                interrupt.assert_not_called()

                reader.emergency_stop()

                self.assertEqual(pauses_at_interruption, [True])
                self.assertFalse(reader.paused)
                self.assertFalse(pause.is_paused())

    def test_nested_emergency_cannot_resume_audio_during_device_stop(self):
        pauses = []
        interrupt = Mock()
        reader = create_reader(interrupt_speech=interrupt)
        reader.current_chunk = SpeechChunk(0, "Ada", "Still paused.")
        self.assertTrue(reader.toggle_pause())

        def stop_device():
            if interrupt.call_count == 1:
                reader.emergency_stop()
                pauses.append(reader.playback_pause.is_paused())

        interrupt.side_effect = stop_device
        self.assertTrue(reader.emergency_stop())
        self.assertEqual(pauses, [True])
        interrupt.assert_called_once_with()
        self.assertFalse(reader.paused)

    def test_terminal_shutdown_cannot_reopen_reader_after_shared_event_is_cleared(self):
        requested = Event()
        reader = create_reader(shutdown_requested=requested)
        chunk = SpeechChunk(0, "Ada", "line")
        reader.current_chunk = chunk
        reader.shutdown()
        requested.clear()

        self.assertTrue(reader.is_shutting_down)
        self.assertFalse(reader.start())
        self.assertFalse(reader.resume_after_emergency())
        self.assertFalse(reader.enqueue("Ada", "new line"))
        self.assertFalse(reader.wait_until_playable(chunk))
        reader.speech.schedule([chunk])
        reader.capture_executor.submit.assert_not_called()
        reader.speech_executor.submit.assert_not_called()

    def test_shutdown_requested_between_start_checks_cannot_submit_workers(self):
        requested = Event()
        reader = create_reader(shutdown_requested=requested)
        reader.clear_queue = Mock(side_effect=lambda *, reason: requested.set())

        self.assertFalse(reader.start())
        reader.clear_queue.assert_called_once_with(reason="start-capture")

        reader.capture_executor.submit.assert_not_called()
        reader.ocr_executor.submit.assert_not_called()

    def test_emergency_request_during_start_blocks_capture_until_explicit_restart(self):
        for finish_during_start in (False, True):
            with self.subTest(finish_during_start=finish_during_start):
                reader = create_reader()
                stop = reader.stop_event

                # Starting releases old queue admissions outside the reader lock.
                # A stop can both arrive and finish in that interval.
                def release(_chunk):
                    self.assertFalse(reader.state_lock._is_owned())
                    if finish_during_start:
                        reader.emergency_stop()
                    else:
                        reader.request_emergency_stop()

                reader.reject_chunk = Mock(side_effect=release)
                queued = reader.speech.admit(SpeechChunk(0, "Ada", "Previous line."))
                self.assertIsNotNone(queued)
                self.assertFalse(reader.start())
                reader.reject_chunk.assert_called_once_with(queued)
                self.assertTrue(stop.is_set())
                self.assertIs(reader.stop_event, stop)
                if not finish_during_start:
                    self.assertFalse(reader.start())
                    reader.emergency_stop()
                reader.capture_executor.submit.assert_not_called()
                reader.ocr_executor.submit.assert_not_called()

                reader.capture_executor.submit.return_value = Future()
                reader.ocr_executor.submit.return_value = Future()
                self.assertTrue(reader.start())
                self.assertTrue(reader.is_running)
                self.assertTrue(stop.is_set())
                self.assertIsNot(reader.stop_event, stop)
                self.assertFalse(reader.stop_event.is_set())

    def test_late_generation_change_cannot_reenable_emergency_playback(self):
        reader = create_reader()
        reader.current_chunk = chunk = SpeechChunk(3, "Ada", "line")
        reader.active_generation = 3
        reader.emergency_stop()

        reader._set_generation(4)

        self.assertFalse(reader.wait_until_playable(chunk))
