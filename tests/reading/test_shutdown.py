"""Real reader workers must wake even when cancellation callbacks fail."""

import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch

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
        resumed = Future()
        primary = OSError("timer cancellation")
        interrupt, advance = Mock(), Mock()

        def capture():
            captured.set()
            release_capture.wait()
            return object()

        def play(chunk, _prepared):
            with reader.pause_condition:
                reader.playback_pause.set_paused(True)
                waiting.set()
                resumed.set_result(reader.playback.wait_until_playable(chunk))
            return False

        with ThreadPoolExecutor(max_workers=3) as executor:
            reader = create_reader(
                executor,
                capture_frame=capture,
                interrupt_speech=interrupt,
                auto_advance=advance,
                play_prepared=play,
            )
            try:
                reader.start()
                self.assertTrue(captured.wait(1))
                with reader.pause_condition:
                    reader.active_generation = 3
                    reader.advance.timers.current = Mock()
                    reader.advance.timers.current.cancel.side_effect = primary
                    serial = reader.advance.timers.serial

                reader.speech.schedule([SpeechChunk(3, "Ada", "line")])
                self.assertTrue(waiting.wait(1))
                with self.assertRaises(OSError) as caught:
                    reader.emergency_stop()
                self.assertIs(caught.exception, primary)
                self.assertFalse(resumed.result(timeout=1))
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
                reader.advance.timers.current = Mock()
                reader.advance.timers.current.cancel.side_effect = primary
                first, second = Future(), Future()
                first.cancel = Mock(side_effect=RuntimeError("first future"))
                reader.speech_executor.submit.side_effect = (first, second)
                reader.speech.schedule(
                    [SpeechChunk(3, "Ada", "First."), SpeechChunk(3, "Ada", "Next.")]
                )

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
                self.assertIsNone(reader.advance.timers.current)
                self.assertTrue(reader.emergency_stopped)
                self.assertFalse(reader.paused)
                interrupt.assert_called_once_with()

    def test_graceful_timer_failure_still_wakes_real_paused_waiter(self):
        waiting = Event()
        with ThreadPoolExecutor(max_workers=1) as executor:
            reader = create_reader()
            chunk = SpeechChunk(0, "Ada", "line")
            reader.playback_pause.set_paused(True)
            reader.advance.timers.current = Mock()
            reader.advance.timers.current.cancel.side_effect = OSError(
                "timer cancellation"
            )

            def paused_playback():
                with reader.pause_condition:
                    waiting.set()
                    return reader.playback.wait_until_playable(chunk)

            reader.workers.ocr_future = executor.submit(paused_playback)
            try:
                self.assertTrue(waiting.wait(1))
                with self.assertRaisesRegex(OSError, "timer cancellation"):
                    reader.stop()
                self.assertTrue(reader.workers.ocr_future.result(timeout=1))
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
                reader.workers.capture_executor.submit.return_value = Future()
                reader.workers.ocr_executor.submit.return_value = Future()
                self.assertTrue(reader.start())
                chunk = SpeechChunk(reader.active_generation, "Ada", "line")
                reader.playback.current = chunk
                self.assertTrue(reader.playback.start_output(chunk))
                self.assertTrue(reader.toggle_pause())
                pause = reader.playback_pause
                interrupt.side_effect = lambda: pauses_at_interruption.append(
                    pause.is_paused()
                )

                self.assertTrue(reader.request_emergency_stop())
                getattr(reader, control)()

                self.assertTrue(reader.emergency_stopped)
                self.assertFalse(reader.playback.is_allowed(chunk))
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
        reader.playback.current = SpeechChunk(0, "Ada", "Still paused.")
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
        reader.playback.current = chunk
        reader.shutdown()
        requested.clear()

        self.assertTrue(reader.is_shutting_down)
        self.assertFalse(reader.start())
        self.assertFalse(reader.resume_after_emergency())
        self.assertFalse(reader.requests.enqueue_line("Ada", "new line"))
        self.assertFalse(reader.playback.wait_until_playable(chunk))
        reader.speech.schedule([chunk])
        reader.workers.capture_executor.submit.assert_not_called()
        reader.speech_executor.submit.assert_not_called()

    def test_shutdown_requested_between_start_checks_cannot_submit_workers(self):
        requested = Event()
        reader = create_reader(shutdown_requested=requested)
        reader.clear_queue = Mock(side_effect=lambda *, reason: requested.set())

        self.assertFalse(reader.start())
        reader.clear_queue.assert_called_once_with(reason="start-capture")

        reader.workers.capture_executor.submit.assert_not_called()
        reader.workers.ocr_executor.submit.assert_not_called()

    def test_graceful_stop_during_release_revokes_the_pending_start(self):
        reader = create_reader()
        old_run, old_stop = reader.run_id, reader.stop_event
        stops = []

        def release(_chunk):
            stops.append((reader.is_running, reader.stop()))

        reader.reject_chunk = release
        reader.speech.admit(SpeechChunk(0, "Ada", "Previous line."))

        self.assertFalse(reader.start())
        self.assertEqual(stops, [(True, True)])
        self.assertFalse(reader.is_running)
        self.assertFalse(reader.emergency_stopped)
        self.assertEqual(reader.run_id, old_run)
        self.assertIs(reader.stop_event, old_stop)
        reader.workers.capture_executor.submit.assert_not_called()
        reader.workers.ocr_executor.submit.assert_not_called()

    def test_stop_during_restart_drain_cannot_reopen_capture(self):
        reader = create_reader()
        pending = reader.workers.ocr_future = Future()
        self.assertTrue(reader.stop())
        previous = reader.stop_event
        waiting = Event()
        wait = reader.workers.wait_until_idle

        def drain(deadline):
            waiting.set()
            wait(deadline)

        with (
            patch.object(reader.workers, "wait_until_idle", side_effect=drain),
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            start = executor.submit(reader.start)
            try:
                self.assertTrue(waiting.wait(1))
                self.assertTrue(reader.stop())
            finally:
                pending.set_result(None)
            self.assertFalse(start.result(timeout=1))
        self.assertIs(reader.stop_event, previous)
        self.assertFalse(reader.is_running)
        reader.workers.capture_executor.submit.assert_not_called()
        reader.workers.ocr_executor.submit.assert_not_called()

    def test_refused_restart_keeps_gracefully_stopped_speech(self):
        for blocked in ("capture", "ocr"):
            with self.subTest(blocked=blocked):
                reader = create_reader()
                pending = Future()
                if blocked == "capture":
                    reader.workers.capture_future = pending
                else:
                    reader.workers.ocr_future = pending
                reader.playback.current = chunk = SpeechChunk(
                    0, "Ada", "Still playing."
                )
                self.assertTrue(reader.stop())
                with patch.object(
                    reader.workers, "wait_until_idle", side_effect=TimeoutError
                ) as drain:
                    self.assertFalse(reader.start(paused=True))
                    if blocked == "capture":
                        drain.assert_not_called()
                    else:
                        drain.assert_called_once()
                self.assertTrue(reader.playback.is_allowed(chunk))
                self.assertFalse(reader.paused)
                pending.set_result(None)

    def test_stop_and_wait_while_ocr_submission_is_in_flight(self):
        entered, release = Event(), Event()
        pending = Future()
        reader = create_reader()

        def submit(*_args):
            self.assertFalse(reader.state_lock._is_owned())
            entered.set()
            self.assertTrue(release.wait(1))
            return pending

        reader.workers.ocr_executor.submit.side_effect = submit
        with ThreadPoolExecutor(max_workers=1) as executor:
            start = executor.submit(reader.start)
            try:
                self.assertTrue(entered.wait(1))
                self.assertTrue(reader.stop())
                with self.assertRaises(TimeoutError):
                    reader.wait(timeout_seconds=0, include_speech=False)
            finally:
                release.set()
            self.assertFalse(start.result(timeout=1))
        reader.workers.capture_executor.submit.assert_not_called()
        self.assertIs(reader.workers.ocr_future, pending)
        self.assertTrue(reader.is_running)
        pending.cancel()
        reader.wait(timeout_seconds=1)
        self.assertFalse(reader.is_running)

    def test_fatal_worker_error_still_drains_the_peer_before_propagating(self):
        reader = create_reader()
        fatal = SystemExit("capture ended")
        reader.workers.capture_future = Future()
        reader.workers.capture_future.set_exception(fatal)
        ocr = Future()
        ocr.set_result(None)
        reader.workers.ocr_future = Mock(wraps=ocr)
        with self.assertRaises(SystemExit) as raised:
            reader.wait(timeout_seconds=1)
        self.assertIs(raised.exception, fatal)
        reader.workers.ocr_future.exception.assert_called_once()

    def test_executor_failure_before_ocr_entry_does_not_launch_capture(self):
        reports = []
        reader = create_reader(
            report_error=lambda error: reports.append(
                (error, reader.state_lock._is_owned())
            )
        )
        error = RuntimeError("OCR executor could not start")
        pending = reader.workers.ocr_executor.submit.return_value = Future()
        pending.set_exception(error)

        self.assertFalse(reader.start())
        reader.wait(timeout_seconds=1)

        self.assertTrue(reader.stop_event.is_set())
        reader.workers.capture_executor.submit.assert_not_called()
        self.assertEqual(reports, [(error, False)])
        self.assertEqual(reader.pipeline.ocr.snapshot()["worker_state"], "failed")

    def test_preparation_can_cancel_either_side_of_the_handoff_without_polling(self):
        for preparing in ("layout", "ocr"):
            with (
                self.subTest(preparing=preparing),
                ThreadPoolExecutor(max_workers=2) as pool,
            ):
                release, waiting = Event(), Event()
                waits = []

                def cancel(stop):
                    if not release.wait(2):
                        raise AssertionError("Preparation was not released")
                    stop.set()

                reader = create_reader(
                    pool,
                    focus_probe=lambda: preparing == "ocr",
                    prepare_layout=cancel if preparing == "layout" else None,
                    prepare_ocr=cancel if preparing == "ocr" else None,
                    interval_seconds=60,
                )
                wait = reader.pause_condition.wait

                def observe_wait(timeout=None):
                    waits.append(timeout)
                    waiting.set()
                    return wait(timeout)

                with patch.object(reader.pause_condition, "wait", observe_wait):
                    try:
                        self.assertTrue(reader.start())
                        self.assertTrue(waiting.wait(1))
                        self.assertEqual(reader.frames.pending, preparing == "ocr")
                        release.set()
                        reader.wait(timeout_seconds=1)
                        self.assertFalse(reader.is_running)
                        self.assertTrue(reader.stop_event.is_set())
                        self.assertTrue(
                            all(timeout is None for timeout in waits), waits
                        )
                        reader.report_error.assert_not_called()
                    finally:
                        release.set()
                        # A missing notification must fail the test, not strand the pool.
                        with reader.pause_condition:
                            reader.stop_event.set()
                            reader.pause_condition.notify_all()

    def test_cancelling_a_queued_worker_wakes_its_live_peer(self):
        for queued in ("capture", "ocr"):
            with (
                self.subTest(queued=queued),
                ThreadPoolExecutor(max_workers=1) as executor,
            ):
                ready = Event()
                pending = Future()
                blocked = Mock()
                blocked.submit.return_value = pending

                def capture():
                    ready.set()
                    return object()

                reader = create_reader(
                    capture_executor=blocked if queued == "capture" else executor,
                    ocr_executor=blocked if queued == "ocr" else executor,
                    prepare_ocr=lambda _stop: ready.set(),
                    capture_frame=capture,
                    interval_seconds=60,
                )
                try:
                    self.assertTrue(reader.start())
                    self.assertTrue(ready.wait(1))
                    self.assertTrue(pending.cancel())
                    reader.wait(timeout_seconds=1)
                    self.assertTrue(reader.stop_event.is_set())
                    self.assertFalse(reader.is_running)
                    reader.report_error.assert_not_called()
                finally:
                    reader.stop()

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
                reader.workers.capture_executor.submit.assert_not_called()
                reader.workers.ocr_executor.submit.assert_not_called()

                reader.workers.capture_executor.submit.return_value = Future()
                reader.workers.ocr_executor.submit.return_value = Future()
                self.assertTrue(reader.start())
                self.assertTrue(reader.is_running)
                self.assertTrue(stop.is_set())
                self.assertIsNot(reader.stop_event, stop)
                self.assertFalse(reader.stop_event.is_set())

    def test_late_generation_change_cannot_reenable_emergency_playback(self):
        reader = create_reader()
        reader.playback.current = chunk = SpeechChunk(3, "Ada", "line")
        reader.active_generation = 3
        reader.emergency_stop()

        reader._set_generation(4)

        self.assertFalse(reader.playback.wait_until_playable(chunk))
