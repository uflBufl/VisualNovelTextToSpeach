import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.reading import test_live as live_tests
from vntts.audio.control import playback_pause_context
from vntts.audio.observer import playback_started_context
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.documents import ReadingDocument
from vntts.reading.observation import ReadingLayout
from vntts.reading.session import ReadingSession
from vntts.reading.tracking import IncrementalDialogTracker, SpeechChunk


class LiveQueueTransitionsTest(unittest.TestCase):
    def create_reader(self, **options):
        self.speech = live_tests.QueuedExecutor()
        self.playback = live_tests.QueuedExecutor()
        self.played = []
        return live_tests.LiveDialogReaderTest().create_reader(
            speech_executor=self.speech,
            playback_executor=self.playback,
            prepare_chunk=options.pop("prepare_chunk", lambda chunk: chunk.text),
            play_prepared=options.pop(
                "play_prepared", lambda _chunk, prepared: self.played.append(prepared)
            ),
            **options,
        )

    def drain(self):
        for _ in range(30):
            if self.speech.jobs:
                self.speech.run_next()
            elif self.playback.jobs:
                self.playback.run_next()
            else:
                return
        self.fail("Queue did not drain")

    def test_clear_during_admission_rolls_back_old_acceptance(self):
        rejected = Mock()
        reader = None

        def accept(chunk):
            if chunk.text == "Old.":
                reader.clear_queue()
                reader.requests.enqueue_line("Ada", "Fresh.")
            return chunk

        reader = self.create_reader(accept_chunk=accept, reject_chunk=rejected)
        self.assertFalse(reader.requests.enqueue_line("Ada", "Old."))
        self.drain()

        self.assertEqual(self.played, ["Fresh."])
        self.assertEqual(rejected.call_args.args[0].text, "Old.")

    def test_retired_manual_request_cannot_advance_or_finish_a_batch(self):
        retired = Event()
        released = Mock()

        def accept(chunk):
            retired.set()
            return chunk

        reader = self.create_reader(accept_chunk=accept, reject_chunk=released)

        def current():
            self.assertTrue(reader.state_lock._is_owned())
            return not retired.is_set()

        rows = (
            ChapterDialogue("first", "chapter", 1, "Ada", "First.", None),
            ChapterDialogue("second", "chapter", 2, "Bob", "Next.", None),
        )
        document = ReadingDocument("note", "Note", "First. Next.", rows=rows)
        retired.set()
        self.assertFalse(reader.requests.enqueue_line("Ada", "Old.", current=current))
        self.assertFalse(reader.requests.enqueue_document(document, current=current))
        self.assertEqual(reader.active_generation, 0)
        retired.clear()
        self.assertFalse(reader.requests.enqueue_document(document, current=current))
        released.assert_called_once()
        self.assertEqual(released.call_args.args[0].text, "First.")
        self.assertFalse(reader.speech.accepted)
        self.assertFalse(self.speech.jobs)

    def test_restart_from_generation_listener_cannot_admit_old_text_to_new_run(self):
        def report(stage, *_args, **_details):
            if stage == "stable-text" and reader.run_id == original:
                self.assertFalse(reader.state_lock._is_owned())
                self.assertTrue(reader.start())

        reader = self.create_reader(
            capture_executor=live_tests.QueuedExecutor(),
            ocr_executor=live_tests.QueuedExecutor(),
            pipeline_event_handler=report,
        )
        original = reader.run_id
        self.assertFalse(reader.requests.enqueue_line("Ada", "Old.", one_shot=True))
        self.assertNotEqual(reader.run_id, original)
        self.assertFalse(reader.speech.accepted)
        self.assertFalse(self.speech.jobs)

        tracker = IncrementalDialogTracker()
        chunks = tracker.observe_canonical("Ada", "Fresh.", "new")
        reader.requests.schedule_tracked(tracker, chunks)
        self.assertEqual(reader.active_generation, tracker.generation)
        self.drain()
        self.assertEqual(self.played, ["Fresh."])
        reader.report_error.assert_not_called()

    def test_capture_stop_during_admission_revokes_ocr_but_allows_manual_speech(self):
        def accept(chunk):
            self.assertFalse(reader.state_lock._is_owned())
            if not chunk.one_shot:
                self.assertTrue(reader.stop())
            return chunk

        released = Mock()
        reader = self.create_reader(accept_chunk=accept, reject_chunk=released)
        reader.workers.capture_future = Future()
        tracker = IncrementalDialogTracker()
        reader.requests.schedule_tracked(
            tracker, tracker.observe_canonical("Ada", "Old.", "line")
        )
        reader.workers.capture_future.set_result(None)

        released.assert_called_once()
        self.assertEqual(released.call_args.args[0].text, "Old.")
        self.assertIsNone(reader.advance.ready_generation)
        self.assertFalse(reader.speech.accepted)
        self.assertTrue(reader.requests.enqueue_line("Ada", "Manual.", one_shot=True))
        self.drain()
        self.assertEqual(self.played, ["Manual."])

    def test_document_uses_the_original_capture_for_every_row_and_only_one_generation(
        self,
    ):
        def frame(identity):
            return SimpleNamespace(provenance=SimpleNamespace(capture_id=identity))

        def accept(chunk):
            self.assertFalse(reader.state_lock._is_owned())
            reader.capture.observe_one_shot(frame("later"))
            return chunk

        reader = self.create_reader(accept_chunk=accept)
        reader.capture.observe_one_shot(frame("original"))
        rows = (
            ChapterDialogue("first", "chapter", 1, "Ada", "First.", None),
            ChapterDialogue("second", "chapter", 2, "Bob", "Next.", None),
        )
        document = ReadingDocument("note", "Note", "First. Next.", rows=rows)
        reader.stop_event.set()
        self.assertTrue(reader.requests.enqueue_document(document))
        chunks = list(reader.speech.accepted.values())
        self.assertEqual(
            [(c.generation, c.ordinal, c.line_id, c.capture_id) for c in chunks],
            [(1, 1, "first", "original"), (1, 2, "second", "original")],
        )
        self.assertEqual(reader.advance.block_reason, "map")
        self.drain()
        self.assertEqual(self.played, ["First.", "Next."])
        reader.report_error.assert_not_called()

    def test_document_reports_whether_any_paragraph_entered_the_queue(self):
        reader = self.create_reader(
            accept_chunk=lambda chunk: chunk if chunk.line_id == "second" else None
        )
        rows = (
            ChapterDialogue("first", "chapter", 1, "Ada", "First.", None),
            ChapterDialogue("second", "chapter", 2, "Bob", "Next.", None),
            ChapterDialogue("last", "chapter", 3, "Ada", "Last.", None),
        )
        self.assertTrue(
            reader.requests.enqueue_document(
                ReadingDocument("note", "Note", "First. Next. Last.", rows=rows)
            )
        )
        self.assertFalse(
            reader.requests.enqueue_document(
                ReadingDocument("other", "Other", "First.", rows=rows[:1])
            )
        )
        self.drain()
        self.assertEqual(self.played, ["Next."])

    def test_manual_read_keeps_anecdote_completion_on_the_queued_generation(self):
        reader = self.create_reader()
        session = ReadingSession(
            IncrementalDialogTracker(), IncrementalDialogTracker, {}
        )
        reader.reading_session = session
        tracker = session.select(ReadingLayout("story", "anecdote"))
        self.assertTrue(reader.requests.enqueue_line("Ada", "Manual.", one_shot=True))
        self.drain()

        reader.requests.schedule_tracked(
            tracker, tracker.observe_canonical("Bob", "Next.", "next")
        )
        self.drain()
        self.assertEqual(self.played, ["Manual.", "Next."])
        self.assertEqual(reader.active_generation, tracker.generation + 1)
        self.assertIsNotNone(reader.playback.last_completed)
        self.assertIsNone(session.completed_anecdote(tracker.generation))
        self.assertIs(
            session.completed_anecdote(reader.active_generation),
            reader.playback.last_completed,
        )

    def test_unavailable_explicit_requests_do_not_advance_the_tracker_offset(self):
        accept = Mock(side_effect=lambda chunk: chunk)
        reader = self.create_reader(accept_chunk=accept)
        tracker = IncrementalDialogTracker()
        empty = ReadingDocument("note", "Empty", "")
        self.assertFalse(reader.requests.enqueue_document(empty))
        self.assertTrue(reader.requests.enqueue_line("Ada", "First."))
        original = reader.active_generation
        reader.emergency_stop()
        accept.reset_mock()
        document = ReadingDocument(
            "note",
            "Note",
            "Hello.",
            rows=(ChapterDialogue("id", "chapter", 1, "Ada", "Hello.", None),),
        )
        self.assertFalse(reader.requests.enqueue_line("Ada", "Blocked."))
        self.assertFalse(reader.requests.enqueue_document(document))
        self.assertEqual(reader.active_generation, original)
        with reader.state_lock:
            self.assertEqual(
                reader.requests.tracked_generation_locked(tracker), original
            )
        accept.assert_not_called()

    def test_admitted_head_owns_the_only_slot_before_its_caller_dispatches(self):
        reader = self.create_reader(max_speech_jobs=1)
        first = SpeechChunk(1, "Ada", "First.")
        second = SpeechChunk(1, "Ada", "Second.")
        reader._set_generation(1)

        # A second producer gets to dispatch between admission and the first
        # producer returning from its batch.
        def batch():
            yield first
            reader.speech.schedule([second])

        reader.speech.schedule(batch())
        self.assertEqual(len(self.speech.jobs), 1)
        self.drain()
        reader.wait(timeout_seconds=0)
        self.assertEqual(self.played, ["First.", "Second."])

    def test_capture_stop_drains_speech_accepted_while_paused(self):
        reader = self.create_reader(max_speech_jobs=1)
        reader.workers.capture_future = Future()
        reader.toggle_pause()
        reader.requests.enqueue_line("Ada", "Paused.")
        self.assertFalse(self.speech.jobs)
        self.assertTrue(reader.stop())
        reader.workers.capture_future.set_result(None)
        reader.requests.enqueue_line("Ada", "Later.")
        self.drain()
        reader.wait(timeout_seconds=1)
        self.assertEqual(self.played, ["Paused.", "Later."])

    def test_cancelled_queued_preparation_only_updates_queue_depth(self):
        prepare = Mock()
        reader = self.create_reader(prepare_chunk=prepare, first_pcm_on_prepare=True)
        reader.requests.enqueue_line("Ada", "Cancelled.")
        pending = self.speech.jobs[0][0]
        queued = reader.pipeline.snapshot()
        self.assertEqual(queued.speech_queue_depth, 1)

        self.assertTrue(reader.clear_queue())
        self.drain()

        self.assertTrue(pending.cancelled())
        prepare.assert_not_called()
        metrics = reader.pipeline.snapshot()
        self.assertEqual(metrics.speech_queue_depth, 0)
        self.assertEqual(metrics.max_speech_queue_depth, queued.max_speech_queue_depth)
        self.assertIsNone(metrics.last_synthesis_at)
        self.assertIsNone(metrics.last_first_pcm_at)
        self.assertIsNone(metrics.last_first_pcm_generation)

    def test_preparation_without_audio_does_not_record_synthesis_or_pcm(self):
        for error in (None, RuntimeError("Preparation failed")):
            with self.subTest(error=error):
                prepare = Mock(return_value=None, side_effect=error)
                reader = self.create_reader(
                    prepare_chunk=prepare, first_pcm_on_prepare=True
                )
                reader.requests.enqueue_line("Ada", "No audio.")
                self.assertEqual(reader.pipeline.snapshot().speech_queue_depth, 1)

                self.drain()

                self.assertEqual(self.played, [])
                metrics = reader.pipeline.snapshot()
                self.assertEqual(metrics.speech_queue_depth, 0)
                self.assertIsNone(metrics.last_synthesis_at)
                self.assertIsNone(metrics.last_first_pcm_at)
                self.assertIsNone(metrics.last_first_pcm_generation)

    def test_older_preparation_does_not_record_first_pcm_for_newer_dialogue(self):
        reader = self.create_reader(max_speech_jobs=1, first_pcm_on_prepare=True)
        reader.requests.enqueue_line("Ada", "Earlier.")
        earlier_generation = reader.active_generation
        reader.requests.enqueue_line("Ada", "Later.")
        later_generation = reader.active_generation

        self.speech.run_next()
        self.assertIn(
            reader.pipeline.snapshot().last_first_pcm_generation,
            (None, earlier_generation),
        )
        self.playback.run_next()
        self.assertEqual(self.played, ["Earlier."])
        self.assertIn(
            reader.pipeline.snapshot().last_first_pcm_generation,
            (None, earlier_generation),
        )

        self.drain()
        self.assertEqual(self.played, ["Earlier.", "Later."])
        metrics = reader.pipeline.snapshot()
        self.assertEqual(metrics.last_first_pcm_generation, later_generation)
        self.assertEqual(metrics.speech_queue_depth, 0)

    def test_prefetch_keeps_visibility_and_preparation_times_per_playback(self):
        events = []

        def report(stage, generation, timestamp, **details):
            if stage == "first-pcm":
                events.append(details)

        reader = self.create_reader(
            max_speech_jobs=2,
            first_pcm_on_prepare=False,
            pipeline_event_handler=report,
            play_prepared=lambda chunk, audio: reader.pipeline.first_pcm(chunk=chunk),
        )
        reader._set_generation(1)
        first = SpeechChunk(1, "Ada", "First.", ordinal=1)
        second = SpeechChunk(1, "Ada", "Second.", ordinal=2)

        with patch("vntts.reading.pipeline.recorder.monotonic") as clock:
            for start, chunk in ((10.0, first), (12.0, second)):
                clock.return_value = start
                reader._report_observation(chunk.character, chunk.text)
                reader.speech.schedule([chunk])
                clock.return_value = start + 1
                self.speech.run_next()

            self.assertEqual(events, [])
            accepted_first = reader.speech.accepted[first.playback_id]
            clock.return_value = 14.0
            self.playback.run_next()
            clock.return_value = 15.0
            self.playback.run_next()

        self.assertEqual(
            [
                (
                    event["playback_id"],
                    event["from_text_visible_ms"],
                    event["from_ocr_stable_ms"],
                    event["from_generation_started_ms"],
                )
                for event in events
            ],
            [
                (first.playback_id, 4000, 4000, 3000),
                (second.playback_id, 3000, 3000, 2000),
            ],
        )
        self.assertEqual(reader.pipeline.snapshot().speech_queue_depth, 0)

        reader.pipeline.first_pcm(16.0, chunk=accepted_first)
        self.assertEqual(events[-1]["playback_id"], first.playback_id)
        self.assertNotIn("from_generation_started_ms", events[-1])
        self.assertEqual(reader.pipeline.snapshot().last_first_pcm_at, 15.0)

    def test_interruption_preserves_onset_measured_before_player_returns(self):
        for interrupt in ("clear_queue", "skip_current"):
            with self.subTest(interrupt=interrupt):
                events = []

                def play(chunk, audio):
                    if chunk.ordinal == 1:
                        getattr(reader, interrupt)()
                        reader.pipeline.first_pcm(14.5, chunk=chunk)
                        return False
                    return True

                reader = self.create_reader(
                    max_speech_jobs=2,
                    first_pcm_on_prepare=False,
                    play_prepared=play,
                    pipeline_event_handler=lambda stage, *args, **details: (
                        events.append((stage, details))
                    ),
                )
                reader._set_generation(1)
                with patch("vntts.reading.pipeline.recorder.monotonic") as clock:
                    clock.return_value = 9.0
                    reader.speech.schedule(
                        [
                            SpeechChunk(1, "Ada", "First.", ordinal=1),
                            SpeechChunk(1, "Ada", "Next.", ordinal=2),
                        ]
                    )
                    clock.return_value = 10.0
                    self.speech.run_next()
                    clock.return_value = 12.0
                    self.speech.run_next()
                    clock.return_value = 14.0
                    self.drain()

                (onset,) = [data for stage, data in events if stage == "first-pcm"]
                self.assertEqual(onset["from_generation_started_ms"], 4500)
                self.assertEqual(reader.pipeline.snapshot().speech_queue_depth, 0)
                self.assertEqual(
                    [stage for stage, _ in events].count("playback-start"),
                    1 if interrupt == "clear_queue" else 2,
                )

    def test_inline_executors_drain_long_batches_without_holding_reader_lock(self):
        locks = []
        played = []

        def prepare(chunk):
            locks.append(reader.state_lock._is_owned())
            return chunk.text

        def play(_chunk, audio):
            locks.append(reader.state_lock._is_owned())
            played.append(audio)

        reader = live_tests.LiveDialogReaderTest().create_reader(
            prepare_chunk=prepare, play_prepared=play, max_speech_jobs=1
        )
        lines = [str(n) for n in range(300)]
        reader.speech.schedule(SpeechChunk(0, "Ada", line) for line in lines)
        self.assertEqual(played, lines)
        self.assertFalse(any(locks))
        reader.report_error.assert_not_called()
        reader.wait(timeout_seconds=0)

    def test_clear_and_wait_during_executor_submission_cover_both_stages(self):
        for stage in ("prepare", "play"):
            with self.subTest(stage=stage):
                interrupt, release = Mock(), Mock()
                reader = self.create_reader(
                    interrupt_speech=interrupt, reject_chunk=release
                )
                executor = self.speech if stage == "prepare" else self.playback
                submitted, publish = Event(), Event()
                original_submit = executor.submit

                def submit(*args):
                    future = original_submit(*args)
                    submitted.set()
                    if not publish.wait(2):
                        raise TimeoutError("Submission was not released")
                    return future

                executor.submit = submit
                with ThreadPoolExecutor(max_workers=1) as pool:
                    if stage == "prepare":
                        producer = pool.submit(
                            reader.requests.enqueue_line, "Ada", "Revoked."
                        )
                    else:
                        reader.requests.enqueue_line("Ada", "Revoked.")
                        producer = pool.submit(self.speech.run_next)
                    try:
                        self.assertTrue(submitted.wait(2))
                        self.assertTrue(reader.clear_queue())
                        with self.assertRaises(TimeoutError):
                            reader.wait(timeout_seconds=0)
                        reader.requests.enqueue_line("Ada", "Next.")
                    finally:
                        publish.set()
                    producer.result(timeout=2)
                self.assertTrue(executor.jobs[0][0].cancelled())
                self.drain()
                reader.wait(timeout_seconds=0)
                interrupt.assert_called_once_with()
                release.assert_called_once()
                reader.report_error.assert_not_called()
                self.assertEqual(self.played, ["Next."])

    def test_first_capture_during_submission_keeps_old_work_out_of_run_metrics(self):
        for stage in ("prepare", "play"):
            for running in (False, True):
                with self.subTest(stage=stage, running=running):
                    release = Mock()
                    reader = self.create_reader(
                        capture_executor=live_tests.QueuedExecutor(),
                        ocr_executor=live_tests.QueuedExecutor(),
                        reject_chunk=release,
                    )
                    late = Future()
                    if running:
                        late.set_running_or_notify_cancel()

                    def submit(*args):
                        self.assertFalse(reader.state_lock._is_owned())
                        self.assertTrue(reader.start())
                        return late

                    executor = self.speech if stage == "prepare" else self.playback
                    with patch.object(
                        executor, "submit", side_effect=submit
                    ) as submitted:
                        reader.requests.enqueue_line("Ada", "Old.", one_shot=True)
                        if stage == "play":
                            self.speech.run_next()
                    submitted.assert_called_once()
                    self.assertEqual(late.cancelled(), not running)
                    self.assertEqual(reader.pipeline.snapshot().speech_queue_depth, 0)
                    self.assertEqual(
                        reader.pipeline.snapshot().max_speech_queue_depth, 0
                    )
                    if running:
                        with self.assertRaises(TimeoutError):
                            reader.speech.wait_until_idle(0)
                        late.set_result("old audio" if stage == "prepare" else None)
                    reader.speech.wait_until_idle(0)
                    self.assertEqual(reader.pipeline.snapshot().speech_queue_depth, 0)
                    self.assertFalse(reader.speech.completed)
                    release.assert_called_once()
                    self.assertTrue(reader.requests.enqueue_line("Bob", "Fresh."))
                    self.drain()
                    self.assertEqual(self.played, ["Fresh."])
                    reader.report_error.assert_not_called()

    def test_fresh_speech_waits_for_the_previous_device_stop(self):
        for action in ("clear", "skip"):
            with self.subTest(action=action):
                events = []

                def stop():
                    reader.requests.enqueue_line("Ada", "Fresh.")
                    events.append("device stopped")

                def play(chunk, audio):
                    if chunk.text == "Old.":
                        reader.skip_current()
                        return False
                    self.played.append(audio)

                reader = self.create_reader(interrupt_speech=stop, play_prepared=play)
                submit = self.speech.submit

                def trace_submit(fn, chunk):
                    events.append(chunk.text)
                    return submit(fn, chunk)

                self.speech.submit = trace_submit
                reader.requests.enqueue_line("Ada", "Old.")
                if action == "clear":
                    reader.clear_queue()
                self.drain()
                self.assertEqual(events, ["Old.", "device stopped", "Fresh."])
                self.assertEqual(self.played, ["Fresh."])
                reader.report_error.assert_not_called()

    def test_broken_playback_listener_cannot_interrupt_speech_or_advance(self):
        for fail_at_onset in (True, False):
            with self.subTest(fail_at_onset=fail_at_onset):
                failure = RuntimeError("UI disconnected")
                transitions = []

                def changed():
                    self.assertFalse(reader.state_lock._is_owned())
                    state = reader.runtime_control_snapshot()
                    transitions.append((state["speaking"], state["queued"]))
                    if state["speaking"] == fail_at_onset:
                        raise failure

                def play(_chunk, audio):
                    playback_started_context.get()()
                    self.played.append(audio)

                reader = self.create_reader(
                    playback_state_changed=changed,
                    play_prepared=play,
                    auto_advance=Mock(),
                )
                tracker = IncrementalDialogTracker()
                with patch("vntts.reading.advance.timers.Timer") as timer:
                    reader.requests.schedule_tracked(
                        tracker, tracker.observe_canonical("Ada", "Hello.", "hello")
                    )
                    timer.assert_not_called()
                    self.drain()
                    timer.return_value.start.assert_called_once_with()
                self.assertEqual(self.played, ["Hello."])
                self.assertEqual(reader.playback.last_completed.text, "Hello.")
                self.assertEqual(transitions, [(True, True), (False, False)])
                reader.report_error.assert_called_once_with(failure)

    def test_broken_end_listener_does_not_hide_job_failure_or_keep_story_lease(self):
        ui_error = RuntimeError("UI disconnected")
        audio_error = OSError("Output lost")
        released = Mock()
        reader = self.create_reader(
            playback_state_changed=Mock(side_effect=[None, ui_error]),
            reject_chunk=released,
        )
        reader.requests.enqueue_line("Ada", "Hello.")
        self.speech.run_next()
        future, _, (chunk, _) = self.playback.jobs.pop()
        self.assertTrue(future.set_running_or_notify_cancel())
        reader.playback.begin_dispatch(chunk)
        self.assertTrue(reader.playback.start_output(chunk))
        reader.playback.end_dispatch(chunk, completed=False)
        future.set_exception(audio_error)

        reader.wait(timeout_seconds=0)
        released.assert_called_once_with(chunk)
        self.assertEqual(
            [call.args[0] for call in reader.report_error.call_args_list],
            [ui_error, audio_error],
        )
        self.assertFalse(reader.speech.accepted)

    def test_worker_failure_cannot_strand_successor_if_reporting_also_fails(self):
        for stage in ("prepare", "play"):
            with self.subTest(stage=stage):
                report = Mock(side_effect=RuntimeError("Reporter closed"))
                reader = self.create_reader(max_speech_jobs=1, report_error=report)
                reader.requests.enqueue_line("Ada", "Failed.")
                reader.requests.enqueue_line("Ada", "Fresh.")
                if stage == "play":
                    self.speech.run_next()
                executor = self.speech if stage == "prepare" else self.playback
                future, _, _ = executor.jobs.pop(0)
                failure = RuntimeError("Worker failed")
                with self.assertLogs("vntts.cleanup", level="ERROR"):
                    future.set_exception(failure)
                self.drain()
                reader.wait(timeout_seconds=0)
                report.assert_called_once_with(failure)
                self.assertEqual(self.played, ["Fresh."])

    def test_repeated_scheduling_of_same_playback_identity_is_idempotent(self):
        reader = self.create_reader()
        chunk = SpeechChunk(1, "Ada", "Once.")
        reader._set_generation(1)
        reader.speech.schedule([chunk, chunk])
        self.drain()
        reader.speech.schedule([chunk])
        self.drain()

        self.assertEqual(self.played, ["Once."])

    def test_tracked_acceptance_callback_runs_without_reader_lock(self):
        lock_states = []
        reader = self.create_reader(
            accept_chunk=lambda chunk: (
                lock_states.append(reader.state_lock._is_owned()) or chunk
            )
        )
        tracker = IncrementalDialogTracker()
        chunks = tracker.observe_canonical("Ada", "Accepted.", "A")

        reader.requests.schedule_tracked(tracker, chunks)
        self.drain()

        self.assertEqual(lock_states, [False])
        self.assertEqual(self.played, ["Accepted."])

    def test_prepared_first_line_survives_pause_ahead_of_second_preparation(self):
        reader = self.create_reader()
        reader._set_generation(1)
        reader.speech.schedule([SpeechChunk(1, "Ada", "First.", ordinal=1)])
        reader._set_generation(2)
        reader.speech.schedule([SpeechChunk(2, "Ada", "Second.", ordinal=1)])
        self.speech.run_next()

        reader.toggle_pause()
        reader.toggle_pause()
        self.drain()

        self.assertEqual(self.played, ["First.", "Second."])

    def test_paused_repeats_play_the_last_spoken_line_across_a_dialogue_seal(self):
        reader = self.create_reader(prepare_chunk=lambda chunk: chunk.line_id)
        reader.requests.enqueue_line("Ada", "Again.", line_id="first")
        reader.requests.enqueue_line("Ada", "Again.", line_id="second")
        self.drain()
        reader.toggle_pause()

        self.assertTrue(reader.repeat_last())
        reader.speech.seal(reader.active_generation)
        self.assertTrue(reader.repeat_last())
        self.assertEqual(self.speech.jobs, [])
        self.assertEqual(self.played, ["first", "second"])
        reader.toggle_pause()
        self.drain()

        self.assertEqual(self.played, ["first", "second", "second", "second"])

    def test_output_loss_during_repeat_admission_only_replays_on_resume(self):
        for resume_inside_admission in (False, True):
            with self.subTest(resume_inside_admission=resume_inside_admission):
                rejected = Mock()
                attempts = []

                def accept(chunk):
                    if chunk.explicit_replay and chunk.resumed_part is None:
                        self.assertFalse(reader.state_lock._is_owned())
                        self.assertTrue(
                            reader.mark_output_interrupted(reader.playback.current)
                        )
                        if resume_inside_admission:
                            self.assertFalse(reader.toggle_pause())
                    return chunk

                def play(chunk, prepared):
                    self.played.append(prepared)
                    if not chunk.explicit_replay:
                        attempts.append(reader.repeat_last())
                        return False
                    return True

                reader = self.create_reader(
                    accept_chunk=accept, reject_chunk=rejected, play_prepared=play
                )
                reader.requests.enqueue_line("Ada", "Interrupted.")
                self.drain()

                self.assertEqual(attempts, [False])
                rejected.assert_called_once()
                self.assertIs(
                    reader.runtime_control_snapshot()["output_interrupted"],
                    not resume_inside_admission,
                )
                if not resume_inside_admission:
                    self.assertFalse(reader.toggle_pause())
                    self.drain()
                self.assertEqual(self.played, ["Interrupted.", "Interrupted."])
                reader.report_error.assert_not_called()

    def test_start_does_not_repeat_the_last_line_of_an_earlier_run(self):
        reader = self.create_reader()
        reader.requests.enqueue_line("Ada", "Previous session.")
        self.drain()
        self.assertTrue(reader.start())
        self.assertFalse(reader.repeat_last())
        reader.requests.enqueue_line("Ada", "Current session.")
        self.drain()
        self.assertTrue(reader.repeat_last())
        self.drain()
        self.assertEqual(
            self.played, ["Previous session.", "Current session.", "Current session."]
        )

    def test_interrupted_resume_replays_before_prepared_and_queued_speech(self):
        attempts = []

        def play(chunk, prepared):
            self.played.append(prepared)
            attempts.append(chunk)
            if len(attempts) == 1:
                self.assertTrue(reader.mark_output_interrupted(chunk))
                return False
            return True

        reader = self.create_reader(play_prepared=play, max_speech_jobs=2)
        reader.requests.enqueue_line("Ada", "First.", line_id="first")
        reader.requests.enqueue_line("Ada", "Second.", line_id="second")
        reader.requests.enqueue_line("Ada", "Third.", line_id="third")
        timers = live_tests.ManualTimerScheduler()
        self.enterContext(
            patch("vntts.reading.advance.timers.Timer", side_effect=timers.create)
        )
        reader.advance.callback = Mock()
        reader.advance.ready_generation = reader.active_generation
        self.drain()

        self.assertTrue(reader.paused)
        self.assertTrue(reader.runtime_control_snapshot()["output_interrupted"])
        self.assertEqual(self.played, ["First."])
        reader.advance.callback.assert_not_called()
        self.assertFalse(timers.pending("request"))
        # Backpressure may have dropped the limit below the buffered backlog.
        reader.speech.max_jobs = 1
        self.assertFalse(reader.toggle_pause())
        self.drain()

        self.assertEqual(self.played, ["First.", "First.", "Second.", "Third."])
        self.assertTrue(attempts[1].explicit_replay)
        self.assertEqual(attempts[1].line_id, "first")
        self.assertEqual(len(timers.pending("request")), 1)
        reader.report_error.assert_not_called()

    def test_immediate_interrupted_resume_preserves_playback_order(self):
        attempts = []

        def play(chunk, prepared):
            self.played.append(prepared)
            attempts.append(chunk)
            if len(attempts) == 1:
                self.assertTrue(reader.mark_output_interrupted(chunk))
                self.assertFalse(reader.toggle_pause())
                return False
            return True

        reader = self.create_reader(play_prepared=play, max_speech_jobs=2)
        reader.requests.enqueue_line("Ada", "First.")
        reader.requests.enqueue_line("Ada", "Second.")
        reader.requests.enqueue_line("Ada", "Third.")
        self.drain()

        self.assertEqual(self.played, ["First.", "First.", "Second.", "Third."])
        self.assertFalse(reader.paused)
        reader.report_error.assert_not_called()

    def test_paused_first_line_retains_playback_ahead_of_prepared_second_line(self):
        interrupt = Mock()
        audio = {"First.": b"first recording", "Second.": b"second recording"}
        prepare = Mock(side_effect=lambda chunk: audio[chunk.text])

        def play(chunk, prepared):
            self.played.append((chunk.text, prepared))
            if len(self.played) == 1:
                token = playback_pause_context.get()
                self.assertTrue(reader.speech.jobs.playing)
                self.assertTrue(reader.toggle_pause())
                try:
                    self.assertTrue(token.is_paused())
                    self.assertIs(reader.playback.current, chunk)
                    reader._set_generation(3)
                    self.assertTrue(reader.playback.is_allowed(chunk))
                finally:
                    self.assertFalse(reader.toggle_pause())
                self.assertFalse(token.is_paused())
                self.assertTrue(reader.speech.jobs.playing)
                self.assertIs(reader.playback.current, chunk)

        reader = self.create_reader(
            prepare_chunk=prepare, play_prepared=play, interrupt_speech=interrupt
        )
        reader.requests.enqueue_line("Ada", "First.")
        reader.requests.enqueue_line("Ada", "Second.")
        self.drain()

        reader.report_error.assert_not_called()
        self.assertEqual(self.played, list(audio.items()))
        self.assertEqual(prepare.call_count, 2)
        interrupt.assert_not_called()

    def test_running_preparation_finishes_during_pause_without_losing_fifo(self):
        started, finish = Event(), Event()
        prepared = []

        def prepare(chunk):
            prepared.append(chunk.text)
            if chunk.text == "First.":
                started.set()
                if not finish.wait(2):
                    raise AssertionError("Preparation was not released")
            return chunk.text

        reader = self.create_reader(prepare_chunk=prepare)
        reader.requests.enqueue_line("Ada", "First.")
        reader.requests.enqueue_line("Ada", "Second.")
        worker = Thread(target=self.speech.run_next)
        worker.start()
        try:
            self.assertTrue(started.wait(2))
            reader.toggle_pause()
        finally:
            finish.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(self.playback.jobs, [])

        reader.toggle_pause()
        self.drain()

        self.assertEqual(prepared, ["First.", "Second."])
        self.assertEqual(self.played, ["First.", "Second."])

    def test_pause_keeps_prepared_audio_queued_without_an_active_job(self):
        def prepare(chunk):
            reader.toggle_pause()
            return chunk.text

        reader = self.create_reader(prepare_chunk=prepare)
        reader.requests.enqueue_line("Ada", "Ready.")
        self.speech.run_next()

        reader.wait(timeout_seconds=0)
        self.assertTrue(reader.runtime_control_snapshot()["queued"])
        self.assertEqual(reader.pipeline.snapshot().speech_queue_depth, 1)
        self.assertFalse(self.playback.jobs)
        self.assertFalse(reader.toggle_pause())
        self.assertFalse(self.speech.jobs)
        self.playback.run_next()
        self.assertEqual(self.played, ["Ready."])
        reader.wait(timeout_seconds=0)

    def test_cancelled_buffered_preparation_releases_capacity_for_next_line(self):
        def prepare(chunk):
            if chunk.text == "Old.":
                reader.toggle_pause()
            return chunk.text

        reader = self.create_reader(max_speech_jobs=1, prepare_chunk=prepare)
        reader.requests.enqueue_line("Ada", "Old.")
        self.speech.run_next()
        old = next(iter(reader.speech.accepted.values()))
        with ExitStack() as cleanup, reader.state_lock:
            reader.speech.cancel_locked(old, cleanup)
        reader.requests.enqueue_line("Ada", "Fresh.")
        reader.toggle_pause()
        self.drain()

        self.assertEqual(self.played, ["Fresh."])
        reader.wait(timeout_seconds=0)

    def test_skip_after_success_while_paused_revokes_completion(self):
        paused = Event()
        device_stops = []

        def play(chunk, audio):
            reader.toggle_pause()
            paused.set()
            return True

        reader = self.create_reader(
            play_prepared=play,
            interrupt_speech=lambda: device_stops.append(reader.paused),
        )
        reader.requests.enqueue_line("Ada", "Paused at the end.")
        self.speech.run_next()
        with ThreadPoolExecutor(max_workers=1) as pool:
            worker = pool.submit(self.playback.run_next)
            try:
                self.assertTrue(paused.wait(1))
                self.assertTrue(reader.skip_current())
                worker.result(timeout=1).result(timeout=0)
                self.assertTrue(reader.paused)
            finally:
                reader.release_waiters()

        self.assertEqual(device_stops, [True])
        self.assertIsNone(reader.playback.current)
        self.assertIsNone(reader.playback.last_completed)
        self.assertIsNone(reader.pipeline.snapshot().last_playback_at)
        self.assertIsNotNone(reader.pipeline.snapshot().last_playback_completed_at)
        reader.report_error.assert_not_called()

    def test_fatal_dispatch_report_releases_current_before_player_start(self):
        def report(stage, *args, **details):
            if stage == "playback-start":
                raise KeyboardInterrupt

        reader = self.create_reader(pipeline_event_handler=report)
        chunk = SpeechChunk(0, "Ada", "Never played.")
        with self.assertRaises(KeyboardInterrupt):
            reader.speech.workers.play(chunk, "prepared")

        self.assertIsNone(reader.playback.current)
        self.assertIsNone(reader.playback.last_completed)
        self.assertFalse(reader.skip_current())
        self.assertIsNone(reader.pipeline.snapshot().last_playback_at)
        self.assertEqual(self.played, [])

    def test_skip_stops_only_the_current_line_when_the_backend_cannot_interrupt(self):
        interrupt = Mock(return_value=False)

        def play(chunk, audio):
            if chunk.text == "First.":
                self.assertTrue(reader.skip_current())
            if reader.playback.wait_until_playable(chunk):
                self.played.append(audio)

        reader = self.create_reader(play_prepared=play, interrupt_speech=interrupt)
        reader.requests.enqueue_line("Ada", "First.")
        reader.requests.enqueue_line("Ada", "Second.")
        self.assertFalse(reader.skip_current())
        interrupt.assert_not_called()

        self.drain()

        reader.report_error.assert_not_called()
        interrupt.assert_called_once_with()
        self.assertEqual(self.played, ["Second."])

    def test_clear_during_preparation_discards_late_audio_and_pending_dialogue(self):
        interrupt = Mock()
        prepared = []

        def prepare(chunk):
            prepared.append(chunk.text)
            if chunk.text == "First.":
                self.assertTrue(reader.clear_queue())
            return chunk.text

        reader = self.create_reader(prepare_chunk=prepare, interrupt_speech=interrupt)
        reader.requests.enqueue_line("Ada", "First.")
        reader.requests.enqueue_line("Ada", "Second.")
        pending = self.speech.jobs[1][0]

        self.speech.run_next()
        self.assertTrue(pending.cancelled())
        reader.speech.schedule(
            [SpeechChunk(reader.active_generation, "Ada", "Late suffix.")]
        )
        self.drain()
        self.assertEqual(self.played, [])
        interrupt.assert_called_once_with()

        reader.requests.enqueue_line("Ada", "Fresh.")
        self.drain()
        reader.report_error.assert_not_called()
        self.assertEqual(prepared, ["First.", "Fresh."])
        self.assertEqual(self.played, ["Fresh."])

    def test_clear_releases_buffered_preparation_capacity(self):
        reader = self.create_reader()
        reader.requests.enqueue_line("Ada", "First.")
        reader.requests.enqueue_line("Ada", "Second.")
        self.speech.run_next()
        self.speech.run_next()

        reader.clear_queue()
        reader.requests.enqueue_line("Ada", "Fresh.")
        self.drain()

        self.assertEqual(self.played, ["Fresh."])
        reader.wait(timeout_seconds=0)
        self.assertFalse(reader.speech.prepared)

    def test_cancelled_playback_identity_cannot_be_resurrected_after_callback(self):
        reader = self.create_reader()
        chunk = SpeechChunk(1, "Ada", "Cancelled.")
        reader._set_generation(1)
        reader.speech.schedule([chunk])
        self.speech.run_next()
        reader.clear_queue()
        self.drain()
        reader._set_generation(2)
        reader.speech.schedule([chunk])
        self.drain()

        self.assertEqual(self.played, [])
        self.assertIn(chunk.attempt, reader.speech.cancelled)

    def test_late_completed_playback_callback_cannot_replay_current_generation(self):
        reader = self.create_reader()
        reader.requests.enqueue_line("Ada", "Once.")
        self.drain()
        chunk = reader.playback.last_completed
        self.assertFalse(reader.speech.accepted)
        reader.speech.workers.play(chunk, "late prepared audio")

        self.assertEqual(self.played, ["Once."])

    def test_rejected_preparation_submission_releases_next_accepted_line(self):
        rejected = Mock()
        reader = self.create_reader(reject_chunk=rejected)
        submit = self.speech.submit
        failure = RuntimeError("Synthesis executor rejected job")
        attempts = []

        def submit_after_failure(*args):
            attempts.append(args)
            if len(attempts) == 1:
                raise failure
            return submit(*args)

        self.speech.submit = submit_after_failure
        reader.requests.enqueue_line("Ada", "Rejected.")
        reader.requests.enqueue_line("Ada", "Fresh.")
        self.drain()

        self.assertEqual(self.played, ["Fresh."])
        self.assertEqual(rejected.call_args.args[0].text, "Rejected.")
        reader.wait(timeout_seconds=0)

    def test_rejected_playback_submission_releases_prepared_successor(self):
        rejected = Mock()
        reader = self.create_reader(reject_chunk=rejected)
        submit = self.playback.submit
        attempts = []

        def submit_after_failure(*args):
            attempts.append(args)
            if len(attempts) == 1:
                raise RuntimeError("Playback executor rejected job")
            return submit(*args)

        self.playback.submit = submit_after_failure
        reader.requests.enqueue_line("Ada", "Rejected.")
        reader.requests.enqueue_line("Ada", "Fresh.")
        self.drain()

        self.assertEqual(self.played, ["Fresh."])
        self.assertEqual(rejected.call_args.args[0].text, "Rejected.")
        reader.wait(timeout_seconds=0)

    def test_new_enqueue_during_acceptance_rejects_unaccepted_old_candidate(self):
        reader = None
        rejected = Mock()

        def accept(chunk):
            if chunk.text == "Old.":
                reader.requests.enqueue_line("Ada", "Fresh.")
            return chunk

        reader = self.create_reader(accept_chunk=accept, reject_chunk=rejected)
        self.assertFalse(reader.requests.enqueue_line("Ada", "Old."))
        self.drain()

        self.assertEqual(self.played, ["Fresh."])
        self.assertEqual(rejected.call_args.args[0].text, "Old.")

    def test_seal_during_acceptance_does_not_leave_ghost_accepted_head(self):
        reader = None

        def accept(chunk):
            if chunk.text == "Old.":
                reader.speech.seal(chunk.generation)
            return chunk

        reader = self.create_reader(accept_chunk=accept)
        self.assertFalse(reader.requests.enqueue_line("Ada", "Old."))
        reader.requests.enqueue_line("Ada", "Fresh.")
        self.drain()

        self.assertEqual(self.played, ["Fresh."])
        reader.wait(timeout_seconds=0)

    def test_sealing_deferred_suffix_cannot_strand_next_accepted_line(self):
        reader = self.create_reader(max_speech_jobs=1)

        def play(chunk, _prepared):
            self.played.append(chunk.text)
            if chunk.text == "First.":
                reader.speech.seal(chunk.generation)

        reader.play_prepared = play
        reader._set_generation(1)
        reader.speech.schedule([SpeechChunk(1, "Ada", "First.", ordinal=1)])
        suffix = SpeechChunk(1, "Ada", "OCR suffix.", ordinal=2)
        reader.speech.schedule([suffix])
        reader.requests.enqueue_line("Ada", "Next.")
        self.drain()

        self.assertEqual(self.played, ["First.", "Next."])
        self.assertIn(suffix.attempt, reader.speech.completed)
        reader.wait(timeout_seconds=0)

    def test_sealing_paused_suffix_cannot_strand_next_accepted_line(self):
        reader = self.create_reader()
        reader.toggle_pause()
        reader._set_generation(1)
        suffix = SpeechChunk(1, "Ada", "OCR suffix.", ordinal=2)
        reader.speech.schedule([suffix])
        reader.requests.enqueue_line("Ada", "Next.")

        reader.speech.seal(1)
        reader.toggle_pause()
        self.drain()

        self.assertEqual(self.played, ["Next."])
        self.assertIn(suffix.attempt, reader.speech.completed)

    def test_all_accepted_lines_survive_capacity_pressure_in_order(self):
        reader = self.create_reader(max_speech_jobs=2)
        for text in ("First.", "Second.", "Third.", "Fourth."):
            reader.requests.enqueue_line("Ada", text)
        self.drain()

        self.assertEqual(self.played, ["First.", "Second.", "Third.", "Fourth."])
        self.assertFalse(tuple(reader.speech.waiting_locked()))
        reader.wait(timeout_seconds=0)


if __name__ == "__main__":
    unittest.main()
