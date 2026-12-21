import unittest
from threading import Event, Thread
from unittest.mock import Mock

from tests.reading import test_live as live_tests
from vntts.audio.control import playback_pause_context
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
                reader.enqueue("Ada", "Fresh.")
            return chunk

        reader = self.create_reader(accept_chunk=accept, reject_chunk=rejected)
        reader.enqueue("Ada", "Old.")
        self.drain()

        self.assertEqual(self.played, ["Fresh."])
        self.assertEqual(rejected.call_args.args[0].text, "Old.")

    def test_repeated_scheduling_of_same_playback_identity_is_idempotent(self):
        reader = self.create_reader()
        chunk = SpeechChunk(1, "Ada", "Once.")
        reader._set_generation(1)
        reader._schedule([chunk, chunk])
        self.drain()
        reader._schedule([chunk])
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

        reader._schedule_tracked_chunks(tracker, chunks)
        self.drain()

        self.assertEqual(lock_states, [False])
        self.assertEqual(self.played, ["Accepted."])

    def test_prepared_first_line_survives_pause_ahead_of_second_preparation(self):
        reader = self.create_reader()
        reader._set_generation(1)
        reader._schedule([SpeechChunk(1, "Ada", "First.", ordinal=1)])
        reader._set_generation(2)
        reader._schedule([SpeechChunk(2, "Ada", "Second.", ordinal=1)])
        self.speech.run_next()

        reader.toggle_pause()
        reader.toggle_pause()
        self.drain()

        self.assertEqual(self.played, ["First.", "Second."])

    def test_paused_repeats_play_the_last_spoken_line_across_a_dialogue_seal(self):
        reader = self.create_reader(prepare_chunk=lambda chunk: chunk.line_id)
        reader.enqueue("Ada", "Again.", line_id="first")
        reader.enqueue("Ada", "Again.", line_id="second")
        self.drain()
        reader.toggle_pause()

        self.assertTrue(reader.repeat_last())
        reader.seal_generation(reader.active_generation)
        self.assertTrue(reader.repeat_last())
        self.assertEqual(self.speech.jobs, [])
        self.assertEqual(self.played, ["first", "second"])
        reader.toggle_pause()
        self.drain()

        self.assertEqual(self.played, ["first", "second", "second", "second"])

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
        reader.enqueue("Ada", "First.", line_id="first")
        reader.enqueue("Ada", "Second.", line_id="second")
        reader.enqueue("Ada", "Third.", line_id="third")
        reader.advance.callback = Mock()
        reader.advance.ready_generation = reader.active_generation
        self.drain()

        self.assertTrue(reader.paused)
        self.assertTrue(reader.runtime_control_snapshot()["output_interrupted"])
        self.assertEqual(self.played, ["First."])
        reader.advance.callback.assert_not_called()
        self.assertFalse(reader.toggle_pause())
        self.drain()

        self.assertEqual(self.played, ["First.", "First.", "Second.", "Third."])
        self.assertTrue(attempts[1].explicit_replay)
        self.assertEqual(attempts[1].line_id, "first")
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
        reader.enqueue("Ada", "First.")
        reader.enqueue("Ada", "Second.")
        reader.enqueue("Ada", "Third.")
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
                playing = reader.playback_future
                self.assertTrue(reader.toggle_pause())
                try:
                    self.assertTrue(token.is_paused())
                    self.assertIs(reader.current_chunk, chunk)
                    reader._set_generation(3)
                    self.assertTrue(reader.is_playback_current(chunk))
                finally:
                    self.assertFalse(reader.toggle_pause())
                self.assertFalse(token.is_paused())
                self.assertIs(reader.playback_future, playing)

        reader = self.create_reader(
            prepare_chunk=prepare, play_prepared=play, interrupt_speech=interrupt
        )
        reader.enqueue("Ada", "First.")
        reader.enqueue("Ada", "Second.")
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
        reader.enqueue("Ada", "First.")
        reader.enqueue("Ada", "Second.")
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

    def test_cancelled_buffered_preparation_releases_capacity_for_next_line(self):
        def prepare(chunk):
            if chunk.text == "Old.":
                reader.toggle_pause()
            return chunk.text

        reader = self.create_reader(max_speech_jobs=1, prepare_chunk=prepare)
        reader.enqueue("Ada", "Old.")
        self.speech.run_next()
        old = next(iter(reader.accepted_chunks.values()))
        reader.cancelled_chunk_ids.add(old.playback_id)
        reader.enqueue("Ada", "Fresh.")
        reader.toggle_pause()
        self.drain()

        self.assertEqual(self.played, ["Fresh."])
        self.assertFalse(reader.speech_futures)

    def test_skip_stops_only_the_current_line_when_the_backend_cannot_interrupt(self):
        interrupt = Mock(return_value=False)

        def play(chunk, audio):
            if chunk.text == "First.":
                self.assertTrue(reader.skip_current())
            if reader.wait_until_playable(chunk):
                self.played.append(audio)

        reader = self.create_reader(play_prepared=play, interrupt_speech=interrupt)
        reader.enqueue("Ada", "First.")
        reader.enqueue("Ada", "Second.")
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
        reader.enqueue("Ada", "First.")
        reader.enqueue("Ada", "Second.")
        pending = self.speech.jobs[1][0]

        self.speech.run_next()
        self.assertTrue(pending.cancelled())
        reader._schedule([SpeechChunk(reader.active_generation, "Ada", "Late suffix.")])
        self.drain()
        self.assertEqual(self.played, [])
        interrupt.assert_called_once_with()

        reader.enqueue("Ada", "Fresh.")
        self.drain()
        reader.report_error.assert_not_called()
        self.assertEqual(prepared, ["First.", "Fresh."])
        self.assertEqual(self.played, ["Fresh."])

    def test_clear_releases_buffered_preparation_capacity(self):
        reader = self.create_reader()
        reader.enqueue("Ada", "First.")
        reader.enqueue("Ada", "Second.")
        self.speech.run_next()
        self.speech.run_next()

        reader.clear_queue()
        reader.enqueue("Ada", "Fresh.")
        self.drain()

        self.assertEqual(self.played, ["Fresh."])
        self.assertFalse(reader.speech_futures)
        self.assertFalse(reader.prepared_results)

    def test_cancelled_playback_identity_cannot_be_resurrected_after_callback(self):
        reader = self.create_reader()
        chunk = SpeechChunk(1, "Ada", "Cancelled.")
        reader._set_generation(1)
        reader._schedule([chunk])
        self.speech.run_next()
        reader.clear_queue()
        self.drain()
        reader._set_generation(2)
        reader._schedule([chunk])
        self.drain()

        self.assertEqual(self.played, [])
        self.assertIn(chunk.playback_id, reader.cancelled_chunk_ids)

    def test_late_completed_playback_callback_cannot_replay_current_generation(self):
        reader = self.create_reader()
        reader.enqueue("Ada", "Once.")
        self.drain()
        chunk = next(iter(reader.accepted_chunks.values()))

        reader._play_if_current(chunk, "late prepared audio")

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
        reader.enqueue("Ada", "Rejected.")
        reader.enqueue("Ada", "Fresh.")
        self.drain()

        self.assertEqual(self.played, ["Fresh."])
        self.assertEqual(rejected.call_args.args[0].text, "Rejected.")
        self.assertFalse(reader.speech_futures)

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
        reader.enqueue("Ada", "Rejected.")
        reader.enqueue("Ada", "Fresh.")
        self.drain()

        self.assertEqual(self.played, ["Fresh."])
        self.assertEqual(rejected.call_args.args[0].text, "Rejected.")
        self.assertFalse(reader.speech_futures)

    def test_new_enqueue_during_acceptance_rejects_unaccepted_old_candidate(self):
        reader = None
        rejected = Mock()

        def accept(chunk):
            if chunk.text == "Old.":
                reader.enqueue("Ada", "Fresh.")
            return chunk

        reader = self.create_reader(accept_chunk=accept, reject_chunk=rejected)
        reader.enqueue("Ada", "Old.")
        self.drain()

        self.assertEqual(self.played, ["Fresh."])
        self.assertEqual(rejected.call_args.args[0].text, "Old.")

    def test_seal_during_acceptance_does_not_leave_ghost_accepted_head(self):
        reader = None

        def accept(chunk):
            if chunk.text == "Old.":
                reader.seal_generation(chunk.generation)
            return chunk

        reader = self.create_reader(accept_chunk=accept)
        reader.enqueue("Ada", "Old.")
        reader.enqueue("Ada", "Fresh.")
        self.drain()

        self.assertEqual(self.played, ["Fresh."])
        self.assertFalse(reader.speech_futures)

    def test_sealing_deferred_suffix_cannot_strand_next_accepted_line(self):
        reader = self.create_reader(max_speech_jobs=1)

        def play(chunk, _prepared):
            self.played.append(chunk.text)
            if chunk.text == "First.":
                reader.seal_generation(chunk.generation)

        reader.play_prepared = play
        reader._set_generation(1)
        reader._schedule([SpeechChunk(1, "Ada", "First.", ordinal=1)])
        suffix = SpeechChunk(1, "Ada", "OCR suffix.", ordinal=2)
        reader._schedule([suffix])
        reader.enqueue("Ada", "Next.")
        self.drain()

        self.assertEqual(self.played, ["First.", "Next."])
        self.assertIn(suffix.playback_id, reader.completed_playback_ids)
        self.assertFalse(reader.speech_futures)

    def test_sealing_paused_suffix_cannot_strand_next_accepted_line(self):
        reader = self.create_reader()
        reader.toggle_pause()
        reader._set_generation(1)
        suffix = SpeechChunk(1, "Ada", "OCR suffix.", ordinal=2)
        reader._schedule([suffix])
        reader.enqueue("Ada", "Next.")

        reader.seal_generation(1)
        reader.toggle_pause()
        self.drain()

        self.assertEqual(self.played, ["Next."])
        self.assertIn(suffix.playback_id, reader.completed_playback_ids)

    def test_all_accepted_lines_survive_capacity_pressure_in_order(self):
        reader = self.create_reader(max_speech_jobs=2)
        for text in ("First.", "Second.", "Third.", "Fourth."):
            reader.enqueue("Ada", text)
        self.drain()

        self.assertEqual(self.played, ["First.", "Second.", "Third.", "Fourth."])
        self.assertFalse(reader.deferred_chunks)
        self.assertFalse(reader.speech_futures)


if __name__ == "__main__":
    unittest.main()
