import unittest
from dataclasses import replace
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from tests.reading.test_live import QueuedExecutor
from vntts.audio.control import pcm_admission_context
from vntts.audio.output import resolve_audio_output
from vntts.reading.frames import FrameContext, FrameSnapshot
from vntts.reading.live import LiveDialogReader
from vntts.reading.live_ocr.contracts import RecognizedDialog
from vntts.reading.live_ocr.dialogue import LiveDialogue
from vntts.reading.live_ocr.recognition import recognize_current_frame
from vntts.reading.tracking import IncrementalDialogTracker

OLD = "turer places the manu on the desk."
FULL = "The lecturer places the manuscript on the desk."


class LiveUnheardReplacementTest(unittest.TestCase):
    def candidate(self, *, qualify=True, replay=False):
        speech, playback = QueuedExecutor(), QueuedExecutor()
        writes = []
        reader = LiveDialogReader(
            capture_executor=QueuedExecutor(),
            ocr_executor=QueuedExecutor(),
            speech_executor=speech,
            playback_executor=playback,
            capture_frame=lambda: "frame",
            recognize_frame=lambda _: RecognizedDialog("Narrator", FULL, "line"),
            prepare_chunk=lambda chunk: chunk.text,
            play_prepared=Mock(),
            interrupt_speech=Mock(return_value=True),
            report_error=Mock(),
            first_pcm_on_prepare=False,
        )

        def play(chunk, _prepared):
            output = resolve_audio_output(
                SimpleNamespace(
                    play=lambda *_args, **_kwargs: writes.append(chunk.text),
                    wait=lambda: None,
                )
            )
            output.play(np.ones(4), 24000, latency="low")

        reader.play_prepared = play
        tracker = IncrementalDialogTracker(stability_frames=1)
        tracker.observe("Narrator", OLD)
        chunks = tracker.observe("Narrator", OLD)
        self.assertEqual(len(chunks), 1)
        if replay:
            chunks = [replace(chunks[0], explicit_replay=True)]
        reader.requests.schedule_tracked(tracker, chunks)
        chunk = speech.jobs[0][2][0]
        if qualify:
            self.assertEqual(
                reader.speech.corrections.allow_replacement(chunk), not replay
            )
        reader.frames.latest = FrameSnapshot(
            "frame", fingerprint="frame", visible=True, version=1
        )
        authority = recognize_current_frame(
            reader, FrameContext.capture_locked(reader), "legacy"
        )
        self.assertIsNotNone(authority)
        return reader, tracker, chunk, authority, speech, playback, writes

    def correct(self, reader, tracker, authority):
        return LiveDialogue(reader, tracker)._track("Narrator", FULL, authority, None)

    def test_replacement_cancels_unprepared_old_job_and_plays_canonical_once(self):
        reader, tracker, old, authority, speech, playback, writes = self.candidate()
        replacement = self.correct(reader, tracker, authority)
        self.assertEqual(replacement[0].line_id, "line")
        reader.requests.schedule_tracked(tracker, replacement)
        self.assertTrue(speech.jobs[0][0].cancelled())
        speech.run_next()
        speech.run_next()
        playback.run_next()
        reader.speech.workers.play(old, OLD)
        self.assertEqual(writes, [FULL])
        self.assertEqual(self.correct(reader, tracker, authority), [])
        self.assertEqual(tracker.observe_canonical("Narrator", FULL, "line"), [])
        self.assertEqual(reader.active_generation, tracker.generation)
        reader.report_error.assert_not_called()

    def test_pcm_and_replacement_compete_under_one_lock(self):
        for pcm_wins in (False, True):
            with self.subTest(pcm_wins=pcm_wins):
                reader, tracker, old, authority, *_ = self.candidate()
                reader.playback.current = reader.playback.last_dispatched = old
                entered = Event()
                outcomes = []

                def contender():
                    entered.set()
                    outcomes.append(
                        self.correct(reader, tracker, authority)
                        if pcm_wins
                        else reader.speech.corrections.claim_first_pcm(old)
                    )

                with reader.state_lock:
                    thread = Thread(target=contender)
                    thread.start()
                    self.assertTrue(entered.wait(1))
                    if pcm_wins:
                        self.assertTrue(reader.speech.corrections.claim_first_pcm(old))
                    else:
                        self.assertIsNotNone(self.correct(reader, tracker, authority))
                thread.join(1)
                self.assertFalse(thread.is_alive())
                if pcm_wins:
                    self.assertEqual(outcomes, [[]])
                    self.assertTrue(reader.playback.wait_until_playable(old))
                    self.assertIs(reader.playback.last_dispatched, old)
                    self.assertEqual(reader.playback.last_dispatched.text, OLD)
                    self.assertEqual(reader.current_canonical_chunk().text, FULL)
                    self.assertEqual(reader.current_canonical_chunk().line_id, "line")
                    self.assertIs(reader.speech.accepted[old.playback_id], old)
                else:
                    self.assertEqual(outcomes, [False])
                    self.assertFalse(reader.playback.wait_until_playable(old))
                    self.assertEqual(tracker.committed_text, FULL)

    def test_delayed_old_playback_cannot_send_pcm_or_clear_new_generation(self):
        reader, tracker, old, authority, speech, playback, writes = self.candidate()
        entered, release = Event(), Event()
        original_play = reader.play_prepared

        def delayed_play(chunk, prepared):
            if chunk is old:
                entered.set()
                if not release.wait(1):
                    raise AssertionError("Test did not release old playback")
            return original_play(chunk, prepared)

        reader.play_prepared = delayed_play
        thread = Thread(target=reader.speech.workers.play, args=(old, OLD))
        thread.start()
        self.assertTrue(entered.wait(1))
        try:
            replacement = self.correct(reader, tracker, authority)
            self.assertIsNotNone(replacement)
            reader.requests.schedule_tracked(tracker, replacement)
            self.assertFalse(reader.repeat_last())
            new_generation = reader.active_generation
        finally:
            release.set()
            thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(writes, [])
        self.assertEqual(reader.active_generation, new_generation)
        speech.run_next()
        speech.run_next()
        playback.run_next()
        self.assertEqual(writes, [FULL])
        reader.report_error.assert_not_called()

    def test_late_pcm_from_previous_line_does_not_close_the_current_window(self):
        reader, tracker, older, authority, speech, *_ = self.candidate()
        tracker.expect_new_dialog()
        chunks = tracker.observe("Narrator", FULL)
        reader.requests.schedule_tracked(tracker, chunks)
        current = speech.jobs[-1][2][0]
        self.assertNotEqual(older.generation, current.generation)
        self.assertTrue(reader.speech.corrections.allow_replacement(current))
        reader.playback.current = older
        self.assertTrue(reader.speech.corrections.claim_first_pcm(older))

        replacement = self.correct(reader, tracker, authority)

        self.assertEqual([chunk.line_id for chunk in replacement], ["line"])
        self.assertFalse(reader.playback.is_allowed(current))
        self.assertTrue(reader.playback.is_allowed(older))

    def test_failed_attempt_without_pcm_can_still_be_retried(self):
        reader, _, old, _, speech, playback, writes = self.candidate()
        play = reader.play_prepared
        reader.play_prepared = Mock(return_value=False)
        speech.run_next().result()
        playback.run_next().result()
        reader.play_prepared = play
        self.assertTrue(reader.repeat_last())
        replay = speech.jobs[0][2][0]
        self.assertTrue(replay.explicit_replay)
        self.assertEqual(replay.text, old.text)
        speech.run_next().result()
        playback.run_next().result()
        self.assertEqual(writes, [OLD])

    def test_correction_after_no_pcm_completion_revokes_in_flight_repeat(self):
        for completed in (False, True):
            with self.subTest(completed=completed):
                reader, tracker, old, authority, speech, playback, writes = (
                    self.candidate()
                )
                play = reader.play_prepared
                reader.play_prepared = Mock(return_value=completed)
                speech.run_next().result()
                playback.run_next().result()
                self.assertIn(old.attempt, reader.speech.completed)
                replacement = []

                def accept(replay):
                    self.assertTrue(replay.explicit_replay)
                    replacement.extend(self.correct(reader, tracker, authority))
                    return replay

                reader.accept_chunk = accept
                self.assertFalse(reader.repeat_last())
                self.assertFalse(reader.repeat_last())
                self.assertIsNone(reader.playback.last_completed)
                self.assertNotIn(old.playback_id, reader.speech.accepted)
                reader.accept_chunk = lambda chunk: chunk
                reader.play_prepared = play
                reader.requests.schedule_tracked(tracker, replacement)
                speech.run_next().result()
                playback.run_next().result()
                self.assertEqual(writes, [FULL])
                reader.report_error.assert_not_called()

    def test_announcement_claim_closes_replacement_window_for_dialogue(self):
        reader, tracker, old, authority, *_ = self.candidate()
        results = []

        def play(chunk, prepared):
            gate = pcm_admission_context.get()
            self.assertIsNotNone(gate)
            gate.admit()  # Speaker announcement sends the first PCM.
            results.append(self.correct(reader, tracker, authority))
            gate.admit()  # Dialogue shares that authority.

        reader.play_prepared = play
        reader.speech.workers.play(old, OLD)
        self.assertEqual(results, [[]])
        self.assertIsNone(pcm_admission_context.get())
        self.assertFalse(reader.speech.corrections.allow_replacement(old))
        self.assertIs(reader.playback.last_dispatched, old)
        self.assertEqual(reader.current_canonical_chunk().line_id, "line")

    def block_replacement(self, reader, old, barrier):
        if barrier == "suppressed":
            reader.suppressed_generation = old.generation
        elif barrier == "run":
            reader.run_id = "other-run"
        elif barrier == "owner":
            reader.stable_frame_owner = lambda: "other"
        elif barrier == "focus":
            reader.capture.focus_probe = lambda: False
        elif barrier == "pause":
            reader.toggle_pause()
        elif barrier == "emergency":
            reader.request_emergency_stop()
        elif barrier == "stop":
            reader.stop_event.set()
        elif barrier == "sealed":
            self.assertTrue(reader.speech.seal(old.generation))
        elif barrier == "epoch":
            reader.frames.invalidate_locked()
        elif barrier == "frame":
            reader.frames.latest = replace(
                reader.frames.latest, frame="other", fingerprint="other"
            )

    def test_same_words_do_not_authorize_replacing_another_occurrence(self):
        for qualify in (False, True):
            for case in ("speaker", "transition", "accepted", "cursor"):
                with self.subTest(case=case, qualify=qualify):
                    reader, tracker, old, authority, speech, *_ = self.candidate(
                        qualify=qualify
                    )
                    character = "Ada" if case == "speaker" else "Narrator"
                    if case == "transition":
                        tracker.expect_new_dialog()
                    if case == "accepted":
                        tracker.accepted_line_ids.add("line")
                    line_id = "cursor" if case == "cursor" else None
                    authority = replace(
                        authority, dialog=replace(authority.dialog, character=character)
                    )
                    chunks = LiveDialogue(reader, tracker)._track(
                        character, FULL, authority, line_id
                    )
                    self.assertFalse(speech.jobs[0][0].cancelled())
                    self.assertTrue(reader.playback.wait_until_playable(old))
                    if case == "accepted":
                        self.assertIsNone(chunks)
                        self.assertEqual(tracker.committed_text, OLD)
                    else:
                        self.assertEqual(
                            [chunk.line_id for chunk in chunks], [line_id or "line"]
                        )

    def test_explicit_replay_is_never_an_unheard_correction_candidate(self):
        reader, tracker, old, authority, speech, *_ = self.candidate(replay=True)
        self.assertEqual(self.correct(reader, tracker, authority), [])
        self.assertFalse(speech.jobs[0][0].cancelled())
        self.assertTrue(reader.playback.wait_until_playable(old))
        self.assertIsNone(reader.current_canonical_chunk())

    def test_stop_pause_and_stale_owners_cannot_replace_speech(self):
        for barrier in (
            "stop",
            "pause",
            "emergency",
            "suppressed",
            "sealed",
            "run",
            "epoch",
            "frame",
            "owner",
            "focus",
        ):
            with self.subTest(barrier=barrier):
                reader, tracker, old, authority, *_ = self.candidate()
                self.block_replacement(reader, old, barrier)
                result = self.correct(reader, tracker, authority)
                self.assertIsNone(result)
                self.assertEqual(tracker.committed_text, OLD)


if __name__ == "__main__":
    unittest.main()
