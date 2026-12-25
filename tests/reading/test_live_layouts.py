import unittest
from dataclasses import replace
from threading import Event, Thread
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from tests.reading.test_live import FakeClock, ManualTimerScheduler, QueuedExecutor
from vntts.controller import AppController
from vntts.games.reverse1999.anecdote_actions import AnecdoteScript
from vntts.ocr.regions import DialogRegion
from vntts.ocr.screen_text import ScreenTextDetection, TextLine
from vntts.reading.advance.request import AutoAdvanceAttempt
from vntts.reading.documents import ReadingDocument
from vntts.reading.frames import FrameSnapshot
from vntts.reading.live import LiveDialogReader
from vntts.reading.live_ocr.contracts import RecognizedDialog
from vntts.reading.tracking import IncrementalDialogTracker
from vntts.settings import AppSettings


class LiveLayoutsTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.speech = QueuedExecutor()
        self.playback = QueuedExecutor()
        self.errors = []
        self.played = []
        self.recognized = []
        self.tracker_factory = Mock(side_effect=IncrementalDialogTracker)
        self.reader = LiveDialogReader(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=self.speech,
            playback_executor=self.playback,
            capture_frame=Mock(),
            recognize_frame=self.recognize,
            ocr_purpose=lambda: None,
            prepare_chunk=lambda chunk: chunk.text,
            play_prepared=lambda chunk, _prepared: self.played.append(chunk.text),
            report_error=self.errors.append,
            frame_equivalent=lambda _before, _after: True,
            tracker_factory=self.tracker_factory,
            tracker_options={
                "clock": self.clock,
                "stability_frames": 2,
                "idle_flush_seconds": 0.1,
                "min_chunk_characters": 1,
            },
        )
        self.worker = Thread(
            target=self.reader._run_ocr, args=(self.reader.stop_event,)
        )
        self.worker.start()
        self.addCleanup(self.stop)

    def stop(self):
        self.reader.stop_event.set()
        with self.reader.pause_condition:
            self.reader.pause_condition.notify_all()
        self.worker.join(timeout=2)
        self.assertFalse(self.worker.is_alive())

    def recognize(self, frame):
        self.recognized.append(frame)
        return "Narrator", frame.text

    def push(
        self,
        text,
        *,
        kind="dialogue",
        layout_id=None,
        allowed=None,
        complete=False,
        silent_id=None,
    ):
        frame = SimpleNamespace(
            text=text,
            layout_id=kind if layout_id is None else layout_id,
            layout_kind=kind,
            silent_event_id=silent_id,
            navigation_allowed=kind == "dialogue" if allowed is None else allowed,
            continue_point=(0.52, 0.68) if kind == "anecdote" and complete else None,
        )
        self.clock.advance(0.2)
        with self.reader.pause_condition:
            version = self.reader.frames.publish_locked(
                frame,
                fingerprint=text,
                visible=True,
                complete=complete,
                captured_at=monotonic(),
            ).version
            self.reader.pause_condition.notify_all()
            self.assertTrue(
                self.reader.pause_condition.wait_for(
                    lambda: self.reader.frames.processed_version >= version, timeout=2
                ),
                self.errors,
            )
        self.assertEqual(self.errors, [])
        return frame

    def stable(self, text, **options):
        self.push(text, **options)
        self.push(text, **options)

    def test_anecdote_waits_for_playback_then_dispatches_once_across_manual_step(self):
        self.check_manual_step(speak_hints=False)

    def test_spoken_choice_does_not_dispatch_or_delay_the_next_entry(self):
        self.check_manual_step(speak_hints=True)

    def check_manual_step(self, *, speak_hints):
        controller = AppController(AppSettings(speak_anecdote_hints=speak_hints))
        controller.live_reader = self.reader
        controller.anecdotes.script = AnecdoteScript(
            {"source:First.": "Select a route."}
        )
        controller.status_handler = Mock()
        controller._speak_with_live_backend = Mock()
        self.reader.advance.state_changed = controller._auto_advance_state_changed
        self.reader.recognize_frame = lambda frame: RecognizedDialog(
            "Narrator", frame.text, "source:" + frame.text
        )
        self.push("First.", kind="anecdote", allowed=True, complete=True)
        self.reader.advance.callback = Mock(
            return_value=AutoAdvanceAttempt(True, "dispatched", retry=Mock())
        )
        scheduler = ManualTimerScheduler()
        with patch(
            "vntts.reading.advance.coordinator.Timer", side_effect=scheduler.create
        ):
            self.reader.advance.dispatch(self.reader.active_generation)
            self.reader.advance.callback.assert_not_called()
            self.speech.run_next()
            self.playback.run_next()
            self.reader.advance.dispatch(self.reader.active_generation)
            self.reader.advance.callback.assert_called_once_with()
            self.assertIsNone(self.reader.advance.retry)
            self.push("Select a route", kind="pending", allowed=False)
            self.assertIn(
                "Select a route.",
                self.reader.runtime_control_snapshot()["reading_notice"],
            )
            if speak_hints:
                self.playback.run_next().result()
                controller._speak_with_live_backend.assert_called_once()
                self.assertEqual(
                    controller._speak_with_live_backend.call_args.args[:2],
                    ("Narrator", "Select a route."),
                )
            else:
                self.assertFalse(self.playback.jobs)
                controller._speak_with_live_backend.assert_not_called()
            self.push("First.", kind="anecdote", allowed=True, complete=True)
            self.reader.advance.dispatch(self.reader.active_generation)
            self.reader.advance.callback.assert_called_once_with()
            self.push("Chosen route.", kind="anecdote", allowed=True, complete=True)
            self.assertFalse(self.reader.runtime_control_snapshot()["reading_notice"])
            self.speech.run_next()
            self.playback.run_next()
            self.reader.advance.dispatch(self.reader.active_generation)
        self.assertEqual(self.played, ["First.", "Chosen route."])
        self.assertEqual(self.reader.advance.callback.call_count, 2)

    def test_scripted_silent_reply_advances_once_without_speech(self):
        self.reader.recognize_frame = lambda frame: RecognizedDialog(
            "Narrator", frame.text, "source:" + frame.text
        )
        self.reader.advance.callback = Mock(
            return_value=AutoAdvanceAttempt(True, "dispatched")
        )
        with patch(
            "vntts.reading.advance.coordinator.Timer",
            side_effect=ManualTimerScheduler().create,
        ):
            self.push("First.", kind="anecdote", allowed=True, complete=True)
            self.speech.run_next().result()
            self.playback.run_next().result()
            self.reader.advance.dispatch(self.reader.active_generation)
            for _ in range(2):
                self.push(
                    '"...!"',
                    kind="anecdote",
                    allowed=True,
                    complete=True,
                    silent_id="pause",
                )
                self.reader.advance.dispatch(self.reader.active_generation)
            self.assertEqual(self.reader.advance.callback.call_count, 2)
            self.assertFalse(self.speech.jobs)
            self.push("Next.", kind="anecdote", allowed=True, complete=True)
            self.speech.run_next().result()
            self.playback.run_next().result()
        self.assertEqual(self.played, ["First.", "Next."])

    def test_layout_initialization_failure_releases_capture_for_the_next_frame(self):
        self.push("First.")
        failure = RuntimeError("layout tracker failed")
        self.tracker_factory.side_effect = [failure, IncrementalDialogTracker()]
        self.reader.report_error = Mock()

        self.push("Missed.", kind="caption")
        self.reader.report_error.assert_called_once_with(failure)
        self.assertFalse(self.reader.frames.pending)

        frame = self.push("Recovered.", kind="caption")
        self.assertEqual(self.recognized, [frame])
        self.assertIs(self.reader.frames.routed.frame, frame)

    def test_explicit_silent_event_reroutes_identical_ocr_in_the_same_layout(self):
        text = "The same visible words."
        before, after = "Before the pause.", "After the pause."
        dialog_observed = Mock(side_effect=[("Narrator", before), ("Narrator", after)])
        self.reader.dialog_observed = dialog_observed
        line_ids = {before: "before-pause", after: "after-pause"}
        self.reader.line_id_resolver = lambda _character, text: line_ids.get(text)

        self.push(text, kind="anecdote")
        self.push("...", kind="anecdote", silent_id="pause")
        dialog_observed.assert_called_once_with("Narrator", text)

        self.push(text, kind="anecdote")
        self.assertEqual(
            dialog_observed.call_args_list,
            [call("Narrator", text), call("Narrator", text)],
        )
        self.assertEqual(
            [chunk.text for chunk in self.reader.speech.accepted.values()],
            [before, after],
        )

    def test_expired_timer_rearms_after_a_transient_silent_reply(self):
        reader = self.reader
        reader.advance.require_visible = True
        reader.advance.callback = Mock(return_value=True)
        reader.recognize_frame = lambda frame: RecognizedDialog(
            "Narrator", frame.text, "source:" + frame.text
        )
        timers = ManualTimerScheduler()
        self.enterContext(
            patch("vntts.reading.advance.coordinator.Timer", side_effect=timers.create)
        )
        original = self.push("First.", kind="anecdote", allowed=True, complete=True)
        self.speech.run_next().result()
        self.playback.run_next().result()

        # Capture can publish and replace a different reply before OCR consumes it.
        transient = SimpleNamespace(**vars(original))
        transient.text = "..."
        transient.silent_event_id = "pause"
        with reader.pause_condition:
            reader.capture.publish(transient, monotonic(), stop_event=reader.stop_event)
            expired = timers.fire_next("request")
            self.assertIsNone(reader.advance.frame_request)
            reader.capture.publish(original, monotonic(), stop_event=reader.stop_event)
        self.push(original.text, kind="anecdote", allowed=True, complete=True)

        (replacement,) = timers.pending("request")
        expired.function(*expired.args)
        self.assertIs(reader.advance.timer, replacement)
        self.assertTrue(replacement.fire())
        reader.advance.callback.assert_not_called()
        self.push(original.text, kind="anecdote", allowed=True, complete=True)
        reader.advance.callback.assert_called_once_with()
        self.assertEqual(self.played, [original.text])

    def start_refused_click(self, timers):
        self.reader.advance.require_visible = True
        self.reader.recognize_frame = lambda frame: RecognizedDialog(
            "Narrator", frame.text, "source:" + frame.text
        )
        self.reader.advance.callback = Mock(
            return_value=AutoAdvanceAttempt(
                False, "click-window-list-unavailable", retryable_before_dispatch=True
            )
        )
        self.push("First.", kind="anecdote", allowed=True, complete=True)
        self.speech.run_next().result()
        self.playback.run_next().result()
        timers.fire_next("request")
        self.push("First.", kind="anecdote", allowed=True, complete=True)
        self.reader.advance.callback.assert_called_once_with()

    def test_transient_pre_click_refusal_waits_for_fresh_ocr(self):
        timers = ManualTimerScheduler()
        with patch(
            "vntts.reading.advance.coordinator.Timer", side_effect=timers.create
        ):
            self.start_refused_click(timers)
            self.reader.advance.callback.return_value = AutoAdvanceAttempt(
                True, "dispatched"
            )
            timers.fire_next("request")
            self.reader.advance.callback.assert_called_once_with()
            self.push("First.", kind="anecdote", allowed=True, complete=True)
            self.assertEqual(self.reader.advance.callback.call_count, 2)
            self.assertEqual(self.reader.advance.pending.attempt, 1)
            self.assertIsNone(self.reader.advance.retry)

    def test_persistent_pre_click_refusal_blocks_after_recheck(self):
        timers = ManualTimerScheduler()
        with patch(
            "vntts.reading.advance.coordinator.Timer", side_effect=timers.create
        ):
            self.start_refused_click(timers)
            timers.fire_next("request")
            self.push("First.", kind="anecdote", allowed=True, complete=True)
            self.assertEqual(self.reader.advance.callback.call_count, 2)
            self.assertEqual(
                self.reader.advance.failed_generation,
                self.reader.active_generation,
            )
            self.assertFalse(timers.pending("request"))

    def test_recheck_does_not_click_a_choice_or_an_unheard_successor(self):
        timers = ManualTimerScheduler()
        with patch(
            "vntts.reading.advance.coordinator.Timer", side_effect=timers.create
        ):
            self.start_refused_click(timers)
            timers.fire_next("request")
            self.push("Pick one.", kind="pending", allowed=False)
            self.push("Next.", kind="anecdote", allowed=True, complete=True)
            self.reader.advance.callback.assert_called_once_with()

    def test_anecdote_without_a_text_target_or_successful_audio_cannot_advance(self):
        self.reader.recognize_frame = lambda frame: RecognizedDialog(
            "Narrator", frame.text, "line"
        )
        self.reader.play_prepared = lambda *_: False
        self.push("First.", kind="anecdote", allowed=True)
        self.assertFalse(self.reader.layout_navigation_allowed())
        self.speech.run_next()
        self.playback.run_next()
        self.push("First.", kind="anecdote", allowed=True, complete=True)
        self.assertTrue(self.reader.layout_navigation_allowed())
        self.reader.advance.callback = Mock()
        self.reader.advance.dispatch(self.reader.active_generation)
        self.reader.advance.callback.assert_not_called()

    def test_unindexed_anecdote_preserves_all_sentences_and_remarks(self):
        prefix = "A complete sentence."
        text = f"{prefix} *laughs* Another sentence?"
        self.push(prefix, kind="anecdote", allowed=False)
        self.push(text, kind="anecdote", allowed=False)
        self.assertFalse(self.speech.jobs)
        self.push(text, kind="anecdote", allowed=False)
        self.speech.run_next().result()
        self.playback.run_next().result()
        self.assertEqual(self.played, [text])
        self.assertTrue(self.reader.last_completed_chunk.anecdote)
        self.assertFalse(self.speech.jobs)

    def test_one_shot_read_passes_anecdote_context(self):
        self.assertTrue(
            self.reader.enqueue("Narrator", "Read once.", one_shot=True, anecdote=True)
        )
        self.speech.run_next().result()
        self.playback.run_next().result()
        chunk = self.reader.last_completed_chunk
        self.assertTrue(chunk.one_shot and chunk.anecdote)

    def test_completed_entry_survives_repeat_and_temporary_caption(self):
        controller = AppController(AppSettings())
        controller.live_reader = self.reader
        letter = ReadingDocument("letter", "Letter", "Dear Ada.")
        controller.anecdotes.script = AnecdoteScript(
            ellipsis_after={"line": ("pause", "...")},
            documents_after={"line": (letter,)},
        )
        self.reader.recognize_frame = lambda frame: RecognizedDialog(
            "Narrator",
            frame.text,
            "line" if frame.layout_id == "anecdote" else "caption",
        )
        dots = ScreenTextDetection(
            (TextLine(DialogRegion(0.35, 0.6, 0.02, 0.01), "...", 100),),
            anecdote="ellipsis",
        )

        def verify_entry():
            self.assertEqual(controller.anecdotes.silent_reply(dots), "pause")
            self.assertEqual(controller.anecdotes.pending_documents(), (letter,))

        text = "He waits."
        self.push(text, kind="anecdote", allowed=True, complete=True)
        self.speech.run_next().result()
        self.playback.run_next().result()
        verify_entry()
        original = self.reader.active_generation
        self.assertTrue(self.reader.repeat_last())
        self.speech.run_next().result()
        self.playback.run_next().result()
        self.assertTrue(self.reader.last_completed_chunk.explicit_replay)
        verify_entry()
        self.push("Temporary caption", kind="caption")
        self.speech.run_next().result()
        self.playback.run_next().result()
        self.assertIsNone(controller.anecdotes.silent_reply(dots))
        self.push(text, kind="anecdote", allowed=True, complete=True)
        self.assertGreater(self.reader.active_generation, original)
        verify_entry()
        self.assertEqual(self.played, [text, text, "Temporary caption"])
        self.reader.clear_queue()
        self.assertIsNone(controller.anecdotes.silent_reply(dots))
        self.assertEqual(controller.anecdotes.pending_documents(), ())

    def start_split_anecdote(self):
        self.reader.advance.require_visible = True
        self.reader.advance.callback = Mock(return_value=True)
        timers = ManualTimerScheduler()
        self.enterContext(
            patch("vntts.reading.advance.coordinator.Timer", side_effect=timers.create)
        )
        text = "The first sentence. The second sentence."
        self.push(text, kind="anecdote", allowed=True, complete=True)
        # Exercise the advance gate independently of whole-entry admission.
        self.reader.reading_session.tracker.preserve_full_dialogue = False
        self.push(text, kind="anecdote", allowed=True, complete=True)
        self.assertEqual(
            [chunk.text for chunk in self.reader.speech.accepted.values()],
            ["The first sentence.", "The second sentence."],
        )
        return text, timers

    def assert_split_anecdote_does_not_advance(self, text, timers):
        self.assertFalse(timers.pending("request"))
        self.reader.advance.request(self.reader.active_generation)
        self.push(text, kind="anecdote", allowed=True, complete=True)
        self.reader.advance.callback.assert_not_called()

    def test_failed_first_sentence_blocks_advance_after_later_success(self):
        text, timers = self.start_split_anecdote()
        self.reader.play_prepared = Mock(side_effect=[False, True])
        self.speech.run_next().result()
        self.speech.run_next().result()
        self.playback.run_next().result()
        self.playback.run_next().result()
        self.assert_split_anecdote_does_not_advance(text, timers)

        successor = "Somewhere else, a new entry begins!"
        self.stable(successor, kind="anecdote", allowed=True, complete=True)
        self.reader.play_prepared.side_effect = None
        self.reader.play_prepared.return_value = True
        self.speech.run_next().result()
        self.playback.run_next().result()
        self.push(successor, kind="anecdote", allowed=True, complete=True)
        timers.fire_next("request")
        self.push(successor, kind="anecdote", allowed=True, complete=True)
        self.reader.advance.callback.assert_called_once_with()

    def test_failed_last_sentence_blocks_advance_after_earlier_success(self):
        text, timers = self.start_split_anecdote()
        self.reader.play_prepared = Mock(side_effect=[True, False, True])
        self.speech.run_next().result()
        self.speech.run_next().result()
        self.playback.run_next().result()
        self.playback.run_next().result()
        self.assert_split_anecdote_does_not_advance(text, timers)
        self.assertTrue(self.reader.repeat_last())
        self.speech.run_next().result()
        self.playback.run_next().result()
        self.assert_split_anecdote_does_not_advance(text, timers)
        self.assertIsNone(
            self.reader.reading_session.completed_anecdote(
                self.reader.active_generation
            )
        )

    def test_missing_prepared_sentence_blocks_advance_after_other_success(self):
        text, timers = self.start_split_anecdote()
        self.reader.prepare_chunk = Mock(side_effect=[None, "prepared"])
        self.speech.run_next().result()
        self.speech.run_next().result()
        self.playback.run_next().result()
        self.assert_split_anecdote_does_not_advance(text, timers)

    def test_restored_anecdote_counts_playback_queued_before_layout_change(self):
        text, timers = self.start_split_anecdote()
        original_generation = self.reader.active_generation
        self.speech.run_next().result()
        self.speech.run_next().result()
        self.playback.run_next().result()
        self.push("Temporary caption", kind="caption")
        self.push(text, kind="anecdote", allowed=True, complete=True)
        self.assertGreater(self.reader.active_generation, original_generation)
        self.assertFalse(timers.pending("request"))

        self.playback.run_next().result()
        timers.fire_next("request")
        self.push(text, kind="anecdote", allowed=True, complete=True)
        self.reader.advance.callback.assert_called_once_with()

    def test_output_resume_finishes_the_interrupted_anecdote_part(self):
        self.reader.advance.require_visible = True
        self.reader.advance.callback = Mock(return_value=True)
        timers = ManualTimerScheduler()
        self.enterContext(
            patch("vntts.reading.advance.coordinator.Timer", side_effect=timers.create)
        )
        text = "The complete anecdote entry."
        self.stable(text, kind="anecdote", allowed=True, complete=True)

        def interrupt(chunk, _prepared):
            self.assertTrue(self.reader.mark_output_interrupted(chunk))
            return False

        self.reader.play_prepared = interrupt
        self.speech.run_next().result()
        self.playback.run_next().result()
        self.assertFalse(timers.pending("request"))
        self.assertFalse(self.reader.toggle_pause())
        self.reader.play_prepared = Mock(return_value=True)
        self.speech.run_next().result()
        self.playback.run_next().result()
        # A device change invalidates the old frame. Confirm the same entry
        # is still visible before allowing the resumed speech to advance it.
        self.assertFalse(timers.pending("request"))
        self.push(text, kind="anecdote", allowed=True, complete=True)
        timers.fire_next("request")
        self.push(text, kind="anecdote", allowed=True, complete=True)
        self.reader.advance.callback.assert_called_once_with()

    def test_complete_unidentified_heading_can_advance_without_repeating(self):
        tracker = IncrementalDialogTracker(
            clock=self.clock, stability_frames=2, idle_flush_seconds=0.1
        )
        self.assertTrue(tracker.observe_complete("Narrator", "At the station"))
        self.clock.advance(0.2)
        self.assertFalse(tracker.observe_complete("Narrator", "At the station"))
        self.assertTrue(tracker.is_idle_complete())
        tracker.transition_expected = True
        self.assertFalse(tracker.observe_complete("Narrator", "At the station"))
        self.assertTrue(tracker.observe_complete("Narrator", "On the train"))

    def test_caption_is_read_when_dialogue_ocr_is_visual_only(self):
        self.stable("A temporary caption.", kind="caption")
        self.assertEqual(len(self.recognized), 2)
        self.assertEqual(
            [chunk.text for chunk in self.reader.speech.accepted.values()],
            ["A temporary caption."],
        )
        self.assertIsNone(self.reader.advance.ready_generation)
        self.assertFalse(self.reader.layout_navigation_allowed())

    def test_dialogue_caption_return_keeps_fifo_without_repeating_dialogue(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.stable("The lower dialogue.")
        first = next(iter(self.reader.speech.accepted.values()))
        self.stable("A temporary caption.", kind="caption")
        caption = list(self.reader.speech.accepted.values())[-1]
        self.stable("The lower dialogue.")
        self.assertEqual(
            [chunk.text for chunk in self.reader.speech.accepted.values()],
            ["The lower dialogue.", "A temporary caption."],
        )
        self.assertGreater(caption.generation, first.generation)
        self.assertGreater(self.reader.active_generation, caption.generation)
        self.assertIsNone(self.reader.advance.ready_generation)
        self.speech.run_next()
        self.speech.run_next()
        self.playback.run_next()
        self.playback.run_next()
        self.assertEqual(self.played, ["The lower dialogue.", "A temporary caption."])

    def test_caption_return_is_a_new_occurrence(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.stable("Repeated caption.", kind="caption")
        self.stable("The lower dialogue.")
        self.stable("Repeated caption.", kind="caption")
        chunks = list(self.reader.speech.accepted.values())
        self.assertEqual(
            [chunk.text for chunk in chunks],
            ["Repeated caption.", "The lower dialogue.", "Repeated caption."],
        )
        self.assertEqual(
            [chunk.generation for chunk in chunks],
            sorted({chunk.generation for chunk in chunks}),
        )

    def test_same_id_layouts_preserve_dialogue_and_repeat_returning_captions(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.reader.recognize_frame = lambda frame: RecognizedDialog(
            "Narrator", frame.text, "source:" + frame.text
        )
        dialogue = "The lower dialogue."
        caption = "A temporary caption."

        self.push(dialogue, layout_id="lower", complete=True)
        self.push(caption, layout_id="lower", kind="caption")
        self.assertFalse(self.reader.layout_navigation_allowed())
        self.push(dialogue, layout_id="lower", complete=True)
        self.assertTrue(self.reader.layout_navigation_allowed())
        self.push(caption, layout_id="lower", kind="caption")

        # Finishing playback frees a slot for the next queued utterance.
        while self.speech.jobs or self.playback.jobs:
            if self.speech.jobs:
                self.speech.run_next().result()
            if self.playback.jobs:
                self.playback.run_next().result()
        self.assertEqual(self.played, [dialogue, caption, caption])

    def test_returned_dialogue_rearms_unsent_key_after_fresh_completion(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.stable("The lower dialogue.", complete=True)
        self.speech.run_next()
        self.playback.run_next()
        self.stable("A temporary caption.", kind="caption")
        self.speech.run_next()
        self.playback.run_next()
        self.stable("The lower dialogue.")
        self.assertIsNone(self.reader.advance.ready_generation)
        self.push("The lower dialogue.", complete=True)
        self.assertEqual(
            self.reader.advance.ready_generation, self.reader.active_generation
        )
        scheduler = ManualTimerScheduler()
        self.reader.advance.callback = Mock()
        with patch(
            "vntts.reading.advance.coordinator.Timer", side_effect=scheduler.create
        ):
            self.reader.advance.dispatch(self.reader.active_generation)
        self.reader.advance.callback.assert_called_once_with()
        self.assertEqual(self.played, ["The lower dialogue.", "A temporary caption."])

    def test_returned_dialogue_never_repeats_an_already_dispatched_key(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.stable("The lower dialogue.", complete=True)
        self.speech.run_next()
        self.playback.run_next()
        self.push("The lower dialogue.", complete=True)
        self.reader.advance.callback = Mock()
        scheduler = ManualTimerScheduler()
        with patch(
            "vntts.reading.advance.coordinator.Timer", side_effect=scheduler.create
        ):
            self.reader.advance.dispatch(self.reader.active_generation)
            self.stable("A temporary caption.", kind="caption")
            self.speech.run_next()
            self.playback.run_next()
            self.stable("The lower dialogue.", complete=True)
            self.reader.advance.dispatch(self.reader.active_generation)
        self.reader.advance.callback.assert_called_once_with()
        self.assertIsNone(self.reader.advance.ready_generation)

    def test_clear_queue_blocks_restored_occurrence_but_not_new_dialogue(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.stable("The lower dialogue.", complete=True)
        self.reader.clear_queue()
        self.stable("A temporary caption.", kind="caption")
        self.stable("The lower dialogue.", complete=True)
        self.assertIsNone(self.reader.advance.ready_generation)
        self.stable("Birds gather beside the fountain.", complete=True)
        self.push("Birds gather beside the fountain.", complete=True)
        self.assertEqual(
            self.reader.advance.ready_generation, self.reader.active_generation
        )

    def test_late_audio_failure_blocks_restored_occurrence(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.stable("The lower dialogue.", complete=True)
        original = self.reader.active_generation
        self.stable("A temporary caption.", kind="caption")
        self.assertFalse(self.reader.advance.block_generation(original, "Audio failed"))
        self.stable("The lower dialogue.", complete=True)
        self.assertIsNone(self.reader.advance.ready_generation)

    def test_restored_completion_cue_must_belong_to_the_routed_frame(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.stable("The lower dialogue.", complete=True)
        self.stable("A temporary caption.", kind="caption")
        self.stable("The lower dialogue.")
        with self.reader.state_lock:
            self.reader.frames.latest = replace(
                self.reader.frames.latest,
                frame=SimpleNamespace(
                    layout_id="dialogue",
                    layout_kind="dialogue",
                    navigation_allowed=True,
                ),
                complete=True,
            )
        self.reader.advance.update_ready(
            self.reader.reading_session.tracker, self.reader.active_generation
        )
        self.assertIsNone(self.reader.advance.ready_generation)

    def switch_layout_after_sequence_dispatch(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.stable("The lower dialogue.", complete=True)
        self.speech.run_next()
        self.playback.run_next()
        self.push("The lower dialogue.", complete=True)
        states = []
        self.reader.advance.state_changed = lambda state, *_: states.append(state)
        self.reader.advance.callback = Mock(
            return_value=AutoAdvanceAttempt(
                True, "dispatched", requires_cursor_confirmation=True
            )
        )
        scheduler = ManualTimerScheduler()
        self.enterContext(
            patch(
                "vntts.reading.advance.coordinator.Timer", side_effect=scheduler.create
            )
        )
        origin = self.reader.active_generation
        self.reader.advance.dispatch(origin)
        self.push("A temporary caption.", kind="caption")
        self.assertNotEqual(self.reader.active_generation, origin)
        self.assertEqual(self.reader.advance.pending_generation, origin)
        self.assertEqual(states, ["dispatched"])
        return scheduler, states

    def test_layout_switch_cannot_confirm_a_sequence_dispatch(self):
        scheduler, states = self.switch_layout_after_sequence_dispatch()
        self.assertTrue(self.reader.advance.confirm_pending())
        self.assertFalse(self.reader.advance.confirm_pending())
        self.assertEqual(states, ["dispatched", "confirmed"])
        self.assertFalse(scheduler.pending("_confirmation_expired"))

    def test_sequence_confirmation_can_still_time_out_after_layout_switch(self):
        scheduler, states = self.switch_layout_after_sequence_dispatch()
        scheduler.fire_next("_confirmation_expired")
        deadline = monotonic() + self.reader.advance.terminal_timeout_seconds
        with patch(
            "vntts.reading.advance.coordinator.monotonic", return_value=deadline
        ):
            scheduler.fire_next("_confirmation_expired")
        self.assertIsNone(self.reader.advance.pending_generation)
        self.assertEqual(
            self.reader.advance.failed_generation, self.reader.active_generation
        )
        self.assertNotIn("confirmed", states)
        self.reader.advance.callback.assert_called_once_with()

    def test_unknown_key_failure_cannot_be_retried_through_layout_switch(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.stable("The lower dialogue.", complete=True)
        self.speech.run_next()
        self.playback.run_next()
        self.push("The lower dialogue.", complete=True)
        self.reader.advance.callback = Mock(side_effect=OSError("Input result unknown"))
        with patch(
            "vntts.reading.advance.coordinator.Timer",
            side_effect=ManualTimerScheduler().create,
        ):
            self.reader.advance.dispatch(self.reader.active_generation)
            self.errors.clear()
            self.stable("A temporary caption.", kind="caption")
            self.speech.run_next()
            self.playback.run_next()
            self.stable("The lower dialogue.", complete=True)
            self.reader.advance.dispatch(self.reader.active_generation)
        self.reader.advance.callback.assert_called_once_with()

    def test_known_no_input_refusal_can_retry_after_layout_returns(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.stable("The lower dialogue.", complete=True)
        self.speech.run_next()
        self.playback.run_next()
        self.push("The lower dialogue.", complete=True)
        self.reader.advance.callback = Mock(
            side_effect=[
                AutoAdvanceAttempt(False, "visual-wait"),
                AutoAdvanceAttempt(True, None),
            ]
        )
        with patch(
            "vntts.reading.advance.coordinator.Timer",
            side_effect=ManualTimerScheduler().create,
        ):
            self.reader.advance.dispatch(self.reader.active_generation)
            self.stable("A temporary caption.", kind="caption")
            self.speech.run_next()
            self.playback.run_next()
            self.stable("The lower dialogue.", complete=True)
            self.reader.advance.dispatch(self.reader.active_generation)
        self.assertEqual(self.reader.advance.callback.call_count, 2)

    def test_key_in_flight_is_consumed_even_if_layout_changes_before_return(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.stable("The lower dialogue.", complete=True)
        self.speech.run_next()
        self.playback.run_next()
        self.push("The lower dialogue.", complete=True)
        entered, release = Event(), Event()

        def send():
            entered.set()
            if not release.wait(2):
                raise RuntimeError("Test did not release input")
            return True

        self.reader.advance.callback = Mock(side_effect=send)
        with patch(
            "vntts.reading.advance.coordinator.Timer",
            side_effect=ManualTimerScheduler().create,
        ):
            dispatch = Thread(
                target=self.reader.advance.dispatch,
                args=(self.reader.active_generation,),
            )
            dispatch.start()
            try:
                self.assertTrue(entered.wait(2))
                self.stable("A temporary caption.", kind="caption")
                self.speech.run_next()
                self.playback.run_next()
                self.stable("The lower dialogue.", complete=True)
            finally:
                release.set()
                dispatch.join(2)
            self.assertFalse(dispatch.is_alive())
            self.reader.advance.dispatch(self.reader.active_generation)
        self.reader.advance.callback.assert_called_once_with()

    def test_adjacent_equivalent_layouts_keep_one_ocr_occurrence(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.stable("The same visible words.")
        self.stable("The same visible words.", kind="caption")
        self.stable("The same visible words.")
        self.assertEqual(
            [chunk.text for chunk in self.reader.speech.accepted.values()],
            ["The same visible words."],
        )

    def test_adjacent_layouts_keep_one_authoritative_source_occurrence(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.reader.recognize_frame = lambda frame: RecognizedDialog(
            "Narrator", frame.text, "same-source-line"
        )
        self.push("The same visible words.")
        self.push("The same visible words.", kind="caption")
        self.assertEqual(
            [chunk.line_id for chunk in self.reader.speech.accepted.values()],
            ["same-source-line"],
        )

    def test_fuzzy_canonical_observation_waits_for_stability_in_the_new_layout(self):
        self.reader.ocr_purpose = lambda: "legacy"
        text = "The complete dialogue."
        self.reader.recognize_frame = lambda frame: RecognizedDialog(
            "Narrator", text, "line", exact_match=False, observed_text=frame.text
        )

        self.push("The complete dialog.", layout_id="lower")
        self.assertIsNone(self.reader.frames.routed.frame)
        self.push("The complete dialog.", kind="caption", layout_id="lower")
        self.assertIsNone(self.reader.frames.routed.frame)
        self.assertEqual(self.reader.speech.accepted, {})

        confirmed = self.push(
            "The complele dialogue.", kind="caption", layout_id="lower"
        )
        self.assertIs(self.reader.frames.routed.frame, confirmed)
        self.assertEqual(
            [
                (chunk.line_id, chunk.text)
                for chunk in self.reader.speech.accepted.values()
            ],
            [("line", text)],
        )

    def test_fuzzy_confirmation_cannot_cross_a_story_owner_or_purpose_change(self):
        owner, purpose = "first", "legacy"
        self.reader.ocr_purpose = lambda: purpose
        self.reader.stable_frame_owner = lambda: owner
        self.reader.recognize_frame = lambda frame: RecognizedDialog(
            "Narrator", frame.text, "same-line", exact_match=False
        )
        text = "Identical in each scene."

        self.push(text)
        owner = "next"
        self.push(text)
        self.assertIsNone(self.reader.frames.routed.frame)
        purpose = "expected-successor-prefix"
        self.push(text)
        self.assertIsNone(self.reader.frames.routed.frame)
        self.assertEqual(self.reader.speech.accepted, {})

        confirmed = self.push(text)
        self.assertIs(self.reader.frames.routed.frame, confirmed)
        self.assertEqual(
            [chunk.line_id for chunk in self.reader.speech.accepted.values()],
            ["same-line"],
        )

    def test_fuzzy_observations_with_different_line_ids_do_not_confirm_each_other(self):
        line_id = "first-line"
        self.reader.recognize_frame = lambda frame: RecognizedDialog(
            "Narrator", frame.text, line_id, exact_match=False
        )
        text = "The same visible words."

        self.push(text, kind="caption")
        line_id = "second-line"
        self.push(text, kind="caption")
        self.assertIsNone(self.reader.frames.routed.frame)
        self.assertEqual(self.reader.speech.accepted, {})

        confirmed = self.push(text, kind="caption")
        self.assertIs(self.reader.frames.routed.frame, confirmed)
        self.assertEqual(
            [chunk.line_id for chunk in self.reader.speech.accepted.values()],
            ["second-line"],
        )

    def test_changing_coalesced_caption_does_not_replace_suspended_dialogue(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.stable("The unchanged lower dialogue.")
        dialogue_generation = self.reader.active_generation
        self.stable("The unchanged lower dialogue.", kind="caption")
        self.assertGreater(self.reader.active_generation, dialogue_generation)
        self.assertEqual(
            self.reader.reading_session.tracker.generation,
            self.reader.active_generation,
        )
        self.stable("A different caption.", kind="caption")
        self.stable("The unchanged lower dialogue.")
        self.assertEqual(
            [chunk.text for chunk in self.reader.speech.accepted.values()],
            ["The unchanged lower dialogue.", "A different caption."],
        )

    def test_coalesced_caption_typing_does_not_mutate_suspended_tracker_state(self):
        self.reader.ocr_purpose = lambda: "legacy"
        text = "A completed sentence. More words"
        self.stable(text)
        session = self.reader.reading_session
        dialogue = session.tracker
        snapshot = (
            dialogue.latest_text,
            dialogue.committed_text,
            tuple(dialogue.history),
            tuple(dialogue.pending_history),
            set(dialogue.accepted_line_ids),
        )
        self.push(text, kind="caption")
        caption = session.tracker
        self.assertIsNot(caption, dialogue)
        self.push(text + " appeared.", kind="caption")
        self.push("Another occurrence begins.", kind="caption")
        caption.accepted_line_ids.add("caption-source-identity")
        self.assertEqual(
            (
                dialogue.latest_text,
                dialogue.committed_text,
                tuple(dialogue.history),
                tuple(dialogue.pending_history),
                set(dialogue.accepted_line_ids),
            ),
            snapshot,
        )

    def test_different_source_id_is_a_new_occurrence_even_with_same_text(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.reader.recognize_frame = lambda frame: RecognizedDialog(
            "Narrator", frame.text, "source:" + frame.layout_kind
        )
        self.push("The same visible words.")
        self.push("The same visible words.", kind="caption")
        self.assertEqual(
            [chunk.line_id for chunk in self.reader.speech.accepted.values()],
            ["source:dialogue", "source:caption"],
        )

    def test_pending_detection_holds_admission_without_restarting_dialogue(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.stable("The lower dialogue.")
        accepted = tuple(self.reader.speech.accepted.values())
        recognized = tuple(self.recognized)
        self.push("Unconfirmed text.", kind="pending", allowed=False)
        self.assertEqual(tuple(self.recognized), recognized)
        self.assertEqual(tuple(self.reader.speech.accepted.values()), accepted)
        self.assertFalse(self.reader.layout_navigation_allowed())
        self.stable("The lower dialogue.")
        self.assertEqual(tuple(self.reader.speech.accepted.values()), accepted)

    def test_initial_pending_frames_do_not_allocate_layout_trackers(self):
        self.push("Unconfirmed text.", kind="pending", allowed=False)
        self.push("Unconfirmed text.", kind="pending", allowed=False)
        self.assertIsNone(self.reader.reading_session)
        self.tracker_factory.assert_called_once()
        self.assertEqual(self.recognized, [])
        self.assertEqual(self.reader.speech.accepted, {})
        self.stable("First confirmed caption.", kind="caption")
        self.tracker_factory.assert_called_once()
        self.assertEqual(
            [chunk.text for chunk in self.reader.speech.accepted.values()],
            ["First confirmed caption."],
        )

    def test_caption_result_cannot_rebind_a_replaced_visual_target(self):
        def recognize(frame):
            self.reader.frames.latest = replace(
                self.reader.frames.latest,
                frame=SimpleNamespace(
                    layout_id="dialogue",
                    layout_kind="dialogue",
                    navigation_allowed=True,
                ),
            )
            return "Narrator", frame.text

        self.reader.recognize_frame = recognize
        self.push("A late caption.", kind="caption")
        self.assertEqual(self.reader.speech.accepted, {})
        self.assertIsNone(self.reader.frames.routed.frame)
        self.assertIsNone(self.reader.advance.ready_generation)

    def test_late_caption_cannot_rebind_same_id_anecdote(self):
        def recognize(frame):
            with self.reader.state_lock:
                self.reader.frames.latest = replace(
                    self.reader.frames.latest,
                    frame=SimpleNamespace(
                        layout_id=frame.layout_id,
                        layout_kind="anecdote",
                        navigation_allowed=True,
                        continue_point=(0.52, 0.68),
                    ),
                )
            return RecognizedDialog("Narrator", frame.text, "late-caption")

        self.reader.recognize_frame = recognize
        self.push("A late caption.", kind="caption", layout_id="lower", complete=True)
        self.assertFalse(self.speech.jobs)
        self.assertFalse(self.reader.layout_navigation_allowed())
        self.assertIsNone(self.reader.frames.routed.frame)
        self.assertIsNone(self.reader.advance.ready_generation)

        self.reader.recognize_frame = lambda frame: RecognizedDialog(
            "Narrator", frame.text, "current-anecdote"
        )
        self.push(
            "The current anecdote.",
            kind="anecdote",
            layout_id="lower",
            allowed=True,
            complete=True,
        )
        self.assertTrue(self.reader.layout_navigation_allowed())
        self.speech.run_next().result()
        self.playback.run_next().result()
        self.assertEqual(self.played, ["The current anecdote."])

    def test_source_identity_is_optional_and_scoped_to_caption_occurrence(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.reader.recognize_frame = lambda frame: RecognizedDialog(
            "Narrator", frame.text, "source:" + frame.text
        )
        self.push("Repeated caption.", kind="caption")
        self.push("The lower dialogue.")
        self.push("Repeated caption.", kind="caption")
        chunks = list(self.reader.speech.accepted.values())
        self.assertEqual(
            [chunk.line_id for chunk in chunks],
            [
                "source:Repeated caption.",
                "source:The lower dialogue.",
                "source:Repeated caption.",
            ],
        )

    def test_caption_revokes_delayed_key_without_cancelling_admitted_speech(self):
        self.reader.ocr_purpose = lambda: "legacy"
        scheduler = ManualTimerScheduler()
        with patch(
            "vntts.reading.advance.coordinator.Timer", side_effect=scheduler.create
        ):
            self.stable("The lower dialogue.")
            self.speech.run_next()
            self.playback.run_next()
            self.push("The lower dialogue.")
            self.reader.advance.callback = Mock()
            self.reader.advance.maybe_schedule()
            timer = scheduler.timers[-1]
            admitted = tuple(self.reader.speech.accepted.values())
            self.push("A temporary caption.", kind="caption")
            timer.function(*timer.args)
            self.reader.advance.dispatch(self.reader.active_generation)
            self.reader.advance.callback.assert_not_called()
            self.assertEqual(tuple(self.reader.speech.accepted.values()), admitted)

    def test_same_id_permission_change_revokes_delayed_key_until_fresh_ocr(self):
        self.reader.ocr_purpose = lambda: "legacy"
        self.reader.advance.callback = Mock(
            return_value=AutoAdvanceAttempt(True, "dispatched")
        )
        scheduler = ManualTimerScheduler()
        text = "The lower dialogue."
        with patch(
            "vntts.reading.advance.coordinator.Timer", side_effect=scheduler.create
        ):
            self.stable(text, complete=True)
            self.speech.run_next().result()
            self.playback.run_next().result()
            self.push(text, complete=True)
            (previous_timer,) = scheduler.pending("request")

            self.push(text, allowed=False, complete=True)
            self.assertFalse(self.reader.layout_navigation_allowed())
            previous_timer.function(*previous_timer.args)
            self.reader.advance.callback.assert_not_called()

            self.push(text, complete=True)
            self.assertTrue(self.reader.layout_navigation_allowed())
            previous_timer.function(*previous_timer.args)
            self.reader.advance.callback.assert_not_called()
            scheduler.fire_next("request")
            self.reader.advance.callback.assert_called_once_with()
        self.assertEqual(self.played, [text])
        self.assertFalse(self.speech.jobs)

    def test_navigation_requires_same_layout_and_explicit_permission(self):
        self.reader.frames.latest = replace(
            self.reader.frames.latest,
            frame=SimpleNamespace(
                layout_id="lower", layout_kind="dialogue", navigation_allowed=True
            ),
        )
        self.reader.frames.routed = FrameSnapshot(
            SimpleNamespace(
                layout_id="other", layout_kind="dialogue", navigation_allowed=True
            )
        )
        self.assertFalse(self.reader.layout_navigation_allowed())
        self.reader.frames.routed.frame.layout_id = "lower"
        self.assertTrue(self.reader.layout_navigation_allowed())
        self.reader.frames.latest.frame.navigation_allowed = False
        self.assertFalse(self.reader.layout_navigation_allowed())


if __name__ == "__main__":
    unittest.main()
