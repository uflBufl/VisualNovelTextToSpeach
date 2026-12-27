"""Manual-boundary prompts follow the routes available to the visible line."""

import unittest
from concurrent.futures import Future
from dataclasses import replace

from tests import test_controller_transition_observation as fixtures
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus
from vntts.reading.frames import FrameSnapshot


class ManualSequenceGuidanceTest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ControllerTransitionObservationTest()

    def _manual_boundary(self, kind, *successors):
        texts = (
            "The lantern is still burning.",
            "The train arrives before sunrise.",
            "Birds gather around the fountain.",
            "Manual boundary.",
        )
        if "event-5" in successors:
            texts += ("Our supplies are hidden in the cellar.",)
        app, lines, harness = self.fixture.sequence_playback_harness(texts)
        navigation = app.navigation
        plan = navigation.plan
        plan.events["event-4"] = replace(
            plan.events["event-4"],
            kind=kind,
            control="manual",
            successors=successors,
            line_id=None,
        )
        del plan.event_id_by_line_id[lines[3].line_id]

        for generation, line in enumerate(lines[:3], start=1):
            chunk = self.fixture.accept(app, line, generation)
            lease = navigation.playback.begin(chunk)
            self.assertTrue(
                navigation.playback.finish(
                    lease,
                    PlaybackOutcome(PlaybackStatus.COMPLETED, 1.0, audio_source="live"),
                )
            )
        reader = harness.reader
        reader.frames.latest = reader.frames.routed = FrameSnapshot(
            object(),
            fingerprint="before-choice",
            visible=True,
            complete=True,
            version=1,
        )
        attempt = navigation.advance.dispatch()
        self.assertTrue(attempt)
        self.assertIsNone(attempt.retry)
        return app, lines, reader

    def test_return_to_heard_line_requires_selection_and_starts_a_fresh_visit(self):
        app, lines, reader = self._manual_boundary("choice", "event-2")
        cursor = app.navigation.cursor
        previous = cursor.snapshot()
        repeated = lines[1]
        reader.frames.latest = FrameSnapshot(
            object(),
            fingerprint="repeated-line",
            visible=True,
            complete=True,
            version=2,
        )

        self.assertFalse(app.dialogues.observe(repeated.speaker, repeated.text))
        self.assertEqual(cursor.snapshot(), previous)
        self.assertFalse(reader.speech.accepted)
        guidance = app.get_live_sequence_status().guidance.lower()
        self.assertIn("select", guidance)
        self.assertIn("line", guidance)
        self.assertNotIn("resumes", guidance)

        options = {
            choice.event_id: choice for choice in app.live_sequence_expected_choices()
        }
        self.assertIn("event-2", options)
        capture = reader.workers.capture_future = Future()
        self.addCleanup(capture.cancel)
        self.assertTrue(options["event-2"].select())
        self.assertEqual(cursor.current_event_id, "event-2")
        self.assertGreater(cursor.occurrence_id, previous.occurrence_id)
        (chunk,) = reader.speech.accepted.values()
        self.assertEqual(chunk.line_id, repeated.line_id)
        self.assertEqual(chunk.sequence_occurrence_id, cursor.occurrence_id)
        app.navigation.advance.input.assert_called_once()

    def test_choice_that_returns_to_current_line_still_needs_a_new_visit(self):
        app, lines, _reader = self._manual_boundary("choice", "event-3")
        cursor = app.navigation.cursor
        previous = cursor.snapshot()
        current = lines[2]

        app.dialogues.observe(current.speaker, current.text)
        self.assertEqual(cursor.snapshot(), previous)
        self.assertIn("select", app.get_live_sequence_status().guidance.lower())
        choices = {
            choice.event_id: choice for choice in app.live_sequence_expected_choices()
        }
        self.assertTrue(choices["event-3"].select())
        self.assertGreater(cursor.occurrence_id, previous.occurrence_id)

    def test_new_line_after_choice_resumes_without_selection(self):
        app, lines, _reader = self._manual_boundary("choice", "event-5")
        guidance = app.get_live_sequence_status().guidance.lower()
        self.assertIn("resumes", guidance)
        self.fixture.accept(app, lines[-1], 4)
        self.assertEqual(app.navigation.cursor.current_event_id, "event-5")
        app.navigation.advance.input.assert_called_once()

    def test_choice_guidance_covers_both_new_and_heard_branches(self):
        app, lines, _reader = self._manual_boundary("choice", "event-2", "event-5")
        guidance = app.get_live_sequence_status().guidance.lower()
        self.assertIn("select", guidance)
        self.assertIn("already read", guidance)
        self.assertTrue(
            {"event-2", "event-5"}.issubset(
                choice.event_id for choice in app.live_sequence_expected_choices()
            )
        )
        self.fixture.accept(app, lines[-1], 4)
        self.assertEqual(app.navigation.cursor.current_event_id, "event-5")

    def test_wait_offers_story_position_in_status_and_advance_feedback(self):
        app, _lines, reader = self._manual_boundary("wait", "event-2")
        self.assertFalse(app.live_sequence_expected_choices())
        picker = app.live_sequence_picker()
        self.assertIn(
            "event-2",
            {event.event_id for event in picker.visible_events(picker.chapters[0])},
        )

        app.status_handler.reset_mock()
        app.reading_feedback.advance_changed("failed", reader.active_generation, 1)
        app.status_handler.assert_called_once()
        for guidance in (
            app.get_live_sequence_status().guidance,
            app.status_handler.call_args.args[0],
        ):
            self.assertIn("story position", guidance.lower())
            self.assertNotIn("resumes", guidance.lower())
        app.navigation.advance.input.assert_called_once()
