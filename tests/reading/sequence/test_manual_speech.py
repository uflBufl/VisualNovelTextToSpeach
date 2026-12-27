"""An indexed line can be spoken even when the player owns the next action."""

import unittest
from concurrent.futures import Future
from dataclasses import replace
from unittest.mock import patch

from tests import test_controller_transition_observation as fixtures
from vntts.reading.sequence.cursor import StoryCursorError, StoryCursorState
from vntts.reading.tracking import SpeechChunk


class ManualSequenceSpeechTest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ControllerTransitionObservationTest()
        self.addCleanup(self.fixture.doCleanups)

    def decision(self, mode="audio-auto"):
        app, lines, harness = self.fixture.sequence_playback_harness()
        app.settings = app.settings.updated(live_sequence_mode=mode)
        events = app.navigation.plan.events
        events["event-1"] = replace(
            events["event-1"], control="manual", successors=("event-2", "event-3")
        )
        return app, lines, harness

    def assert_manual_stop(self, app, line):
        nav = app.navigation
        self.assertEqual(nav.cursor.state, StoryCursorState.MANUAL)
        self.assertEqual(nav.cursor.reason, "playback-completed")
        self.assertFalse(nav.cursor.can_auto_advance)
        self.assertFalse(nav.advance.dispatch())
        nav.advance.input.assert_not_called()
        self.assertIsNone(
            nav.playback.accept_chunk(
                SpeechChunk(2, line.speaker, line.text, line_id=line.line_id)
            )
        )

    def test_decision_is_read_once_and_the_visible_branch_can_resume(self):
        for mode in ("audio-auto", "audio-manual"):
            with self.subTest(mode=mode):
                app, lines, harness = self.decision(mode)
                first, chosen = lines[0], lines[2]
                with patch(
                    "vntts.reading.advance.timers.Timer",
                    side_effect=harness.timer_scheduler.create,
                ):
                    harness.start()
                    try:
                        harness.push(first.speaker, first.text, background="decision")
                        harness.finish_playback()
                        self.assert_manual_stop(app, first)
                        self.assertIn(
                            "in-game decision", app.get_live_sequence_status().guidance
                        )
                        harness.push(
                            chosen.speaker,
                            chosen.text,
                            background="branch",
                            fingerprint="chosen",
                        )
                        harness.finish_playback()
                        self.assertEqual(harness.played, [first.text, chosen.text])
                        self.assertEqual(
                            app.navigation.cursor.current_event_id, "event-3"
                        )
                        app.navigation.advance.input.assert_not_called()
                    finally:
                        harness.stop()

    def test_explicit_decision_replays_only_on_a_new_visit(self):
        app, lines, harness = self.decision()
        capture = harness.reader.workers.capture_future = Future()
        self.addCleanup(capture.cancel)
        for _ in range(2):
            previous = app.navigation.cursor.occurrence_id
            self.assertTrue(app.live_sequence_picker().select("event-1"))
            self.assertGreater(app.navigation.cursor.occurrence_id, previous)
            harness.finish_playback()
            self.assert_manual_stop(app, lines[0])
        self.assertEqual(harness.played, [lines[0].text] * 2)

    def test_generated_prefix_confirmation_does_not_authorize_a_decision(self):
        app, harness, output, line, _ = self.fixture.generated_transition_harness(
            "Ada", "The room was quiet."
        )
        nav = app.navigation
        events = nav.plan.events
        events["event-2"] = replace(events["event-2"], control="manual")
        with patch(
            "vntts.reading.advance.timers.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            try:
                harness.push(
                    "Ada", "The door", background="typing", expected=("Ada", line.text)
                )
                self.assertTrue(nav.prefix.recheck_required())
                harness.finish_playback()
                self.assert_manual_stop(app, line)
                harness.push("Ada", line.text, background="full")
                self.assertFalse(nav.prefix.recheck_required())
                self.assert_manual_stop(app, line)
                self.assertEqual(len(output.plays), 1)
            finally:
                harness.stop()

    def test_control_events_and_silence_cannot_borrow_a_dialogue(self):
        app, lines, _ = self.decision()
        nav = app.navigation
        line = lines[0]
        events = nav.plan.events
        del nav.plan.event_id_by_line_id[line.line_id]
        for kind in ("choice", "wait", "silent"):
            with self.subTest(kind=kind):
                events["event-1"] = replace(events["event-1"], kind=kind, line_id=None)
                nav.cursor.anchor_event("event-1")
                with self.assertRaisesRegex(StoryCursorError, "not speakable"):
                    nav.cursor.begin_playback()
                chunk = SpeechChunk(1, line.speaker, line.text, line_id=line.line_id)
                self.assertIsNone(nav.playback.accept_chunk(chunk))
                self.assertFalse(nav.advance.dispatch())
        nav.advance.input.assert_not_called()
