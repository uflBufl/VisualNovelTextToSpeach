import unittest
from dataclasses import replace
from unittest.mock import ANY, patch

from tests import test_controller_transition_observation as fixtures
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus
from vntts.reading.live_ocr.contracts import CanonicalDialogRoute
from vntts.reading.tracking import SpeechChunk


class SequencePrefixTest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ControllerTransitionObservationTest()
        self.app, lines, self.harness = self.fixture.expected_prefix_harness()
        self.line = lines[1]
        self.nav = self.app.navigation
        self.prefix = "Birds gather"

    def play_prefix(self):
        self.enterContext(
            patch(
                "vntts.reading.advance.timers.Timer",
                side_effect=self.harness.timer_scheduler.create,
            )
        )
        self.harness.start()
        self.addCleanup(self.harness.stop)
        self.harness.push(
            self.line.speaker,
            self.prefix,
            background="prefix",
            fingerprint="prefix",
            expected=(self.line.speaker, self.line.text),
        )
        self.assertTrue(self.nav.prefix.recheck_required())
        self.harness.finish_playback()
        self.assertEqual(self.harness.played, [self.line.text])
        return self.nav.cursor.snapshot()

    def test_reanchored_event_can_advance_after_its_own_playback(self):
        first_visit = self.play_prefix()
        self.assertTrue(self.nav.cursor.can_auto_advance)
        self.assertFalse(self.nav.advance.dispatch())
        self.nav.advance.input.assert_not_called()

        revisit = self.nav.cursor.anchor_event(first_visit.current_event_id)
        self.assertNotEqual(revisit.occurrence_id, first_visit.occurrence_id)
        accepted = self.nav.playback.accept_chunk(
            SpeechChunk(
                self.harness.reader.active_generation,
                self.line.speaker,
                self.line.text,
                line_id=self.line.line_id,
            )
        )
        self.assertIsNotNone(accepted)
        lease = self.nav.playback.begin(accepted)
        self.assertTrue(
            self.nav.playback.finish(
                lease,
                PlaybackOutcome(PlaybackStatus.COMPLETED, 1.0, audio_source="live"),
            )
        )
        self.assertTrue(self.nav.advance.dispatch())
        self.nav.advance.input.assert_called_once_with(ANY)
        self.assertFalse(self.nav.prefix.recheck_required())
        self.app.audio_routing.reserve_prefix.assert_called_once_with(self.line)
        self.assertEqual(self.harness.errors, [])

    def test_full_observation_after_reanchor_does_not_confirm_abandoned_prefix(self):
        first_visit = self.play_prefix()
        revisit = self.nav.cursor.anchor_event(first_visit.current_event_id)

        self.assertEqual(
            self.app.dialogues.observe(self.line.speaker, self.line.text),
            (self.line.speaker, self.line.text),
        )
        self.assertEqual(self.nav.cursor.occurrence_id, revisit.occurrence_id)
        self.assertFalse(self.nav.prefix.recheck_required())
        self.assertNotIn(
            "canonical-full-text",
            [stage for stage, *_ in self.harness.pipeline_events],
        )
        self.app.audio_routing.reserve_prefix.assert_called_once_with(self.line)
        self.assertEqual(self.harness.errors, [])

    def test_cancel_after_cursor_move_preserves_the_full_text_requirement(self):
        with self.nav.lock:
            lease = self.app.recognition.lease_locked(None)
        lease.request_cancelled = lambda: self.nav.cursor.current_event_id == "event-2"

        self.assertIsNone(
            self.nav.transitions.observe(self.line.speaker, self.prefix, lease=lease)
        )
        self.assertTrue(lease.stale)
        self.assertTrue(self.nav.prefix.recheck_required())
        position = self.nav.cursor.snapshot()
        self.assertEqual(position.current_event_id, "event-2")

        self.assertIsNotNone(
            self.nav.transitions.observe(self.line.speaker, self.line.text)
        )
        self.assertEqual(self.nav.cursor.occurrence_id, position.occurrence_id)
        self.assertFalse(self.nav.prefix.recheck_required())

    def test_in_flight_prefix_cannot_cross_plan_reload_with_same_position(self):
        origin = self.nav.cursor
        position = origin.snapshot()
        replacement = replace(self.nav.plan)
        self.app.live_sequence_plan_factory.return_value = replacement
        reserve = self.app.audio_routing.reserve_prefix

        def reload_during_reservation(_line):
            self.assertTrue(self.nav.load_plan())
            self.fixture.dispatch_first_event(self.app)
            self.assertIs(self.nav.plan, replacement)
            self.assertIsNot(self.nav.cursor, origin)
            self.assertEqual(self.nav.cursor.snapshot(), position)
            return True

        reserve.side_effect = reload_during_reservation
        self.assertFalse(self.app.dialogues.observe(self.line.speaker, self.prefix))
        reserve.assert_called_once_with(self.line)
        self.assertEqual(self.nav.cursor.snapshot(), position)
        self.assertFalse(self.nav.prefix.recheck_required())

        reserve.side_effect = None
        self.assertEqual(
            self.app.dialogues.observe(self.line.speaker, self.prefix),
            CanonicalDialogRoute(self.line.speaker, self.line.text),
        )
        self.assertTrue(self.nav.prefix.recheck_required())
        visit = self.nav.cursor.snapshot()
        self.assertEqual(
            self.app.dialogues.observe(self.line.speaker, self.line.text),
            (self.line.speaker, self.line.text),
        )
        self.assertEqual(self.nav.cursor.occurrence_id, visit.occurrence_id)
        self.assertFalse(self.nav.prefix.recheck_required())
