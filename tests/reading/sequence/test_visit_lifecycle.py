"""Playback and advance permissions follow the current story visit."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from tests import test_main
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus
from vntts.reading.advance.request import AutoAdvanceAttempt
from vntts.reading.tracking import SpeechChunk


class SequenceVisitLifecycleTest(unittest.TestCase):
    def setUp(self):
        fixture = test_main.MainTest()
        self.app, self.lines, _ = fixture._sequence_controller(capture_mode="window")
        self.reader = fixture._sequence_reader(self.app, frame_fingerprint=id)
        self.app.capture_target = SimpleNamespace(is_focused=lambda: True)
        self.nav = self.app.navigation
        self.playback = self.nav.playback
        self.send_input = Mock(return_value=AutoAdvanceAttempt(True, "dispatched"))
        self.nav.advance.input = self.send_input
        self.completed = PlaybackOutcome(
            PlaybackStatus.COMPLETED, 1.0, audio_source="live"
        )

    def bind_visible_frame(self):
        self.assertTrue(self.reader.capture.observe_one_shot(object()))
        self.assertTrue(self.reader.bind_current_frame_route())

    def observe(self, line):
        self.bind_visible_frame()
        self.assertEqual(
            self.app.dialogues.observe(line.speaker, line.text),
            (line.speaker, line.text),
        )

    def admit_and_begin(self, chunk):
        admitted = self.playback.accept_chunk(chunk)
        self.assertIsNotNone(admitted)
        lease = self.playback.begin(admitted)
        self.assertIsNotNone(lease)
        return admitted, lease

    def test_paused_start_keeps_completed_speech_eligible_only_for_advance(self):
        line = self.lines[0]
        self.observe(line)
        utterance = SpeechChunk(1, line.speaker, line.text, line_id=line.line_id)
        admitted, lease = self.admit_and_begin(utterance)
        self.assertTrue(self.playback.finish(lease, self.completed))

        self.nav.start_session(preserve_position=True)
        self.observe(line)

        self.assertIsNone(self.playback.begin(admitted))
        self.assertIsNone(self.playback.accept_chunk(utterance))
        self.assertIsNone(self.playback.begin(utterance))
        self.assertTrue(self.nav.advance.dispatch().dispatched)
        self.send_input.assert_called_once()

    def test_unheard_interruption_releases_only_the_cancelled_chunk(self):
        line = self.lines[0]
        self.observe(line)
        utterance = SpeechChunk(1, line.speaker, line.text, line_id=line.line_id)
        first, lease = self.admit_and_begin(utterance)
        self.playback.reject_chunk(first)
        self.assertIsNone(self.playback.accept_chunk(utterance))
        interrupted = PlaybackOutcome(PlaybackStatus.INTERRUPTED, None)
        self.assertFalse(self.playback.finish(lease, interrupted))

        fresh = self.playback.accept_chunk(utterance)
        self.assertIsNotNone(fresh)
        self.playback.reject_chunk(first)
        self.assertIsNone(self.playback.begin(first))
        retry = self.playback.begin(fresh)
        self.assertIsNotNone(retry)
        self.assertFalse(self.playback.finish(lease, self.completed))
        self.assertTrue(self.playback.finish(retry, self.completed))
        self.assertIsNone(self.playback.accept_chunk(utterance))

    def test_only_the_admitted_copy_can_play_or_publish_the_visible_route(self):
        line = self.lines[0]
        self.observe(line)
        source = SpeechChunk(
            self.reader.active_generation, line.speaker, line.text, line_id=line.line_id
        )
        queued = self.playback.accept_chunk(source)
        self.assertIsNotNone(queued)
        for stale in (source, replace(queued)):
            with self.subTest(tagged=stale.sequence_event_id is not None):
                self.assertIsNone(self.playback.begin(stale))
                self.assertFalse(
                    self.playback.visible_occurrence_current(self.reader, stale)
                )
                with self.nav.lock:
                    self.assertIsNone(self.nav.route_owner_locked(stale))
        self.assertTrue(self.playback.visible_occurrence_current(self.reader, queued))
        lease = self.playback.begin(queued)
        self.assertTrue(self.playback.finish(lease, self.completed))
        self.assertTrue(self.nav.advance.dispatch().dispatched)
        self.send_input.assert_called_once()

    def test_finished_visits_leave_only_event_history_and_one_terminal_route(self):
        line = self.lines[0]
        utterance = SpeechChunk(1, line.speaker, line.text, line_id=line.line_id)
        visits = self.nav.visits
        self.nav.cursor.anchor_event("event-1")
        previous, previous_lease = self.admit_and_begin(utterance)
        self.assertTrue(self.playback.finish(previous_lease, self.completed))
        self.nav.cursor.anchor_event("event-1")
        current, current_lease = self.admit_and_begin(utterance)
        self.assertTrue(self.playback.finish(current_lease, self.completed))
        self.assertFalse(visits.queued)
        self.assertFalse(visits.active)
        self.assertEqual(visits.heard, {"event-1"})
        self.assertIsNone(visits.chunk(previous_lease))
        self.assertIsNone(visits.route(previous_lease))
        self.assertIsNone(self.playback.begin(previous))
        self.assertIs(visits.chunk(current_lease), current)
        self.assertEqual(visits.route(current_lease), "live")

        self.nav.start_session()
        self.assertFalse(visits.seen("event-1"))
        self.assertIsNone(visits.terminal)
        self.assertIsNone(self.playback.begin(current))

    def test_manually_anchored_silence_keeps_advance_permission_until_next_start(self):
        plan = self.nav.plan
        plan.events["event-1"] = replace(
            plan.events["event-1"], kind="silent", line_id=None
        )
        del plan.event_id_by_line_id[self.lines[0].line_id]
        self.assertTrue(self.app.live_sequence_picker().select("event-1"))

        self.nav.start_session()
        self.bind_visible_frame()
        self.assertTrue(self.nav.advance.dispatch().dispatched)

        self.nav.start_session()
        self.assertIsNone(self.app.get_live_sequence_status().event_id)
        # Give the new visit an eligible cursor so dispatch has to check permission.
        self.nav.cursor.anchor_event("event-1", "visual-transition-confirmed")
        self.bind_visible_frame()
        self.assertFalse(self.nav.advance.dispatch().dispatched)
        self.send_input.assert_called_once()

    def test_late_completion_cannot_advance_a_revisited_event(self):
        line, intervening = self.lines
        self.observe(line)
        first, first_lease = self.admit_and_begin(
            SpeechChunk(1, line.speaker, line.text, line_id=line.line_id)
        )
        self.observe(intervening)
        self.nav.cursor.anchor_event("event-1")
        self.observe(line)
        second, second_lease = self.admit_and_begin(
            SpeechChunk(2, line.speaker, line.text, line_id=line.line_id)
        )
        playing = self.nav.cursor.snapshot()

        self.assertFalse(self.playback.finish(first_lease, self.completed))
        self.assertEqual(self.nav.cursor.snapshot(), playing)
        self.assertIsNone(self.playback.begin(first))
        self.assertFalse(self.nav.advance.dispatch().dispatched)
        self.send_input.assert_not_called()

        self.assertTrue(self.playback.finish(second_lease, self.completed))
        self.assertIsNone(self.playback.begin(second))
        self.assertTrue(self.nav.advance.dispatch().dispatched)
        self.send_input.assert_called_once()
