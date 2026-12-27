"""Controller-facing behavior of the live story status."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import Mock, patch

from tests import test_controller_transition_observation as fixtures
from vntts.reading.audio_routes import AudioRouteTrace
from vntts.reading.frames import FrameSnapshot
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.sequence.cursor import LiveSequenceEvent
from vntts.reading.tracking import SpeechChunk


class SequenceReportingTest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ControllerTransitionObservationTest()
        self.app, self.lines = self.fixture.controller()
        self.app.dialog_handler = Mock()
        self.nav = self.app.navigation
        self.cursor = self.nav.cursor

    def test_published_and_polled_status_describe_the_same_read_only_position(self):
        app = self.app
        line = replace(self.lines[0], story_title="Opening")
        matcher = DialogueMatcher((line, *self.lines[1:]))
        app.dialogue_matcher = matcher
        self.cursor.anchor_event("event-1")
        before = self.cursor.snapshot()
        published = []
        app.sequence_status_handler = published.append
        with patch.object(matcher, "line_for_id", wraps=matcher.line_for_id) as lookup:
            status = self.nav.status.publish()
            lookup.assert_called_once_with(line.line_id)
        self.assertEqual(status.story_title, line.story_title)
        self.assertEqual(status.text, line.text)
        self.assertEqual(status, app.poll_live_sequence_status())
        self.assertEqual(status, app.get_live_sequence_status())
        self.assertEqual(published, [status])
        self.assertEqual(before, self.cursor.snapshot())
        self.assertIsNone(matcher.current_match)

    def test_anchoring_and_playback_failure_offer_different_next_actions(self):
        self.cursor.begin_anchoring()
        status = self.app.get_live_sequence_status()
        self.assertIn("OCR anchor", status.guidance)
        self.assertIn("Full OCR anchoring", status.ocr_activity)
        self.assertFalse(status.recovery_required)

        self.cursor.anchor_event("event-1")
        self.cursor.begin_playback()
        self.cursor.finish_playback(successful=False)
        failed = self.app.get_live_sequence_status()
        self.assertTrue(failed.recovery_required)
        self.assertIn("Replay", failed.guidance)

    def test_in_game_choice_after_manual_playback_needs_no_key_or_resync(self):
        app = self.app
        app.settings = app.settings.updated(live_sequence_mode="audio-manual")
        events = self.nav.plan.events
        events["event-1"] = replace(events["event-1"], successors=("choice",))
        events["choice"] = LiveSequenceEvent(
            "choice", "chapter", 2, "choice", "manual", ("event-2", "event-3"), None
        )
        self.cursor.anchor_event("event-1")
        self.assertIn("playback", app.get_live_sequence_status().guidance)
        self.cursor.begin_playback()
        self.cursor.finish_playback()
        status = app.get_live_sequence_status()
        self.assertEqual(status.state, "locked")
        self.assertFalse(status.recovery_required)
        self.assertIn("in-game decision", status.guidance)
        self.assertIn("resumes", status.guidance)
        self.assertEqual(status.next_event_count, 1)
        self.assertEqual(
            status.expected_candidate_count, len(app.live_sequence_expected_options())
        )
        self.assertGreater(status.expected_candidate_count, status.next_event_count)
        self.fixture.accept(app, self.lines[2])
        self.assertEqual(self.cursor.current_event_id, "event-3")

    def test_wait_boundary_does_not_promise_automatic_resume(self):
        events = self.nav.plan.events
        events["event-1"] = replace(events["event-1"], successors=("wait",))
        events["wait"] = LiveSequenceEvent(
            "wait", "chapter", 2, "wait", "manual", ("event-2",), None
        )
        self.cursor.anchor_event("event-1")
        self.cursor.begin_playback()
        self.cursor.finish_playback()
        self.cursor.dispatch_advance()
        status = self.app.get_live_sequence_status()
        self.assertEqual(status.expected_candidate_count, 0)
        self.assertIn("manually", status.guidance)
        self.assertNotIn("resumes", status.guidance)

    def test_poll_skips_busy_state_and_releases_navigation_after_contention(self):
        reader = self.fixture.reader_harness(self.app).reader
        self.cursor.anchor_event("event-1")
        with ThreadPoolExecutor(max_workers=1) as pool:
            for name, lock in (
                ("navigation", self.nav.lock),
                ("reader", reader.state_lock),
                ("diagnostics", self.app.diagnostics._lock),
            ):
                with self.subTest(lock=name):
                    with lock:
                        poll = pool.submit(self.app.poll_live_sequence_status)
                        self.assertIsNone(poll.result(timeout=2))
                    self.assertEqual(
                        self.app.poll_live_sequence_status().event_id, "event-1"
                    )

    def test_frame_comparison_cannot_mix_a_new_position_with_an_old_indexed_offer(self):
        app = self.app
        self.fixture.accept(app, self.lines[0])
        reader = self.fixture.reader_harness(app).reader
        reader.frames.observed = FrameSnapshot(object(), visible=True, version=1)
        reader.frames.latest = FrameSnapshot(object(), visible=True, version=2)
        with self.nav.lock:
            self.nav.recovery.remember_locked(self.lines[1], "event-1", ())

        def compare(before, after):
            self.cursor.anchor_event("event-3", "manual")
            return True

        reader.frame_equivalent = compare
        status = app.poll_live_sequence_status()
        self.assertIsNone(status.indexed_current_event_id)
        self.assertEqual(status.event_id, "event-3")
        self.assertEqual(status.text, self.lines[2].text)
        self.assertFalse(app.read_indexed_current_dialogue())

    def test_audio_route_is_bound_to_the_prepared_occurrence_even_when_text_repeats(
        self,
    ):
        app = self.app
        line = self.lines[0]
        self.cursor.anchor_event("event-1")
        chunk = self.nav.playback.accept_chunk(
            SpeechChunk(1, line.speaker, line.text, line_id=line.line_id)
        )
        trace = AudioRouteTrace(
            1, "live", "expected-exact", "unavailable", None, line.line_id, "ok"
        )
        with patch.object(app.audio_diagnostics, "build_trace", return_value=trace):
            app.audio_diagnostics.publish(chunk, None, cancelled=lambda: False)
            self.assertEqual(
                app.get_live_sequence_status().actual_audio_route, "live (unavailable)"
            )
            self.cursor.anchor_event("event-1", "repeated")
            self.assertEqual(app.get_live_sequence_status().actual_audio_route, "-")
            app.audio_diagnostics.publish(chunk, None, cancelled=lambda: False)
            self.assertEqual(app.get_live_sequence_status().actual_audio_route, "-")
        self.assertIs(app.last_audio_route_trace, trace)

    def test_reloaded_plan_reuses_event_numbers_but_not_audio_routes(self):
        app, nav, line = self.app, self.nav, self.lines[0]
        app.status_handler = Mock()

        def admit(generation):
            nav.cursor.anchor_event("event-1")
            return nav.playback.accept_chunk(
                SpeechChunk(generation, line.speaker, line.text, line_id=line.line_id)
            )

        def publish(chunk, source):
            trace = AudioRouteTrace(
                chunk.generation,
                source,
                "expected-exact",
                None,
                None,
                line.line_id,
                "ok",
            )
            with patch.object(app.audio_diagnostics, "build_trace", return_value=trace):
                app.audio_diagnostics.publish(chunk, None, cancelled=lambda: False)

        old = admit(1)
        publish(old, "old")
        self.assertEqual(app.get_live_sequence_status().actual_audio_route, "old")
        app.sequence_status_handler = Mock()
        self.assertTrue(nav.load_plan())
        app.sequence_status_handler.assert_called_once_with(
            app.get_live_sequence_status()
        )
        fresh = admit(2)
        self.assertEqual(old.sequence_event_id, fresh.sequence_event_id)
        self.assertEqual(old.sequence_occurrence_id, fresh.sequence_occurrence_id)
        self.assertEqual(app.get_live_sequence_status().actual_audio_route, "-")
        publish(fresh, "fresh")
        publish(old, "old")
        self.assertEqual(app.last_audio_route_trace.effective_source, "old")
        self.assertEqual(app.get_live_sequence_status().actual_audio_route, "fresh")
        app.diagnostics.record_route("Voice preview", None)
        self.assertEqual(app.get_live_sequence_status().actual_audio_route, "-")

    def test_failed_listener_is_reported_without_disturbing_the_cursor(self):
        error = RuntimeError("listener failed")
        self.app.sequence_status_handler = Mock(side_effect=error)
        self.app.error_handler = Mock()
        self.cursor.anchor_event("event-1")
        status = self.nav.status.publish()
        self.app.error_handler.assert_called_once_with(error)
        self.assertEqual(self.app.get_live_sequence_status(), status)
        self.assertEqual(self.cursor.current_event_id, "event-1")
