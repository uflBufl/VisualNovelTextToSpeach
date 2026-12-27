import unittest
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from vntts_artifacts.story_index import write_story_index

from tests import test_controller_transition_observation as fixtures
from vntts.ocr.result import OCRResult
from vntts.reading.frames import FrameSnapshot
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.sequence.recovery import find_indexed_line


class SequenceRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ControllerTransitionObservationTest()

    def offer(self, *, bad_checksum=False, stopped=False):
        app, lines = self.fixture.controller()
        if bad_checksum:
            lines = (lines[0], replace(lines[1], text_sha256="0" * 64), *lines[2:])
            app.dialogue_matcher = DialogueMatcher(lines)
        app.dialog_handler = Mock()
        self.fixture.accept(app, lines[0])
        reader = self.fixture.reader_harness(app).reader
        if stopped:
            reader.stop_event.set()
        reader.frames.observed = reader.frames.latest = FrameSnapshot(
            object(), fingerprint="A", visible=True, version=1
        )
        reader.requests.replace_queue = Mock(wraps=reader.requests.replace_queue)
        with app.navigation.lock:
            app.navigation.recovery.remember_locked(lines[1], "event-1", ())
        return app, lines

    def assert_rejected_without_replacement(self, app):
        cursor = app.navigation.cursor
        position = cursor.snapshot()
        match = app.dialogue_matcher.current_match
        self.assertIsNone(app.get_live_sequence_status().indexed_current_event_id)
        self.assertFalse(app.read_indexed_current_dialogue())
        app.live_reader.requests.replace_queue.assert_not_called()
        self.assertEqual(cursor.snapshot(), position)
        self.assertEqual(app.dialogue_matcher.current_match, match)

    def test_bad_checksum_does_not_replace_current_speech_or_position(self):
        app, _ = self.offer(bad_checksum=True)
        self.assert_rejected_without_replacement(app)
        self.assertFalse(app.resync_live_sequence("event-2"))
        self.assertEqual(app.navigation.cursor.current_event_id, "event-1")
        app.live_reader.requests.replace_queue.assert_not_called()

    def test_offer_expires_with_each_observation_owner(self):
        for change in (
            "source",
            "session",
            "observation",
            "occurrence",
            "matcher",
            "stop",
            "emergency",
        ):
            with self.subTest(change=change):
                app, lines = self.offer(stopped=change == "emergency")
                reader = app.live_reader
                self.assertEqual(
                    app.get_live_sequence_status().indexed_current_event_id, "event-2"
                )
                if change == "source":
                    app.capture_target = object()
                elif change == "session":
                    app.live_reader_session_id = "replacement"
                elif change == "observation":
                    app.recognition.invalidate()
                elif change == "occurrence":
                    app.navigation.cursor.anchor_event("event-1", "repeated")
                elif change == "matcher":
                    matcher = DialogueMatcher(lines)
                    matcher.current_match = app.dialogue_matcher.current_match
                    app.dialogue_matcher = matcher
                elif change == "stop":
                    reader.stop_event.set()
                else:
                    reader.emergency_stop()
                    self.assertTrue(reader.resume_after_emergency())
                self.assert_rejected_without_replacement(app)

    def test_fresh_manual_read_after_stop_is_single_use_and_blocks_advance(self):
        app, _ = self.offer(stopped=True)
        reader = app.live_reader
        self.assertTrue(app.read_indexed_current_dialogue())
        self.assertFalse(app.read_indexed_current_dialogue())
        self.assertEqual(app.navigation.cursor.current_event_id, "event-2")
        self.assertEqual(reader.advance.blocked_generation, reader.active_generation)
        self.assertEqual(
            reader.advance.block_reason, "explicit-current-read-manual-continuation"
        )
        reader.requests.replace_queue.assert_called_once()

    def test_new_frame_during_anchor_is_never_used_for_the_old_dialogue(self):
        for indexed in (False, True):
            with self.subTest(indexed=indexed):
                app, _ = self.offer()
                reader = app.live_reader
                reader.workers.capture_future = Future()
                cursor = app.navigation.cursor
                anchor = cursor.anchor_event

                def publish_after_anchor(*args, **kwargs):
                    result = anchor(*args, **kwargs)
                    with reader.state_lock:
                        reader.frames.publish_locked(
                            object(),
                            fingerprint="B",
                            captured_at=None,
                            visible=True,
                            complete=True,
                        )
                    return result

                with patch.object(
                    cursor, "anchor_event", side_effect=publish_after_anchor
                ):
                    if indexed:
                        self.assertFalse(app.read_indexed_current_dialogue())
                    else:
                        self.assertFalse(app.resync_live_sequence("event-2"))
                self.assertEqual(reader.frames.latest.fingerprint, "B")
                self.assertNotEqual(reader.frames.routed.fingerprint, "B")
                self.assertFalse(reader.speech.accepted)
                self.assertNotEqual(cursor.reason, "explicit-route-failed")

    def test_identical_choice_labels_keep_both_events_selectable(self):
        app, _ = self.fixture.controller(("First line.", "Repeated.", "Repeated."))
        events = app.navigation.plan.events
        events["event-3"] = replace(events["event-3"], sequence=2)
        cursor = app.navigation.cursor
        cursor.anchor_event("event-1")
        cursor.begin_playback()
        cursor.finish_playback()
        choices = app.live_sequence_expected_options()
        self.assertEqual(list(dict(choices).values()), ["event-2", "event-3"])
        for label, event_id in choices:
            self.assertIn(event_id, label)
        self.assertTrue(
            app.select_expected_live_sequence_event(dict(choices)[choices[0][0]])
        )
        self.assertEqual(cursor.current_event_id, "event-2")

    def test_expected_line_bypasses_chapter_and_recovery_search(self):
        app, lines = self.fixture.controller()
        self.fixture.accept(app, lines[0])
        transitions = app.navigation.transitions
        with (
            patch.object(
                transitions,
                "_chapter_line_ids_locked",
                wraps=transitions._chapter_line_ids_locked,
            ) as chapter,
            patch.object(
                app.dialogue_matcher.store,
                "exact_rows",
                wraps=app.dialogue_matcher.store.exact_rows,
            ) as indexed,
        ):
            self.fixture.accept(app, lines[1], 2)
            indexed.assert_not_called()
            self.assertFalse(app.dialogues.observe("Ada", "An unknown observation."))
        chapter.assert_not_called()
        indexed.assert_called()

    @staticmethod
    def indexed_line(matcher, plan, speaker, text):
        return find_indexed_line(
            matcher, plan, speaker, text, matcher.indexed_line_ids(text)
        )

    def test_recovery_requires_unambiguous_text_and_speaker_inside_the_plan(self):
        app, lines = self.fixture.controller(
            ("First line.", "It's time to go.", "It's time to go.")
        )
        plan = app.navigation.plan
        matcher = app.dialogue_matcher
        self.assertIsNone(self.indexed_line(matcher, plan, "Ada", lines[1].text))
        plan = replace(plan, event_id_by_line_id={"line-2": "event-2"})
        self.assertIsNone(self.indexed_line(matcher, plan, "Eve", lines[1].text))
        self.assertIsNone(self.indexed_line(matcher, plan, "Ada", lines[0].text))
        self.assertEqual(
            self.indexed_line(matcher, plan, "Ada", "It’s time to go"), lines[1]
        )
        self.assertIsNone(matcher.current_match)

    def sqlite_controller(self):
        app, lines = self.fixture.controller()
        root = Path(self.enterContext(TemporaryDirectory()))
        index = root / "story.jsonl"
        write_story_index(
            index,
            {"game": "Test", "language": "en"},
            [
                {
                    "record_type": "line",
                    "kind": "dialogue",
                    "line_id": line.line_id,
                    "chapter": line.chapter,
                    "sequence": line.sequence,
                    "speaker": line.speaker,
                    "text": line.text,
                }
                for line in lines
            ],
        )
        with (
            patch("vntts.reading.content.story_cache.story_catalog_minimum_bytes", 0),
            patch(
                "vntts.reading.content.story_cache.story_catalog_path",
                return_value=root / "cache.sqlite3",
            ),
        ):
            matcher = DialogueMatcher.load_optional(index)
        catalog = self.enterContext(matcher.store.catalog)
        app.dialogue_matcher = matcher
        return app, lines, catalog

    def test_sqlite_recovery_loads_only_text_matches(self):
        app, lines, catalog = self.sqlite_controller()
        matcher, plan = app.dialogue_matcher, app.navigation.plan
        with patch.object(catalog, "dialogues", wraps=catalog.dialogues) as fetch:
            self.assertIsNone(
                self.indexed_line(matcher, plan, "Ada", "An unknown observation.")
            )
            fetch.assert_not_called()
            line = self.indexed_line(matcher, plan, "Ada", lines[2].text)
            self.assertEqual(line.line_id, lines[2].line_id)
        self.assertEqual(
            {line_id for call in fetch.call_args_list for line_id in call.args[0]},
            {lines[2].line_id},
        )
        self.assertIsNone(matcher.current_match)

    def test_sequence_ocr_stays_bounded_on_an_expected_match_or_unknown_text(self):
        app, lines, catalog = self.sqlite_controller()
        app.navigation.cursor.anchor_event("event-1")
        app.dialogue_matcher.select_line_id(lines[0].line_id)
        with patch.object(catalog, "dialogues", wraps=catalog.dialogues) as fetch:
            known = app.recognition.resolve_result(
                OCRResult("Ada", lines[1].text, 95, "test", 1)
            )
            self.assertEqual(known.line.line_id, lines[1].line_id)
            missing = app.recognition.resolve_result(
                OCRResult("Ada", "An unknown observation.", 95, "test", 1)
            )
            self.assertIsNone(missing.line)
            self.assertEqual(missing.match_result, "expected-no-match")
            loaded = {
                line_id for call in fetch.call_args_list for line_id in call.args[0]
            }
        self.assertIn(lines[1].line_id, loaded)
        self.assertNotIn(lines[-1].line_id, loaded)

    def test_cancelled_index_lookup_cannot_load_a_chapter_or_publish_a_match(self):
        app, lines = self.fixture.controller()
        self.fixture.accept(app, lines[0])
        matcher, nav = app.dialogue_matcher, app.navigation
        previous = matcher.current_match
        diagnostics = matcher.last_resolution_diagnostics.copy()
        exact = matcher.store.exact_rows

        def cancel_lookup(*args, **kwargs):
            rows = exact(*args, **kwargs)
            with nav.lock:
                nav.invalidate_observation_locked()
            return rows

        with (
            patch.object(matcher.store, "exact_rows", side_effect=cancel_lookup),
            patch.object(nav.transitions, "_chapter_line_ids_locked") as chapter,
        ):
            result = app.recognition.resolve_result(
                OCRResult("Ada", lines[-1].text, 95, "test", 1)
            )
        self.assertEqual(result.match_result, "stale-observation")
        chapter.assert_not_called()
        self.assertEqual(matcher.current_match, previous)
        self.assertEqual(matcher.last_resolution_diagnostics, diagnostics)
