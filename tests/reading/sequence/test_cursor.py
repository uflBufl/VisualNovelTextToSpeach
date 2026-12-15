import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from vntts_artifacts.story_index import write_story_index

from vntts.reading.sequence.cursor import (
    LIVE_SEQUENCE_SCHEMA,
    LIVE_SEQUENCE_SCHEMA_VERSION,
    LiveSequenceEvent,
    LiveSequencePlanError,
    StoryCursor,
    StoryCursorError,
    StoryCursorState,
    _ordered_visible_events,
    load_live_sequence_plan,
    write_live_sequence_plan,
)


def write_story(path):
    write_story_index(
        path,
        {"game": "Synthetic", "language": "en"},
        [
            {
                "record_type": "line",
                "line_id": "synthetic:chapter-1:1",
                "chapter": "chapter-1",
                "sequence": 1,
                "speaker": "Ada",
                "text": "First line.",
                "kind": "dialogue",
                "source_audio_status": "absent",
            },
            {
                "record_type": "line",
                "line_id": "synthetic:chapter-1:3",
                "chapter": "chapter-1",
                "sequence": 3,
                "speaker": "Bea",
                "text": "Third line after one silent box.",
                "kind": "dialogue",
                "source_audio_status": "absent",
            },
        ],
    )


def plan_input():
    return {
        "game_id": "synthetic",
        "producer": {"name": "synthetic-extractor", "version": "1.0"},
        "source_extract_sha256": "1" * 64,
        "chapters": [
            {
                "chapter": "chapter-1",
                "entry_event_ids": ["event-1"],
                "events": [
                    {
                        "event_id": "event-1",
                        "sequence": 1,
                        "kind": "speech",
                        "line_id": "synthetic:chapter-1:1",
                        "control": "automatic",
                        "successors": ["event-2"],
                    },
                    {
                        "event_id": "event-2",
                        "sequence": 2,
                        "kind": "silent",
                        "control": "automatic",
                        "successors": ["event-transition"],
                    },
                    {
                        "event_id": "event-transition",
                        "sequence": 2,
                        "kind": "transition",
                        "control": "passive",
                        "successors": ["event-3"],
                    },
                    {
                        "event_id": "event-3",
                        "sequence": 3,
                        "kind": "speech",
                        "line_id": "synthetic:chapter-1:3",
                        "control": "terminal",
                        "successors": [],
                    },
                ],
            }
        ],
    }


class LiveSequencePlanTest(unittest.TestCase):
    def create_plan(self, root):
        story = root / "story-index.jsonl"
        plan_path = root / "live-sequence-plan.json"
        write_story(story)
        plan = write_live_sequence_plan(plan_path, plan_input(), story)
        return story, plan_path, plan

    def test_visible_order_follows_graph_through_hidden_event(self):
        with TemporaryDirectory() as directory:
            _story, _path, plan = self.create_plan(Path(directory))
        events = {
            "event-26": LiveSequenceEvent(
                "event-26", "chapter-1", 26, "silent", "terminal", ()
            ),
            "event-111": LiveSequenceEvent(
                "event-111", "chapter-1", 111, "speech", "automatic", ("event-26",)
            ),
            "event-25": LiveSequenceEvent(
                "event-25", "chapter-1", 25, "transition", "passive", ("event-111",)
            ),
            "event-24": LiveSequenceEvent(
                "event-24", "chapter-1", 24, "speech", "automatic", ("event-25",)
            ),
        }
        plan = replace(
            plan,
            events=events,
            chapters=(
                replace(
                    plan.chapters[0],
                    entry_event_ids=("event-24",),
                    event_ids=tuple(events),
                ),
            ),
        )
        self.assertEqual(
            [
                event.event_id
                for event in _ordered_visible_events(plan, require_linear=True)
            ],
            ["event-24", "event-111", "event-26"],
        )
        for blocked in (
            replace(events["event-25"], kind="wait", control="manual"),
            replace(events["event-25"], successors=("event-111", "event-26")),
        ):
            with self.subTest(blocked=blocked):
                invalid = replace(plan, events=events | {"event-25": blocked})
                self.assertEqual(len(_ordered_visible_events(invalid)), 3)
                with self.assertRaisesRegex(
                    LiveSequencePlanError, "one deterministic path"
                ):
                    _ordered_visible_events(invalid, require_linear=True)

    def test_visible_order_refuses_a_manual_cycle_after_all_visible_events(self):
        with TemporaryDirectory() as directory:
            _story, _path, plan = self.create_plan(Path(directory))
        last = replace(
            plan.events["event-3"], control="manual", successors=("event-1",)
        )
        plan = replace(plan, events=plan.events | {last.event_id: last})
        with self.assertRaisesRegex(LiveSequencePlanError, "one deterministic path"):
            _ordered_visible_events(plan, require_linear=True)

    def test_complete_visible_path_rejects_manual_sources_and_hidden_tails(self):
        with TemporaryDirectory() as directory:
            _story, _path, plan = self.create_plan(Path(directory))
        tail = LiveSequenceEvent("tail", "chapter-1", 4, "wait", "manual", ())
        last = replace(
            plan.events["event-3"], control="automatic", successors=("tail",)
        )
        for events in (
            plan.events
            | {"event-1": replace(plan.events["event-1"], control="manual")},
            plan.events | {"event-3": last, "tail": tail},
            plan.events
            | {
                "event-3": last,
                "tail": replace(
                    tail, kind="transition", control="passive", successors=("tail",)
                ),
            },
        ):
            with self.subTest(events=events):
                invalid = replace(plan, events=events)
                self.assertEqual(len(_ordered_visible_events(invalid)), 3)
                with self.assertRaisesRegex(
                    LiveSequencePlanError, "one deterministic path"
                ):
                    _ordered_visible_events(invalid, require_linear=True)

    def test_writer_binds_plan_to_exact_story_bytes_and_loads_silent_events(self):
        with TemporaryDirectory() as directory:
            story, plan_path, plan = self.create_plan(Path(directory))
            document = json.loads(plan_path.read_text(encoding="utf-8"))

        self.assertEqual(document["schema"], LIVE_SEQUENCE_SCHEMA)
        self.assertEqual(document["schema_version"], LIVE_SEQUENCE_SCHEMA_VERSION)
        self.assertEqual(plan.story_index_path, story.resolve())
        self.assertEqual(plan.events["event-2"].kind, "silent")
        self.assertEqual(
            plan.event_for_line("synthetic:chapter-1:3").event_id,
            "event-3",
        )

    def test_changed_story_bytes_invalidate_plan(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story, plan_path, _plan = self.create_plan(root)
            story.write_text(story.read_text(encoding="utf-8") + "\n", encoding="utf-8")

            with self.assertRaisesRegex(
                LiveSequencePlanError, "different story-index bytes"
            ):
                load_live_sequence_plan(plan_path, story)

    def test_speech_event_must_bind_an_existing_line_in_the_same_chapter(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = root / "story-index.jsonl"
            write_story(story)
            document = plan_input()
            document["chapters"][0]["events"][0]["line_id"] = "missing"

            output = root / "plan.json"
            with self.assertRaisesRegex(LiveSequencePlanError, "unknown story line"):
                write_live_sequence_plan(output, document, story)

            self.assertFalse(output.exists())

    def test_dangling_successor_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = root / "story-index.jsonl"
            write_story(story)
            document = plan_input()
            document["chapters"][0]["events"][1]["successors"] = ["missing"]

            with self.assertRaisesRegex(LiveSequencePlanError, "missing successor"):
                write_live_sequence_plan(root / "plan.json", document, story)

    def test_unguarded_automatic_cycle_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = root / "story-index.jsonl"
            write_story(story)
            document = plan_input()
            transition = document["chapters"][0]["events"][2]
            transition["kind"] = "silent"
            transition["control"] = "automatic"
            final = document["chapters"][0]["events"][3]
            final["control"] = "automatic"
            final["successors"] = ["event-1"]

            with self.assertRaisesRegex(LiveSequencePlanError, "automatic cycle"):
                write_live_sequence_plan(root / "plan.json", document, story)

    def test_choice_requires_manual_control(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = root / "story-index.jsonl"
            write_story(story)
            document = plan_input()
            middle = document["chapters"][0]["events"][1]
            middle["kind"] = "choice"
            middle["control"] = "automatic"

            with self.assertRaisesRegex(
                LiveSequencePlanError, "choice requires manual control"
            ):
                write_live_sequence_plan(root / "plan.json", document, story)


class StoryCursorTest(unittest.TestCase):
    def create_cursor(self):
        temporary = TemporaryDirectory()
        root = Path(temporary.name)
        story = root / "story-index.jsonl"
        write_story(story)
        plan = write_live_sequence_plan(root / "plan.json", plan_input(), story)
        return temporary, StoryCursor(plan)

    def test_playback_and_one_confirmed_transition_are_explicit_states(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)

        cursor.anchor_line("synthetic:chapter-1:1")
        self.assertEqual(cursor.state, StoryCursorState.LOCKED)
        self.assertFalse(cursor.can_auto_advance)

        cursor.begin_playback()
        self.assertEqual(cursor.state, StoryCursorState.PLAYING)
        cursor.finish_playback()
        self.assertTrue(cursor.can_auto_advance)
        cursor.dispatch_advance()
        self.assertEqual(cursor.state, StoryCursorState.WAITING_TRANSITION)

        cursor.confirm_transition("event-2")
        self.assertEqual(cursor.state, StoryCursorState.LOCKED)
        self.assertEqual(cursor.current_event_id, "event-2")

    def test_completed_event_cannot_play_twice_without_explicit_reanchor(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)
        cursor.anchor_event("event-1")
        cursor.begin_playback()
        cursor.finish_playback()
        cursor.observe_line("synthetic:chapter-1:1")

        with self.assertRaisesRegex(StoryCursorError, "already completed playback"):
            cursor.begin_playback()

        cursor.anchor_event("event-1", "explicit-user-resync")
        cursor.begin_playback()
        self.assertEqual(cursor.state, StoryCursorState.PLAYING)

    def test_repeated_current_observation_preserves_completed_playback_authority(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)
        cursor.anchor_event("event-1")
        cursor.begin_playback()
        cursor.finish_playback()

        snapshot = cursor.observe_bounded_line(
            "synthetic:chapter-1:1",
            ("event-1", "event-2"),
        )

        self.assertEqual(snapshot.reason, "playback-completed")
        self.assertTrue(cursor.can_auto_advance)

    def test_event_occurrence_changes_on_resync_and_invalidates_old_ownership(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)
        first = cursor.anchor_event("event-1")

        repeated = cursor.observe_line("synthetic:chapter-1:1")
        resynced = cursor.anchor_event("event-1", "explicit-user-resync")
        failed = cursor.desynchronize("test-recovery")

        self.assertEqual(repeated.occurrence_id, first.occurrence_id)
        self.assertGreater(resynced.occurrence_id, repeated.occurrence_id)
        self.assertGreater(failed.occurrence_id, resynced.occurrence_id)

    def test_waiting_dispatch_inspects_deterministic_successor_without_confirming(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)
        cursor.anchor_line("synthetic:chapter-1:1")
        cursor.begin_playback()
        cursor.finish_playback()
        cursor.dispatch_advance()

        candidate = cursor.deterministic_visual_successor()

        self.assertEqual(candidate.event_id, "event-2")
        self.assertEqual(cursor.current_event_id, "event-1")
        self.assertEqual(cursor.state, StoryCursorState.WAITING_TRANSITION)
        self.assertFalse(cursor.can_auto_advance)

    def test_unique_upcoming_visible_event_can_be_inspected_during_playback(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)
        cursor.anchor_line("synthetic:chapter-1:1")
        cursor.begin_playback()

        candidate = cursor.deterministic_upcoming_visible_event()

        self.assertEqual(candidate.event_id, "event-2")
        self.assertEqual(cursor.current_event_id, "event-1")
        self.assertEqual(cursor.state, StoryCursorState.PLAYING)

    def test_observations_can_move_visible_cursor_during_older_playback(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)
        cursor.anchor_event("event-1")
        cursor.begin_playback()
        snapshot = cursor.observe_bounded_line("synthetic:chapter-1:3", ("event-3",))

        self.assertEqual(snapshot.current_event_id, "event-3")
        self.assertEqual(snapshot.state, StoryCursorState.LOCKED)
        repeated = cursor.observe_line("synthetic:chapter-1:3")
        self.assertEqual(repeated.current_event_id, snapshot.current_event_id)
        self.assertEqual(repeated.occurrence_id, snapshot.occurrence_id)

    def test_waiting_dispatch_identifies_manual_boundary_without_second_key(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = root / "story-index.jsonl"
            write_story(story)
            document = plan_input()
            choice = document["chapters"][0]["events"][2]
            choice["kind"] = "choice"
            choice["control"] = "manual"
            plan = write_live_sequence_plan(root / "plan.json", document, story)
            cursor = StoryCursor(plan)
            cursor.anchor_event("event-2", "visual-transition-confirmed")
            cursor.dispatch_advance()

            boundary = cursor.deterministic_manual_successor()

        self.assertEqual(boundary.event_id, "event-transition")
        self.assertEqual(cursor.state, StoryCursorState.WAITING_TRANSITION)
        self.assertFalse(cursor.can_auto_advance)

    def test_unexpected_transition_fails_closed(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)
        cursor.anchor_event("event-1")
        cursor.begin_playback()
        cursor.finish_playback()
        cursor.dispatch_advance()

        snapshot = cursor.confirm_transition("event-3")

        self.assertEqual(snapshot.state, StoryCursorState.DESYNCHRONIZED)
        self.assertFalse(cursor.can_auto_advance)
        self.assertIn("unexpected-transition", snapshot.reason)

    def test_visible_successor_requires_successful_playback_and_stops_on_silent_box(
        self,
    ):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)
        cursor.anchor_event("event-1")

        self.assertIsNone(cursor.deterministic_visual_successor())
        cursor.begin_playback()
        cursor.finish_playback()

        candidate = cursor.deterministic_visual_successor()

        self.assertEqual(candidate.event_id, "event-2")
        self.assertEqual(cursor.current_event_id, "event-1")
        self.assertTrue(cursor.can_confirm_visual_transition)

    def test_visible_successor_inspection_follows_deterministic_passive_path(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)
        cursor.anchor_event("event-2", "visual-transition-confirmed")

        candidate = cursor.deterministic_visual_successor()

        self.assertEqual(candidate.event_id, "event-3")
        self.assertEqual(cursor.current_event_id, "event-2")

    def test_failed_playback_never_opens_visual_transition(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)
        cursor.anchor_event("event-1")
        cursor.begin_playback()
        cursor.finish_playback(successful=False)

        self.assertFalse(cursor.can_confirm_visual_transition)
        self.assertIsNone(cursor.deterministic_visual_successor())
        self.assertEqual(cursor.current_event_id, "event-1")

    def test_shadow_observations_follow_an_explicit_silent_successor_chain(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)

        first = cursor.observe_line("synthetic:chapter-1:1")
        repeated = cursor.observe_line("synthetic:chapter-1:1")
        successor = cursor.observe_line("synthetic:chapter-1:3")

        self.assertEqual(first.current_event_id, "event-1")
        self.assertEqual(repeated.reason, "observation-current-event")
        self.assertEqual(successor.state, StoryCursorState.LOCKED)
        self.assertEqual(successor.reason, "observation-successor-chain")

    def test_shadow_observation_of_unplanned_line_fails_closed(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)
        cursor.observe_line("synthetic:chapter-1:1")

        snapshot = cursor.observe_line("not-in-plan")

        self.assertEqual(snapshot.state, StoryCursorState.DESYNCHRONIZED)

    def test_bounded_visible_successors_cross_only_explicit_graph_edges(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)
        cursor.anchor_event("event-1")

        candidates = cursor.bounded_visible_successors()

        self.assertEqual(
            [candidate.event_id for candidate in candidates],
            ["event-2", "event-3"],
        )

    def test_bounded_visible_successors_emit_converging_event_once(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = root / "story-index.jsonl"
            write_story(story)
            document = plan_input()
            document["chapters"][0]["events"] = [
                {
                    "event_id": "event-1",
                    "sequence": 1,
                    "kind": "speech",
                    "line_id": "synthetic:chapter-1:1",
                    "control": "manual",
                    "successors": ["visible-a", "transition-x"],
                },
                {
                    "event_id": "visible-a",
                    "sequence": 2,
                    "kind": "silent",
                    "control": "automatic",
                    "successors": ["event-3"],
                },
                {
                    "event_id": "transition-x",
                    "sequence": 2,
                    "kind": "transition",
                    "control": "passive",
                    "successors": ["transition-y"],
                },
                {
                    "event_id": "transition-y",
                    "sequence": 2,
                    "kind": "transition",
                    "control": "passive",
                    "successors": ["event-3"],
                },
                {
                    "event_id": "event-3",
                    "sequence": 3,
                    "kind": "speech",
                    "line_id": "synthetic:chapter-1:3",
                    "control": "terminal",
                    "successors": [],
                },
            ]
            plan = write_live_sequence_plan(root / "plan.json", document, story)
            cursor = StoryCursor(plan)
            cursor.anchor_event("event-1")

            candidates = cursor.bounded_visible_successors()

        self.assertEqual(
            [candidate.event_id for candidate in candidates],
            ["visible-a", "event-3"],
        )

    def test_bounded_observation_can_recover_a_declared_lookahead_line(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)
        cursor.anchor_event("event-1")
        cursor.desynchronize("test-recovery")

        snapshot = cursor.observe_bounded_line(
            "synthetic:chapter-1:3",
            ("event-2", "event-3"),
        )

        self.assertEqual(snapshot.current_event_id, "event-3")
        self.assertEqual(snapshot.state, StoryCursorState.LOCKED)
        self.assertEqual(snapshot.reason, "observation-bounded-lookahead")

    def test_shadow_observation_cannot_implicitly_recover_after_desync(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)
        cursor.observe_line("synthetic:chapter-1:1")
        failed = cursor.observe_line("not-in-plan")

        repeated = cursor.observe_line("synthetic:chapter-1:1")
        successor = cursor.observe_line("synthetic:chapter-1:3")

        self.assertEqual(repeated, failed)
        self.assertEqual(successor, failed)
        self.assertEqual(cursor.state, StoryCursorState.DESYNCHRONIZED)

    def test_manual_and_silent_events_cannot_start_speech_playback(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)
        cursor.anchor_event("event-2")

        with self.assertRaisesRegex(StoryCursorError, "not speakable"):
            cursor.begin_playback()

    def test_passive_transition_never_becomes_auto_advanceable(self):
        temporary, cursor = self.create_cursor()
        self.addCleanup(temporary.cleanup)
        cursor.anchor_event("event-transition")

        self.assertFalse(cursor.can_auto_advance)
        snapshot = cursor.confirm_passive_transition("event-3")

        self.assertEqual(snapshot.current_event_id, "event-3")
        self.assertEqual(snapshot.reason, "passive-transition-confirmed")


if __name__ == "__main__":
    unittest.main()
