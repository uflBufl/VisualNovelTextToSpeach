import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from vntts_artifacts import write_story_index_document  # noqa: E402

from tests.qt_task_fixtures import flush_deferred_deletes  # noqa: E402
from vntts.model_download_ui import ModelSetup  # noqa: E402
from vntts.pregeneration.jobs.setup import PregenerationJobStore  # noqa: E402
from vntts.pregeneration.ui.library import StorySelectionPanel  # noqa: E402
from vntts.reading.content.story_index import inspect_story_index  # noqa: E402


def _story_index(path):
    collections = (
        ("main", "The City", "main_story"),
        ("event", "The Fair", "event"),
        ("exploration", "The Market", "exploration"),
    )
    lines = (
        ("main", "step-1", "Lobby", None),
        ("main", "map-1", "Map Plaque", "note"),
        ("main", "step-2", "Arrival", None),
        ("main", "map-2", "A New Sign", "note"),
        ("main", "map-3", "A Surprise Visitor", "dialogue"),
        ("event", "event-step", "Welcome", None),
        ("event", "event-map", "A Question", "dialogue"),
        ("exploration", "market-map", "Closing Time", "note"),
    )
    return write_story_index_document(
        path,
        {
            "game": "Synthetic Game",
            "language": "en",
            "collections": [
                {"collection_id": key, "title": title, "kind": kind, "order": order}
                for order, (key, title, kind) in enumerate(collections, start=1)
            ],
        },
        [
            {
                "record_type": "line",
                "line_id": chapter,
                "chapter": chapter,
                "sequence": 1,
                "speaker": "Ada",
                "text": title,
                "episode_title": title,
                "kind": "dialogue",
                "collection_id": key,
                "source_audio_status": "absent",
            }
            | ({"map_content_kind": map_kind} if map_kind else {})
            | ({"map_marker_title": "Harbor post"} if chapter == "map-2" else {})
            for key, chapter, title, map_kind in lines
        ],
    ).path


class MapStorySelectionTest(unittest.TestCase):
    def test_map_leaves_round_trip_without_changing_normal_story_membership(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        content = inspect_story_index(_story_index(root / "story-index.jsonl"))
        self.assertEqual(
            [
                (selection.selection_id, selection.title, tuple(selection.line_ids))
                for selection in content.selections
            ],
            [
                ("main:stage:step-1", "The City - Episode 1", ("step-1",)),
                ("main:stage:step-2", "The City - Episode 2", ("step-2",)),
                ("main:map:note", "The City - Map notes", ("map-1", "map-2")),
                ("main:map:dialogue", "The City - Map conversations", ("map-3",)),
                ("event", "The Fair", ("event-step",)),
                ("event:map:dialogue", "The Fair - Map conversations", ("event-map",)),
                ("exploration:map:note", "The Market - Map notes", ("market-map",)),
            ],
        )
        store = PregenerationJobStore(root / "jobs")
        for selected_ids, selected_lines in (
            (("main:map:note",), ("map-1", "map-2")),
            (("main:stage:step-2", "main:map:dialogue"), ("step-2", "map-3")),
            (("event",), ("event-step",)),
            (("exploration:map:note",), ("market-map",)),
        ):
            with self.subTest(selected_ids=selected_ids):
                job = store.create_or_resume(content, selected_ids)
                self.assertEqual(job.selected_line_ids, selected_lines)
                selected = store.selected_content(job)
                self.assertEqual(
                    tuple(selection.selection_id for selection in selected.selections),
                    selected_ids,
                )
                resumed = store.create_or_resume(selected, selected_ids)
                self.assertEqual(resumed.selected_line_ids, selected_lines)


class MapStoryTreeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def test_grouped_labels_and_tree_selection_with_map_content(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        content = inspect_story_index(_story_index(root / "story-index.jsonl"))
        panel = StorySelectionPanel(ModelSetup())
        self.addCleanup(flush_deferred_deletes)
        self.addCleanup(panel.deleteLater)
        panel.selectionChanged.connect(panel.filter_stories)
        panel.set_stories(content, set())
        panel.update_statuses(lambda _: ("not_started", "Audio needed", False))

        main_category, events, exploration = (
            panel.stories.topLevelItem(i) for i in range(3)
        )
        city, fair, market = (
            main_category.child(0),
            events.child(0),
            exploration.child(0),
        )
        self.assertEqual(events.text(0), "Events")
        self.assertEqual(exploration.text(0), "Exploration")
        self.assertEqual(
            [city.text(0), fair.text(0), market.text(0)],
            [
                "The City",
                "The Fair",
                "The Market",
            ],
        )
        self.assertEqual(
            [city.child(i).text(0) for i in range(city.childCount())],
            [
                "Episode 1: Lobby",
                "Episode 2: Arrival",
                "Map notes",
                "Map conversations",
            ],
        )
        self.assertEqual(
            [fair.child(i).text(0) for i in range(fair.childCount())],
            ["Story: Welcome", "Map conversations"],
        )
        self.assertEqual(market.child(0).text(0), "Map notes")
        self.assertEqual(panel.selected_story_ids(), ())

        notes = city.child(2)
        panel.search.setText("harbor post")
        self.assertFalse(notes.isHidden())
        self.assertTrue(city.child(3).isHidden())
        panel.search.setText("new sign")
        self.assertFalse(notes.isHidden())
        self.assertEqual(notes.toolTip(0), "The City - Map notes")
        self.assertTrue(city.child(3).isHidden())
        main_category.setCheckState(0, Qt.CheckState.Checked)
        self.assertEqual(panel.selected_story_ids(), ("main:map:note",))
        self.assertEqual(city.checkState(0), Qt.CheckState.PartiallyChecked)
        self.assertIn("1 item selected", panel.filter_status.text())

        city.setCheckState(0, Qt.CheckState.Checked)
        self.assertEqual(
            panel.selected_story_ids(),
            (
                "main:stage:step-1",
                "main:stage:step-2",
                "main:map:note",
                "main:map:dialogue",
            ),
        )
        panel.search.clear()
        panel.set_all_checked(False, include_hidden=True)
        fair.child(0).setCheckState(0, Qt.CheckState.Checked)
        self.assertEqual(panel.selected_story_ids(), ("event",))
        self.assertEqual(fair.checkState(0), Qt.CheckState.PartiallyChecked)
