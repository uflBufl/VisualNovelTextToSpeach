import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts_artifacts.story_index import StoryIndexError

from tests.test_map_selections import _story_index
from vntts.pregeneration.jobs.setup import (
    PregenerationJobStore,
    PregenerationSetupError,
)
from vntts.reading.content.story_index import inspect_story_index
from vntts.reading.content.story_selections import story_selections
from vntts.selected_story_snapshot import (
    _source_receipts,
    create_selected_story_snapshot,
)
from vntts.story_index_snapshot import load_story_index_snapshot


class MapSelectionMigrationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.source = _story_index(self.root / "story-index.jsonl")
        self.store = PregenerationJobStore(self.root / "jobs")
        self.enterContext(
            patch(
                "vntts.reading.content.story_cache.get_local_data_directory",
                return_value=self.root / "cache",
            )
        )
        self.addCleanup(_source_receipts.clear)

    def test_persisted_map_job_retains_scope_when_current_catalog_is_indexed(self):
        self.enterContext(
            patch("vntts.reading.content.story_cache.story_catalog_minimum_bytes", 0)
        )
        content = inspect_story_index(self.source)
        document = load_story_index_snapshot(self.source, self.source.read_bytes())
        old_content = replace(
            content, selections=story_selections(document, legacy_map_sections=True)
        )
        old_ids = ("main:map:note",)
        job = self.store.create_or_resume(old_content, old_ids)
        self.assertEqual(job.selected_line_ids, ("map-1", "map-2"))

        # A current snapshot warms the full source's indexed membership receipt.
        current_job = self.store.create_or_resume(content, ("main:map:all",))
        current_snapshot = self.store.selected_content(current_job).story_index
        _source_receipts.clear()
        load_story_index_snapshot(current_snapshot, current_snapshot.read_bytes())
        self.assertTrue(next(iter(_source_receipts.values())).indexed)

        restarted = PregenerationJobStore(self.store.root)
        persisted = restarted.load(job.job_id)
        selected = restarted.selected_content(persisted)
        self.assertEqual(
            tuple(
                (item.selection_id, tuple(item.line_ids))
                for item in selected.selections
            ),
            (("main:map:note", ("map-1", "map-2")),),
        )
        self.assertEqual(restarted.load(job.job_id), job)
        _source_receipts.clear()
        self.assertEqual(
            restarted.selected_content(persisted).story_index, selected.story_index
        )
        self.assertFalse(next(iter(_source_receipts.values())).indexed)

    def test_preferences_restore_current_ids_without_changing_saved_ids(self):
        content = inspect_story_index(self.source)
        old_ids = ("main:map:note", "main:map:dialogue", "main:stage:step-1")
        checksum = content.catalog_story_index_sha256
        self.store.catalog.save_selection(checksum, old_ids)

        self.assertEqual(
            self.store.selection_for_content(content),
            ("main:stage:step-1", "main:map:all"),
        )
        self.assertEqual(self.store.catalog.selection(checksum), old_ids)
        with self.assertRaisesRegex(PregenerationSetupError, "Unknown story selection"):
            self.store.create_or_resume(content, old_ids)

        self.store.catalog.save_selection(checksum, ("missing:map:note",))
        with self.assertRaisesRegex(PregenerationSetupError, "Unknown story selection"):
            self.store.selection_for_content(content)

    def test_legacy_snapshot_rejects_mixed_ids_and_incomplete_selection(self):
        content = inspect_story_index(self.source)
        snapshot = create_selected_story_snapshot(
            self.source,
            content.story_index_sha256,
            ("map-1", "map-2", "event-map"),
            ("main:map:note", "event:map:dialogue"),
            self.root / "snapshot",
        )
        original = snapshot.read_bytes()

        rows = [json.loads(row) for row in original.splitlines()]
        origin = rows[0]["selection_origin"]
        origin["selected_story_ids"][1] = "event:map:all"
        with self.assertRaisesRegex(StoryIndexError, "unknown story IDs"):
            load_story_index_snapshot(snapshot, _json_lines(rows))

        rows = [json.loads(row) for row in original.splitlines()]
        origin = rows[0]["selection_origin"]
        origin["selected_line_ids"].pop(1)
        origin["records"].pop(1)
        rows.pop(2)
        rows[0]["line_count"] = len(rows) - 1
        with self.assertRaisesRegex(StoryIndexError, "complete story selection"):
            load_story_index_snapshot(snapshot, _json_lines(rows))


def _json_lines(rows):
    return "".join(json.dumps(row) + "\n" for row in rows).encode()
