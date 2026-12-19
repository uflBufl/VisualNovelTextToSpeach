import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, call, patch

from tests.story_fixtures import write_story_index
from vntts.pregeneration.jobs.restoration import StorySelections, load_saved_selection
from vntts.reading.content.story_index import inspect_story_index


class StoryRestorationTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.content = inspect_story_index(write_story_index(root / "content"))
        self.store = Mock()
        self.selections = StorySelections(self.store)

    def test_empty_saved_selection_and_unsaved_edits_override_the_latest_job(self):
        self.store.selection_for_content.return_value = ()
        resumed = ("main-1",)
        self.assertEqual(self.selections.restore(self.content, resumed), set())
        self.selections.remember(self.content, ("rhiannon",))
        self.assertEqual(self.selections.restore(self.content, resumed), {"rhiannon"})
        self.store.selection_for_content.assert_called_once_with(self.content)

    def test_failed_save_keeps_only_the_unsaved_drafts_for_retry(self):
        other = replace(self.content, story_index_sha256="b" * 64)
        self.selections.remember(self.content, ("main-1",))
        self.selections.remember(other, ())
        self.store.save_selection.side_effect = [None, OSError("disk full"), None]
        with self.assertRaisesRegex(OSError, "disk full"):
            self.selections.save()
        self.selections.save()
        self.assertEqual(
            self.store.save_selection.call_args_list,
            [call(self.content, ("main-1",)), call(other, ()), call(other, ())],
        )

    def test_returning_to_a_revision_saves_its_own_unsaved_selection(self):
        updated = replace(self.content, story_index_sha256="b" * 64)
        for selected in (("main-1",), ()):
            with self.subTest(selected=selected):
                store = Mock()
                store.selection_for_content.return_value = ("rhiannon",)
                selections = StorySelections(store)
                selections.restore(self.content, ())
                selections.remember(self.content, selected)
                selections.carry(updated, (self.content,))
                selections.remember(updated, ("rhiannon",))
                selections.carry(self.content, (updated,))
                self.assertEqual(selections.restore(self.content, ()), set(selected))
                selections.save()
                store.save_selection.assert_called_once_with(self.content, selected)

    def test_revision_changes_only_suspend_edits_for_the_same_path(self):
        updated = replace(self.content, story_index_sha256="b" * 64)
        other = replace(
            self.content,
            story_index=self.content.story_index.with_name("other.jsonl"),
            story_index_sha256="c" * 64,
        )
        self.selections.remember(self.content, ("main-1",))
        self.selections.remember(other, ("rhiannon",))
        self.selections.carry(updated, (other, self.content))
        self.selections.save()
        self.assertEqual(
            self.store.save_selection.call_args_list,
            [call(other, ("rhiannon",)), call(updated, ("main-1",))],
        )

        self.store.save_selection.reset_mock()
        self.selections.carry(self.content, (other, updated))
        self.selections.save()
        self.store.save_selection.assert_called_once_with(self.content, ("main-1",))

    def test_returning_to_saved_revision_does_not_replace_its_selection(self):
        updated = replace(self.content, story_index_sha256="b" * 64)
        self.store.selection_for_content.return_value = ("main-1",)
        self.selections.restore(self.content, ())
        self.selections.carry(updated, (self.content,))
        self.selections.remember(updated, ())
        self.selections.carry(self.content, (updated,))
        self.assertEqual(self.selections.restore(self.content, ()), {"main-1"})
        self.selections.save()
        self.store.save_selection.assert_not_called()

    def test_cancel_after_review_does_not_update_the_catalog(self):
        cancel = Event()
        selection = self.content.selections[0]
        lines = frozenset(selection.line_ids)
        pack = Mock(fallback_line_ids=lines | {"unselected"})
        inputs = Mock()

        def reopen(*args):
            cancel.set()
            return (Mock(),), lines

        with (
            patch(
                "vntts.pregeneration.jobs.restoration.load_saved_pack",
                return_value=pack,
            ),
            patch(
                "vntts.pregeneration.jobs.restoration.StoryAudioInspector"
            ) as inspector,
            patch(
                "vntts.pregeneration.jobs.restoration.reopen_saved_reviews",
                side_effect=reopen,
            ) as reviews,
            patch(
                "vntts.pregeneration.jobs.restoration.record_publication"
            ) as publication,
        ):
            inspector.return_value.inspect.return_value.missing = 0
            load_saved_selection(
                self.store,
                inputs,
                self.content,
                (selection.selection_id,),
                Path("pack.json"),
                cancel,
                {},
            )
        reviews.assert_called_once_with(pack, lines, inputs, {}, cancel)
        publication.assert_not_called()
