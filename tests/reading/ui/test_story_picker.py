import os
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtTest import QSignalSpy, QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QWidget  # noqa: E402

from tests import test_controller_transition_observation as fixtures  # noqa: E402
from vntts.reading.sequence.cursor import LiveSequenceChapter  # noqa: E402
from vntts.reading.sequence.picker import PAGE_SIZE  # noqa: E402
from vntts.reading.ui.story_picker import (  # noqa: E402
    StoryPositionDialog,
    choose_story_position,
)


class StoryPositionDialogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.parent = QWidget()
        self.addCleanup(self.parent.deleteLater)
        self.fixture = fixtures.ControllerTransitionObservationTest()
        texts = ["A long introduction " * 7 + "Hidden ending."]
        texts += [f"Chapter line {n}." for n in range(PAGE_SIZE + 2)]
        self.app, _ = self.fixture.controller(texts)
        plan = self.app.navigation.plan
        ids = tuple(plan.events)
        plan.events[ids[0]] = replace(plan.events[ids[0]], chapter="intro")
        plan.events[ids[1]] = replace(plan.events[ids[1]], kind="wait", line_id=None)
        self.app.live_sequence_plan_factory.return_value = replace(
            plan,
            chapters=(
                LiveSequenceChapter("intro", ids[:1], ids[:1]),
                LiveSequenceChapter("chapter", ids[1:2], ids[1:]),
            ),
        )
        self.assertTrue(self.app.navigation.load_plan())
        self.app.navigation.cursor.anchor_event(ids[-1])
        self.picker = self.app.live_sequence_picker()

    def test_open_only_reads_current_page_and_skips_non_dialogue_events(self):
        store = self.app.dialogue_matcher.store
        with patch.object(store, "lines_for_ids", wraps=store.lines_for_ids) as fetch:
            dialog = StoryPositionDialog(self.picker, self.parent)
            fetch.assert_called_once_with((f"line-{PAGE_SIZE + 3}",))
        self.assertEqual(dialog.chapter.currentText(), "chapter")
        self.assertEqual(
            dialog.selected_choice().event_id, self.picker.current_event_id
        )
        self.assertFalse(dialog.next_page.isEnabled())
        self.assertTrue(dialog.previous.isEnabled())
        dialog.previous.click()
        self.assertEqual(dialog.lines.count(), PAGE_SIZE)
        self.assertEqual(dialog.selected_choice().event_id, "event-3")
        dialog.next_page.click()
        self.assertEqual(
            dialog.selected_choice().event_id, self.picker.current_event_id
        )
        dialog.chapter.setCurrentIndex(0)
        self.assertEqual(dialog.selected_choice().event_id, "event-1")
        self.assertIn("entry", dialog.lines.item(0).text())
        buddies = {label.buddy() for label in dialog.findChildren(QLabel)}
        for field in (dialog.chapter, dialog.search):
            self.assertIn(field, buddies)
            self.assertTrue(field.accessibleName())
            self.assertTrue(field.accessibleDescription())

    def test_search_uses_full_text_across_chapters_and_handles_changes_and_empty_results(
        self,
    ):
        dialog = StoryPositionDialog(self.picker, self.parent)
        dialog.search.setText("absent")
        self.assertFalse(dialog.choose.isEnabled())
        self.assertFalse(dialog.chapter.isEnabled())
        dialog.search.setText("HIDDEN ENDING")
        self.finish_search(dialog)
        self.assertEqual(dialog.selected_choice().event_id, "event-1")
        dialog.search.setText("nothing matches")
        self.finish_search(dialog)
        self.assertIsNone(dialog.selected_choice())
        self.assertFalse(dialog.choose.isEnabled())
        dialog.search.clear()
        self.assertTrue(dialog.chapter.isEnabled())
        self.assertEqual(
            dialog.selected_choice().event_id, self.picker.current_event_id
        )

    def test_search_paginates_without_losing_selection_when_more_results_arrive(self):
        dialog = StoryPositionDialog(self.picker, self.parent)
        dialog.search.setText("Chapter line")
        dialog._timer.stop()
        dialog._search_batch()
        dialog.lines.setCurrentRow(3)
        changed = QSignalSpy(dialog.lines.currentRowChanged)
        self.finish_search(dialog)
        self.assertEqual(changed.count(), 0)
        self.assertEqual(dialog.lines.count(), PAGE_SIZE)
        self.assertTrue(dialog.next_page.isEnabled())
        dialog.next_page.click()
        self.assertEqual(
            dialog.selected_choice().event_id, self.picker.current_event_id
        )

    def finish_search(self, dialog):
        for _ in range(4):
            if not dialog._timer.isActive():
                return
            dialog._timer.start(0)
            self.application.processEvents()
        self.assertFalse(dialog._timer.isActive())

    def test_stale_reply_and_cancellation_do_not_select_a_reused_event_id(self):
        self.app.dialog_handler = Mock()
        replacement, _ = self.fixture.controller(("Another story.", "Another line."))

        def reload_during_dialog():
            dialog = self.application.activeModalWidget()
            dialog.chapter.setCurrentIndex(0)
            self.app.dialogue_matcher = replacement.dialogue_matcher
            self.app.live_sequence_plan_factory.return_value = (
                replacement.navigation.plan
            )
            self.app.navigation.load_plan()
            dialog.choose.click()

        QTimer.singleShot(0, reload_during_dialog)
        self.assertFalse(choose_story_position(self.picker, self.parent))
        self.assertIsNone(self.app.navigation.cursor.current_event_id)
        QTimer.singleShot(0, lambda: self.application.activeModalWidget().reject())
        self.assertFalse(
            choose_story_position(self.app.live_sequence_picker(), self.parent)
        )
        self.app.dialog_handler.assert_not_called()

    def test_search_return_and_single_click_do_not_commit_the_first_result(self):
        dialog = StoryPositionDialog(self.picker, self.parent)
        dialog.show()
        self.addCleanup(dialog.close)
        dialog.search.setFocus()
        dialog.search.setText("Hidden ending")
        self.finish_search(dialog)
        self.assertTrue(dialog.choose.isEnabled())
        accepted = QSignalSpy(dialog.accepted)
        QTest.keyClick(dialog.search, Qt.Key.Key_Return)
        self.assertEqual(accepted.count(), 0)
        QTest.mouseClick(
            dialog.lines.viewport(),
            Qt.MouseButton.LeftButton,
            pos=dialog.lines.visualItemRect(dialog.lines.item(0)).center(),
        )
        self.assertEqual(accepted.count(), 0)
        dialog.lines.setFocus()
        QTest.keyClick(dialog.lines, Qt.Key.Key_Return)
        self.assertEqual(accepted.count(), 1)

    def test_accepting_the_line_commits_the_selected_event(self):
        def choose_line():
            dialog = self.application.activeModalWidget()
            dialog.previous.click()
            dialog.lines.setCurrentRow(1)
            dialog.choose.click()

        QTimer.singleShot(0, choose_line)
        self.assertTrue(choose_story_position(self.picker, self.parent))
        self.assertEqual(self.app.navigation.cursor.current_event_id, "event-4")
