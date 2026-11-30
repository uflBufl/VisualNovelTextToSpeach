import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeySequence, QShortcut  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from vntts.game_window_picker import GameWindowPicker  # noqa: E402
from vntts.window_capture import WindowInfo  # noqa: E402


class GameWindowPickerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.host = QWidget()
        layout = QVBoxLayout(self.host)
        self.picker = GameWindowPicker()
        layout.addWidget(self.picker)
        self.other = QLineEdit()
        layout.addWidget(self.other)
        self.first = WindowInfo(7, "First game", 100)
        self.second = WindowInfo(8, "Other GAME", 101)
        self.duplicate = WindowInfo(9, "Other GAME", 102)
        self.picker.add_windows([self.first, self.second, self.duplicate])
        self.picker.addItem("Screen region", "screen")
        self.picker.setCurrentIndex(0)
        self.activated = []
        self.picker.activated.connect(self.activated.append)
        self.host.show()
        self.picker.setFocus()
        self.application.processEvents()

    def tearDown(self):
        self.picker.hidePopup()
        self.host.close()
        self.host.deleteLater()
        self.application.processEvents()

    def test_search_narrows_popup_without_committing_and_enter_uses_original_row(self):
        QTest.keyClicks(self.picker.lineEdit(), "oThEr")
        self.assertTrue(self.picker.view().isVisible())
        self.assertTrue(self.picker.view().isRowHidden(0))
        self.assertFalse(self.picker.view().isRowHidden(1))
        self.assertTrue(self.picker.view().isRowHidden(3))
        self.assertEqual(self.picker.selected_text(), "")
        self.assertEqual(self.activated, [])
        QTest.keyClick(self.picker.view(), Qt.Key.Key_Down)
        QTest.keyClick(self.picker.view(), Qt.Key.Key_Return)
        self.assertEqual(self.activated, [2])
        self.assertEqual(self.picker.currentData(), self.duplicate)
        self.assertEqual(self.picker.selected_text(), self.duplicate.title)
        self.assertFalse(self.picker.view().isVisible())

    def test_mouse_selection_preserves_window_data(self):
        QTest.keyClicks(self.picker.lineEdit(), "other")
        index = self.picker.model().index(1, 0)
        position = self.picker.view().visualRect(index).center()
        QTest.mouseClick(
            self.picker.view().viewport(), Qt.MouseButton.LeftButton, pos=position
        )
        self.assertEqual(self.activated, [1])
        self.assertEqual(self.picker.currentData(), self.second)

    def test_escape_and_focus_loss_restore_selection_without_activation(self):
        QTest.keyClicks(self.picker.lineEdit(), "missing")
        QTest.keyClick(self.picker.view(), Qt.Key.Key_Escape)
        self.assertEqual(self.picker.currentText(), self.first.title)
        self.other.setFocus()
        self.application.processEvents()
        self.assertEqual(self.picker.selected_text(), self.first.title)
        self.assertEqual(self.activated, [])

    def test_programmatic_selection_is_silent(self):
        changed = []
        self.picker.currentTextChanged.connect(changed.append)
        self.picker.setCurrentIndex(1)
        self.picker.setCurrentText("Saved game")
        self.assertEqual(changed, [])
        self.assertEqual(self.activated, [])
        self.assertEqual(self.picker.selected_text(), "Saved game")

    def test_manual_entry_survives_focus_loss_without_opening_popup(self):
        self.picker.set_manual_entry(True)
        self.picker.setCurrentText("")
        QTest.keyClicks(self.picker.lineEdit(), "Unavailable game")
        self.assertFalse(self.picker.view().isVisible())
        self.other.setFocus()
        self.application.processEvents()
        self.assertEqual(self.picker.selected_text(), "Unavailable game")
        self.assertEqual(self.activated, [])

    def test_duplicate_labels_and_identity_keep_the_original_title(self):
        self.assertIn("PID 101", self.picker.itemText(1))
        self.assertIn("window 8", self.picker.itemText(1))
        self.assertNotEqual(self.picker.itemText(1), self.picker.itemText(2))
        self.assertEqual(self.picker.find_window("fIRst GAME"), 0)
        self.assertEqual(self.picker.find_window("Other GAME"), -1)
        self.assertEqual(
            self.picker.find_window(WindowInfo(8, " other game ", 101, True)), 1
        )
        self.picker.setCurrentIndex(1)
        self.assertEqual(self.picker.selected_text(), "Other GAME")

    def test_popup_visibly_shrinks_and_empty_search_stays_uncommitted(self):
        self.picker.showPopup()
        initial_height = self.picker.view().window().height()
        QTest.keyClicks(self.picker.view(), "First")
        self.assertLess(self.picker.view().window().height(), initial_height)
        self.assertEqual(self.picker.selected_text(), "")
        self.picker.lineEdit().selectAll()
        QTest.keyClick(self.picker.lineEdit(), Qt.Key.Key_Backspace)
        self.assertEqual(self.picker.lineEdit().text(), "")
        self.assertEqual(self.picker.selected_text(), "")
        self.assertEqual(self.activated, [])

    def test_no_matching_rows_cannot_commit_hidden_selection(self):
        QTest.keyClicks(self.picker.lineEdit(), "missing")
        QTest.keyClick(self.picker.view(), Qt.Key.Key_Return)
        self.assertEqual(self.activated, [])
        self.assertEqual(self.picker.selected_text(), "")

    def test_refresh_rebuild_keeps_search_without_activation(self):
        def refresh():
            blocked = self.picker.blockSignals(True)
            self.picker.clear()
            self.picker.add_windows([self.first, self.second])
            self.picker.setCurrentIndex(0)
            self.picker.blockSignals(blocked)

        self.picker.popup_requested.connect(refresh)
        QTest.keyClicks(self.picker.lineEdit(), "other")
        self.assertEqual(self.picker.lineEdit().text(), "other")
        self.assertEqual(self.picker.selected_text(), "")
        self.assertTrue(self.picker.view().isRowHidden(0))
        QTest.keyClick(self.picker.view(), Qt.Key.Key_Return)
        self.assertEqual(self.activated, [1])
        self.assertEqual(self.picker.currentData(), self.second)

    def test_keyboard_open_does_not_change_selection(self):
        QTest.keyClick(self.picker, Qt.Key.Key_Down)
        self.assertTrue(self.picker.view().isVisible())
        self.assertEqual(self.picker.currentData(), self.first)
        self.assertEqual(self.activated, [])
        QTest.keyClick(self.picker.view(), Qt.Key.Key_Down)
        self.assertEqual(self.activated, [])
        QTest.keyClick(self.picker.view(), Qt.Key.Key_Return)
        self.assertEqual(self.activated, [1])

    def test_selected_window_excludes_manual_draft_and_unknown_titles(self):
        self.assertEqual(self.picker.selected_window(), self.first)
        QTest.keyClicks(self.picker.lineEdit(), "other")
        self.assertIsNone(self.picker.selected_window())
        self.picker.hidePopup()
        self.picker.setCurrentText("missing")
        self.assertEqual(self.picker.currentIndex(), -1)
        self.assertIsNone(self.picker.selected_window())
        self.picker.setCurrentText("Other GAME")
        self.assertEqual(self.picker.currentIndex(), -1)
        self.assertIsNone(self.picker.selected_window())
        self.picker.setCurrentText("FIRST GAME")
        self.assertEqual(self.picker.currentIndex(), 0)
        self.assertEqual(self.picker.selected_window(), self.first)
        self.picker.set_manual_entry(True)
        self.assertIsNone(self.picker.selected_window())

    def test_refresh_lost_native_identity_stays_empty_with_manual_recovery(self):
        for failed in (False, True):
            with self.subTest(failed=failed):
                self.picker.setCurrentIndex(0)

                def loader():
                    if failed:
                        raise OSError("permission")
                    return []

                message = self.picker.refresh_windows(loader)
                self.assertEqual(self.picker.selected_text(), "")
                self.assertIsNone(self.picker.selected_window())
                self.assertIn("unavailable", message)
                self.assertIn("exact window title", message)
                QTest.keyClicks(self.picker.lineEdit(), "Manual game")
                self.assertEqual(self.picker.selected_text(), "Manual game")
                self.assertFalse(self.picker.view().isVisible())
                self.picker.add_windows([self.first])
                self.picker.set_manual_entry(False)

    def test_search_supports_editor_commands_and_tab_without_committing(self):
        QTest.keyClicks(self.picker.lineEdit(), "other")
        QTest.keySequence(
            self.picker.view(), QKeySequence(QKeySequence.StandardKey.SelectAll)
        )
        self.assertEqual(self.picker.lineEdit().selectedText(), "other")
        QTest.keySequence(
            self.picker.view(), QKeySequence(QKeySequence.StandardKey.Copy)
        )
        self.assertEqual(self.application.clipboard().text(), "other")
        QTest.keyClick(self.picker.view(), Qt.Key.Key_Backspace)
        self.assertEqual(self.picker.lineEdit().text(), "")
        QTest.keySequence(
            self.picker.view(), QKeySequence(QKeySequence.StandardKey.Paste)
        )
        self.assertEqual(self.picker.lineEdit().text(), "other")
        QTest.keyClick(self.picker.view(), Qt.Key.Key_Tab)
        self.host.activateWindow()
        self.application.processEvents()
        self.assertTrue(self.other.hasFocus())
        self.assertFalse(self.picker.view().isVisible())
        self.assertEqual(self.activated, [])
        self.assertEqual(self.picker.selected_window(), self.first)

    def test_filtering_does_not_swallow_unrelated_application_shortcut(self):
        triggered = []
        shortcut = QShortcut(QKeySequence("Ctrl+R"), self.host)
        shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        shortcut.activated.connect(lambda: triggered.append(True))
        self.host.activateWindow()
        self.application.processEvents()
        QTest.keyClicks(self.picker.lineEdit(), "other")
        QTest.keySequence(self.picker.view(), QKeySequence("Ctrl+R"))
        self.application.processEvents()
        self.assertEqual(triggered, [True])
        self.assertEqual(self.activated, [])

    def test_native_destruction_of_opened_picker_does_not_access_destroyed_editor(self):
        picker = GameWindowPicker()
        picker.add_windows([self.first])
        picker.setCurrentIndex(0)
        picker.show()
        picker.showPopup()
        editor = picker.lineEdit()
        editor.deleteLater()
        QCoreApplication.sendPostedEvents(editor, QEvent.Type.DeferredDelete)
        picker.hidePopup()
        picker.deleteLater()
        QCoreApplication.sendPostedEvents(picker, QEvent.Type.DeferredDelete)

    def test_open_refreshes_once_and_typing_keeps_query(self):
        refreshed = []
        self.picker.popup_requested.connect(lambda: refreshed.append(True))
        QTest.keyClicks(self.picker.lineEdit(), "other")
        self.assertEqual(refreshed, [True])
        self.assertEqual(self.picker.lineEdit().text(), "other")
        self.assertEqual(self.activated, [])


if __name__ == "__main__":
    unittest.main()
