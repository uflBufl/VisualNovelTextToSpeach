import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from tests.qt_task_fixtures import ManualThreadPool  # noqa: E402
from vntts.data_folder_ui import DataFolderPanel  # noqa: E402
from vntts.storage import (  # noqa: E402
    StorageItem,
    StorageReport,
    cleanup_pending,
    scheduled_cleanup,
)
from vntts.storage_ui import StorageDialog  # noqa: E402


class StorageDialogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve() / "data"
        self.enterContext(
            patch(
                "vntts.application_directories.default_data_directory",
                return_value=self.root,
            )
        )
        self.pool = ManualThreadPool()

    def dialog(self):
        dialog = StorageDialog(self.root, thread_pool=self.pool)
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.reject)
        self.pool.run_next()
        self.application.processEvents()
        return dialog

    def test_on_demand_preview_confirm_reopen_and_undo(self):
        audio = self.root / "audio-cache/live.wav"
        audio.parent.mkdir(parents=True)
        audio.write_bytes(b"saved audio")
        panel = DataFolderPanel()
        self.addCleanup(panel.deleteLater)
        with patch("vntts.storage_ui.inspect_storage") as scan:
            panel._refresh_pending()
            scan.assert_not_called()
        dialog = self.dialog()
        self.assertFalse(dialog.remove.isEnabled())
        dialog.checks["live"].setCheckState(Qt.CheckState.Checked)
        self.assertIn("11 B", dialog.estimate.text())
        self.assertTrue(dialog.remove.isEnabled())

        def dismiss():
            self.application.activeModalWidget().reject()

        QTimer.singleShot(0, dismiss)
        dialog.remove.click()
        self.assertFalse(cleanup_pending())
        review = []

        def confirm():
            box = self.application.activeModalWidget()
            review.append(
                (
                    box.detailedText(),
                    box.defaultButton()
                    == box.button(QMessageBox.StandardButton.Cancel),
                )
            )
            for button in box.buttons():
                if box.buttonRole(button) == QMessageBox.ButtonRole.DestructiveRole:
                    button.click()
                    return
            box.reject()

        QTimer.singleShot(0, confirm)
        dialog.remove.click()
        self.assertEqual(review, [("Live speech cache\nSpeech from Reading", True)])
        self.assertEqual(set(scheduled_cleanup()), {"live"})
        self.assertTrue(audio.exists())
        pending = self.dialog()
        self.assertEqual(pending.checks["live"].checkState(), Qt.CheckState.Checked)
        self.assertTrue(pending.remove.isHidden())
        panel._refresh_pending()
        self.assertTrue(panel.move_button.isHidden())
        self.assertEqual(panel.undo_button.text(), "Undo cleanup")
        panel.undo_button.click()
        self.assertFalse(cleanup_pending())
        self.assertTrue(panel.pending.isHidden())
        self.assertFalse(panel.move_button.isHidden())
        self.assertTrue(audio.exists())

    def test_complete_sets_and_selection_dependent_estimate(self):
        first = StorageItem(
            "a", "Story", "Game", ("Story · Part 1", "Story · Part 2"), 1024, (), "id"
        )
        second = StorageItem("b", "Later", "Game", ("Later · Part 1",), 1024, (), "id2")
        report = StorageReport(
            (first, second), {"Story audio": 1024}, {frozenset({"a", "b"}): 1024}, {}, 0
        )
        with patch("vntts.storage_ui.inspect_storage", return_value=report):
            dialog = self.dialog()
        self.assertEqual(
            dialog.contents.toPlainText().splitlines(), list(first.contents)
        )
        dialog.checks["a"].setCheckState(Qt.CheckState.Checked)
        self.assertIn("0 B", dialog.estimate.text())
        dialog.table.setCurrentCell(1, 0)
        self.assertEqual(dialog.contents.toPlainText(), second.contents[0])
        dialog.checks["b"].setCheckState(Qt.CheckState.Checked)
        self.assertIn("1.0 KiB", dialog.estimate.text())

    def test_empty_and_failed_scans_offer_no_cleanup(self):
        dialog = self.dialog()
        self.assertFalse(dialog.remove.isEnabled())
        self.assertIn("No saved audio", dialog.notice.text())
        with (
            self.assertLogs("vntts.async_ui", level="ERROR"),
            patch("vntts.storage_ui.inspect_storage", side_effect=OSError("busy")),
        ):
            failed = self.dialog()
        self.assertFalse(failed.remove.isEnabled())
        self.assertIn("busy", failed.notice.text())
