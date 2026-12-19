import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QWidget  # noqa: E402

from tests.qt_task_fixtures import (  # noqa: E402
    ManualThreadPool,
    flush_deferred_deletes,
)
from vntts.speech.ui.hub_account import HubAccount  # noqa: E402


class HubAccountTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.pool = ManualThreadPool()
        self.enterContext(
            patch("vntts.async_ui.QThreadPool.globalInstance", return_value=self.pool)
        )
        self.enterContext(patch("vntts.speech.ui.hub_sign_in.sign_in_to_hub"))
        self.enterContext(
            patch(
                "vntts.speech.ui.hub_account.hub_account_status",
                return_value="anonymous",
            )
        )
        self.account = HubAccount(self.app)
        self.owner = QDialog()
        self.addCleanup(self._close)

    def _close(self):
        self.account.shutdown()
        while self.pool.tasks:
            self.pool.run_next()
        self.account.deleteLater()
        self.owner.deleteLater()
        flush_deferred_deletes()

    def test_closing_catalog_window_cancels_the_child_panels_login(self):
        catalog = QWidget(self.owner)
        self.owner.show()
        self.account.sign_in(catalog)
        dialog = self.account.dialog
        self.assertEqual(dialog.windowModality(), Qt.WindowModality.WindowModal)
        self.owner.close()
        self.assertTrue(dialog.panel.cancel_event.is_set())
        self.assertFalse(dialog.isVisible())
        self.assertTrue(self.account.busy)
        self.pool.run_next()
        self.assertFalse(self.account.busy)

    def test_destroyed_owner_cannot_release_login_before_the_worker_exits(self):
        catalog = QWidget(self.owner)
        self.account.sign_in(catalog)
        callbacks = self.pool.tasks[0].function.keywords
        catalog.deleteLater()
        flush_deferred_deletes()
        self.assertTrue(callbacks["cancel_event"].is_set())
        self.assertIsNone(self.account.dialog)
        self.assertTrue(self.account.busy)
        self.account.sign_in(self.owner)
        self.assertEqual(len(self.pool.tasks), 1)
        with (
            patch("vntts.speech.ui.hub_sign_in.QDesktopServices.openUrl") as browser,
            patch("vntts.speech.ui.hub_sign_in.copy_text") as copy,
        ):
            callbacks["authorize"]("https://huggingface.co/device", "EXPIRED", 60)
            self.pool.run_next()
            browser.assert_not_called()
            copy.assert_not_called()
        self.assertFalse(self.account.busy)
        self.account.sign_in(self.owner)
        self.assertTrue(self.account.dialog.panel.active)

    def test_retired_dialog_cannot_clear_a_replacement_started_during_settlement(self):
        self.account.sign_in(self.owner)
        original = self.account.dialog

        def reopen(active):
            if not active:
                original.reject()
                self.account.sign_in(self.owner)

        original.panel.runner.activeChanged.connect(reopen)
        self.pool.run_next()
        replacement = self.account.dialog
        self.assertIsNot(replacement, original)
        self.assertTrue(replacement.panel.active)
        flush_deferred_deletes()
        self.assertIs(self.account.dialog, replacement)
        self.pool.run_next()
        self.assertEqual(replacement.close_button.text(), "Close")
        self.assertTrue(self.account.busy)
        replacement.reject()
        self.assertFalse(self.account.busy)
