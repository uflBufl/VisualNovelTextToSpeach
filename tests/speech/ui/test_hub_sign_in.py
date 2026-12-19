import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QDialog,
    QLabel,
)

from tests.error_logging_fixtures import isolated_application_error_log  # noqa: E402
from tests.qt_task_fixtures import ManualThreadPool  # noqa: E402
from vntts.huggingface_assets import AssetProgress  # noqa: E402
from vntts.speech.errors import TTSConfigurationError  # noqa: E402
from vntts.speech.ui.hub_sign_in import HubSignInPanel  # noqa: E402


class HubSignInPanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.enterContext(isolated_application_error_log())
        self.pool = ManualThreadPool()
        self.enterContext(
            patch("vntts.async_ui.QThreadPool.globalInstance", return_value=self.pool)
        )
        self.sign_in = self.enterContext(
            patch("vntts.speech.ui.hub_sign_in.sign_in_to_hub")
        )
        self.prepare = self.enterContext(
            patch("vntts.speech.ui.pocket_cloning.prepare_pocket_model")
        )
        self.browser = self.enterContext(
            patch(
                "vntts.speech.ui.hub_sign_in.QDesktopServices.openUrl",
                return_value=True,
            )
        )
        self.clipboard = Mock()
        self.enterContext(
            patch("vntts.ui_text.QApplication.clipboard", return_value=self.clipboard)
        )
        self.enterContext(
            patch("vntts.speech.ui.hub_sign_in.monotonic", return_value=100)
        )
        self.owner = QDialog()
        self.status = QLabel(self.owner)
        self.panel = HubSignInPanel(self.owner, status=self.status)
        self.addCleanup(self._close)

    def test_optional_sign_in_reuses_auto_copy_pending_and_safe_retry(self):
        self.panel.start()
        callbacks = self.pool.tasks[-1].function.keywords
        callbacks["authorize"]("https://huggingface.co/device", "OLD-CODE", 60)
        self.clipboard.setText.assert_called_once_with("OLD-CODE")
        self.browser.assert_called_once()
        self.assertTrue(self.panel.continue_button.isHidden())
        callbacks["progress"](AssetProgress("authorization", "Waiting for sign-in"))
        self.assertEqual(self.panel.code.text(), "OLD-CODE")
        self.assertEqual(self.status.text(), "Waiting for sign-in")
        old_cancel = self.panel.cancel_event
        self.panel.retry_button.click()
        self.assertTrue(old_cancel.is_set())
        self.assertTrue(self.panel.active)
        self.assertEqual(len(self.pool.tasks), 1)
        self.pool.run_next()
        self.assertIsNot(self.panel.cancel_event, old_cancel)
        callbacks["authorize"]("https://huggingface.co/device", "STALE", 60)
        self.assertEqual(self.panel.code.text(), "")
        current = self.pool.tasks[-1].function.keywords
        current["authorize"]("https://huggingface.co/device", "NEW-CODE", 60)
        self.assertEqual(self.panel.code.text(), "NEW-CODE")
        settled = []
        self.panel.settled.connect(settled.append)
        self.pool.run_next()
        self.assertEqual(settled, [True])
        self.assertEqual(self.panel.code.text(), "")
        self.assertIn("Signed in", self.status.text())
        self.assertTrue(self.panel.continue_button.isHidden())
        self.prepare.assert_not_called()
        self.assertNotIn("continue_event", self.sign_in.call_args.kwargs)

    def test_sign_in_failure_retry_and_cancel_ignore_late_callbacks(self):
        self.sign_in.side_effect = TTSConfigurationError("Sign-in was declined")
        self.panel.start()
        callbacks = self.pool.tasks[-1].function.keywords
        callbacks["authorize"]("https://huggingface.co/device", "CODE", 60)
        self.pool.run_next()
        self.assertIn("declined", self.status.text())
        self.assertEqual(self.panel.code.text(), "")
        self.assertFalse(self.panel.retry_button.isHidden())
        self.panel.retry_button.click()
        self.panel.cancel()
        callbacks["authorize"]("https://huggingface.co/device", "STALE", 60)
        callbacks["progress"](AssetProgress("authorization", "stale status"))
        self.assertEqual(self.panel.code.text(), "")
        self.assertNotIn("stale", self.status.text())
        self.pool.run_next()
        self.assertFalse(self.panel.active)
        self.assertTrue(self.panel.retry_button.isHidden())

    def _close(self):
        self.panel.cancel()
        while self.pool.tasks:
            self.pool.run_next()
        self.owner.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
