import os
import unittest
from threading import Event, Thread
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, QThread  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QDialog,
    QLabel,
    QToolButton,
    QVBoxLayout,
)
from shiboken6 import isValid  # noqa: E402

from tests.error_logging_fixtures import isolated_application_error_log  # noqa: E402
from tests.pocket_model_fixtures import pocket_model_readiness  # noqa: E402
from tests.qt_task_fixtures import ManualThreadPool  # noqa: E402
from vntts.huggingface_assets import AssetProgress  # noqa: E402
from vntts.model_download_ui import (  # noqa: E402
    POCKET_CLONING,
    ModelSetup,
)
from vntts.pocket_setup_ui import HubSignInPanel  # noqa: E402
from vntts.speech.errors import TTSConfigurationError  # noqa: E402
from vntts.speech.ui.download import ModelDownloadPanel  # noqa: E402


class PocketCloningPanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.enterContext(isolated_application_error_log())
        self.readiness = self.enterContext(pocket_model_readiness(False))
        self.pool = ManualThreadPool()
        self.enterContext(
            patch("vntts.async_ui.QThreadPool.globalInstance", return_value=self.pool)
        )
        self.browser = self.enterContext(
            patch("vntts.pocket_setup_ui.QDesktopServices.openUrl", return_value=True)
        )
        self.clipboard = Mock()
        self.enterContext(
            patch("vntts.ui_text.QApplication.clipboard", return_value=self.clipboard)
        )
        self.prepare = self.enterContext(
            patch("vntts.pocket_setup_ui.prepare_pocket_model")
        )
        self.enterContext(patch("vntts.pocket_setup_ui.monotonic", return_value=100))
        self.owner = QDialog()
        self.setup = ModelSetup(self.owner)
        self.setup.backend = POCKET_CLONING
        self.download_panel = ModelDownloadPanel(self.setup, self.owner)
        self.panel = self.download_panel.cloning
        self.setup._cloning_panel = self.panel
        self.status = self.download_panel.phase_label
        self.progress = self.download_panel.progress
        layout = QVBoxLayout(self.owner)
        layout.addWidget(self.download_panel)
        self.addCleanup(self._delete_owner)

    def test_uses_shared_status_and_progress_and_waits_for_explicit_start(self):
        self.assertEqual(self.pool.tasks, [])
        self.assertFalse(self.panel.active)
        self.assertIs(self.panel.status, self.status)
        self.assertEqual(self.owner.findChildren(type(self.progress)), [self.progress])
        self.assertIsInstance(self.panel.copy_button, QToolButton)
        self.assertEqual(self.panel.copy_button.text(), "")
        self.assertFalse(self.panel.copy_button.icon().isNull())
        self.assertEqual(self.panel.copy_button.toolTip(), "Copy sign-in code")
        self.assertEqual(self.panel.copy_button.accessibleName(), "Copy sign-in code")

    def test_copies_raw_new_code_before_browser_once_and_manual_copy_remains(self):
        events = []
        self.clipboard.setText.side_effect = lambda text: events.append(("copy", text))
        self.browser.side_effect = lambda url: (
            events.append(("browser", url.toString(), QThread.currentThread())) or True
        )
        callbacks = self._start()
        with patch("vntts.pocket_setup_ui.monotonic", return_value=100):
            callbacks["authorize"]("https://huggingface.co/device", "ABCD-EFGH", 65)
        deadline = self.panel._code_deadline
        self.assertEqual(
            events,
            [
                ("copy", "ABCD-EFGH"),
                ("browser", "https://huggingface.co/device", self.application.thread()),
            ],
        )
        self.assertEqual(self.panel.countdown.text(), "Expires in 1:05")
        self.assertEqual(self.panel.code.text(), "ABCD-EFGH")
        self.assertTrue(self.progress.isHidden())
        self.assertEqual(self.panel.retry_button.text(), "Get new code")
        self.assertFalse(self.panel.retry_button.isHidden())
        self.assertFalse(self.panel.copy_button.isHidden())
        callbacks["authorize"]("https://huggingface.co/device", "ABCD-EFGH", 65)
        self.clipboard.setText.assert_called_once_with("ABCD-EFGH")
        self.panel.browser_button.click()
        self.assertEqual(self.panel._code_deadline, deadline)
        self.clipboard.setText.assert_called_once_with("ABCD-EFGH")
        self.panel.copy_button.click()
        self.assertEqual(self.clipboard.setText.call_args.args, ("ABCD-EFGH",))
        self.assertEqual(self.clipboard.setText.call_count, 2)

    def test_browser_failure_keeps_pending_code_actions(self):
        self.browser.return_value = False
        callbacks = self._start()
        callbacks["authorize"]("https://huggingface.co/device", "ABCD-EFGH", 60)
        callbacks["progress"](AssetProgress("authorization", "Waiting for sign-in"))
        self.assertIn("https://huggingface.co/device", self.status.text())
        self.assertFalse(self.panel.copy_button.isHidden())
        self.assertFalse(self.panel.retry_button.isHidden())
        self.assertFalse(self.panel.browser_button.isHidden())
        self.assertFalse(self.panel.countdown.isHidden())
        self.browser.return_value = True
        self.panel.browser_button.click()
        self.assertNotIn("Unable to open", self.status.text())
        self.clipboard.setText.assert_called_once_with("ABCD-EFGH")

    def test_browser_only_error_keeps_pending_sign_in_recoverable_with_a_new_code(self):
        callbacks = self._start()
        callbacks["authorize"]("https://huggingface.co/device", "OLD-CODE", 60)
        callbacks["progress"](
            AssetProgress(
                "authorization",
                "If the browser says this code is already being used, click Get new code.",
            )
        )
        self.assertIn("already being used", self.status.text())
        self.assertEqual(self.panel.code.text(), "OLD-CODE")
        self.assertEqual(self.panel.retry_button.text(), "Get new code")
        self.assertFalse(self.panel.copy_button.isHidden())
        self.assertFalse(self.panel.browser_button.isHidden())
        self.assertTrue(self.progress.isHidden())
        self.assertTrue(self.panel._code_timer.isActive())
        previous = self.panel.cancel_event
        self.panel.retry_button.click()
        self.assertTrue(previous.is_set())
        self.assertTrue(self.panel.active)
        self.pool.run_next()
        self.assertIsNot(self.panel.cancel_event, previous)
        callbacks["progress"](AssetProgress("authorization", "stale pending status"))
        self.assertNotIn("stale", self.status.text())
        current = self._start()
        current["authorize"]("https://huggingface.co/device", "NEW-CODE", 60)
        self.assertEqual(self.panel.code.text(), "NEW-CODE")

    def test_terminal_sign_in_failure_clears_the_code_and_offers_retry_immediately(
        self,
    ):
        for reason in ("sign-in was declined", "sign-in code expired"):
            with self.subTest(reason=reason):

                def prepare(*, authorize, progress, **_kwargs):
                    authorize("https://huggingface.co/device", "OLD-CODE", 60)
                    progress(AssetProgress("authorization", "Waiting for sign-in"))
                    raise RuntimeError(f"Hugging Face {reason}")

                self.prepare.side_effect = prepare
                self.panel.start()
                self.pool.run_next()
                self.assertFalse(self.panel.active)
                self.assertIn(reason, self.status.text())
                self._assert_no_code_actions()
                self.assertFalse(self.panel.retry_button.isHidden())
                self.assertEqual(self.panel.retry_button.text(), "Retry")

    def test_countdown_expires_and_offers_fresh_code_without_stale_actions(self):
        callbacks = self._start()
        with patch("vntts.pocket_setup_ui.monotonic", return_value=100):
            callbacks["authorize"]("https://huggingface.co/device", "ABCD-EFGH", 65)
        with patch("vntts.pocket_setup_ui.monotonic", return_value=102):
            self.panel._update_countdown()
        self.assertEqual(self.panel.countdown.text(), "Expires in 1:03")
        with patch("vntts.pocket_setup_ui.monotonic", return_value=165):
            self.panel._update_countdown()
        self.assertFalse(self.panel.cancel_event.is_set())
        self.assertIn("expired", self.status.text())
        self._assert_no_code_actions()
        self.assertFalse(self.panel.retry_button.isHidden())
        self.assertEqual(self.panel.retry_button.text(), "Get new code")
        self.assertFalse(self.panel._code_timer.isActive())
        self.pool.run_next()
        self.panel.retry_button.click()
        self.assertTrue(self.panel.active)
        self.assertFalse(self.panel.cancel_event.is_set())

    def test_renew_waits_for_worker_retirement_and_ignores_all_old_signals(self):
        release = Event()
        old_callbacks = []
        retired = Event()
        settled = []
        self.panel.settled.connect(lambda: settled.append(True))

        def prepare(**arguments):
            old_callbacks.append(arguments)
            arguments["authorize"]("https://huggingface.co/device", "OLD-CODE", 60)
            try:
                self.assertTrue(arguments["cancel_event"].wait(3))
                self.assertTrue(release.wait(3))
                arguments["authorize"]("https://huggingface.co/device", "LATE-CODE", 60)
                arguments["progress"](
                    AssetProgress("downloading", "late download", percent=99)
                )
            finally:
                retired.set()

        self.prepare.side_effect = prepare
        self.panel.start()
        thread = Thread(target=self.pool.run_next)
        thread.start()
        try:
            self._wait_until(lambda: self.panel._code_value == "OLD-CODE")
            old_cancel = self.panel.cancel_event
            old_continue = self.panel.continue_event
            self.panel.retry_button.click()
            self.assertTrue(old_cancel.is_set())
            self.assertTrue(self.panel.active)
            self.assertEqual(self.pool.tasks, [])
            self.assertEqual(settled, [])
            self.assertIn("Stopping", self.status.text())
            self._assert_no_code_actions()
            self.panel._retry()
            self.assertEqual(self.pool.tasks, [])
            release.set()
            thread.join(3)
            self.assertFalse(thread.is_alive())
            self._wait_until(lambda: bool(self.pool.tasks))
            self.assertTrue(retired.is_set())
            self.assertIsNot(self.panel.cancel_event, old_cancel)
            self.assertIsNot(self.panel.continue_event, old_continue)
            self.assertEqual(settled, [])
            old_callbacks[0]["authorize"]("https://huggingface.co/device", "STALE", 60)
            old_callbacks[0]["progress"](
                AssetProgress("downloading", "stale status", percent=99)
            )
            old_callbacks[0]["progress"](
                AssetProgress("authorization", "stale browser error")
            )
            self.assertEqual(
                self.status.text(), "Preparing the original Pocket model..."
            )
            self.assertEqual(self.browser.call_count, 1)
            self.prepare.side_effect = None
            self.readiness.return_value = True
            self.pool.run_next()
            self.assertEqual(settled, [True])
        finally:
            release.set()
            self.panel.cancel()
            thread.join(3)

    def test_terms_download_and_ready_clear_code_and_update_shared_progress(self):
        callbacks = self._start()
        ready = []
        self.panel.settled.connect(ready.append)
        callbacks["authorize"]("https://huggingface.co/device", "ABCD-EFGH", 60)
        callbacks["authorize"]("https://huggingface.co/kyutai/pocket-tts", "", 0)
        self._assert_no_code_actions(browser=False)
        self.assertTrue(self.panel.retry_button.isHidden())
        self.assertFalse(self.panel.continue_button.isHidden())
        self.panel.continue_button.click()
        self.assertTrue(self.panel.continue_event.is_set())
        self.assertTrue(self.panel.continue_button.isHidden())
        callbacks["progress"](
            AssetProgress(
                "downloading", "Downloading original model", model_bytes=(37, 100)
            )
        )
        self._assert_no_code_actions()
        self.assertEqual(self.status.text(), "Downloading model files")
        self.assertEqual((self.progress.minimum(), self.progress.maximum()), (0, 100))
        self.assertEqual(self.progress.value(), 37)
        callbacks["progress"](AssetProgress("runtime", "Verifying downloaded files"))
        self.assertEqual((self.progress.minimum(), self.progress.maximum()), (0, 0))
        self.readiness.return_value = True
        self.pool.run_next()
        self.assertEqual(ready, [True])
        self.assertIn("ready", self.status.text())
        self._assert_no_code_actions()
        self.assertTrue(self.progress.isHidden())
        self.assertTrue(self.panel.retry_button.isHidden())
        self._assert_no_transfer_progress()

    def test_shared_byte_labels_reset_for_auth_runtime_retry_and_cancellation(self):
        callbacks = self._start()
        activity = AssetProgress(
            "downloading", "Downloading original model", model_bytes=(1024, 4096)
        )

        def downloading():
            callbacks["progress"](activity)
            self.assertEqual(self.progress.value(), 25)
            self.assertEqual(
                self.download_panel.progress_amount.text(), "1 KiB / 4 KiB"
            )
            self.assertEqual(self.download_panel.progress_caption.text(), "3 KiB left")
            self.assertFalse(self.download_panel.progress_labels.isHidden())
            self.assertEqual(
                self.progress.accessibleDescription(), "1 KiB / 4 KiB 3 KiB left"
            )

        downloading()
        callbacks["authorize"]("https://huggingface.co/device", "ABCD-EFGH", 60)
        self._assert_no_transfer_progress()
        downloading()
        callbacks["authorize"]("https://huggingface.co/kyutai/pocket-tts", "", 0)
        self._assert_no_transfer_progress()
        self.panel.continue_button.click()
        self._assert_no_transfer_progress()
        downloading()
        callbacks["progress"](AssetProgress("runtime", "Verifying downloaded files"))
        self._assert_no_transfer_progress()
        self.assertEqual(self.progress.maximum(), 0)
        downloading()
        self.panel._retry()
        self._assert_no_transfer_progress()
        self.pool.run_next()
        callbacks = self.pool.tasks[-1].function.keywords
        self._assert_no_transfer_progress()
        downloading()
        self.panel.cancel()
        self._assert_no_transfer_progress()
        self.pool.run_next()
        self._assert_no_transfer_progress()
        self.assertTrue(self.progress.isHidden())

    def test_ready_event_clears_transfer_progress_before_worker_finishes(self):
        callbacks = self._start()
        callbacks["progress"](
            AssetProgress("downloading", "Downloading model", model_bytes=(4096, 4096))
        )
        callbacks["progress"](AssetProgress("ready", "Pocket model is ready"))
        self._assert_no_transfer_progress()
        self.assertTrue(self.progress.isHidden())

    def test_authorization_success_clears_pending_code_before_download(self):
        callbacks = self._start()
        callbacks["authorize"]("https://huggingface.co/device", "ABCD-EFGH", 60)
        callbacks["progress"](
            AssetProgress("runtime", "Preparing Pocket model files...")
        )
        self._assert_no_code_actions()
        self.assertTrue(self.panel.retry_button.isHidden())
        self.assertFalse(self.panel._code_timer.isActive())

    def test_authorization_can_succeed_after_local_countdown_reaches_zero(self):
        callbacks = self._start()
        callbacks["authorize"]("https://huggingface.co/device", "ABCD-EFGH", 60)
        with patch("vntts.pocket_setup_ui.monotonic", return_value=160):
            self.panel._update_countdown()
        self.assertFalse(self.panel.cancel_event.is_set())
        callbacks["progress"](
            AssetProgress("runtime", "Preparing Pocket model files...")
        )
        self.assertEqual(self.status.text(), "Preparing Pocket model files...")
        self.readiness.return_value = True
        self.pool.run_next()
        self.assertIn("ready", self.status.text())

    def test_failure_retries_in_place_and_ignores_late_failed_attempt_callbacks(self):
        callbacks = self._start()
        callbacks["progress"](
            AssetProgress("downloading", "Downloading model", model_bytes=(1024, 4096))
        )
        self.prepare.side_effect = ValueError("Account does not have model access")
        self.pool.run_next()
        self.assertIn("does not have model access", self.status.text())
        self._assert_no_transfer_progress()
        self.assertFalse(self.panel.retry_button.isHidden())
        failure = self.status.text()
        callbacks["authorize"]("https://huggingface.co/device", "OLD", 60)
        callbacks["progress"](AssetProgress("downloading", "late progress", percent=10))
        self.assertEqual(self.status.text(), failure)
        self.browser.assert_not_called()
        old_cancel = self.panel.cancel_event
        self.panel.retry_button.click()
        self.assertTrue(old_cancel.is_set())
        self.assertIsNot(self.panel.cancel_event, old_cancel)
        callbacks["authorize"]("https://huggingface.co/device", "OLD", 60)
        self.assertEqual(self.status.text(), "Preparing the original Pocket model...")
        self.browser.assert_not_called()
        self.prepare.side_effect = None
        self.pool.run_next()
        self.assertIn("did not finish", self.status.text())
        self.assertFalse(self.panel.retry_button.isHidden())

    def test_cancel_waits_for_real_worker_exit_and_prevents_queued_renew(self):
        callbacks = self._start()
        settled = []
        self.panel.settled.connect(lambda: settled.append(True))
        callbacks["authorize"]("https://huggingface.co/device", "ABCD-EFGH", 60)
        self.panel.retry_button.click()
        self.panel.cancel()
        self.assertTrue(self.panel.active)
        self.assertEqual(settled, [])
        callbacks["progress"](AssetProgress("downloading", "late download", percent=50))
        callbacks["authorize"]("https://huggingface.co/device", "LATE", 60)
        self.pool.run_next()
        self.assertFalse(self.panel.active)
        self.assertEqual(settled, [True])
        self.assertEqual(self.pool.tasks, [])
        self._assert_no_code_actions()
        self.assertEqual(self.browser.call_count, 1)

    def test_deleting_owner_cancels_and_ignores_late_worker_updates(self):
        callbacks = self._start()
        cancel_event = self.panel.cancel_event
        self.owner.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertTrue(cancel_event.is_set())
        callbacks["authorize"]("https://huggingface.co/device", "LATE", 60)
        callbacks["progress"](AssetProgress("downloading", "late download", percent=50))
        self.pool.run_next()
        self.application.processEvents()
        self.browser.assert_not_called()
        self.clipboard.setText.assert_not_called()

    def _start(self):
        self.panel.start()
        return self.pool.tasks[-1].function.keywords

    def _assert_no_code_actions(self, *, browser=True):
        self.assertEqual(self.panel.code.text(), "")
        self.assertTrue(self.panel.code.isHidden())
        self.assertTrue(self.panel.copy_button.isHidden())
        self.assertTrue(self.panel.countdown.isHidden())
        if browser:
            self.assertTrue(self.panel.browser_button.isHidden())

    def _assert_no_transfer_progress(self):
        self.assertEqual(self.download_panel.progress_amount.text(), "")
        self.assertEqual(self.download_panel.progress_caption.text(), "")
        self.assertTrue(self.download_panel.progress_labels.isHidden())
        self.assertEqual(self.progress.accessibleDescription(), "")

    def _delete_owner(self):
        if isValid(self.owner):
            self.panel.cancel()
            while self.pool.tasks:
                self.pool.run_next()
            self.owner.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def _wait_until(self, predicate):
        for _ in range(300):
            if predicate():
                return
            QTest.qWait(10)
        self.fail("Pocket setup did not update")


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
        self.sign_in = self.enterContext(patch("vntts.pocket_setup_ui.sign_in_to_hub"))
        self.prepare = self.enterContext(
            patch("vntts.pocket_setup_ui.prepare_pocket_model")
        )
        self.browser = self.enterContext(
            patch("vntts.pocket_setup_ui.QDesktopServices.openUrl", return_value=True)
        )
        self.clipboard = Mock()
        self.enterContext(
            patch("vntts.ui_text.QApplication.clipboard", return_value=self.clipboard)
        )
        self.enterContext(patch("vntts.pocket_setup_ui.monotonic", return_value=100))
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
