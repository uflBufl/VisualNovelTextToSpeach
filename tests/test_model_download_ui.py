import os
import unittest
from itertools import pairwise
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QComboBox,
    QDialog,
    QFrame,
    QLabel,
    QPushButton,
    QScrollArea,
)

from tests.pocket_model_fixtures import pocket_model_readiness  # noqa: E402
from tests.qt_task_fixtures import (  # noqa: E402
    ManualThreadPool,
    destruction_threads,
    flush_deferred_deletes,
)
from vntts.huggingface_assets import AssetProgress, SnapshotSize  # noqa: E402
from vntts.model_activity import begin_model_activity  # noqa: E402
from vntts.model_download_ui import ModelSetup  # noqa: E402
from vntts.release_backends import (  # noqa: E402
    FISH_DRAMA_CHOICE,
    POCKET_18M_MODEL,
    SPEECH_MODEL_LABELS,
    speech_model_choice,
)
from vntts.settings import AppSettings  # noqa: E402
from vntts.speech.backends.fish.model import LICENSE_URL  # noqa: E402
from vntts.speech.backends.pocket.model import PocketPublicAssetsStatus  # noqa: E402
from vntts.speech.backends.qwen.model import QwenAssetsStatus  # noqa: E402
from vntts.speech.catalog import (  # noqa: E402
    DEFAULT_XTTS,
    SpeechModelDetails,
    SpeechModelMemory,
    SpeechModelThroughput,
)
from vntts.speech.errors import TTSConfigurationError  # noqa: E402
from vntts.speech.model_choices import (  # noqa: E402
    COQUI_BACKEND,
    MOSS_BACKEND,
    POCKET_BACKEND,
    POCKET_CLONING,
    POCKET_CLONING_CHOICES,
    QWEN_BACKEND,
)
from vntts.speech.ui.catalog import ModelCatalogPanel, ReadingModelDialog  # noqa: E402
from vntts.speech.ui.download import ModelDownloadPanel  # noqa: E402
from vntts.speech.ui.pocket_setup import PocketSetupControl  # noqa: E402
from vntts.ui_text import make_text_copyable  # noqa: E402


class ModelDownloadUITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(flush_deferred_deletes)
        self.hub_account = self.enterContext(
            patch(
                "vntts.speech.ui.hub_account.hub_account_status",
                return_value="anonymous",
            )
        )
        self.hub_token = self.enterContext(
            patch(
                "vntts.speech.model_operations.hub_download_token", return_value=False
            )
        )
        self.enterContext(
            patch(
                "vntts.speech.model_readiness.packaged_speech_backend_available",
                side_effect=lambda backend: backend in SPEECH_MODEL_LABELS,
            )
        )
        self.qwen_status = self.enterContext(
            patch(
                "vntts.speech.backends.qwen.model.qwen_assets_status",
                return_value=QwenAssetsStatus(False, "Missing files"),
            )
        )
        self.enterContext(patch("vntts.speech.backends.qwen.model.ensure_qwen_runtime"))

    def test_catalogue_hugging_face_status_is_local_and_controls_owned_login(self):
        setup = self.make_setup()
        owner = self.make_owner()
        with (
            patch("vntts.speech.catalog.speech_catalog_entries", return_value={}),
            patch("vntts.speech.ui.hub_account.sign_out_of_hub") as sign_out,
        ):
            panel = ModelCatalogPanel(setup, owner)
            self.assertEqual(panel.hub_status.text(), "Hugging Face")
            self.assertEqual(panel.hub_button.text(), "Sign in…")
            hint = panel.hub_button.toolTip()
            self.assertIn("Optional", hint)
            self.assertIn("request limits", hint)
            self.assertEqual(panel.hub_button.accessibleDescription(), hint)
            self.hub_token.assert_not_called()
            self.hub_account.return_value = "signed-in"
            setup.hub_account_changed.emit()
            self.assertEqual(panel.hub_button.text(), "Sign out")
            self.assertNotEqual(panel.hub_button.accessibleDescription(), hint)
            sign_out.side_effect = lambda: setattr(
                self.hub_account, "return_value", "anonymous"
            )
            panel.hub_button.click()
            sign_out.assert_called_once_with()
            self.assertEqual(panel.hub_status.text(), "Hugging Face")
            self.assertEqual(panel.hub_button.text(), "Sign in…")
            for state in ("external", "disabled"):
                self.hub_account.return_value = state
                setup.hub_account_changed.emit()
                self.assertIn(state, panel.hub_status.text())
                self.assertTrue(panel.hub_button.isHidden())
            self.hub_token.assert_not_called()

    def test_catalogue_refreshes_pocket_login_and_blocks_sign_out_during_download(self):
        setup = self.make_setup()
        pool, prepare = self.stub_cloning_worker()
        owner = self.make_owner()
        with (
            patch("vntts.speech.catalog.speech_catalog_entries", return_value={}),
            patch("vntts.speech.ui.hub_account.sign_out_of_hub") as sign_out,
        ):
            panel = ModelCatalogPanel(setup, owner)
            prepare.side_effect = TTSConfigurationError("Retry after login")
            setup.open_pocket_cloning(owner, Mock())
            self.hub_account.return_value = "signed-in"
            pool.run_next()
            self.assertEqual(panel.hub_button.text(), "Sign out")
            self.assertFalse(panel.hub_button.isEnabled())
            self.assertFalse(setup.catalog_busy)
            setup._dialog.panel.cloning.retry_button.click()
            self.assertTrue(setup.catalog_busy)
            panel._hub_account_action()
            sign_out.assert_not_called()
            setup.cancel_download()
            self.assertTrue(setup.catalog_busy)
            pool.run_next()
            self.assertTrue(panel.hub_button.isEnabled())

    def test_hugging_face_sign_in_updates_catalogue_and_close_action(self):
        setup = self.make_setup()
        owner = self.make_owner()
        pool = ManualThreadPool()
        with (
            patch("vntts.speech.catalog.speech_catalog_entries", return_value={}),
            patch("vntts.async_ui.QThreadPool.globalInstance", return_value=pool),
            patch("vntts.speech.ui.hub_sign_in.sign_in_to_hub") as sign_in,
        ):
            catalog = ModelCatalogPanel(setup, owner)
            catalog.hub_button.click()
            dialog = setup._hub.dialog
            self.assertFalse(catalog.hub_button.isEnabled())
            sign_in.side_effect = lambda **_: setattr(
                self.hub_account, "return_value", "signed-in"
            )
            pool.run_next()
            self.assertIn("signed in", catalog.hub_status.text())
            close = next(
                button
                for button in dialog.findChildren(QPushButton)
                if button.text() == "Close"
            )
            close.click()
            self.assertTrue(catalog.hub_button.isEnabled())
            self.assertEqual(catalog.hub_button.text(), "Sign out")
            self.assertIsNone(setup._hub.dialog)

    def test_sign_in_dialog_fits_the_device_code_and_wrapped_instructions(self):
        setup = self.make_setup()
        owner = self.make_owner()
        pool = ManualThreadPool()
        with (
            patch("vntts.async_ui.QThreadPool.globalInstance", return_value=pool),
            patch("vntts.speech.ui.hub_sign_in.sign_in_to_hub"),
            patch(
                "vntts.speech.ui.hub_sign_in.QDesktopServices.openUrl",
                return_value=True,
            ),
            patch("vntts.speech.ui.hub_sign_in.copy_text"),
        ):
            setup.open_hub_sign_in(owner)
            dialog = setup._hub.dialog
            panel = dialog.panel
            self.app.processEvents()
            panel._signals.authorize.emit(
                "https://huggingface.co/device", "TEST-CODE", 600
            )
            panel._signals.progress.emit(
                AssetProgress(
                    "authorization",
                    "Waiting for Hugging Face to confirm sign-in. If the browser says "
                    "this code is already being used, click Get new code.",
                )
            )
            self.app.processEvents()
            self.assertGreaterEqual(
                panel.status.height(), panel.status.heightForWidth(panel.status.width())
            )
            for control in (
                panel.code,
                panel.countdown,
                panel.browser_button,
                panel.retry_button,
            ):
                self.assertTrue(control.isVisible())
                self.assertTrue(panel.rect().contains(control.geometry()))
            self.assertTrue(dialog.rect().contains(panel.geometry()))
            dialog.reject()
            pool.run_next()

    def test_catalogue_hugging_face_sign_out_failure_keeps_retry_available(self):
        setup = self.make_setup()
        owner = self.make_owner()
        self.hub_account.return_value = "signed-in"
        with (
            patch("vntts.speech.catalog.speech_catalog_entries", return_value={}),
            patch(
                "vntts.speech.ui.hub_account.sign_out_of_hub",
                side_effect=OSError("secret path"),
            ),
        ):
            panel = ModelCatalogPanel(setup, owner)
            panel.hub_button.click()
            self.assertIn("Try again", panel.hub_status.text())
            self.assertNotIn("secret path", panel.hub_status.text())
            self.assertTrue(panel.hub_button.isEnabled())

    def test_hugging_face_dialog_cancels_and_retains_worker_until_settlement(self):
        setup = self.make_setup()
        owner = self.make_owner()
        pool = ManualThreadPool()
        with (
            patch("vntts.async_ui.QThreadPool.globalInstance", return_value=pool),
            patch("vntts.speech.ui.hub_sign_in.sign_in_to_hub") as sign_in,
            patch.object(setup, "request_ready") as request,
        ):
            setup.open_hub_sign_in(owner)
            dialog = setup._hub.dialog
            panel = dialog.panel
            self.assertIs(dialog.parentWidget(), owner)
            self.assertTrue(panel.active)
            setup.open_hub_sign_in(owner)
            self.assertIs(setup._hub.dialog, dialog)
            self.assertEqual(len(pool.tasks), 1)
            setup.open_pocket_cloning(owner, Mock())
            request.assert_not_called()
            close = next(
                button
                for button in dialog.findChildren(QPushButton)
                if button.text() == "Cancel"
            )
            close.click()
            self.assertTrue(panel.cancel_event.is_set())
            runner = panel.runner
            destroyed = destruction_threads(dialog)
            flush_deferred_deletes()
            self.assertEqual(destroyed, [get_ident()])
            self.assertTrue(runner.active)
            setup.open_hub_sign_in(owner)
            setup.open_pocket_cloning(owner, Mock())
            request.assert_not_called()
            self.assertIsNone(setup._hub.dialog)
            self.assertTrue(setup.catalog_busy)
            pool.run_next()
            self.assertIsNone(setup._hub.dialog)
            self.assertFalse(setup.catalog_busy)
            setup.open_pocket_cloning(owner, Mock())
            request.assert_called_once()
            sign_in.assert_called_once()
            self.assertNotIn("continue_event", sign_in.call_args.kwargs)
            self.assertNotIn("model_name", sign_in.call_args.kwargs)

    def test_shutdown_stops_sign_in_and_prevents_reopening(self):
        setup = self.make_setup()
        owner = self.make_owner()
        pool = ManualThreadPool()
        with (
            patch("vntts.async_ui.QThreadPool.globalInstance", return_value=pool),
            patch("vntts.speech.ui.hub_sign_in.sign_in_to_hub") as sign_in,
        ):
            setup.open_hub_sign_in(owner)
            dialog = setup._hub.dialog
            destroyed = destruction_threads(dialog)
            setup.shutdown()
            self.assertTrue(dialog.panel.cancel_event.is_set())
            self.assertFalse(dialog.isVisible())
            flush_deferred_deletes()
            self.assertEqual(destroyed, [get_ident()])
            self.assertTrue(setup.catalog_busy)
            pool.run_next()
            setup.change_hub_account(owner)
            setup.open_hub_sign_in(owner)
            self.assertFalse(setup.catalog_busy)
            self.assertFalse(pool.tasks)
            sign_in.assert_called_once()

    def test_hugging_face_sign_in_is_blocked_until_failed_pocket_flow_closes(self):
        setup = self.make_setup()
        owner = self.make_owner()
        pool = ManualThreadPool()
        with (
            pocket_model_readiness(False),
            patch("vntts.speech.catalog.speech_catalog_entries", return_value={}),
            patch("vntts.async_ui.QThreadPool.globalInstance", return_value=pool),
            patch("vntts.speech.ui.pocket_cloning.prepare_pocket_model"),
        ):
            catalog = ModelCatalogPanel(setup, owner)
            setup.open_pocket_cloning(owner, Mock())
            pool.run_next()
            self.assertFalse(catalog.hub_button.isEnabled())
            setup.open_hub_sign_in(owner)
            self.assertIsNone(setup._hub.dialog)
            setup._dialog.close()
            self.assertTrue(catalog.hub_button.isEnabled())

    def test_qwen_tasks_capture_source_and_cache_but_resolve_login_in_worker(self):
        setup = self.make_setup()
        with (
            patch("vntts.speech.model_operations.download_model_snapshot") as download,
            patch(
                "vntts.speech.model_operations.inspect_snapshot",
                return_value=SnapshotSize("pin", 4096, 0, 4096, 1, 0),
            ) as inspect,
        ):
            setup.source, setup.revision, setup.cache_dir = (
                "source",
                "pin",
                Path("original"),
            )
            setup.download_backend(QWEN_BACKEND)
            self.hub_token.assert_not_called()
            self.hub_token.return_value = "first-login"
            self.finish_task(setup)
            inspect.assert_called_once_with(
                "source",
                revision="pin",
                cache_dir=Path("original"),
                token="first-login",
            )

            setup.source, setup.revision, setup.cache_dir = (
                "other",
                "new",
                Path("other"),
            )
            self.hub_token.return_value = "current-login"
            self.finish_task(setup)
            self.assertEqual(download.call_args.args, ("source",))
            self.assertEqual(download.call_args.kwargs["revision"], "pin")
            self.assertEqual(download.call_args.kwargs["cache_dir"], Path("original"))
            inspect.assert_called_with(
                "source",
                revision="pin",
                cache_dir=Path("original"),
                token="current-login",
            )

    def test_queued_removal_keeps_selected_pocket_variant_and_cache(self):
        setup = self.make_setup()
        with patch("vntts.speech.model_operations.remove_managed_model") as remove:
            setup.cache_dir = Path("original")
            setup.remove_backend(POCKET_BACKEND, POCKET_18M_MODEL)
            setup.cache_dir = Path("other")
            self.finish_task(setup)
            remove.assert_called_once_with(
                POCKET_BACKEND, Path("original"), model_name=POCKET_18M_MODEL
            )

    def test_automatic_dialog_is_nonmodal_and_stays_closed_for_activity(self):
        setup = self.make_setup()
        setup._checked = True
        activity = begin_model_activity(
            QWEN_BACKEND, AssetProgress("downloading", "Model", 1, 10)
        )
        self.addCleanup(activity.close)
        setup._refresh_activity()
        dialog = setup._dialog
        self.assertEqual(dialog.windowModality(), Qt.WindowModality.NonModal)
        dialog.close()
        activity.report(AssetProgress("downloading", "Model", 2, 10))
        setup._refresh_activity()
        self.assertIsNone(setup._dialog)

        setup.open_dialog()
        self.assertEqual(
            setup._dialog.windowModality(), Qt.WindowModality.ApplicationModal
        )

        setup._dialog.close()
        activity.close()
        next_activity = begin_model_activity(
            QWEN_BACKEND, AssetProgress("downloading", "Model", 2, 10)
        )
        self.addCleanup(next_activity.close)
        setup._refresh_activity()
        self.assertIsNotNone(setup._dialog)
        self.assertEqual(setup._dialog.windowModality(), Qt.WindowModality.NonModal)
        setup.open_dialog()
        self.assertEqual(
            setup._dialog.windowModality(), Qt.WindowModality.ApplicationModal
        )

    def stub_cloning_worker(self):
        pool = ManualThreadPool()
        self.enterContext(
            patch("vntts.async_ui.QThreadPool.globalInstance", return_value=pool)
        )
        installed = set()
        readiness = self.enterContext(pocket_model_readiness(False))
        readiness.side_effect = lambda model_name: model_name in installed

        def install(*, model_name, cancel_event, **_kwargs):
            if not cancel_event.is_set():
                installed.add(model_name)

        prepare = self.enterContext(
            patch(
                "vntts.speech.ui.pocket_cloning.prepare_pocket_model",
                side_effect=install,
            )
        )
        return pool, prepare

    def test_cloning_result_survives_opening_another_variant_from_models_changed(self):
        setup = self.make_setup()
        pool, _ = self.stub_cloning_worker()
        first, second = self.make_owner(), self.make_owner()
        first.show()
        original, replacement = Mock(), Mock()
        installed = []
        setup.pocket_cloning_installed.connect(installed.append)
        setup.open_pocket_cloning(first, original)

        def switch_variant():
            first.hide()
            setup.open_pocket_cloning(second, replacement, POCKET_18M_MODEL)

        setup.models_changed.connect(
            switch_variant, Qt.ConnectionType.SingleShotConnection
        )
        pool.run_next()
        self.assertEqual(installed, [POCKET_BACKEND])
        self.assertTrue(setup.catalog_busy)
        original.assert_not_called()
        replacement.assert_not_called()
        pool.run_next()
        self.assertEqual(installed, [POCKET_BACKEND, POCKET_18M_MODEL])
        replacement.assert_called_once_with()
        original.assert_not_called()
        self.assertIsNone(setup._dialog)

    def test_reopening_another_cloning_variant_waits_for_the_cancelled_worker(self):
        setup = self.make_setup()
        pool, prepare = self.stub_cloning_worker()
        original, replacement = Mock(), Mock()
        installed = []
        setup.pocket_cloning_installed.connect(installed.append)
        setup.open_pocket_cloning(self.make_owner(), original)
        dialog = setup._dialog
        dialog.close()
        setup.open_pocket_cloning(self.make_owner(), replacement, POCKET_18M_MODEL)
        self.assertIs(setup._dialog, dialog)
        self.assertEqual(len(pool.tasks), 1)
        pool.run_next()
        self.assertEqual(installed, [])
        self.assertEqual(dialog.windowTitle(), "Pocket TTS 18M voice cloning")
        self.assertEqual(len(pool.tasks), 1)
        pool.run_next()
        self.assertEqual(prepare.call_args.kwargs["model_name"], POCKET_18M_MODEL)
        self.assertEqual(installed, [POCKET_18M_MODEL])
        original.assert_not_called()
        replacement.assert_called_once_with()
        self.assertFalse(setup.catalog_busy)

    def test_cloning_keeps_dialog_alive_from_first_progress_through_runner_exit(self):
        for close_at, shutdown in (
            ("initial progress", False),
            ("runner inactive", False),
            ("initial progress", True),
            ("runner inactive", True),
        ):
            with self.subTest(close_at=close_at, shutdown=shutdown):
                setup = self.make_setup()
                pool, _ = self.stub_cloning_worker()
                owner, ready, installed = self.make_owner(), Mock(), Mock()
                owner.show()
                setup.pocket_cloning_installed.connect(installed)
                setup.open_dialog(backend=POCKET_CLONING)
                dialog = setup._dialog
                destroyed = destruction_threads(dialog)
                cloning = dialog.panel.cloning
                busy = []

                def close():
                    if shutdown:
                        setup.shutdown()
                    else:
                        owner.hide()
                    flush_deferred_deletes()
                    busy.append(setup.catalog_busy)

                if close_at == "initial progress":
                    cloning.progressChanged.connect(
                        close, Qt.ConnectionType.SingleShotConnection
                    )
                else:
                    cloning.runner.activeChanged.connect(
                        lambda active: None if active else close()
                    )
                setup.open_pocket_cloning(owner, ready)
                pool.run_next()
                self.assertEqual(busy, [True])
                self.assertFalse(destroyed)
                flush_deferred_deletes()
                self.assertEqual(destroyed, [get_ident()])
                self.assertIsNone(setup._dialog)
                self.assertFalse(setup.catalog_busy)
                ready.assert_not_called()
                installed.assert_not_called()

    def test_cloning_releases_dialog_even_if_setup_is_deleted_before_worker_exit(self):
        setup = ModelSetup()
        pool, _ = self.stub_cloning_worker()
        ready, installed = Mock(), Mock()
        setup.pocket_cloning_installed.connect(installed)
        setup.open_pocket_cloning(self.make_owner(), ready)
        dialog = setup._dialog
        destroyed = destruction_threads(dialog)
        cancelled = dialog.panel.cloning.cancel_event
        setup.shutdown()
        self.assertTrue(cancelled.is_set())
        self.assertFalse(dialog.isVisible())
        setup.deleteLater()
        flush_deferred_deletes()
        self.assertFalse(destroyed)
        pool.run_next()
        flush_deferred_deletes()
        self.assertEqual(destroyed, [get_ident()])
        ready.assert_not_called()
        installed.assert_not_called()

    def test_cloning_renews_and_resumes_download_in_shared_models_window(self):
        ready = self.enterContext(pocket_model_readiness(False))
        pool = ManualThreadPool()
        self.enterContext(
            patch("vntts.async_ui.QThreadPool.globalInstance", return_value=pool)
        )
        self.enterContext(
            patch(
                "vntts.speech.ui.hub_sign_in.QDesktopServices.openUrl",
                return_value=True,
            )
        )
        clipboard = self.enterContext(
            patch("vntts.ui_text.QApplication.clipboard")
        ).return_value
        setup = ModelSetup()
        self.addCleanup(setup.deleteLater)
        self.addCleanup(setup.shutdown)
        owner = self.make_owner()
        control = PocketSetupControl(owner, model_setup=setup)
        attempts = []

        def prepare(*, authorize, progress, cancel_event, continue_event, model_name):
            self.assertIsNone(model_name)
            attempts.append(cancel_event)
            code = "CODE-0001" if len(attempts) == 1 else "CODE-0002"
            authorize("https://huggingface.co/device", code, 600)
            self.assertEqual(clipboard.setText.call_args.args, (code,))
            if len(attempts) == 1:
                panel.cloning.retry_button.click()
                self.assertTrue(cancel_event.is_set())
                self.assertFalse(pool.tasks)
            else:
                authorize("https://huggingface.co/kyutai/pocket-tts", "", 0)
                panel.cloning.continue_button.click()
                self.assertTrue(continue_event.is_set())
                progress(
                    AssetProgress(
                        "downloading", "Downloading model", model_bytes=(1515, 4096)
                    )
                )
                self.assertIs(setup._dialog, dialog)
                self.assertTrue(panel.cloning.copy_button.isHidden())
                self.assertEqual(panel.progress.value(), 37)
                self.assertEqual(panel.progress_amount.text(), "1 KiB / 4 KiB")
                self.assertEqual(panel.progress_caption.text(), "3 KiB left")
                self.assertFalse(panel.progress_labels.isHidden())
                ready.return_value = True

        with patch(
            "vntts.speech.ui.pocket_cloning.prepare_pocket_model", side_effect=prepare
        ):
            control.button.click()
            dialog = setup._dialog
            self.assertEqual(dialog.windowTitle(), "Pocket TTS voice cloning")
            panel = dialog.findChild(ModelDownloadPanel)
            self.assertEqual(setup.backend, POCKET_CLONING)
            self.assertIsNone(panel.findChild(QComboBox))
            pool.run_next()
            self.app.processEvents()
            pool.run_next()
            self.app.processEvents()
        self.assertIsNone(setup._dialog)
        self.assertTrue(control.is_ready)
        self.assertFalse(control.button.isEnabled())

    def test_optional_cloning_is_explicit_and_close_cancels_before_reopen(self):
        self.enterContext(pocket_model_readiness(False))
        pool = ManualThreadPool()
        self.enterContext(
            patch("vntts.async_ui.QThreadPool.globalInstance", return_value=pool)
        )
        setup = ModelSetup()
        self.addCleanup(setup.deleteLater)
        self.addCleanup(setup.shutdown)
        owner = self.make_owner()
        owner.show()
        control = PocketSetupControl(owner, model_setup=setup)
        with patch("vntts.speech.ui.pocket_cloning.prepare_pocket_model") as prepare:
            setup.open_dialog(backend=POCKET_CLONING)
            dialog = setup._dialog
            panel = dialog.findChild(ModelDownloadPanel)
            self.assertFalse(pool.tasks)
            self.assertEqual(panel.button.text(), "Prepare voice cloning")
            control.button.click()
            previous = panel.cloning.cancel_event
            owner.close()
            self.assertTrue(previous.is_set())
            self.assertFalse(dialog.isVisible())
            owner.show()
            control.button.click()
            self.assertIs(setup._dialog, dialog)
            self.assertTrue(dialog.isVisible())
            self.assertEqual(len(pool.tasks), 1)
            pool.run_next()
            self.app.processEvents()
            self.assertIsNot(panel.cloning.cancel_event, previous)
            self.assertEqual(len(pool.tasks), 1)
            dialog.close()
            pool.run_next()
            self.app.processEvents()
            self.assertIsNone(setup._dialog)
            self.assertFalse(control.is_ready)
            self.assertEqual(prepare.call_count, 2)
        owner.close()

    def test_hiding_cloning_owner_during_prompt_creation_discards_the_request(self):
        setup = self.make_setup()
        owner = self.make_owner()
        owner.show()
        ready = Mock()
        self.enterContext(pocket_model_readiness(False))
        pool = ManualThreadPool()
        self.enterContext(
            patch("vntts.async_ui.QThreadPool.globalInstance", return_value=pool)
        )

        def hide_when_opening():
            if setup._dialog is not None:
                owner.hide()

        setup.changed.connect(hide_when_opening)
        setup.open_pocket_cloning(owner, ready)
        self.assertFalse(owner.isVisible())
        self.assertIsNone(setup._dialog)
        self.assertFalse(pool.tasks)
        ready.assert_not_called()

    def test_long_cloning_progress_grows_the_shared_dialog_without_shrinking(self):
        self.enterContext(pocket_model_readiness(False))
        pool = ManualThreadPool()
        self.enterContext(
            patch("vntts.async_ui.QThreadPool.globalInstance", return_value=pool)
        )
        setup = self.make_setup()
        setup.open_dialog(backend=POCKET_CLONING)
        dialog = setup._dialog
        panel = dialog.findChild(ModelDownloadPanel)
        measured = []

        def prepare(*, progress, **_kwargs):
            progress(
                AssetProgress(
                    "runtime",
                    "\n".join(
                        [
                            "Preparing Pocket runtime dependencies. "
                            "Checking the selected speech runtime environment."
                        ]
                        * 12
                    ),
                )
            )
            self.app.processEvents()
            measured.append(
                (
                    dialog.width(),
                    dialog.height(),
                    panel.phase_label.height(),
                    panel.phase_label.heightForWidth(panel.phase_label.width()),
                )
            )
            progress(AssetProgress("runtime", "Checking Pocket runtime..."))
            self.app.processEvents()
            measured.append(dialog.height())

        with patch(
            "vntts.speech.ui.pocket_cloning.prepare_pocket_model", side_effect=prepare
        ):
            panel.button.click()
            self.assertTrue(panel.cloning.active)
            self.assertTrue(panel.close_button.isVisible())
            self.assertEqual(panel.close_button.text(), "Cancel")
            dialog.resize(440, 180)
            self.app.processEvents()
            width, height = dialog.width(), dialog.height()
            pool.run_next()
            self.app.processEvents()
        expanded_width, expanded_height, label_height, required_height = measured[0]
        self.assertEqual(expanded_width, width)
        self.assertGreater(expanded_height, height)
        self.assertGreaterEqual(label_height, required_height)
        self.assertEqual(measured[1], expanded_height)

    def test_disposing_standalone_editor_retires_its_cloning_request(self):
        self.enterContext(pocket_model_readiness(False))
        pool = ManualThreadPool()
        self.enterContext(
            patch("vntts.async_ui.QThreadPool.globalInstance", return_value=pool)
        )
        self.enterContext(patch("vntts.speech.ui.pocket_cloning.prepare_pocket_model"))
        owner = QDialog()
        control = PocketSetupControl(owner)
        control.button.click()
        setup = control.model_setup
        self.assertIs(setup, ModelSetup.for_standalone_editor())
        self.addCleanup(setup.deleteLater)
        self.addCleanup(setup.shutdown)
        dialog = setup._dialog
        cancelled = dialog.panel.cloning.cancel_event
        owner.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertTrue(cancelled.is_set())
        self.assertIsNone(setup._pending)
        self.assertFalse(dialog.isVisible())
        pool.run_next()
        self.app.processEvents()
        self.assertIsNone(setup._dialog)

    def test_preparing_cloning_directly_in_models_refreshes_the_voice_editor(self):
        ready = self.enterContext(pocket_model_readiness(False))
        pool = ManualThreadPool()
        self.enterContext(
            patch("vntts.async_ui.QThreadPool.globalInstance", return_value=pool)
        )
        setup = ModelSetup()
        self.addCleanup(setup.deleteLater)
        self.addCleanup(setup.shutdown)
        control = PocketSetupControl(model_setup=setup)
        self.addCleanup(control.deleteLater)
        setup.open_dialog(backend=POCKET_CLONING)
        panel = setup._dialog.findChild(ModelDownloadPanel)
        with patch("vntts.speech.ui.pocket_cloning.prepare_pocket_model"):
            panel.button.click()
            ready.return_value = True
            pool.run_next()
            self.app.processEvents()
        self.assertTrue(control.is_ready)
        self.assertTrue(panel.cloning.isHidden())
        self.assertIn("ready", panel.phase_label.text().lower())

    def test_one_dialog_for_first_use_settings_and_progress(self):
        setup = ModelSetup()
        self.addCleanup(setup.deleteLater)
        self.addCleanup(setup.shutdown)
        pool = ManualThreadPool()
        setup.runner.thread_pool = pool
        with patch(
            "vntts.speech.model_operations.inspect_snapshot",
            return_value=SnapshotSize(
                setup.revision, 3 * 1024**3, 1024**3, 2 * 1024**3, 9, 3
            ),
        ) as inspect:
            self.assertFalse(setup.ready_for_use(QWEN_BACKEND))
            dialog = setup._dialog
            setup.open_dialog()
            self.assertIs(setup._dialog, dialog)
            self.assertEqual(len(pool.tasks), 1)
            pool.tasks.pop().run()
            self.app.processEvents()
            inspect.assert_called_once_with(
                setup.source,
                revision=setup.revision,
                cache_dir=setup.cache_dir,
                token=False,
            )

        panel = dialog.findChild(ModelDownloadPanel)
        self.assertEqual(panel.total_size.text(), "3.0 GiB")
        self.assertEqual(panel.cached_size.text(), "1.0 GiB")
        self.assertEqual(panel.cached_size_label.text(), "On disk")
        self.assertEqual(panel.progress_caption.text(), "2.0 GiB to download")
        self.assertEqual(panel.button.text(), "Download model")
        activity = begin_model_activity(
            QWEN_BACKEND,
            AssetProgress(
                "downloading",
                "Model",
                completed_files=6,
                total_files=9,
                completed_bytes=512,
            ),
        )
        self.addCleanup(activity.close)
        setup._refresh_activity()
        self.assertEqual(panel.progress.maximum(), 0)
        self.assertEqual(panel.progress_caption.text(), "6 / 9 files")
        self.assertEqual(panel.progress_amount.text(), "512 B transferred")
        self.assertTrue(panel.transfer_fields.isHidden())
        activity.report(
            AssetProgress(
                "downloading", "Model", completed_bytes=1024, total_bytes=4096
            )
        )
        setup._refresh_activity()
        self.assertEqual(panel.progress.value(), 25)
        self.assertEqual(panel.progress_amount.text(), "File: 1 KiB / 4 KiB")
        self.assertEqual(panel.progress_caption.text(), "3 KiB left")
        activity.report(
            AssetProgress(
                "downloading", "Model", model_bytes=(2 * 1024**3, 3 * 1024**3)
            )
        )
        setup._refresh_activity()
        self.assertEqual(panel.progress.value(), 67)
        self.assertEqual(panel.progress_amount.text(), "2.0 GiB / 3.0 GiB")
        self.assertEqual(panel.progress_caption.text(), "1.0 GiB left")
        self.assertTrue(panel.transfer_fields.isHidden())
        activity.report(AssetProgress("loading", "Model"))
        setup._refresh_activity()
        self.assertEqual(panel.progress.maximum(), 0)
        self.assertIn("memory", panel.phase_label.text())
        self.assertTrue(panel.progress_labels.isHidden())

    def test_stalled_download_refreshes_saved_files_and_allows_retry(self):
        setup = ModelSetup()
        self.addCleanup(setup.deleteLater)
        self.addCleanup(setup.shutdown)
        pool = ManualThreadPool()
        setup.runner.thread_pool = pool

        def finish_task():
            pool.tasks.pop().run()
            self.app.processEvents()

        with (
            patch(
                "vntts.speech.model_operations.inspect_snapshot",
                side_effect=[
                    SnapshotSize(setup.revision, 4096, 0, 4096, 2, 0),
                    SnapshotSize(setup.revision, 4096, 1024, 3072, 2, 1),
                    SnapshotSize(setup.revision, 4096, 4096, 0, 2, 2),
                ],
            ),
            patch(
                "vntts.speech.model_operations.download_model_snapshot",
                side_effect=[TimeoutError(), None],
            ) as download,
        ):
            setup.open_dialog()
            finish_task()
            panel = setup._dialog.findChild(ModelDownloadPanel)
            self.assertEqual(panel.progress_caption.text(), "4 KiB to download")
            self.assertTrue(panel.transfer_fields.isHidden())
            setup.action()
            finish_task()
            finish_task()
            state = setup.state()
            self.assertIn("Download stalled", state.detail)
            self.assertEqual(panel.cached_size.text(), "1 KiB")
            self.assertEqual(panel.progress_caption.text(), "3 KiB to download")
            self.assertEqual(state.action, "Download model")

            setup.action()

            def downloaded(*args, **kwargs):
                kwargs["progress"](
                    AssetProgress(
                        "downloading",
                        "Qwen",
                        completed_bytes=128,
                        reconstructed_bytes=1024,
                    )
                )
                self.assertEqual(setup.state().progress_amount, "2 KiB / 4 KiB")
                self.assertEqual(setup.state().progress_caption, "2 KiB left")
                self.qwen_status.return_value = QwenAssetsStatus(True, "Ready")

            self.qwen_status.return_value = QwenAssetsStatus(
                False,
                "Partial download",
                SnapshotSize(setup.revision, 4096, 1024, 3072, 2, 1),
            )
            download.side_effect = downloaded
            finish_task()
            self.assertTrue(setup.is_ready_for_use(QWEN_BACKEND))
            self.assertEqual(panel.cached_size.text(), "4 KiB")
            self.assertTrue(panel.total_size.isHidden())
            for call in download.call_args_list:
                self.assertEqual(call.kwargs["cache_dir"], setup.cache_dir)

    def make_owner(self):
        owner = QDialog()
        self.addCleanup(owner.deleteLater)
        self.addCleanup(owner.close)
        return owner

    def make_setup(self):
        setup = ModelSetup()
        self.addCleanup(setup.deleteLater)
        self.addCleanup(setup.shutdown)
        setup.runner.thread_pool = ManualThreadPool()
        return setup

    def test_cleanup_deletes_model_windows_and_setup_on_gui_thread(self):
        case = ModelDownloadUITest()
        case.setUp()
        try:
            setup = case.make_setup()
            owner = case.make_owner()
            setup.open_dialog()
            destroyed = [
                destruction_threads(obj) for obj in (owner, setup._dialog, setup)
            ]
        finally:
            case.doCleanups()
        for threads in destroyed:
            self.assertEqual(threads, [get_ident()])

    def finish_task(self, setup):
        setup.runner.thread_pool.tasks.pop(0).run()
        self.app.processEvents()

    def test_progress_has_no_model_picker_or_ocr_catalogue_entries(self):
        setup = self.make_setup()
        setup.open_dialog()
        panel = setup._dialog.findChild(ModelDownloadPanel)
        self.assertIsNone(panel.findChild(QComboBox))
        setup.request_ready(None, Mock())
        setup.select_backend(POCKET_CLONING)
        self.assertNotEqual(setup.backend, POCKET_CLONING)
        setup.select_backend("story-ocr")
        self.assertNotEqual(setup.backend, "story-ocr")

    def test_fixed_ocr_dependencies_cannot_enter_speech_installation(self):
        for backend in ("story-ocr", "sparse-ocr"):
            with self.subTest(backend=backend):
                setup = self.make_setup()
                resume, cancel = Mock(), Mock()
                setup.request_ready(backend, resume, on_cancel=cancel)
                cancel.assert_called_once_with()
                resume.assert_not_called()
                self.assertFalse(setup._supports_backend(backend))
                self.assertNotEqual(setup.backend, backend)
                self.assertNotEqual(setup._operation, "download")

    def test_public_pocket_choice_download_requires_consent_then_resumes_once(self):
        setup = self.make_setup()
        ready = Mock()
        status = PocketPublicAssetsStatus(False, "Missing files")
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                side_effect=lambda _model: status,
            ),
            patch(
                "vntts.speech.backends.pocket.model.estimate_pocket_public_assets_download_size",
                return_value=SnapshotSize("public", 4096, 1024, 3072, 4, 1),
            ),
            patch(
                "vntts.speech.backends.pocket.model.prepare_pocket_public_assets"
            ) as prepare,
        ):
            setup.request_ready(None, ready)
            dialog = setup._dialog
            panel = dialog.findChild(ModelDownloadPanel)
            self.assertEqual(setup.backend, POCKET_BACKEND)
            self.assertIn(QWEN_BACKEND, setup.models)
            self.finish_task(setup)
            prepare.assert_not_called()
            ready.assert_not_called()
            self.assertEqual(panel.progress_caption.text(), "3 KiB to download")
            self.assertEqual(panel.button.text(), "Download model")
            setup.request_ready(None, Mock())
            self.assertIs(setup._dialog, dialog)
            self.assertFalse(setup.runner.thread_pool.tasks)
            setup.action()
            self.assertIsNone(panel.findChild(QComboBox))
            self.assertEqual(panel.button.text(), "Cancel download")
            self.assertTrue(panel.close_button.isHidden())
            status = PocketPublicAssetsStatus(True, "Ready")
            self.finish_task(setup)
            prepare.assert_called_once()
            ready.assert_called_once_with(POCKET_BACKEND)
            self.assertIsNone(setup._dialog)

    def test_cached_pocket_first_choice_is_offline_and_requires_use(self):
        setup = self.make_setup()
        ready = Mock()
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(True, "Ready"),
            ),
            patch(
                "vntts.speech.backends.pocket.model.estimate_pocket_public_assets_download_size"
            ) as estimate,
            patch(
                "vntts.speech.backends.pocket.model.prepare_pocket_public_assets"
            ) as prepare,
        ):
            setup.request_ready(None, ready)
            self.finish_task(setup)
            self.assertEqual(setup.state().action, "Use model")
            ready.assert_not_called()
            setup.action()
            ready.assert_called_once_with(POCKET_BACKEND)
            estimate.assert_not_called()
            prepare.assert_not_called()
            explicit = Mock()
            setup.request_ready(POCKET_BACKEND, explicit)
            explicit.assert_called_once_with(POCKET_BACKEND)
            self.assertIsNone(setup._dialog)

    def test_qwen_cached_check_continues_without_showing_dialog(self):
        setup = self.make_setup()
        ready = Mock()
        with patch(
            "vntts.speech.model_operations.inspect_snapshot",
            return_value=SnapshotSize(setup.revision, 4096, 4096, 0, 2, 2),
        ):
            setup.request_ready(QWEN_BACKEND, ready)
            self.assertIsNone(setup._dialog)
            self.qwen_status.return_value = QwenAssetsStatus(True, "Ready")
            self.finish_task(setup)
        ready.assert_called_once_with(QWEN_BACKEND)
        self.assertIsNone(setup._dialog)

    def test_missing_runtime_shows_real_error_and_retries_before_continuing(self):
        setup = self.make_setup()
        ready = Mock()
        snapshot = SnapshotSize(setup.revision, 4096, 4096, 0, 2, 2)
        self.qwen_status.return_value = QwenAssetsStatus(
            False, "Missing runtime", snapshot
        )
        with patch("vntts.speech.backends.qwen.model.ensure_qwen_runtime") as prepare:
            prepare.side_effect = RuntimeError("runtime executable is not writable")
            setup.request_ready(QWEN_BACKEND, ready)
            # A slow size check exposes the same dialog before a transfer starts.
            setup._refresh_activity()
            self.assertTrue(setup._dialog.isVisible())
            self.assertTrue(setup.state().busy)
            prepare.assert_not_called()
            self.finish_task(setup)
            self.assertEqual(setup.state().action, "Prepare runtime")
            setup.action()
            self.finish_task(setup)
            self.finish_task(setup)
            self.assertIn("runtime executable is not writable", setup.state().detail)
            ready.assert_not_called()

            def installed(**_kwargs):
                self.qwen_status.return_value = QwenAssetsStatus(
                    True, "Ready", snapshot
                )

            prepare.side_effect = installed
            setup.action()
            self.finish_task(setup)
            ready.assert_called_once_with(QWEN_BACKEND)
            self.assertIsNone(setup._dialog)

    def test_cancel_request_only_retires_its_owner_and_closes_prompt(self):
        setup = self.make_setup()
        owner, other = self.make_owner(), self.make_owner()
        ready, cancel = Mock(), Mock()
        snapshot = SnapshotSize(setup.revision, 4096, 0, 4096, 2, 0)
        with patch(
            "vntts.speech.model_operations.inspect_snapshot", return_value=snapshot
        ):
            setup.request_ready(QWEN_BACKEND, ready, owner=owner, on_cancel=cancel)
            self.finish_task(setup)
            self.assertIsNotNone(setup._dialog)
            self.assertFalse(setup.cancel_request(other))
            self.assertTrue(setup.cancel_request(owner))
            self.assertIsNone(setup._dialog)
            self.assertFalse(setup.cancel_request(owner))
            cancel.assert_called_once_with()
            ready.assert_not_called()

    def test_owner_close_during_selection_cannot_resume_after_a_ready_check(self):
        setup = self.make_setup()
        setup.select_backend(POCKET_BACKEND, check=False)
        owner = self.make_owner()
        owner.show()
        ready, cancel = Mock(), Mock()
        setup.changed.connect(owner.close, Qt.ConnectionType.SingleShotConnection)
        setup.request_ready(QWEN_BACKEND, ready, owner=owner, on_cancel=cancel)
        self.qwen_status.return_value = QwenAssetsStatus(
            True, "Ready", SnapshotSize("pin", 4096, 4096, 0, 1, 1)
        )
        self.finish_task(setup)
        self.assertFalse(owner.isVisible())
        ready.assert_not_called()
        cancel.assert_not_called()
        self.assertIsNone(setup._dialog)

    def test_selection_reserves_request_for_its_owner_across_notifications(self):
        setup = self.make_setup()
        setup.select_backend(POCKET_BACKEND, check=False)
        owner, other = self.make_owner(), self.make_owner()
        owner.show()
        ready, duplicate, rejected = Mock(), Mock(), Mock()

        def retry_during_selection():
            setup.request_ready(QWEN_BACKEND, Mock(), owner=owner, on_cancel=duplicate)
            setup.request_ready(QWEN_BACKEND, Mock(), owner=other, on_cancel=rejected)

        setup.changed.connect(
            retry_during_selection, Qt.ConnectionType.SingleShotConnection
        )
        setup.request_ready(QWEN_BACKEND, ready, owner=owner)
        duplicate.assert_not_called()
        rejected.assert_called_once_with()
        owner.hide()
        self.qwen_status.return_value = QwenAssetsStatus(
            True, "Ready", SnapshotSize("pin", 4096, 4096, 0, 1, 1)
        )
        self.finish_task(setup)
        ready.assert_called_once_with(QWEN_BACKEND)

    def test_cancel_callback_can_open_another_request_without_losing_its_prompt(self):
        setup = self.make_setup()
        owner, other = self.make_owner(), self.make_owner()
        ready, cancel = Mock(), Mock()
        with (
            patch(
                "vntts.speech.model_operations.inspect_snapshot",
                return_value=SnapshotSize("pin", 4096, 0, 4096, 1, 0),
            ),
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(True, "Ready"),
            ),
        ):
            setup.request_ready(
                QWEN_BACKEND,
                Mock(),
                owner=owner,
                on_cancel=lambda: setup.request_ready(
                    None, ready, owner=other, on_cancel=cancel
                ),
            )
            self.finish_task(setup)
            previous = setup._dialog
            self.assertTrue(setup.cancel_request(owner))
            self.finish_task(setup)
            self.assertIsNot(setup._dialog, previous)
            self.assertTrue(setup._dialog.isVisible())
            self.assertEqual(setup.state().action, "Use model")
            setup.action()
            ready.assert_called_once_with(POCKET_BACKEND)
            cancel.assert_not_called()

    def test_unavailable_request_cannot_replace_another_owners_prompt(self):
        with (
            patch(
                "vntts.speech.model_readiness.packaged_speech_backend_available",
                side_effect=lambda key: key == POCKET_BACKEND,
            ),
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(True, "Ready"),
            ),
        ):
            setup = self.make_setup()
            owner, other = self.make_owner(), self.make_owner()
            ready, cancel = Mock(), Mock()
            setup.request_ready(
                QWEN_BACKEND,
                Mock(),
                owner=other,
                on_cancel=lambda: setup.request_ready(None, ready, owner=owner),
            )
            self.finish_task(setup)
            self.assertNotIn("not included", setup.state().detail)
            dialog = setup._dialog
            setup.request_ready(QWEN_BACKEND, Mock(), owner=other, on_cancel=cancel)
            cancel.assert_called_once_with()
            self.assertIs(setup._dialog, dialog)
            self.assertNotIn("not included", setup.state().detail)
            setup.action()
            ready.assert_called_once_with(POCKET_BACKEND)

    def test_rejected_request_can_close_progress_without_it_reopening(self):
        setup = self.make_setup()
        with (
            patch(
                "vntts.speech.model_operations.inspect_snapshot",
                return_value=SnapshotSize("pin", 4096, 0, 4096, 1, 0),
            ),
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(False, "Missing files"),
            ),
        ):
            setup.download_backend(QWEN_BACKEND)
            self.finish_task(setup)
            setup.request_ready(POCKET_BACKEND, Mock(), on_cancel=setup._dialog.close)
            self.assertIsNone(setup._dialog)
            self.assertTrue(setup._cancel.is_set())

    def test_owner_replacement_during_check_cancellation_keeps_the_new_choice(self):
        setup = self.make_setup()
        owner, other = self.make_owner(), self.make_owner()
        owner.show()
        original, replacement = Mock(), Mock()
        setup.download_backend(COQUI_BACKEND, "original-xtts")

        def replace_request():
            owner.close()
            setup.request_ready(None, replacement, owner=other)

        setup.runner.activeChanged.connect(
            replace_request, Qt.ConnectionType.SingleShotConnection
        )
        with patch(
            "vntts.speech.backends.pocket.model.pocket_public_assets_status",
            return_value=PocketPublicAssetsStatus(True, "Ready"),
        ):
            setup.request_ready(QWEN_BACKEND, original, owner=owner)
            self.finish_task(setup)
            self.finish_task(setup)
            self.assertEqual(setup.backend, POCKET_BACKEND)
            self.assertEqual(setup.state().action, "Use model")
            setup.action()
            original.assert_not_called()
            replacement.assert_called_once_with(POCKET_BACKEND)

    def test_owner_close_during_source_change_retires_the_new_request(self):
        setup = self.make_setup()
        owner = self.make_owner()
        owner.show()
        ready, cancel = Mock(), Mock()
        setup.download_backend(COQUI_BACKEND, "first-xtts")
        setup.runner.activeChanged.connect(
            owner.close, Qt.ConnectionType.SingleShotConnection
        )
        setup.request_ready(
            COQUI_BACKEND,
            ready,
            owner=owner,
            on_cancel=cancel,
            model_name="second-xtts",
            configured_model=True,
        )
        self.finish_task(setup)
        self.assertFalse(owner.isVisible())
        self.assertIsNone(setup._pending)
        self.assertIsNone(setup._dialog)
        self.assertFalse(setup.runner.active)
        ready.assert_not_called()
        cancel.assert_not_called()

    def test_owner_close_while_dismissing_ready_prompt_suppresses_both_callbacks(self):
        setup = self.make_setup()
        owner = self.make_owner()
        owner.show()
        ready, cancel = Mock(), Mock()
        with patch(
            "vntts.speech.backends.pocket.model.pocket_public_assets_status",
            return_value=PocketPublicAssetsStatus(True, "Ready"),
        ):
            setup.request_ready(None, ready, owner=owner, on_cancel=cancel)
            self.finish_task(setup)
            setup._dialog.finished.connect(owner.close)
            setup.action()
        self.assertFalse(owner.isVisible())
        self.assertIsNone(setup._dialog)
        ready.assert_not_called()
        cancel.assert_not_called()

    def test_replacing_configured_source_keeps_checks_and_download_consent_separate(
        self,
    ):
        setup = self.make_setup()
        ready = Mock()
        with (
            patch(
                "vntts.speech.backends.moss.cpp_installation.managed_download_space",
                side_effect=[(1024, 1024, 16384), (4096, 4096, 16384)],
            ) as space,
            patch("vntts.speech.backends.moss.cpp_installation.moss_cpp_paths"),
            patch(
                "vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp"
            ) as install,
        ):
            setup.download_backend(MOSS_BACKEND, "first.gguf")
            setup.request_ready(
                MOSS_BACKEND, ready, model_name="second.gguf", configured_model=True
            )
            self.finish_task(setup)
            self.assertIsNone(setup.state().size)
            self.finish_task(setup)
            self.assertEqual(
                space.call_args_list, [call("first.gguf"), call("second.gguf")]
            )
            self.assertEqual(setup.state().size.remaining_bytes, 4096)
            self.assertEqual(setup.state().action, "Prepare OpenMOSS")
            self.assertFalse(setup.runner.active)
            install.assert_not_called()
            ready.assert_not_called()

    def test_configured_moss_install_requires_consent_then_retries_real_error(self):
        setup = self.make_setup()
        ready = Mock()
        with (
            patch(
                "vntts.speech.backends.moss.cpp_installation.moss_cpp_paths",
                side_effect=TTSConfigurationError(
                    "Native server executable is missing"
                ),
            ) as paths,
            patch(
                "vntts.speech.backends.moss.cpp_installation.managed_download_space",
                return_value=(4 * 1024**3, 5 * 1024**3, 8 * 1024**3),
            ),
            patch(
                "vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp"
            ) as install,
        ):
            setup.request_ready(
                MOSS_BACKEND, ready, model_name="configured.gguf", configured_model=True
            )
            self.finish_task(setup)
            panel = setup._dialog.findChild(ModelDownloadPanel)
            self.assertEqual(setup.backend, MOSS_BACKEND)
            self.assertIsNone(panel.findChild(QComboBox))
            self.assertNotIn(MOSS_BACKEND, setup.models)
            self.assertEqual(panel.progress_caption.text(), "4.0 GiB to download")
            self.assertTrue(panel.total_size.isHidden())
            install.assert_not_called()
            ready.assert_not_called()

            install.side_effect = TTSConfigurationError(
                "Native runtime checksum mismatch"
            )
            setup.action()
            self.finish_task(setup)
            self.finish_task(setup)
            self.assertIn("Native runtime checksum mismatch", setup.state().detail)
            ready.assert_not_called()

            def installed(*_args, **kwargs):
                kwargs["progress"]("Verifying OpenMOSS runtime")
                paths.side_effect = None
                paths.return_value = ("server.exe", "configured.gguf", "audio.gguf")

            install.side_effect = installed
            setup.action()
            self.finish_task(setup)
            self.assertEqual(install.call_args.args, ("configured.gguf",))
            self.assertTrue(install.call_args.kwargs["allow_download"])
            ready.assert_called_once_with(MOSS_BACKEND)
            self.assertIsNone(setup._dialog)

    def test_configured_moss_repair_does_not_treat_existing_files_as_verified(self):
        setup = self.make_setup()
        ready = Mock()
        with (
            patch(
                "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
                return_value=True,
            ),
            patch(
                "vntts.speech.backends.moss.cpp_installation.moss_cpp_paths",
                return_value=("server", "model", "audio"),
            ),
            patch(
                "vntts.speech.backends.moss.cpp_installation.managed_download_space",
                return_value=(0, 0, 16384),
            ),
            patch(
                "vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp"
            ) as install,
        ):
            setup.request_ready(MOSS_BACKEND, ready, configured_model=True)
            self.finish_task(setup)
            self.assertIsNotNone(setup._dialog)
            self.assertEqual(setup.state().action, "Prepare OpenMOSS")
            self.assertIn("Download size is unavailable", setup.state().detail)
            install.assert_not_called()
            ready.assert_not_called()

    def test_cancelled_configured_moss_prompt_never_installs_or_changes_fresh_choices(
        self,
    ):
        setup = self.make_setup()
        owner = self.make_owner()
        ready, cancel = Mock(), Mock()
        with (
            patch(
                "vntts.speech.backends.moss.cpp_installation.moss_cpp_paths",
                side_effect=TTSConfigurationError("Model GGUF is missing"),
            ),
            patch(
                "vntts.speech.backends.moss.cpp_installation.managed_download_space",
                return_value=(4096, 8192, 16384),
            ),
            patch(
                "vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp"
            ) as install,
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(True, "Ready"),
            ),
        ):
            setup.request_ready(
                MOSS_BACKEND,
                ready,
                owner=owner,
                on_cancel=cancel,
                configured_model=True,
            )
            self.finish_task(setup)
            self.assertTrue(setup.cancel_request(owner))
            install.assert_not_called()
            ready.assert_not_called()
            cancel.assert_called_once_with()
            setup.request_ready(None, Mock())
            self.finish_task(setup)
            self.assertEqual(setup.backend, POCKET_BACKEND)

    def test_configured_coqui_verifies_in_download_worker_and_resumes_without_ui_hashing(
        self,
    ):
        setup = self.make_setup()
        ready = Mock()
        with patch("vntts.speech.model_operations.ModelAssetManager") as assets:
            setup.request_ready(
                COQUI_BACKEND,
                ready,
                model_name="configured-xtts",
                configured_model=True,
            )
            self.finish_task(setup)
            panel = setup._dialog.findChild(ModelDownloadPanel)
            self.assertEqual(setup.backend, COQUI_BACKEND)
            self.assertIsNone(panel.findChild(QComboBox))
            self.assertNotIn(COQUI_BACKEND, setup.models)
            self.assertEqual(setup.state().action, "Download without size estimate")
            assets.return_value.download.assert_not_called()
            assets.return_value.is_ready.assert_not_called()

            def downloaded(_model_name, **kwargs):
                kwargs["progress"](100, "Model download completed and checksums passed")

            assets.return_value.download.side_effect = downloaded
            setup.action()
            self.finish_task(setup)
            self.assertEqual(
                assets.return_value.download.call_args.args, ("configured-xtts",)
            )
            assets.return_value.is_ready.assert_not_called()
            ready.assert_called_once_with(COQUI_BACKEND)
            self.assertIsNone(setup._dialog)

    def test_explicit_xtts_checks_and_prepares_the_requested_source(self):
        setup = self.make_setup()
        cached, ready = Mock(), Mock()
        with (
            patch(
                "vntts.speech.catalog.configured_speech_ready",
                side_effect=lambda backend, source: source == "cached-xtts",
            ),
            patch("vntts.speech.model_operations.ModelAssetManager") as assets,
        ):
            setup.request_ready(COQUI_BACKEND, cached, model_name="cached-xtts")
            cached.assert_called_once_with(COQUI_BACKEND)
            self.assertIsNone(setup._dialog)
            setup.request_ready(COQUI_BACKEND, ready)
            self.finish_task(setup)
            self.assertEqual(setup.backend, COQUI_BACKEND)
            assets.return_value.download.assert_not_called()
            ready.assert_not_called()
            setup.action()
            self.finish_task(setup)
            self.assertEqual(
                assets.return_value.download.call_args.args, (DEFAULT_XTTS,)
            )
            ready.assert_called_once_with(COQUI_BACKEND)

    def test_only_the_same_xtts_source_can_join_a_transfer(self):
        setup = self.make_setup()
        rejected, cancel, joined = Mock(), Mock(), Mock()
        with (
            patch("vntts.speech.catalog.configured_speech_ready", return_value=False),
            patch("vntts.speech.model_operations.ModelAssetManager") as assets,
        ):
            setup.download_backend(COQUI_BACKEND, "custom-xtts")
            self.finish_task(setup)
            setup.request_ready(COQUI_BACKEND, rejected, on_cancel=cancel)
            cancel.assert_called_once_with()
            setup.request_ready(COQUI_BACKEND, joined, model_name="custom-xtts")
            self.finish_task(setup)
            assets.return_value.download.assert_called_once()
            self.assertEqual(
                assets.return_value.download.call_args.args, ("custom-xtts",)
            )
            rejected.assert_not_called()
            joined.assert_called_once_with(COQUI_BACKEND)

    def test_configured_readiness_uses_local_catalogue_admission(self):
        setup = self.make_setup()
        with patch(
            "vntts.speech.catalog.configured_speech_ready", return_value=False
        ) as ready:
            for backend in (MOSS_BACKEND, COQUI_BACKEND, "chatterbox-nano"):
                with self.subTest(backend=backend):
                    self.assertFalse(
                        setup.is_ready_for_use(backend, model_name="configured")
                    )
                    ready.assert_called_with(backend, "configured")
            self.assertIsNone(setup._dialog)

    def test_catalogue_has_separate_cards_for_distinct_saved_live_and_story_models(
        self,
    ):
        setup = self.make_setup()
        owner = self.make_owner()
        settings = SimpleNamespace(
            speech_backend=COQUI_BACKEND,
            tts_model="live-xtts",
            offline_speech_backend=COQUI_BACKEND,
            offline_tts_model="story-xtts",
            xtts_terms_accepted=True,
        )
        with (
            patch(
                "vntts.speech.catalog.speech_catalog_entries",
                return_value={COQUI_BACKEND: ("XTTS", "live-xtts")},
            ),
            patch(
                "vntts.speech.catalog.configured_speech_removable", return_value=False
            ),
            patch.object(setup, "is_ready_for_use", return_value=False),
            patch.object(setup, "download_backend") as download,
        ):
            panel = ModelCatalogPanel(setup, owner, settings=settings)
            for key, model in (
                (COQUI_BACKEND, "live-xtts"),
                ((COQUI_BACKEND, "story-xtts"), "story-xtts"),
            ):
                with self.subTest(model=model):
                    download.reset_mock()
                    card = panel.cards[key]
                    self.assertIn(
                        model, {label.text() for label in card.findChildren(QLabel)}
                    )
                    button = panel.cards[key].download
                    self.assertTrue(card.files.isAncestorOf(button))
                    button.click()
                    download.assert_called_once_with(COQUI_BACKEND, model)

    def test_reading_picker_preserves_custom_live_model_without_story_overrides(self):
        from vntts.speech.catalog import DEFAULT_MOSS

        setup = self.make_setup()
        owner = self.make_owner()
        settings = AppSettings(
            speech_backend=COQUI_BACKEND,
            tts_model="custom-live-xtts",
            offline_speech_backend=MOSS_BACKEND,
            offline_tts_model="custom-story-moss",
        )
        with (
            patch(
                "vntts.speech.catalog.packaged_speech_backend_available",
                return_value=True,
            ),
            patch.object(setup, "is_ready_for_use", return_value=True),
            patch(
                "vntts.speech.model_readiness.managed_model_removable",
                return_value=False,
            ),
            patch(
                "vntts.speech.catalog.configured_speech_removable", return_value=False
            ),
        ):
            dialog = ReadingModelDialog(setup, settings, owner)
            self.addCleanup(dialog.close)
            selected = Mock()
            dialog.model_selected.connect(selected)
            dialog.open()
            self.app.processEvents()
            self.assertIs(dialog.parentWidget(), owner)
            self.assertEqual(dialog.windowModality(), Qt.WindowModality.WindowModal)
            catalog = dialog.catalog
            self.assertEqual(set(catalog._roles), {ModelCatalogPanel.LIVE})
            self.assertEqual(catalog._row_models[COQUI_BACKEND][2], "custom-live-xtts")
            self.assertEqual(catalog._row_models[MOSS_BACKEND][2], DEFAULT_MOSS)
            self.assertTrue(all(isinstance(key, str) for key in catalog.cards))
            choice = catalog._choices[
                ModelCatalogPanel.LIVE, COQUI_BACKEND, "custom-live-xtts"
            ]
            self.assertTrue(choice.isChecked())
            selected.assert_not_called()
            choice.click()
            selected.assert_called_once_with(COQUI_BACKEND)
            self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
            self.assertEqual(settings.tts_model, "custom-live-xtts")
            self.assertEqual(settings.offline_tts_model, "custom-story-moss")

    def test_reading_picker_download_requires_license_and_explicit_installed_choice(
        self,
    ):
        setup = self.make_setup()
        owner = self.make_owner()
        installed = set()
        with (
            patch(
                "vntts.speech.catalog.speech_catalog_entries",
                return_value={COQUI_BACKEND: ("XTTS", "configured-xtts")},
            ),
            patch.object(
                setup,
                "is_ready_for_use",
                side_effect=lambda backend, **_: backend in installed,
            ),
            patch(
                "vntts.speech.catalog.configured_speech_removable", return_value=False
            ),
            patch.object(setup, "download_backend") as download,
        ):
            dialog = ReadingModelDialog(setup, AppSettings(), owner)
            self.addCleanup(dialog.close)
            selected = Mock()
            dialog.model_selected.connect(selected)
            dialog.open()
            self.app.processEvents()
            catalog = dialog.catalog
            self.assertTrue(catalog._role_controls[COQUI_BACKEND].isHidden())
            button = catalog.cards[COQUI_BACKEND].download
            self.assertFalse(button.isEnabled())
            catalog.xtts_terms.click()
            button.click()
            download.assert_called_once_with(COQUI_BACKEND, "configured-xtts")
            self.assertTrue(dialog.isVisible())
            selected.assert_not_called()

            installed.add(COQUI_BACKEND)
            setup.models_changed.emit()
            self.assertTrue(dialog.isVisible())
            selected.assert_not_called()
            self.assertFalse(catalog._role_controls[COQUI_BACKEND].isHidden())
            setup._operation = "download"
            setup.changed.emit()
            self.assertFalse(catalog._role_controls[COQUI_BACKEND].isEnabled())
            setup._operation = None
            setup.changed.emit()
            catalog._choices[
                ModelCatalogPanel.LIVE, COQUI_BACKEND, "configured-xtts"
            ].click()
            selected.assert_called_once_with(COQUI_BACKEND)

    def test_reading_picker_emits_concrete_pocket_variant_and_scrolls_small_windows(
        self,
    ):
        setup = self.make_setup()
        owner = self.make_owner()
        with (
            patch(
                "vntts.speech.catalog.speech_catalog_entries",
                return_value={
                    POCKET_BACKEND: ("Pocket TTS", None),
                    POCKET_18M_MODEL: ("Pocket TTS 18M", POCKET_18M_MODEL),
                    QWEN_BACKEND: ("Qwen", None),
                },
            ),
            patch.object(
                setup,
                "is_ready_for_use",
                side_effect=lambda backend, model_name=None: (
                    speech_model_choice(backend, model_name) == POCKET_18M_MODEL
                ),
            ),
            patch(
                "vntts.speech.model_readiness.managed_model_removable",
                return_value=False,
            ),
        ):
            dialog = ReadingModelDialog(setup, AppSettings(), owner)
            self.addCleanup(dialog.close)
            selected = Mock()
            dialog.model_selected.connect(selected)
            dialog.resize(420, 300)
            dialog.open()
            self.app.processEvents()
            self.assertTrue(dialog.catalog._compact)
            self.assertGreater(dialog.catalog_scroll.verticalScrollBar().maximum(), 0)
            self.assertEqual(dialog.catalog_scroll.horizontalScrollBar().maximum(), 0)
            dialog.catalog._choices[
                ModelCatalogPanel.LIVE, POCKET_18M_MODEL, None
            ].click()
            selected.assert_called_once_with(POCKET_18M_MODEL)
            self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)

    def test_reading_picker_cancel_does_not_select_model_or_cancel_shared_work(self):
        setup = self.make_setup()
        owner = self.make_owner()
        with (
            patch(
                "vntts.speech.catalog.speech_catalog_entries",
                return_value={QWEN_BACKEND: ("Qwen", None)},
            ),
            patch.object(setup, "is_ready_for_use", return_value=True),
            patch(
                "vntts.speech.model_readiness.managed_model_removable",
                return_value=False,
            ),
        ):
            dialog = ReadingModelDialog(setup, AppSettings(), owner)
            self.addCleanup(dialog.close)
            selected = Mock()
            dialog.model_selected.connect(selected)
            dialog.open()
            self.app.processEvents()
            dialog.reject()
            selected.assert_not_called()
            self.assertFalse(setup._cancel.is_set())
            self.assertEqual(dialog.result(), QDialog.DialogCode.Rejected)

    def test_zonos_catalogue_filters_unverified_files_and_prepares_shared_setup(self):
        setup = self.make_setup()
        with (
            patch(
                "vntts.speech.catalog.speech_catalog_entries",
                return_value={"zonos3-mini": ("ZONOS3-Mini", None)},
            ),
            patch(
                "vntts.speech.catalog.configured_speech_ready", return_value=False
            ) as ready,
            patch(
                "vntts.speech.catalog.configured_speech_removable", return_value=False
            ),
            patch(
                "vntts.speech.model_readiness.packaged_speech_backend_available",
                return_value=True,
            ),
        ):
            self.assertEqual(setup.ready_models(), {})
            ready.return_value = True
            self.assertEqual(setup.ready_models(), {"zonos3-mini": "ZONOS3-Mini"})
            ready.return_value = False
            owner = self.make_owner()
            panel = ModelCatalogPanel(setup, owner)
            self.assertIn("zonos3-mini", panel.cards)
            self.assertFalse(
                any(
                    "recording is required" in label.toolTip()
                    for label in panel.findChildren(QLabel)
                )
            )
            with (
                patch(
                    "vntts.speech.backends.zonos.model.zonos_assets_size",
                    return_value=SnapshotSize("pin", 4096, 0, 4096, 1, 0),
                ),
                patch("vntts.speech.catalog.prepare_configured_speech") as prepare,
            ):
                panel.cards["zonos3-mini"].download.click()
                self.assertEqual(setup.backend, "zonos3-mini")
                self.finish_task(setup)
                self.finish_task(setup)
            self.assertEqual(prepare.call_args.args[:2], ("zonos3-mini", None))

    def test_fish_catalogue_prepares_shared_setup_and_checks_installed_assets(self):
        from vntts.speech.backends.fish.model import MODEL_GGUF

        setup = self.make_setup()
        with (
            patch(
                "vntts.speech.runtime.platform.sys", SimpleNamespace(platform="win32")
            ),
            patch("vntts.speech.catalog.sys", SimpleNamespace(platform="win32")),
            patch("platform.machine", return_value="AMD64"),
            patch(
                "vntts.speech.catalog.speech_catalog_entries",
                return_value={MODEL_GGUF: ("Fish S2 Pro", MODEL_GGUF)},
            ),
            patch(
                "vntts.speech.catalog.configured_speech_ready", return_value=False
            ) as ready,
            patch(
                "vntts.speech.catalog.configured_speech_removable", return_value=False
            ),
        ):
            self.assertEqual(setup.ready_models(), {})
            ready.return_value = True
            self.assertEqual(setup.ready_models(), {MODEL_GGUF: "Fish S2 Pro"})
            ready.return_value = False
            owner = self.make_owner()
            panel = ModelCatalogPanel(setup, owner)
            card = panel.cards[MODEL_GGUF]
            labels = card.findChildren(QLabel)
            self.assertEqual(
                [label.text() for label in card.memory.findChildren(QLabel)],
                ["—", "Loaded memory"],
            )
            card.info.click()
            self.assertFalse(card.details.isHidden())
            self.assertIn("NVIDIA CUDA (audio.cpp)", card.details.text())
            self.assertIn(
                "Clones a voice from a recording with an optional transcript.",
                card.details.text(),
            )
            attribution = next(
                label for label in labels if label.text() == "Built with Fish Audio"
            )
            license_link = next(
                label
                for label in labels
                if label.text() == f'<a href="{LICENSE_URL}">License</a>'
            )
            self.assertEqual(license_link.textFormat(), Qt.TextFormat.RichText)
            self.assertTrue(license_link.openExternalLinks())
            make_text_copyable(panel)
            self.assertFalse(attribution.wordWrap())
            self.assertFalse(license_link.wordWrap())
            self.assertTrue(
                license_link.textInteractionFlags()
                & Qt.TextInteractionFlag.LinksAccessibleByKeyboard
            )
            with (
                patch(
                    "vntts.speech.backends.fish.model.fish_assets_size",
                    return_value=SnapshotSize("pin", 4096, 0, 4096, 1, 0),
                ),
                patch("vntts.speech.catalog.prepare_configured_speech") as prepare,
            ):
                panel.cards[MODEL_GGUF].download.click()
                self.assertEqual(setup.backend, MODEL_GGUF)
                self.finish_task(setup)
                self.finish_task(setup)
            self.assertEqual(prepare.call_args.args[:2], ("fish-s2-pro", MODEL_GGUF))

    @patch("sys.platform", "darwin")
    def test_fish_quantization_cards_have_independent_readiness_and_actions(self):
        from vntts.release_backends import FISH_4BIT_CHOICE
        from vntts.speech.backends.fish.model import MODEL_4BIT_REPO, MODEL_REPO

        setup = self.make_setup()
        entries = {
            "fish-s2-pro": (SPEECH_MODEL_LABELS["fish-s2-pro"], MODEL_REPO),
            FISH_4BIT_CHOICE: (SPEECH_MODEL_LABELS[FISH_4BIT_CHOICE], MODEL_4BIT_REPO),
        }
        settings = AppSettings(
            speech_backend="fish-s2-pro",
            offline_speech_backend="fish-s2-pro",
            offline_tts_model=MODEL_4BIT_REPO,
        )
        owner = self.make_owner()
        with (
            patch("vntts.speech.catalog.speech_catalog_entries", return_value=entries),
            patch(
                "vntts.speech.catalog.configured_speech_ready",
                side_effect=lambda backend, model: (
                    backend == "fish-s2-pro" and model == MODEL_4BIT_REPO
                ),
            ) as ready,
            patch(
                "vntts.speech.catalog.configured_speech_removable", return_value=False
            ),
        ):
            self.assertEqual(
                setup.ready_models(settings),
                {FISH_4BIT_CHOICE: SPEECH_MODEL_LABELS[FISH_4BIT_CHOICE]},
            )
            panel = ModelCatalogPanel(setup, owner, settings=settings)
            self.assertEqual(set(panel.cards), set(entries))
            self.assertEqual(panel._installed, {FISH_4BIT_CHOICE})
            for key, variant in (("fish-s2-pro", "8-bit"), (FISH_4BIT_CHOICE, "4-bit")):
                card = panel.cards[key]
                self.assertEqual(card.title.text(), "Fish S2 Pro")
                self.assertEqual(card.variant.text(), variant)
            panel.set_selection(panel.STORY, FISH_4BIT_CHOICE, MODEL_4BIT_REPO)
            self.assertTrue(
                panel._choices[panel.STORY, FISH_4BIT_CHOICE, None].isChecked()
            )
            selected = Mock()
            panel.model_selected.connect(selected)
            panel._choices[panel.LIVE, FISH_4BIT_CHOICE, None].click()
            selected.assert_called_once_with(panel.LIVE, FISH_4BIT_CHOICE, None)
            ready.side_effect = None
            ready.return_value = False
            panel.refresh()
            panel.cards[FISH_4BIT_CHOICE].download.click()
            self.assertEqual(setup.backend, FISH_4BIT_CHOICE)
            with patch(
                "vntts.speech.backends.fish.model.fish_assets_size",
                return_value=SnapshotSize("pin", 4096, 0, 4096, 1, 0),
            ) as size:
                self.finish_task(setup)
                size.assert_called_once_with(MODEL_4BIT_REPO)
            with patch("vntts.speech.catalog.prepare_configured_speech") as prepare:
                self.finish_task(setup)
                self.assertEqual(
                    prepare.call_args.args[:2], ("fish-s2-pro", MODEL_4BIT_REPO)
                )
            with patch("vntts.speech.catalog.remove_configured_speech") as remove:
                setup.remove_backend(FISH_4BIT_CHOICE, MODEL_4BIT_REPO)
                self.finish_task(setup)
                remove.assert_called_once_with("fish-s2-pro", MODEL_4BIT_REPO)

    @patch("sys.platform", "darwin")
    @patch("platform.machine", lambda: "arm64")
    def test_fish_drama_download_and_assignments_keep_the_concrete_model(self):
        from vntts.settings_ui.models import SpeechModels
        from vntts.speech.backends.fish.model import DRAMA_REPO

        setup = self.make_setup()
        owner = self.make_owner()
        settings = AppSettings(speech_backend="fish-s2-pro")
        installed = False
        with (
            patch(
                "vntts.speech.catalog.packaged_speech_backend_available",
                side_effect={"fish-s2-pro", FISH_DRAMA_CHOICE}.__contains__,
            ),
            patch(
                "vntts.speech.catalog.configured_speech_ready",
                side_effect=lambda backend, model: (
                    installed and backend == "fish-s2-pro" and model == DRAMA_REPO
                ),
            ),
            patch(
                "vntts.speech.catalog.configured_speech_removable", return_value=False
            ),
            patch(
                "vntts.speech.backends.fish.model.fish_assets_size",
                return_value=SnapshotSize("pin", 4096, 0, 4096, 1, 0),
            ) as size,
            patch("vntts.speech.catalog.prepare_configured_speech") as prepare,
        ):
            panel = ModelCatalogPanel(setup, owner, settings=settings)
            card = panel.cards[FISH_DRAMA_CHOICE]
            self.assertEqual(card.title.text(), "Fish Drama 3")
            self.assertEqual(card.variant.text(), "3-bit")
            self.assertTrue(panel._role_controls[FISH_DRAMA_CHOICE].isHidden())
            card.download.click()
            self.assertEqual(setup.backend, FISH_DRAMA_CHOICE)
            self.finish_task(setup)
            self.finish_task(setup)
            size.assert_called_once_with(DRAMA_REPO)
            self.assertEqual(prepare.call_args.args[:2], ("fish-s2-pro", DRAMA_REPO))

            installed = True
            setup.models_changed.emit()
            self.assertFalse(panel._role_controls[FISH_DRAMA_CHOICE].isHidden())
            models = SpeechModels(settings, setup, owner)
            panel.model_selected.connect(models.select_catalog_model)
            panel._choices[panel.STORY, FISH_DRAMA_CHOICE, None].click()
            selected = settings.updated(**models.changes("stable"))
            self.assertEqual(selected.live_model_choice, "fish-s2-pro")
            self.assertEqual(selected.offline_tts_model, DRAMA_REPO)
            self.assertEqual(
                models.offline.picker.currentText(), "Fish Drama 3 (3-bit)"
            )

            reader = ReadingModelDialog(setup, settings, owner)
            self.addCleanup(reader.close)
            live = Mock()
            reader.model_selected.connect(live)
            reader.catalog._choices[panel.LIVE, FISH_DRAMA_CHOICE, None].click()
            live.assert_called_once_with(FISH_DRAMA_CHOICE)

    def test_fish_gguf_setup_uses_its_own_download_and_assignment_for_both_roles(self):
        from vntts.speech.backends.fish.model import MODEL_GGUF, MODEL_GGUF_Q8

        setup = self.make_setup()
        owner = self.make_owner()
        entries = {
            model: (SPEECH_MODEL_LABELS[model], model)
            for model in (MODEL_GGUF, MODEL_GGUF_Q8)
        }
        installed = set()
        with (
            patch(
                "vntts.speech.runtime.platform.sys", SimpleNamespace(platform="win32")
            ),
            patch("platform.machine", return_value="AMD64"),
            patch("vntts.speech.catalog.speech_catalog_entries", return_value=entries),
            patch(
                "vntts.speech.catalog.configured_speech_ready",
                side_effect=lambda backend, model: model in installed,
            ),
            patch(
                "vntts.speech.catalog.configured_speech_removable", return_value=False
            ),
            patch(
                "vntts.speech.backends.fish.gguf_installation.fish_gguf_assets_size",
                return_value=SnapshotSize("pin", 4096, 0, 4096, 1, 0),
            ) as size,
            patch("vntts.speech.catalog.prepare_configured_speech") as prepare,
            patch("vntts.speech.catalog.remove_configured_speech") as remove,
        ):
            panel = ModelCatalogPanel(setup, owner, settings=AppSettings())
            selected = Mock()
            panel.model_selected.connect(selected)
            for model, variant in ((MODEL_GGUF_Q8, "Q8_0"), (MODEL_GGUF, "Q4_K")):
                card = panel.cards[model]
                self.assertIn(variant, card.variant.text())
                self.assertTrue(card.details.isHidden())
                self.assertTrue(
                    any(
                        "free space" in label.text() and label.isVisibleTo(panel)
                        for label in card.findChildren(QLabel)
                    )
                )
                card.download.click()
                self.assertEqual(setup.backend, model)
                self.finish_task(setup)
                self.assertIs(setup.state().size, size.return_value)
                size.assert_called_with(model)
                self.finish_task(setup)
                self.assertEqual(prepare.call_args.args[:2], ("fish-s2-pro", model))
                installed.add(model)
                panel.refresh()
                self.assertEqual(set(setup.ready_models()), installed)
                for role in (panel.LIVE, panel.STORY):
                    panel._choices[role, model, None].click()
                    selected.assert_called_with(role, model, None)
                setup.remove_backend(model, model)
                self.finish_task(setup)
                remove.assert_called_with("fish-s2-pro", model)

    def test_windows_fish_setup_uses_q4_for_legacy_mlx_requests(self):
        from vntts.release_backends import packaged_speech_backend_available
        from vntts.speech.backends.fish.model import MODEL_4BIT_REPO, MODEL_GGUF

        setup = self.make_setup()
        with (
            patch(
                "vntts.speech.runtime.platform.sys", SimpleNamespace(platform="win32")
            ),
            patch("platform.machine", return_value="AMD64"),
            patch(
                "vntts.speech.model_readiness.packaged_speech_backend_available",
                packaged_speech_backend_available,
            ),
            patch(
                "vntts.speech.backends.fish.model.fish_assets_size",
                return_value=SnapshotSize("pin", 4096, 0, 4096, 1, 0),
            ) as size,
            patch("vntts.speech.catalog.prepare_configured_speech") as prepare,
        ):
            setup.request_ready(
                "fish-s2-pro", Mock(), model_name=MODEL_4BIT_REPO, configured_model=True
            )
            self.assertEqual(setup.backend, MODEL_GGUF)
            self.finish_task(setup)
            size.assert_called_once_with(MODEL_GGUF)
            setup.action()
            self.finish_task(setup)
            self.assertEqual(prepare.call_args.args[:2], ("fish-s2-pro", MODEL_GGUF))

    def test_fish_quantization_progress_uses_selected_variant(self):
        from vntts.release_backends import FISH_4BIT_CHOICE

        setup = self.make_setup()
        setup._configured_backend = FISH_4BIT_CHOICE
        setup.select_backend(FISH_4BIT_CHOICE, check=False)
        setup._checked = True
        owner = begin_model_activity(
            "fish-s2-pro", AssetProgress("loading", "8-bit weights")
        )
        self.addCleanup(owner.close)
        self.assertFalse(setup.state().busy)
        selected = begin_model_activity(
            FISH_4BIT_CHOICE, AssetProgress("loading", "4-bit weights")
        )
        self.addCleanup(selected.close)
        self.assertEqual(setup.state().title, "Loading model into memory")
        self.assertTrue(setup.state().busy)

    def test_fish_catalogue_does_not_duplicate_stale_or_pinned_story_sources(self):
        from vntts.release_backends import FISH_4BIT_CHOICE
        from vntts.speech.backends.fish.model import (
            MODEL_4BIT_IDENTITY,
            MODEL_4BIT_REPO,
            MODEL_REPO,
        )

        setup = self.make_setup()
        entries = {
            "fish-s2-pro": ("Fish S2 Pro (8-bit)", MODEL_REPO),
            FISH_4BIT_CHOICE: ("Fish S2 Pro (4-bit)", MODEL_4BIT_REPO),
        }
        with (
            patch("vntts.speech.catalog.speech_catalog_entries", return_value=entries),
            patch("vntts.speech.catalog.configured_speech_ready", return_value=False),
            patch(
                "vntts.speech.catalog.configured_speech_removable", return_value=False
            ),
        ):
            for live, story in (
                ("old-model", "stale-model"),
                (MODEL_4BIT_REPO, MODEL_4BIT_IDENTITY),
                (MODEL_4BIT_IDENTITY, MODEL_4BIT_REPO),
            ):
                with self.subTest(live=live, story=story):
                    owner = self.make_owner()
                    settings = AppSettings(
                        speech_backend="fish-s2-pro",
                        tts_model=live,
                        offline_speech_backend="fish-s2-pro",
                        offline_tts_model=story,
                    )
                    panel = ModelCatalogPanel(setup, owner, settings=settings)
                    self.assertEqual(set(panel.cards), set(entries))

    def test_external_fish_loading_opens_progress_for_the_active_quantization(self):
        from vntts.release_backends import FISH_4BIT_CHOICE

        setup = self.make_setup()
        owner = begin_model_activity(
            FISH_4BIT_CHOICE, AssetProgress("loading", "4-bit weights")
        )
        self.addCleanup(owner.close)
        setup._refresh_activity()
        self.assertEqual(setup.backend, FISH_4BIT_CHOICE)
        self.assertTrue(setup._temporary_dialog)
        self.assertEqual(setup._dialog.windowTitle(), "Fish S2 Pro (4-bit)")

    def test_models_navigation_uses_settings_receiver_without_a_standalone_dialog(self):
        setup = self.make_setup()
        requested = Mock()
        setup.catalog_requested.connect(requested)
        setup.open_catalog()
        requested.assert_called_once_with()
        self.assertIsNone(setup._catalog_dialog)

    def test_standalone_catalog_reuses_open_window_and_closes_on_shutdown(self):
        setup = self.make_setup()
        with patch("vntts.speech.catalog.speech_catalog_entries", return_value={}):
            setup.open_catalog()
            first = setup._catalog_dialog
            self.assertTrue(first.isVisible())
            self.assertIs(first.findChild(ModelCatalogPanel).setup, setup)
            setup.open_catalog()
            self.assertIs(setup._catalog_dialog, first)

            closed = destruction_threads(first)
            first.close()
            self.assertIsNone(setup._catalog_dialog)
            setup.open_catalog()
            second = setup._catalog_dialog
            flush_deferred_deletes()
            self.assertEqual(closed, [get_ident()])
            self.assertIs(setup._catalog_dialog, second)
            self.assertTrue(second.isVisible())

            closed = destruction_threads(second)
            setup.shutdown()
            flush_deferred_deletes()
            self.assertIsNone(setup._catalog_dialog)
            self.assertEqual(closed, [get_ident()])

    def test_catalogue_cards_reflow_without_losing_options_or_details(self):
        setup = self.make_setup()
        owner = self.make_owner()
        with (
            patch(
                "vntts.speech.catalog.speech_catalog_entries",
                return_value={
                    POCKET_BACKEND: ("Pocket TTS", None),
                    QWEN_BACKEND: ("Qwen3-TTS", None),
                },
            ),
            patch.object(setup, "is_ready_for_use", return_value=False),
            patch(
                "vntts.speech.catalog.speech_model_throughput",
                side_effect=lambda backend, _model: (
                    SpeechModelThroughput(8.5, "Test computer")
                    if backend == POCKET_BACKEND
                    else None
                ),
            ),
            patch(
                "vntts.speech.model_readiness.managed_model_removable",
                return_value=False,
            ),
        ):
            panel = ModelCatalogPanel(setup, owner)
            scroll = QScrollArea(owner)
            scroll.setWidgetResizable(True)
            scroll.setWidget(panel)
            make_text_copyable(owner)
            include, _ = panel._pocket_options[POCKET_BACKEND]
            owner.resize(860, 1250)
            owner.show()
            include.setChecked(True)
            pocket = panel.cards[POCKET_BACKEND]
            qwen = panel.cards[QWEN_BACKEND]
            self.assertTrue(qwen.details.isHidden())
            qwen.info.setFocus()
            QTest.keyClick(qwen.info, Qt.Key.Key_Space)
            self.assertTrue(qwen.info.isChecked())
            self.assertEqual(
                [field.text() for field in pocket.metadata],
                ["English", "CPU", "26 built-in voices"],
            )
            for width, compact in ((820, False), (335, True), (820, False)):
                with self.subTest(width=width):
                    scroll.resize(width + 2, 1200)
                    self.app.processEvents()
                    self.assertLessEqual(panel.width(), width)
                    self.assertEqual(panel._compact, compact)
                    self.assertTrue(include.isChecked())
                    self.assertTrue(panel.sort_choice.isVisible())
                    self.assertGreater(qwen.y() - pocket.geometry().bottom() - 1, 1)
                    self.assertEqual(pocket.speed.x(), qwen.speed.x())
                    self.assertEqual(pocket.memory.x(), qwen.memory.x())
                    self.assertEqual(pocket.files.x(), qwen.files.x())
                    for card in (pocket, qwen):
                        for label in card.metadata:
                            self.assertGreater(label.width(), 0)
                            self.assertGreaterEqual(
                                label.height(), label.heightForWidth(label.width())
                            )
                        for left, right in pairwise(card.metadata):
                            self.assertLess(left.geometry().right(), right.x())
                        self.assertIsInstance(card, QFrame)
                        self.assertGreaterEqual(panel._list.indexOf(card), 0)
                        self.assertGreater(card.mark.width(), 0)
                        for column in (
                            card.identity,
                            card.speed,
                            card.memory,
                            card.files,
                        ):
                            self.assertIs(column.parentWidget(), card)
                            self.assertFalse(column.geometry().isEmpty())
                            self.assertTrue(card.rect().contains(column.geometry()))
                        self.assertLess(card.speed.geometry().right(), card.memory.x())
                        if compact:
                            self.assertLess(
                                card.identity.geometry().bottom(), card.speed.y()
                            )
                        else:
                            self.assertLess(
                                card.identity.geometry().right(), card.speed.x()
                            )
                            self.assertLess(
                                card.memory.geometry().right(), card.files.x()
                            )
                    self.assertTrue(qwen.details.isVisible())
                    self.assertTrue(
                        qwen.files.isAncestorOf(panel.cards[QWEN_BACKEND].download)
                    )

            self.assertTrue(
                any(
                    "Recording required" in label.text()
                    for label in qwen.identity.findChildren(QLabel)
                )
            )
            speed, speed_unit = pocket.speed.findChildren(QLabel)
            self.assertEqual(
                (speed.text(), speed_unit.text()), ("8.5 s", "per min of audio")
            )
            self.assertLess(speed.y(), speed_unit.y())
            self.assertIn("Benchmark input", speed.toolTip())
            memory, memory_pool = pocket.memory.findChildren(QLabel)
            self.assertEqual((memory.text(), memory_pool.text()), ("~0.7 GiB", "RAM"))
            self.assertLess(memory.y(), memory_pool.y())
            self.assertIn("after loading", memory.toolTip())
            self.assertEqual(
                [label.text() for label in qwen.speed.findChildren(QLabel)],
                ["—", "per min of audio"],
            )
            self.assertIn(
                "Generation time measured on Test computer",
                {label.text() for label in panel.findChildren(QLabel)},
            )
            self.assertIn(
                "A transcript can help preserve the recording's intonation and rhythm.",
                qwen.details.text(),
            )
            self.assertTrue(pocket.details.isHidden())
            qwen.info.click()
            self.assertTrue(qwen.details.isHidden())

    def test_catalogue_sorts_numeric_metrics_inside_ready_groups_with_unknown_last(
        self,
    ):
        setup = self.make_setup()
        owner = self.make_owner()
        entries = {
            QWEN_BACKEND: ("Qwen", None),
            POCKET_BACKEND: ("Pocket", None),
            MOSS_BACKEND: ("MOSS", None),
            COQUI_BACKEND: ("XTTS", None),
            "chatterbox-nano": ("Chatterbox", None),
            "zonos3-mini": ("Zonos", None),
        }
        installed = {QWEN_BACKEND, POCKET_BACKEND, MOSS_BACKEND}
        times = {
            QWEN_BACKEND: 10,
            POCKET_BACKEND: 2,
            COQUI_BACKEND: 12,
            "chatterbox-nano": 3,
        }
        memory = {
            QWEN_BACKEND: 2,
            POCKET_BACKEND: 10,
            COQUI_BACKEND: 10,
            "chatterbox-nano": 2,
        }
        with (
            patch("vntts.speech.catalog.speech_catalog_entries", return_value=entries),
            patch.object(
                setup, "is_ready_for_use", side_effect=lambda key, **_: key in installed
            ),
            patch(
                "vntts.speech.model_readiness.managed_model_removable",
                return_value=False,
            ),
            patch(
                "vntts.speech.catalog.configured_speech_removable", return_value=False
            ),
            patch(
                "vntts.speech.catalog.speech_model_throughput",
                side_effect=lambda key, _: (
                    SpeechModelThroughput(times[key], "Test computer")
                    if key in times
                    else None
                ),
            ),
            patch(
                "vntts.speech.catalog.speech_model_details",
                side_effect=lambda key, _: SpeechModelDetails(
                    "English",
                    "CPU",
                    "Unknown",
                    "None",
                    "Included",
                    memory=SpeechModelMemory(memory[key]) if key in memory else None,
                ),
            ),
        ):
            panel = ModelCatalogPanel(setup, owner)
            self.assertEqual(
                panel._ordered_keys,
                [
                    POCKET_BACKEND,
                    QWEN_BACKEND,
                    MOSS_BACKEND,
                    "chatterbox-nano",
                    COQUI_BACKEND,
                    "zonos3-mini",
                ],
            )
            panel.sort_choice.setCurrentIndex(1)
            self.assertEqual(panel.sort_choice.currentData(), ("time", True))
            self.assertEqual(
                panel._ordered_keys,
                [
                    QWEN_BACKEND,
                    POCKET_BACKEND,
                    MOSS_BACKEND,
                    COQUI_BACKEND,
                    "chatterbox-nano",
                    "zonos3-mini",
                ],
            )
            panel.sort_choice.setCurrentIndex(2)
            self.assertEqual(panel.sort_choice.currentData(), ("memory", False))
            self.assertEqual(
                panel._ordered_keys,
                [
                    QWEN_BACKEND,
                    POCKET_BACKEND,
                    MOSS_BACKEND,
                    "chatterbox-nano",
                    COQUI_BACKEND,
                    "zonos3-mini",
                ],
            )
            panel.sort_choice.setCurrentIndex(3)
            self.assertEqual(panel.sort_choice.currentData(), ("memory", True))
            self.assertEqual(
                panel._ordered_keys,
                [
                    POCKET_BACKEND,
                    QWEN_BACKEND,
                    MOSS_BACKEND,
                    COQUI_BACKEND,
                    "chatterbox-nano",
                    "zonos3-mini",
                ],
            )
            installed.add("chatterbox-nano")
            setup.models_changed.emit()
            self.assertEqual(
                panel._ordered_keys,
                [
                    POCKET_BACKEND,
                    "chatterbox-nano",
                    QWEN_BACKEND,
                    MOSS_BACKEND,
                    COQUI_BACKEND,
                    "zonos3-mini",
                ],
            )
            installed_heading = panel._group_headings["Installed"]
            available_heading = panel._group_headings["Available to download"]
            cards = [panel.cards[key] for key in panel._ordered_keys]
            sequence = [
                installed_heading,
                *cards[: len(installed)],
                available_heading,
                *cards[len(installed) :],
            ]
            positions = [panel._list.indexOf(widget) for widget in sequence]
            self.assertNotIn(-1, positions)
            self.assertEqual(positions, sorted(positions))
            installed.clear()
            setup.models_changed.emit()
            self.assertTrue(installed_heading.isHidden())
            self.assertFalse(available_heading.isHidden())
            installed.update(entries)
            setup.models_changed.emit()
            self.assertFalse(installed_heading.isHidden())
            self.assertTrue(available_heading.isHidden())

    def test_catalogue_filter_only_narrows_downloads_and_keeps_choices(self):
        setup = self.make_setup()
        owner = self.make_owner()
        installed = {QWEN_BACKEND}
        with (
            patch("vntts.speech.catalog.speech_model_throughput", return_value=None),
            patch(
                "vntts.speech.catalog.speech_catalog_entries",
                return_value={
                    POCKET_BACKEND: ("Pocket TTS", None),
                    QWEN_BACKEND: ("Qwen", None),
                    "zonos3-mini": ("Zonos", None),
                    MOSS_BACKEND: ("MOSS", None),
                },
            ),
            patch.object(
                setup,
                "is_ready_for_use",
                side_effect=lambda backend, **_: backend in installed,
            ),
            patch(
                "vntts.speech.model_readiness.managed_model_removable",
                return_value=False,
            ),
            patch(
                "vntts.speech.catalog.configured_speech_removable", return_value=False
            ),
        ):
            panel = ModelCatalogPanel(setup, owner, settings=AppSettings())
            self.assertTrue(all(card.speed.isHidden() for card in panel.cards.values()))
            self.assertEqual(panel.sort_choice.currentData(), ("name", False))
            self.assertEqual(panel.sort_choice.findText("Fastest first"), -1)
            include, _ = panel._pocket_options[POCKET_BACKEND]
            include.setChecked(True)
            panel.without_recording.click()
            panel.sort_choice.setCurrentText("Highest memory first")
            self.assertEqual(panel.sort_choice.currentData(), ("memory", True))
            self.assertEqual(panel._ordered_keys[0], QWEN_BACKEND)
            self.assertCountEqual(
                panel._ordered_keys[1:], [POCKET_BACKEND, "zonos3-mini"]
            )
            self.assertTrue(panel.cards[MOSS_BACKEND].isHidden())
            self.assertTrue(include.isChecked())
            installed.add(MOSS_BACKEND)
            setup.models_changed.emit()
            self.assertFalse(panel.without_recording.isChecked())
            self.assertTrue(panel.without_recording.isHidden())
            self.assertIn(MOSS_BACKEND, panel._ordered_keys[:2])
            self.assertTrue(panel._role_controls[MOSS_BACKEND].isVisibleTo(panel))
            setup._operation = "remove"
            setup.changed.emit()
            self.assertFalse(panel._role_controls[MOSS_BACKEND].isEnabled())

    def test_catalogue_manage_confirms_removal_of_the_exact_selected_variant(self):
        from PySide6.QtWidgets import QMessageBox

        setup = self.make_setup()
        owner = self.make_owner()
        with (
            patch(
                "vntts.speech.catalog.speech_catalog_entries",
                return_value={
                    POCKET_18M_MODEL: ("Pocket TTS 18M", POCKET_18M_MODEL),
                },
            ),
            patch.object(setup, "is_ready_for_use", return_value=True),
            patch(
                "vntts.speech.model_readiness.managed_model_removable",
                return_value=True,
            ),
            patch.object(setup, "remove_backend") as remove,
            patch.object(
                QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel
            ) as confirm,
        ):
            panel = ModelCatalogPanel(setup, owner, settings=AppSettings())
            panel.set_selection("Live reading", POCKET_18M_MODEL, "")
            action = panel.cards[POCKET_18M_MODEL].remove
            self.assertIn(action, panel.cards[POCKET_18M_MODEL].manage.menu().actions())
            action.trigger()
            remove.assert_not_called()
            self.assertIn("Live reading", confirm.call_args.args[2])
            self.assertIn("voice-cloning files", confirm.call_args.args[2])
            confirm.return_value = QMessageBox.StandardButton.Yes
            action.trigger()
            remove.assert_called_once_with(POCKET_BACKEND, POCKET_18M_MODEL)

    def test_catalogue_keeps_incomplete_removable_models_available_for_repair(self):
        setup = self.make_setup()
        owner = self.make_owner()
        with (
            patch(
                "vntts.speech.catalog.speech_catalog_entries",
                return_value={QWEN_BACKEND: ("Qwen", None)},
            ),
            patch.object(setup, "is_ready_for_use", return_value=False) as ready,
            patch(
                "vntts.speech.model_readiness.managed_model_removable",
                return_value=True,
            ),
        ):
            panel = ModelCatalogPanel(setup, owner)
            self.assertTrue(panel._group_headings["Installed"].isHidden())
            self.assertFalse(panel._group_headings["Available to download"].isHidden())
            card = panel.cards[QWEN_BACKEND]
            download, remove = card.download, card.remove
            self.assertGreater(
                panel._list.indexOf(card),
                panel._list.indexOf(panel._group_headings["Available to download"]),
            )
            self.assertTrue(card.files.isAncestorOf(download))
            self.assertTrue(card.files.isAncestorOf(panel.cards[QWEN_BACKEND].manage))
            self.assertFalse(download.isHidden())
            self.assertTrue(remove.isVisible())
            setup._operation = "download"
            setup.changed.emit()
            self.assertFalse(download.isEnabled())
            self.assertFalse(remove.isEnabled())
            setup._operation = None
            ready.return_value = True
            setup.models_changed.emit()
            self.assertIs(panel.cards[QWEN_BACKEND], card)
            self.assertGreater(
                panel._list.indexOf(card),
                panel._list.indexOf(panel._group_headings["Installed"]),
            )
            self.assertFalse(panel._group_headings["Installed"].isHidden())
            self.assertTrue(panel._group_headings["Available to download"].isHidden())
            self.assertTrue(download.isHidden())
            self.assertTrue(remove.isEnabled())

    def test_catalogue_warns_when_model_leaves_little_system_memory(self):
        setup = self.make_setup()
        owner = self.make_owner()
        with (
            patch(
                "vntts.speech.catalog.speech_catalog_entries",
                return_value={MOSS_BACKEND: ("MOSS Local", None)},
            ),
            patch("vntts.speech.catalog.moss_cpp_requested", return_value=False),
            patch(
                "vntts.speech.ui.catalog.psutil.virtual_memory",
                return_value=SimpleNamespace(total=8 * 1024**3),
            ),
            patch.object(setup, "is_ready_for_use", return_value=False),
            patch(
                "vntts.speech.model_readiness.managed_model_removable",
                return_value=False,
            ),
        ):
            panel = ModelCatalogPanel(setup, owner)
            card = panel.cards[MOSS_BACKEND]
            self.assertEqual(
                [label.text() for label in card.memory.findChildren(QLabel)][:2],
                ["~7 GiB", "unified memory"],
            )
            warning = next(
                label
                for label in card.findChildren(QLabel)
                if label.text() == "May leave little memory for other apps"
            )
            self.assertTrue(warning.isVisibleTo(panel))

    def test_catalogue_download_uses_row_model_without_a_second_selection(self):
        setup = self.make_setup()
        owner = self.make_owner()
        with (
            patch(
                "vntts.speech.catalog.speech_catalog_entries",
                return_value={QWEN_BACKEND: ("Qwen", "pinned-model")},
            ),
            patch.object(setup, "is_ready_for_use", return_value=False),
            patch(
                "vntts.speech.model_readiness.managed_model_removable",
                return_value=False,
            ),
            patch.object(setup, "download_backend") as download,
        ):
            panel = ModelCatalogPanel(setup, owner)
            panel.cards[QWEN_BACKEND].download.click()
            download.assert_called_once_with(QWEN_BACKEND, "pinned-model")
            self.assertIsNone(setup._dialog)

    def test_catalogue_refresh_changes_installed_state_and_gates_xtts_consent(self):
        setup = self.make_setup()
        owner = self.make_owner()
        with (
            patch(
                "vntts.speech.catalog.speech_catalog_entries",
                return_value={COQUI_BACKEND: ("XTTS", "configured-xtts")},
            ),
            patch.object(setup, "is_ready_for_use", return_value=False) as ready,
            patch(
                "vntts.speech.catalog.configured_speech_removable", return_value=False
            ) as removable,
        ):
            panel = ModelCatalogPanel(setup, owner)
            card = panel.cards[COQUI_BACKEND]
            status, download, remove = card.status, card.download, card.remove
            self.assertFalse(download.isEnabled())
            panel.xtts_terms.click()
            self.assertTrue(download.isEnabled())
            ready.return_value = removable.return_value = True
            setup.models_changed.emit()
            self.assertTrue(status.isHidden())
            self.assertTrue(download.isHidden())
            self.assertTrue(remove.isVisible())

    def test_pocket_cloning_options_share_one_catalogue_row_and_download(self):
        setup = self.make_setup()
        owner = self.make_owner()
        installed = set()
        with (
            patch(
                "vntts.speech.catalog.speech_catalog_entries",
                return_value={POCKET_BACKEND: ("Pocket TTS", None)},
            ),
            patch.object(
                setup,
                "is_ready_for_use",
                side_effect=lambda backend, **_: backend in installed,
            ),
            patch(
                "vntts.speech.model_readiness.managed_model_removable",
                return_value=False,
            ),
            patch.object(setup, "download_backend") as download,
            patch.object(setup, "open_pocket_cloning") as clone,
        ):
            # Earlier profiles could retain an XTTS model name after switching to Pocket.
            settings = AppSettings(
                offline_speech_backend=POCKET_BACKEND, offline_tts_model="old-xtts"
            )
            panel = ModelCatalogPanel(setup, owner, settings=settings)
            include, cloning_button = panel._pocket_options[POCKET_BACKEND]
            self.assertEqual(list(panel.cards), [POCKET_BACKEND])
            card = panel.cards[POCKET_BACKEND]
            status, action, remove = card.status, card.download, card.remove
            self.assertFalse(include.isHidden())
            action.click()
            download.assert_called_once_with(POCKET_BACKEND, None)
            include.click()
            clone.assert_not_called()
            action.click()
            clone.assert_called_once_with(panel, panel.refresh, None)
            download.assert_called_once()

            installed.add(POCKET_BACKEND)
            setup.models_changed.emit()
            self.assertTrue(include.isHidden())
            self.assertTrue(action.isHidden())
            self.assertTrue(cloning_button.isVisible())
            clone.reset_mock()
            cloning_button.trigger()
            clone.assert_called_once_with(panel, panel.refresh, None)
            # Cancelling sign-in leaves the installed presets usable.
            panel.refresh()
            self.assertTrue(status.isHidden())
            self.assertFalse(remove.isVisible())
            installed.add(POCKET_CLONING)
            setup.pocket_cloning_installed.emit("pocket-tts")
            self.assertFalse(cloning_button.isVisible())
            self.assertFalse(status.isHidden())
            self.assertEqual(status.text(), "Voice cloning enabled")

    def test_18m_row_prepares_only_its_own_presets_or_cloning(self):
        setup = self.make_setup()
        owner = self.make_owner()
        installed = {None}
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                side_effect=lambda model: PocketPublicAssetsStatus(
                    model in installed, ""
                ),
            ),
            patch(
                "vntts.speech.backends.pocket.model.pocket_model_ready",
                return_value=False,
            ),
            patch(
                "vntts.speech.backends.pocket.model.estimate_pocket_public_assets_download_size",
                return_value=SnapshotSize("public", 16, 0, 16, 2, 0),
            ) as estimate,
            patch(
                "vntts.speech.backends.pocket.model.prepare_pocket_public_assets",
                side_effect=lambda **kw: installed.add(kw["model_name"]),
            ) as prepare,
            patch(
                "vntts.speech.model_readiness.managed_model_removable",
                return_value=False,
            ),
        ):
            panel = ModelCatalogPanel(setup, owner)
            self.assertNotIn(POCKET_18M_MODEL, setup.ready_models())
            self.assertIn(POCKET_BACKEND, setup.ready_models())
            pocket = panel.cards[POCKET_BACKEND]
            pocket_18m = panel.cards[POCKET_18M_MODEL]
            self.assertEqual(pocket.title.text(), pocket_18m.title.text())
            self.assertTrue(pocket.variant.isHidden())
            self.assertEqual(pocket_18m.variant.text(), "18M")
            panel.cards[POCKET_18M_MODEL].download.click()
            self.assertIn("18M", setup._dialog.windowTitle())
            self.finish_task(setup)
            self.finish_task(setup)
            estimate.assert_called_once_with(POCKET_18M_MODEL)
            self.assertEqual(prepare.call_args.kwargs["model_name"], POCKET_18M_MODEL)
            self.assertIn(POCKET_18M_MODEL, setup.ready_models())
            setup._dialog.close()
            include, add_cloning = panel._pocket_options[POCKET_18M_MODEL]
            self.assertTrue(include.isHidden())
            self.assertTrue(add_cloning.isVisible())
            with patch(
                "vntts.speech.ui.pocket_cloning.PocketCloningPanel.start"
            ) as start:
                add_cloning.trigger()
                start.assert_called_once()
                self.assertEqual(
                    setup.backend, POCKET_CLONING_CHOICES[POCKET_18M_MODEL]
                )
                self.assertEqual(
                    setup._dialog.panel.cloning.model_name, POCKET_18M_MODEL
                )

    def test_pocket_repair_replaces_pending_size_check_and_keeps_prompt_open(self):
        setup = self.make_setup()
        ready = Mock()
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(False, "Missing files"),
            ),
            patch(
                "vntts.speech.model_operations.ModelFiles.inspect",
                return_value=SnapshotSize("public", 4096, 0, 4096, 1, 0),
            ),
        ):
            setup.request_ready(POCKET_BACKEND, ready)
            setup.require_pocket_repair("Pocket worker cannot import")
            self.finish_task(setup)
            self.assertTrue(setup._dialog.isVisible())
            self.assertEqual(setup.state().action, "Repair Pocket TTS")
            self.assertIsNone(setup.state().size)
            self.assertFalse(setup.runner.active)
            ready.assert_not_called()

    def test_pocket_runtime_failure_during_weights_download_still_needs_repair(self):
        setup = self.make_setup()
        ready = Mock()
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(False, "Missing files"),
            ) as status,
            patch(
                "vntts.speech.backends.pocket.model.estimate_pocket_public_assets_download_size",
                return_value=SnapshotSize("public", 4096, 0, 4096, 1, 0),
            ),
            patch(
                "vntts.speech.backends.pocket.model.prepare_pocket_public_assets"
            ) as weights,
            patch("vntts.speech.backends.pocket.model.repair_pocket_runtime") as repair,
        ):
            setup.request_ready(POCKET_BACKEND, ready)
            self.finish_task(setup)
            setup.action()
            setup.require_pocket_repair("Pocket worker cannot import")
            self.assertEqual(setup.state().action, "Cancel download")
            status.return_value = PocketPublicAssetsStatus(True, "Ready")
            self.finish_task(setup)
            weights.assert_called_once()
            repair.assert_not_called()
            ready.assert_not_called()
            self.assertFalse(setup.is_ready_for_use(POCKET_BACKEND))
            self.assertEqual(setup.state().action, "Repair Pocket TTS")
            self.assertIn("Pocket worker cannot import", setup.state().detail)
            setup.action()
            self.finish_task(setup)
            repair.assert_called_once()
            ready.assert_called_once_with(POCKET_BACKEND)

    def test_catalogue_pocket_runtime_failure_stays_unavailable_until_repaired(self):
        setup = self.make_setup()
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(True, "Ready"),
            ),
            patch("vntts.speech.backends.pocket.model.repair_pocket_runtime") as repair,
        ):
            setup.require_pocket_repair("Pocket worker cannot import")
            setup.select_backend(POCKET_BACKEND, check=False)
            setup.select_backend(QWEN_BACKEND, check=False)
            self.assertFalse(setup.is_ready_for_use(POCKET_BACKEND))
            setup.download_backend(POCKET_BACKEND)
            self.assertEqual(setup._operation, "download")
            self.finish_task(setup)
            repair.assert_called_once()
            self.assertTrue(setup.is_ready_for_use(POCKET_BACKEND))

    def test_explicit_catalogue_download_checks_then_starts_shared_transfer(self):
        setup = self.make_setup()
        with (
            patch(
                "vntts.speech.model_operations.ModelFiles.inspect",
                return_value=SnapshotSize("public", 1, 0, 1, 1, 0),
            ),
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(False, "Model files are missing"),
            ),
        ):
            setup.download_backend(POCKET_BACKEND)
            self.finish_task(setup)
            self.assertEqual(setup._operation, "download")
            panel = setup._dialog.findChild(ModelDownloadPanel)
            self.assertIsNone(panel.findChild(QComboBox))
            self.assertEqual(setup.backend, POCKET_BACKEND)
            setup.runner.thread_pool.tasks.clear()

    def test_closing_configured_prompt_restores_normal_model_downloads(self):
        setup = self.make_setup()
        with patch(
            "vntts.speech.backends.pocket.model.pocket_public_assets_status",
            return_value=PocketPublicAssetsStatus(True, "Ready"),
        ):
            setup.request_ready(
                COQUI_BACKEND,
                Mock(),
                model_name="configured-xtts",
                configured_model=True,
            )
            self.finish_task(setup)
            setup._dialog.close()
            self.assertIsNone(setup._configured_backend)
            self.assertIn(setup.backend, setup.models)
            setup.open_dialog()
            self.finish_task(setup)
            panel = setup._dialog.findChild(ModelDownloadPanel)
            self.assertIsNone(panel.findChild(QComboBox))

    def test_fresh_request_during_configured_transfer_is_cancelled_without_joining(
        self,
    ):
        setup = self.make_setup()
        configured_ready, configured_cancel = Mock(), Mock()
        fresh_ready, fresh_cancel = Mock(), Mock()
        with patch("vntts.speech.model_operations.ModelAssetManager") as assets:
            setup.request_ready(
                COQUI_BACKEND,
                configured_ready,
                model_name="configured-xtts",
                configured_model=True,
                on_cancel=configured_cancel,
            )
            self.finish_task(setup)
            setup.action()
            setup._dialog.close()
            self.assertTrue(setup.runner.active)
            configured_cancel.assert_called_once_with()

            setup.request_ready(None, fresh_ready, on_cancel=fresh_cancel)
            fresh_cancel.assert_called_once_with()
            self.assertIsNone(setup._pending)
            self.assertEqual(setup.backend, COQUI_BACKEND)
            self.assertIsNotNone(setup._dialog)
            self.finish_task(setup)
            assets.return_value.download.assert_not_called()
            configured_ready.assert_not_called()
            fresh_ready.assert_not_called()
            self.finish_task(setup)
            setup._dialog.close()
            self.assertIsNone(setup._configured_backend)
            self.assertIn(setup.backend, setup.models)

    def test_pocket_runtime_repair_requires_explicit_verification_despite_cached_status(
        self,
    ):
        setup = self.make_setup()
        ready = Mock()
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(True, "Ready"),
            ),
            patch("vntts.speech.backends.pocket.model.repair_pocket_runtime") as repair,
            patch(
                "vntts.speech.backends.pocket.model.prepare_pocket_public_assets"
            ) as prepare,
        ):
            setup.request_ready(
                POCKET_BACKEND,
                ready,
                repair_reason="Pocket worker runtime import failed: missing module",
            )
            self.assertFalse(setup.runner.thread_pool.tasks)
            self.assertFalse(setup._ready)
            self.assertEqual(setup.state().action, "Repair Pocket TTS")
            self.assertFalse(setup.is_ready_for_use(POCKET_BACKEND))
            self.assertIn("missing module", setup.state().detail)
            ready.assert_not_called()
            repair.assert_not_called()
            setup.action()
            self.finish_task(setup)
            repair.assert_called_once()
            prepare.assert_not_called()
            ready.assert_called_once_with(POCKET_BACKEND)

    def test_user_managed_pocket_runtime_error_stays_actionable_and_can_retry(self):
        setup = self.make_setup()
        ready = Mock()
        paths = (Path("runtime"), Path("runtime/python"), Path("runtime/site-packages"))
        with (
            patch.dict(os.environ, {"VNTTS_POCKET_TTS_RUNTIME": "runtime"}),
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(True, "Ready"),
            ),
            patch(
                "vntts.speech.runtime.installation.ensure_speech_runtime",
                return_value=paths,
            ),
            patch(
                "vntts.speech.runtime.installation.runtime_installation_available",
                return_value=False,
            ),
            patch("vntts.speech.runtime.ownership.owned_generation", return_value=None),
            patch(
                "vntts.speech.worker.runtime.probe_speech_runtime",
                side_effect=TTSConfigurationError("Pocket worker import failed"),
            ) as probe,
            patch(
                "vntts.speech.backends.pocket.model.prepare_pocket_public_assets"
            ) as prepare,
        ):
            setup.request_ready(
                POCKET_BACKEND, ready, repair_reason="Pocket runtime failed"
            )
            setup.action()
            self.finish_task(setup)
            self.assertFalse(setup.runner.thread_pool.tasks)
            self.assertEqual(setup.state().action, "Retry repair")
            self.assertIn("Pocket worker import failed", setup.state().detail)
            self.assertIn(
                "cannot replace this Pocket TTS runtime", setup.state().detail
            )
            self.assertIn("VNTTS_POCKET_TTS_RUNTIME", setup.state().detail)
            self.assertNotIn("scripts/build.py", setup.state().detail)
            ready.assert_not_called()
            prepare.assert_not_called()
            probe.side_effect = None
            setup.action()
            self.finish_task(setup)
            ready.assert_called_once_with(POCKET_BACKEND)

    def test_saved_ready_pocket_has_manual_runtime_repair_in_models(self):
        setup = self.make_setup()
        setup.select_backend(POCKET_BACKEND, check=False)
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(True, "Ready"),
            ),
            patch("vntts.speech.backends.pocket.model.repair_pocket_runtime") as repair,
        ):
            setup.open_dialog()
            self.finish_task(setup)
            self.assertEqual(setup.state().action, "Repair Pocket TTS")
            repair.assert_not_called()
            setup.action()
            self.finish_task(setup)
            repair.assert_called_once()
            self.assertTrue(setup._ready)

    def test_cancelled_pocket_runtime_repair_never_resumes_the_reading_test(self):
        setup = self.make_setup()
        ready, cancel = Mock(), Mock()
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(True, "Ready"),
            ),
            patch("vntts.speech.backends.pocket.model.repair_pocket_runtime"),
        ):
            setup.request_ready(
                POCKET_BACKEND,
                ready,
                on_cancel=cancel,
                repair_reason="Pocket runtime failed",
            )
            setup.action()
            setup.action()
            self.finish_task(setup)
            cancel.assert_called_once_with()
            ready.assert_not_called()

    def test_damaged_managed_pocket_runtime_downloads_only_after_repair_action(self):
        setup = self.make_setup()
        ready = Mock()
        paths = (Path("runtime"), Path("runtime/python"), Path("runtime/site-packages"))
        visible_progress = []

        def installed(*_args, **kwargs):
            kwargs["report"]("Downloading Pocket runtime dependencies")
            visible_progress.append(setup.state().detail)
            return paths

        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(True, "Ready"),
            ),
            patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=paths,
            ),
            patch(
                "vntts.speech.worker.runtime.probe_speech_runtime",
                side_effect=TTSConfigurationError("Managed runtime import failed"),
            ),
            # Import the installer before mocking the function it imports.
            patch(
                "vntts.speech.runtime.installation.owned_generation",
                return_value=object(),
            ),
            patch(
                "vntts.speech.runtime.ownership.owned_generation", return_value=object()
            ),
            patch(
                "vntts.speech.runtime.installation.runtime_installation_available",
                return_value=True,
            ),
            patch(
                "vntts.speech.runtime.installation.managed_runtime_location",
                return_value=Path("managed"),
            ),
            patch(
                "vntts.speech.runtime.installation.source_runtime_project",
                return_value=Path("recipe"),
            ),
            patch("vntts.speech.runtime.installation.shutil.which", return_value="uv"),
            patch("vntts.speech.runtime.installation.cleanup_managed_runtimes"),
            patch(
                "vntts.speech.runtime.installation._install_runtime_generation",
                side_effect=installed,
            ) as install,
            patch(
                "vntts.speech.backends.pocket.model.prepare_pocket_public_assets"
            ) as weights,
        ):
            setup.request_ready(
                POCKET_BACKEND,
                ready,
                repair_reason="Managed Pocket runtime import failed",
            )
            install.assert_not_called()
            setup.action()
            self.finish_task(setup)
            install.assert_called_once()
            self.assertIn(
                "Downloading Pocket runtime dependencies", visible_progress[0]
            )
            weights.assert_not_called()
            ready.assert_called_once_with(POCKET_BACKEND)

    def test_closing_pocket_repair_discards_late_ready_callback(self):
        setup = self.make_setup()
        ready, cancel = Mock(), Mock()
        later_ready, later_cancel = Mock(), Mock()
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(True, "Ready"),
            ),
            patch("vntts.speech.backends.pocket.model.repair_pocket_runtime"),
        ):
            setup.request_ready(
                POCKET_BACKEND,
                ready,
                on_cancel=cancel,
                repair_reason="Pocket runtime failed",
            )
            setup.action()
            setup._dialog.close()
            cancel.assert_called_once_with()
            self.assertFalse(setup.is_ready_for_use(POCKET_BACKEND))
            setup.request_ready(POCKET_BACKEND, later_ready, on_cancel=later_cancel)
            later_cancel.assert_called_once_with()
            later_ready.assert_not_called()
            self.assertEqual(setup.state().title, "Stopping runtime repair")
            self.finish_task(setup)
            ready.assert_not_called()
            later_ready.assert_not_called()

    def test_runtime_repair_does_not_inspect_or_download_weights_before_or_after_failure(
        self,
    ):
        setup = self.make_setup()
        ready = Mock()
        with (
            patch(
                "vntts.speech.model_operations.ModelFiles.inspect",
                side_effect=AssertionError("Weight metadata must not be inspected"),
            ) as inspect,
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(False, "Model files are missing"),
            ),
            patch(
                "vntts.speech.backends.pocket.model.prepare_pocket_public_assets"
            ) as weights,
            patch(
                "vntts.speech.backends.pocket.model.repair_pocket_runtime",
                side_effect=[RuntimeError("Runtime verification failed"), None],
            ) as repair,
        ):
            setup.request_ready(
                POCKET_BACKEND, ready, repair_reason="Pocket runtime import failed"
            )
            setup.check()
            self.assertFalse(setup.runner.thread_pool.tasks)
            self.assertEqual(setup.state().detail, "Pocket runtime import failed")
            setup.action()
            self.assertEqual(setup.state().action, "Cancel repair")
            self.finish_task(setup)
            self.assertFalse(setup.runner.thread_pool.tasks)
            self.assertEqual(setup.state().action, "Retry repair")
            self.assertIn("Runtime verification failed", setup.state().detail)
            self.assertNotIn("to download", setup.state().detail)
            ready.assert_not_called()
            setup.action()
            self.finish_task(setup)
            self.assertEqual(repair.call_count, 2)
            weights.assert_not_called()
            inspect.assert_not_called()
            ready.assert_called_once_with(POCKET_BACKEND)

    def test_files_removed_before_use_offer_download_in_the_same_dialog(self):
        setup = self.make_setup()
        ready = Mock()
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(True, "Ready"),
            ) as status,
            patch(
                "vntts.speech.backends.pocket.model.estimate_pocket_public_assets_download_size",
                return_value=SnapshotSize("public", 1024, 0, 1024, 1, 0),
            ),
        ):
            setup.request_ready(None, ready)
            self.finish_task(setup)
            dialog = setup._dialog
            self.assertEqual(setup.state().action, "Use model")
            status.return_value = PocketPublicAssetsStatus(False, "Missing files")
            setup.action()
            self.finish_task(setup)
            self.assertIs(setup._dialog, dialog)
            self.assertEqual(setup.state().action, "Download model")
            ready.assert_not_called()

    def test_closing_owner_discards_pending_check(self):
        setup = self.make_setup()
        owner = self.make_owner()
        owner.show()
        ready, cancel = Mock(), Mock()
        with patch(
            "vntts.speech.model_operations.inspect_snapshot",
            return_value=SnapshotSize(setup.revision, 4096, 4096, 0, 2, 2),
        ):
            setup.request_ready(QWEN_BACKEND, ready, owner=owner, on_cancel=cancel)
            owner.close()
            self.finish_task(setup)
        ready.assert_not_called()
        cancel.assert_not_called()
        self.assertIsNone(setup._dialog)

    def test_earlier_destroyed_slot_cannot_notify_an_invalid_owner(self):
        with patch(
            "vntts.speech.backends.pocket.model.pocket_public_assets_status",
            return_value=PocketPublicAssetsStatus(True, "Ready"),
        ):
            for action in ("complete", "cancel"):
                with self.subTest(action=action):
                    setup = self.make_setup()
                    owner = QDialog()
                    ready, cancel = Mock(), Mock()
                    if action == "complete":
                        owner.destroyed.connect(setup.action)
                    else:
                        owner.destroyed.connect(lambda: setup.cancel_request(owner))
                    setup.request_ready(None, ready, owner=owner, on_cancel=cancel)
                    self.finish_task(setup)
                    owner.deleteLater()
                    flush_deferred_deletes()
                    ready.assert_not_called()
                    cancel.assert_not_called()
                    self.assertIsNone(setup._dialog)

    def test_shutdown_releases_owner_and_discards_late_result_without_callbacks(self):
        setup = self.make_setup()
        owner = self.make_owner()
        ready, cancel = Mock(), Mock()
        setup.request_ready(QWEN_BACKEND, ready, owner=owner, on_cancel=cancel)
        setup.open_dialog()
        destroyed = destruction_threads(setup._pending)
        setup.shutdown()
        flush_deferred_deletes()
        self.assertEqual(destroyed, [get_ident()])
        self.assertFalse(setup.cancel_request(owner))
        self.qwen_status.return_value = QwenAssetsStatus(
            True, "Ready", SnapshotSize("pin", 4096, 4096, 0, 1, 1)
        )
        self.finish_task(setup)
        self.assertIsNone(setup._dialog)
        ready.assert_not_called()
        cancel.assert_not_called()

    def test_closing_manager_cancels_queued_download_and_discards_continuation(
        self,
    ):
        setup = self.make_setup()
        ready, cancel = Mock(), Mock()
        status = PocketPublicAssetsStatus(False, "Missing files")
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                side_effect=lambda _model: status,
            ),
            patch(
                "vntts.speech.backends.pocket.model.estimate_pocket_public_assets_download_size",
                return_value=SnapshotSize("public", 4096, 0, 4096, 2, 0),
            ),
            patch(
                "vntts.speech.backends.pocket.model.prepare_pocket_public_assets"
            ) as prepare,
        ):
            setup.request_ready(None, ready, on_cancel=cancel)
            self.finish_task(setup)
            setup.action()
            setup._dialog.close()
            self.assertTrue(setup.runner.active)
            self.assertTrue(setup._cancel.is_set())
            cancel.assert_called_once_with()
            status = PocketPublicAssetsStatus(True, "Ready")
            self.finish_task(setup)
            ready.assert_not_called()
            prepare.assert_not_called()
            self.assertFalse(setup.runner.active)
            self.assertFalse(setup.runner.thread_pool.tasks)

    def test_closing_catalogue_size_check_cannot_start_a_late_download(self):
        setup = self.make_setup()
        with (
            patch(
                "vntts.speech.model_operations.ModelFiles.inspect",
                return_value=SnapshotSize("pin", 4096, 0, 4096, 1, 0),
            ),
            patch("vntts.speech.model_operations.ModelFiles.download") as download,
        ):
            setup.download_backend(QWEN_BACKEND)
            self.assertEqual(setup._operation, "check")
            setup._dialog.close()
            self.finish_task(setup)
            download.assert_not_called()
            self.assertFalse(setup.runner.active)
            self.assertFalse(setup.runner.thread_pool.tasks)

    def test_closing_download_routes_signal_active_zonos_worker_before_unlocking(self):
        for route in ("native", "button", "escape"):
            for phase in ("runtime", "downloading"):
                with self.subTest(route=route, phase=phase):
                    setup = self.make_setup()
                    with (
                        patch(
                            "vntts.speech.model_operations.ModelFiles.inspect",
                            return_value=SnapshotSize("pin", 4096, 0, 4096, 1, 0),
                        ),
                        patch(
                            "vntts.speech.catalog.configured_speech_ready",
                            return_value=False,
                        ),
                        patch(
                            "vntts.speech.model_readiness.packaged_speech_backend_available",
                            return_value=True,
                        ),
                        patch(
                            "vntts.speech.catalog.prepare_configured_speech"
                        ) as prepare,
                    ):
                        setup.download_backend("zonos3-mini")
                        self.finish_task(setup)
                        dialog = setup._dialog
                        self.assertTrue(setup.runner.active)

                        def running(_backend, _model, cancelled, report):
                            report(AssetProgress(phase, "Preparing model"))
                            setup._refresh_activity()
                            if route == "native":
                                dialog.close()
                            elif route == "button":
                                panel = dialog.findChild(ModelDownloadPanel)
                                self.assertTrue(panel.close_button.isHidden())
                                self.assertEqual(panel.button.text(), "Cancel download")
                                panel.button.click()
                            else:
                                QTest.keyClick(dialog, Qt.Key.Key_Escape)
                            self.assertTrue(cancelled.is_set())
                            self.assertTrue(setup.runner.active)
                            self.assertEqual(setup._operation, "download")
                            setup.remove_backend("zonos3-mini")
                            self.assertEqual(setup._operation, "download")
                            from vntts.speech.runtime.preparation import (
                                check_runtime_cancelled,
                            )

                            check_runtime_cancelled(cancelled)

                        prepare.side_effect = running
                        self.finish_task(setup)
                        self.assertIsNone(setup._dialog)
                        self.assertIsNone(setup._operation)
                        self.assertFalse(setup.runner.active)
                        self.assertFalse(setup.runner.thread_pool.tasks)
                        setup.download_backend("zonos3-mini")
                        self.assertIsNotNone(setup._dialog)
                        self.assertEqual(setup._operation, "check")
                        setup.shutdown()

    def test_consumer_cancel_preserves_shared_transfer(self):
        setup = self.make_setup()
        owner = self.make_owner()
        with (
            patch.object(setup, "_model_ready", return_value=False),
            patch(
                "vntts.speech.model_operations.ModelFiles.inspect",
                return_value=SnapshotSize("pin", 4096, 0, 4096, 1, 0),
            ),
        ):
            setup.request_ready(QWEN_BACKEND, Mock(), owner=owner)
            self.finish_task(setup)
            setup.action()
            self.assertTrue(setup.cancel_request(owner))
            self.assertFalse(setup._cancel.is_set())
            self.assertTrue(setup.runner.active)

    def test_closing_progress_during_removal_keeps_removal_owned_until_completion(self):
        setup = self.make_setup()
        with (
            patch(
                "vntts.speech.model_readiness.packaged_speech_backend_available",
                return_value=True,
            ),
            patch("vntts.speech.catalog.remove_configured_speech") as remove,
        ):
            setup.remove_backend("zonos3-mini")
            cancel = Mock()
            setup.request_ready(
                "zonos3-mini", Mock(), configured_model=True, on_cancel=cancel
            )
            cancel.assert_called_once_with()
            self.assertEqual(setup.state().title, "Removing model files")
            self.assertFalse(setup.state().action)
            setup._dialog.close()
            self.assertTrue(setup.runner.active)
            self.assertEqual(setup._operation, "remove")
            self.assertFalse(setup._cancel.is_set())
            self.finish_task(setup)
            remove.assert_called_once_with("zonos3-mini", None)
            self.assertFalse(setup.runner.active)
            self.assertIsNone(setup._operation)

    def test_runtime_stage_wraps_and_shows_known_transfer_bytes(self):
        setup = self.make_setup()
        setup._checked = True
        setup._snapshot = SnapshotSize("pin", 4096, 0, 4096, 1, 0)
        setup.open_dialog()
        dialog = setup._dialog
        dialog.resize(640, 320)
        panel = dialog.findChild(ModelDownloadPanel)
        activity = begin_model_activity(
            setup.backend,
            AssetProgress(
                "runtime",
                "Downloading speech runtime. This may take a few minutes.",
                completed_bytes=1024,
                total_bytes=4096,
            ),
        )
        self.addCleanup(activity.close)
        setup._refresh_activity()
        self.app.processEvents()
        self.assertEqual(panel.phase_label.text(), "Preparing speech runtime")
        self.assertEqual(panel.progress.value(), 25)
        self.assertEqual(panel.progress_amount.text(), "File: 1 KiB / 4 KiB")
        self.assertEqual(panel.progress_caption.text(), "3 KiB left")
        self.assertTrue(panel.transfer_fields.isHidden())
        self.assertEqual(dialog.width(), 640)
        self.assertGreaterEqual(dialog.height(), 320)
        self.assertGreaterEqual(
            panel.detail.height(), panel.detail.heightForWidth(panel.detail.width())
        )
        activity.report(AssetProgress("runtime", "Checking speech runtime..."))
        setup._refresh_activity()
        self.assertEqual(dialog.width(), 640)
        self.assertGreaterEqual(dialog.height(), 320)

    def test_long_detail_grows_the_dialog_without_shrinking_on_next_update(self):
        setup = self.make_setup()
        setup._checked = True
        setup.open_dialog()
        dialog = setup._dialog
        width, height = dialog.width(), dialog.height()
        setup._issue = "\n".join(
            ["Check the connection and retry downloading the model."] * 12
        )
        setup.changed.emit()
        self.app.processEvents()
        self.assertEqual(dialog.width(), width)
        self.assertGreater(dialog.height(), height)
        height = dialog.height()
        setup._issue = ""
        setup.changed.emit()
        self.app.processEvents()
        self.assertEqual(dialog.width(), width)
        self.assertEqual(dialog.height(), height)

    def test_stop_does_not_resume_and_failed_pocket_verification_can_retry(self):
        setup = self.make_setup()
        ready, cancel = Mock(), Mock()
        status = PocketPublicAssetsStatus(False, "Missing files")
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                side_effect=lambda _model: status,
            ),
            patch(
                "vntts.speech.backends.pocket.model.estimate_pocket_public_assets_download_size",
                return_value=SnapshotSize("public", 4096, 0, 4096, 2, 0),
            ),
            patch(
                "vntts.speech.backends.pocket.model.prepare_pocket_public_assets"
            ) as prepare,
        ):
            setup.request_ready(None, ready, on_cancel=cancel)
            self.finish_task(setup)
            setup.action()
            setup.action()
            cancel.assert_called_once_with()
            self.finish_task(setup)
            self.finish_task(setup)
            ready.assert_not_called()
            self.assertIn("Download stopped", setup.state().detail)
            self.assertEqual(setup.state().action, "Download model")
            setup.action()
            status = PocketPublicAssetsStatus(True, "Ready")
            self.finish_task(setup)
            self.assertTrue(setup.is_ready_for_use(POCKET_BACKEND))
            prepare.assert_called_once()
            ready.assert_not_called()

    def test_qwen_worker_activity_is_shown_after_selecting_pocket(self):
        setup = self.make_setup()
        setup.select_backend(POCKET_BACKEND, check=False)
        activity = begin_model_activity(QWEN_BACKEND, AssetProgress("loading", "Qwen"))
        self.addCleanup(activity.close)
        setup._refresh_activity()
        self.assertEqual(setup.backend, QWEN_BACKEND)
        self.assertIsNotNone(setup._dialog)
        self.assertIn("memory", setup.state().title)
        self.assertFalse(setup.runner.active)
        setup._dialog.close()
        setup._refresh_activity()
        self.assertIsNone(setup._dialog)

    def test_package_without_qwen_hides_choice_and_rejects_preparation(self):
        with patch(
            "vntts.speech.model_readiness.packaged_speech_backend_available",
            side_effect=lambda backend: backend == POCKET_BACKEND,
        ):
            setup = self.make_setup()
            ready, cancel = Mock(), Mock()
            with patch(
                "vntts.speech.backends.pocket.model.pocket_public_assets_status",
                return_value=PocketPublicAssetsStatus(True, "Ready"),
            ):
                setup.request_ready(QWEN_BACKEND, ready, on_cancel=cancel)
                self.finish_task(setup)
                self.assertNotIn(QWEN_BACKEND, setup.models)
                self.assertFalse(setup.is_ready_for_use(QWEN_BACKEND))
                self.assertIn("not included", setup.state().detail)
                cancel.assert_called_once_with()
                ready.assert_not_called()
                setup.request_ready(QWEN_BACKEND, ready, on_cancel=setup._dialog.close)
                self.assertIsNone(setup._dialog)
