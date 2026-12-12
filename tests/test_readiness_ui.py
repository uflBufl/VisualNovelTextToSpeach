import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, Qt  # noqa: E402
from PySide6.QtGui import QColor, QKeySequence, QPalette, QTextCursor  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tests.qt_task_fixtures import ManualThreadPool  # noqa: E402
from vntts.onboarding import DiagnosticResult, OnboardingDiagnostics  # noqa: E402
from vntts.readiness_ui import ReadinessDialog  # noqa: E402
from vntts.settings import AppSettings  # noqa: E402
from vntts.window_capture import WindowInfo  # noqa: E402


class ReadinessDialogTest(unittest.TestCase):
    def test_story_option_gates_stale_remediation_and_other_checks_hide_it(self):
        pool = ManualThreadPool()
        diagnostics = Mock()
        diagnostics.run.return_value = (
            DiagnosticResult("Story area", "warning", "Choose an area", "story-area"),
            DiagnosticResult("OCR", "warning", "Review settings", "settings"),
        )
        dialog = ReadinessDialog(
            AppSettings(discover_text_layouts=True), diagnostics, thread_pool=pool
        )
        changed = Mock()
        selected = Mock()
        dialog.story_reading_changed.connect(changed)
        dialog.story_area_requested.connect(selected)
        pool.run_next()
        self.application.processEvents()
        dialog.select_check("Story area")
        self.assertFalse(dialog.story_reading.isHidden())
        self.assertTrue(dialog.story_reading.isChecked())
        self.assertEqual(dialog.remediation_button.text(), "Set story area")
        dialog.remediation_button.click()
        selected.assert_called_once_with()

        dialog.story_reading.click()
        changed.assert_called_once_with(False)
        self.assertFalse(dialog.settings.discover_text_layouts)
        self.assertFalse(dialog.remediation_button.isEnabled())
        dialog._run_selected_remediation()
        selected.assert_called_once_with()
        self.assertFalse(dialog.remediation_reason.isVisibleTo(dialog))

        dialog.set_story_reading_enabled(True)
        changed.assert_called_once_with(False)
        self.assertTrue(dialog.remediation_button.isEnabled())
        dialog.select_check("OCR")
        self.assertTrue(dialog.story_reading.isHidden())
        self.assertTrue(dialog.remediation_button.isEnabled())
        self.assertEqual(dialog.remediation_button.text(), "Open Settings")
        dialog.close()

    def test_story_option_syncs_across_settings_refresh_and_suspend(self):
        pool = ManualThreadPool()
        diagnostics = Mock()
        diagnostics.run.return_value = (
            DiagnosticResult("Story area", "ok", "Dialogue only"),
        )
        dialog = ReadinessDialog(
            AppSettings(discover_text_layouts=False), diagnostics, thread_pool=pool
        )
        changed = Mock()
        dialog.story_reading_changed.connect(changed)
        self.assertTrue(dialog.story_reading.isHidden())
        pool.run_next()
        self.application.processEvents()
        self.assertFalse(dialog.story_reading.isHidden())
        self.assertFalse(dialog.story_reading.isChecked())

        dialog.update_settings(AppSettings(discover_text_layouts=True))
        self.assertTrue(dialog.story_reading.isChecked())
        self.assertTrue(dialog.story_reading.isHidden())
        pool.run_next()
        self.application.processEvents()
        self.assertFalse(dialog.story_reading.isHidden())

        dialog.suspend_checks()
        self.assertTrue(dialog.story_reading.isHidden())
        self.assertFalse(dialog.story_reading.isEnabled())
        dialog.set_story_reading_enabled(False)
        self.assertTrue(dialog.story_reading.isHidden())
        dialog.show()
        dialog.resume_checks(AppSettings(discover_text_layouts=False))
        self.assertTrue(dialog.story_reading.isHidden())
        pool.run_next()
        self.application.processEvents()
        self.assertFalse(dialog.story_reading.isHidden())
        self.assertFalse(dialog.story_reading.isChecked())
        self.assertTrue(dialog.story_reading.isEnabled())
        changed.assert_not_called()
        dialog.close()

    def test_each_refresh_checks_the_window_selected_when_queued(self):
        first, second = (WindowInfo(handle, "Game", 42) for handle in (10, 20))
        selected = Mock(side_effect=[first, second])
        diagnostics = Mock()
        diagnostics.run.return_value = ()
        pool = ManualThreadPool()
        dialog = ReadinessDialog(
            AppSettings(capture_mode="window", game_window_title="Game"),
            diagnostics,
            thread_pool=pool,
            selected_window=selected,
        )
        pool.run_next()
        self.application.processEvents()
        dialog.refresh()
        pool.run_next()
        self.application.processEvents()
        self.assertEqual(
            [kwargs["selected_window"] for _, kwargs in diagnostics.run.call_args_list],
            [first, second],
        )

    def tearDown(self):
        for widget in self.application.topLevelWidgets():
            if isinstance(widget, ReadinessDialog):
                widget.close()
                widget.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_missing_audio_and_capture_workers_open_their_build_instructions(self):
        pool = ManualThreadPool()
        diagnostics = Mock()
        instruction = "Run uv run --no-project python scripts/build.py"
        diagnostics.run.return_value = (
            DiagnosticResult(
                "Audio output", "error", "Run cargo build", "external-audio-runtime"
            ),
            DiagnosticResult(
                "Capture component", "error", instruction, "external-capture-runtime"
            ),
        )
        dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)
        pool.run_next()
        self.application.processEvents()
        self.assertIn("cargo build", dialog.selected_details.toPlainText())
        self.assertFalse(dialog.selected_details.isHidden())
        self.assertNotIn("cargo build", dialog.remediation_reason.text())
        self.assertIn("automatically", dialog.remediation_reason.text())
        self.assertNotIn("Connect", dialog.remediation_reason.text())

        dialog.details_toggle.click()
        dialog.table.selectRow(1)
        self.assertTrue(dialog.details_toggle.isChecked())
        self.assertEqual(
            dialog.selected_details.toPlainText(),
            f"ERROR | Capture component\n{instruction}",
        )
        self.assertIn("automatically", dialog.remediation_reason.text())
        self.assertTrue(dialog.remediation_button.isHidden())
        dialog.close()

    def test_invalid_hotkey_offers_settings(self):
        settings = AppSettings(read_hotkey="<cmd>+q")
        with (
            patch("vntts.onboarding.sys.platform", "darwin"),
            self.assertLogs("vntts.onboarding", level="ERROR"),
        ):
            result = OnboardingDiagnostics()._check_hotkeys(settings)
        diagnostics = Mock()
        diagnostics.run.return_value = (result,)
        pool = ManualThreadPool()
        dialog = ReadinessDialog(settings, diagnostics, thread_pool=pool)
        pool.run_next()
        self.application.processEvents()
        dialog.select_check("Hotkeys")

        self.assertEqual(result.status, "error")
        self.assertEqual(result.remediation, "settings")
        self.assertEqual(dialog.remediation_button.text(), "Open Settings")
        self.assertTrue(dialog.remediation_button.isEnabled())
        dialog.close()

    def test_capture_timeout_retries_without_opening_settings(self):
        diagnostics = Mock()
        result = DiagnosticResult(
            "Capture source",
            "error",
            "Unlock the screen and open the game",
            "retry-capture",
        )
        diagnostics.run.return_value = (result,)
        pool = ManualThreadPool()
        dialog = ReadinessDialog(
            AppSettings(game_window_title="Game"), diagnostics, thread_pool=pool
        )
        requests = []
        dialog.settings_requested.connect(lambda: requests.append(True))
        pool.run_next()
        self.application.processEvents()
        dialog.select_check("Capture source")
        self.assertEqual(dialog.remediation_button.text(), "Retry capture")
        self.assertEqual(dialog.remediation_reason.text(), result.message)
        dialog.remediation_button.click()
        self.assertEqual(requests, [])
        pool.run_next()
        self.application.processEvents()
        self.assertEqual(diagnostics.run.call_count, 2)
        self.assertEqual(diagnostics.run.call_args.args[0].game_window_title, "Game")

    def test_requested_audio_check_opens_full_copyable_details(self):
        for pending in (True, False):
            with self.subTest(pending=pending):
                pool = ManualThreadPool()
                diagnostics = Mock()
                instruction = (
                    "Run cargo build --release --locked from the project directory"
                )
                diagnostics.run.return_value = (
                    DiagnosticResult("Game window", "error", "Select a window"),
                    DiagnosticResult(
                        "Audio output", "error", instruction, "external-audio-runtime"
                    ),
                )
                dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)
                if pending:
                    dialog.select_check("Audio output")
                pool.run_next()
                self.application.processEvents()
                if not pending:
                    dialog.select_check("Audio output")
                self.assertEqual(dialog.table.currentRow(), 1)
                self.assertTrue(dialog.details_toggle.isChecked())
                self.assertFalse(dialog.selected_details.isHidden())
                self.assertIn(instruction, dialog.selected_details.toPlainText())
                dialog.copy_selected.click()
                self.assertEqual(
                    self.application.clipboard().text(),
                    f"ERROR | Audio output\n{instruction}",
                )
                dialog.table.selectRow(0)
                dialog.refresh()
                pool.run_next()
                self.application.processEvents()
                self.assertEqual(dialog.table.currentRow(), 0)
                dialog.close()

    def test_copy_selected_check_keeps_full_error_and_path(self):
        pool = ManualThreadPool()
        message = "Missing voice reference: C:/voices/" + "a" * 100 + "/centurion.wav"
        diagnostics = type(
            "Diagnostics",
            (),
            {
                "run": lambda _self, _settings, *, cancellation=None: (
                    DiagnosticResult("Narrator", "error", message),
                )
            },
        )()
        dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)
        palette = dialog.table.palette()
        palette.setColor(QPalette.ColorRole.Base, QColor("#222222"))
        dialog.table.setPalette(palette)
        pool.run_next()
        self.application.processEvents()
        dialog.show()
        dialog.table.setFocus()
        self.application.processEvents()
        dialog.copy_selected.click()
        expected = f"ERROR | Narrator\n{message}"
        self.assertEqual(self.application.clipboard().text(), expected)
        self.assertIn(
            dialog.copy_shortcut.key().toString(QKeySequence.SequenceFormat.NativeText),
            dialog.copy_selected.toolTip(),
        )
        self.assertIn("focus in the checks table", dialog.copy_selected.toolTip())
        self.application.clipboard().clear()
        QTest.keyClick(dialog.table, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(self.application.clipboard().text(), expected)
        dialog.copy_all.click()
        self.assertIn(expected, self.application.clipboard().text())
        self.assertEqual(dialog.selected_details.toPlainText(), expected)
        self.assertNotIn("a" * 100, dialog.table.item(0, 2).text())
        self.assertGreater(
            dialog.table.item(0, 0).foreground().color().lightness(), 128
        )
        palette.setColor(QPalette.ColorRole.Base, QColor("#ffffff"))
        dialog.table.setPalette(palette)
        self.assertLess(dialog.table.item(0, 0).foreground().color().lightness(), 128)
        self.assertEqual(dialog.selected_details.toPlainText(), expected)
        dialog.close()
        dialog.deleteLater()

    def test_long_details_can_scroll_to_end_at_compact_size(self):
        pool = ManualThreadPool()
        message = (
            "Missing OCR language data: " + "/Example Folder" * 50 + "/eng.traineddata"
        )
        diagnostics = type(
            "Diagnostics",
            (),
            {
                "run": lambda _self, _settings, *, cancellation=None: (
                    DiagnosticResult("OCR", "error", message),
                )
            },
        )()
        dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)
        pool.run_next()
        self.application.processEvents()
        dialog.resize(620, 440)
        font = dialog.font()
        font.setPointSize(font.pointSize() + 4)
        dialog.setFont(font)
        dialog.show()
        self.application.processEvents()
        dialog.details_toggle.click()
        dialog.selected_details.moveCursor(QTextCursor.MoveOperation.End)
        self.application.processEvents()
        scrollbar = dialog.selected_details.verticalScrollBar()
        self.assertGreater(scrollbar.maximum(), 0)
        self.assertGreaterEqual(scrollbar.value(), scrollbar.maximum() - 1)
        self.assertTrue(
            dialog.selected_details.toPlainText().endswith("/eng.traineddata")
        )
        dialog.copy_selected.click()
        self.assertIn(message, self.application.clipboard().text())
        dialog.close()
        dialog.deleteLater()

    def test_wrapped_reason_remains_readable_after_resizing(self):
        pool = ManualThreadPool()
        diagnostics = Mock()
        message = (
            "The selected game window is no longer available. "
            "Open the game and select its window again in Settings."
        )
        diagnostics.run.return_value = (
            DiagnosticResult("Capture source", "error", message, "settings"),
        )
        dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)
        pool.run_next()
        dialog.show()
        for width in (760, 600, 520, 760):
            dialog.resize(width, 480)
            QTest.qWait(20)
            label = dialog.remediation_reason
            area = dialog.reason_scroll
            required = label.heightForWidth(label.width())
            self.assertGreaterEqual(label.height(), required)
            self.assertGreaterEqual(
                area.viewport().height() + area.verticalScrollBar().maximum(), required
            )

    def test_long_reason_scrolls_without_displacing_the_fix_or_the_selected_row(self):
        pool = ManualThreadPool()
        diagnostics = Mock()
        message = "Cannot open the selected window <Game>. " * 25
        diagnostics.run.return_value = (
            DiagnosticResult("Capture source", "error", message, "settings"),
            DiagnosticResult(
                "Permissions", "error", "Screen recording denied", "permissions"
            ),
        )
        dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)
        dialog.resize(620, 440)
        dialog.show()
        pool.run_next()
        self.application.processEvents()
        self.assertEqual(dialog.remediation_reason.text(), message)
        self.assertEqual(
            dialog.remediation_reason.textFormat(), Qt.TextFormat.PlainText
        )
        scroll = dialog.reason_scroll.verticalScrollBar()
        self.assertGreater(scroll.maximum(), 0)
        scroll.setValue(scroll.maximum())
        self.assertTrue(
            dialog.table.visualItemRect(dialog.table.item(0, 0)).intersects(
                dialog.table.viewport().rect()
            )
        )
        button = dialog.remediation_button
        self.assertTrue(
            dialog.rect().contains(button.mapTo(dialog, button.rect().bottomRight()))
        )
        self.assertTrue(button.isDefault())
        QTest.keyClick(dialog.table, Qt.Key.Key_Down)
        self.application.processEvents()
        self.assertEqual(scroll.value(), 0)
        self.assertEqual(dialog.remediation_reason.text(), "Screen recording denied")
        self.assertEqual(button.text(), "Open Permissions")
        self.assertTrue(button.isDefault())

    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def test_loading_controls_give_way_to_error_and_warning_summary(self):
        pool = ManualThreadPool()
        diagnostics = type(
            "Diagnostics",
            (),
            {
                "run": lambda _self, _settings, *, cancellation=None: (
                    DiagnosticResult("Capture", "error", "Select a window"),
                    DiagnosticResult("Voices", "warning", "Narrator fallback"),
                )
            },
        )()

        dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)

        self.assertEqual(dialog.windowTitle(), "Check readiness")
        self.assertTrue(dialog.details_toggle.isHidden())
        self.assertTrue(dialog.selected_details.isHidden())
        self.assertTrue(dialog.cancel_button.isDefault())
        self.assertEqual(dialog.summary.text(), "Running readiness checks...")
        self.assertEqual(dialog.table.rowCount(), 0)
        self.assertTrue(dialog.copy_selected.isHidden())
        self.assertTrue(dialog.copy_all.isHidden())
        self.assertTrue(dialog.refresh_button.isHidden())
        pool.run_next()
        self.application.processEvents()

        self.assertEqual(dialog.summary.text(), "Cannot start reading")
        self.assertEqual(dialog.totals.text(), "1 error · 1 warning")
        self.assertIn(dialog.totals.text(), dialog._report_text())
        self.assertFalse(dialog.copy_all.isHidden())
        self.assertFalse(dialog.refresh_button.isHidden())
        self.assertEqual(dialog.table.rowCount(), 2)
        dialog.deleteLater()

    def test_selected_statuses_use_the_window_palette_and_remain_named(self):
        pool = ManualThreadPool()
        diagnostics = Mock()
        diagnostics.run.return_value = (
            DiagnosticResult("Capture", "error", "Select a window"),
            DiagnosticResult("Voices", "warning", "Narrator fallback"),
        )
        dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)
        pool.run_next()
        self.application.processEvents()

        for background, text, highlight, highlighted_text in (
            ("#ffffff", "#202020", "#0065c0", "#ffffff"),
            ("#202020", "#ffffff", "#85c5ff", "#101010"),
        ):
            with self.subTest(background=background):
                palette = dialog.palette()
                for role, color in (
                    (QPalette.ColorRole.Base, background),
                    (QPalette.ColorRole.Text, text),
                    (QPalette.ColorRole.Highlight, highlight),
                    (QPalette.ColorRole.HighlightedText, highlighted_text),
                ):
                    palette.setColor(role, QColor(color))
                dialog.setPalette(palette)
                self.application.processEvents()
                for role in (
                    QPalette.ColorRole.Highlight,
                    QPalette.ColorRole.HighlightedText,
                ):
                    self.assertEqual(
                        dialog.table.palette().color(role), palette.color(role)
                    )
                for row, status in enumerate(("ERROR", "WARNING")):
                    dialog.table.selectRow(row)
                    self.assertEqual(dialog.table.item(row, 0).text(), status)
                    self.assertTrue(dialog._selected_text().startswith(status + " |"))

    def test_details_follow_selection_and_reset_when_checks_restart(self):
        pool = ManualThreadPool()
        results = (
            DiagnosticResult("Runtime", "ok", "Installed at /full/runtime/path"),
            DiagnosticResult("Voices", "warning", "Narrator fallback", "voices"),
            DiagnosticResult("Audio", "error", "No output device", "external-audio"),
        )
        diagnostics = Mock()
        diagnostics.run.return_value = results
        dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)
        pool.run_next()
        self.application.processEvents()
        dialog.show()
        self.application.processEvents()

        self.assertEqual(
            [dialog.table.item(row, 1).text() for row in range(3)],
            ["Audio", "Voices", "Runtime"],
        )
        self.assertEqual(dialog.table.currentRow(), 0)
        self.assertIn("Cannot start reading", dialog.summary.text())
        self.assertTrue(dialog.selected_details.isHidden())
        dialog.details_toggle.setFocus()
        QTest.keyClick(dialog.details_toggle, Qt.Key.Key_Space)
        self.assertFalse(dialog.selected_details.isHidden())
        self.assertIn("No output device", dialog.selected_details.toPlainText())
        dialog.table.selectRow(2)
        self.assertIn("/full/runtime/path", dialog.selected_details.toPlainText())
        dialog.copy_all.click()
        report = self.application.clipboard().text()
        for result in results:
            self.assertIn(result.message, report)
        dialog.refresh()
        self.assertTrue(dialog.details_toggle.isHidden())
        self.assertFalse(dialog.details_toggle.isChecked())
        self.assertTrue(dialog.selected_details.isHidden())
        pool.run_next()
        self.application.processEvents()
        self.assertTrue(dialog.selected_details.isHidden())
        dialog.close()
        dialog.deleteLater()

    def test_changed_settings_discard_stale_probe_results(self):
        pool = ManualThreadPool()

        class Diagnostics:
            def run(self, settings, *, cancellation=None):
                return (
                    DiagnosticResult(
                        "Backend", "ok", f"Using {settings.speech_backend}"
                    ),
                )

        dialog = ReadinessDialog(
            AppSettings(speech_backend="pocket-tts"),
            Diagnostics(),
            thread_pool=pool,
        )
        dialog.update_settings(AppSettings(speech_backend="moss-tts"))

        pool.run_next()
        self.application.processEvents()
        self.assertEqual(dialog.table.rowCount(), 0)
        self.assertEqual(dialog.summary.text(), "Running readiness checks...")

        pool.run_next()
        self.application.processEvents()
        self.assertEqual(dialog.table.item(0, 2).text(), "Using moss-tts")
        dialog.deleteLater()

    def test_suspended_dialog_defers_all_refreshes_until_visible_resume(self):
        pool = ManualThreadPool()
        diagnostics = Mock()
        diagnostics.run.return_value = (DiagnosticResult("OCR", "ok", "Ready"),)
        dialog = ReadinessDialog(
            AppSettings(), diagnostics, thread_pool=pool, suspended=True
        )
        dialog.show()
        current = AppSettings(speech_backend="moss-tts")
        dialog.update_settings(current)
        dialog.refresh()
        self.assertEqual(pool.tasks, [])
        self.assertFalse(dialog.refresh_button.isEnabled())
        self.assertIn("finish updating", dialog.summary.text())
        self.assertTrue(dialog.reading_button.isHidden())

        dialog.resume_checks(current)
        dialog.resume_checks(current)
        self.assertEqual(len(pool.tasks), 1)
        pool.run_next()
        self.application.processEvents()
        self.assertEqual(diagnostics.run.call_args.args, (current,))
        self.assertFalse(diagnostics.run.call_args.kwargs["cancellation"].is_set())
        self.assertEqual(dialog.table.item(0, 2).text(), "Ready")

    def test_suspending_inflight_probe_discards_late_failure_and_cancels_token(self):
        pool = ManualThreadPool()
        diagnostics = Mock()
        dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)
        dialog.show()
        cancelled = []

        def old_probe(_settings, *, cancellation):
            dialog.suspend_checks()
            cancelled.append(cancellation.is_set())
            return (DiagnosticResult("OCR", "error", "OCR service is shutting down"),)

        diagnostics.run.side_effect = old_probe
        pool.run_next()
        self.application.processEvents()
        self.assertEqual(cancelled, [True])
        self.assertEqual(dialog.table.rowCount(), 0)
        self.assertIn("finish updating", dialog.summary.text())
        diagnostics.run.side_effect = None
        diagnostics.run.return_value = (DiagnosticResult("OCR", "ok", "Reloaded"),)
        dialog.resume_checks(AppSettings())
        pool.run_next()
        self.application.processEvents()
        self.assertEqual(dialog.table.item(0, 2).text(), "Reloaded")

    def test_closed_suspended_dialog_waits_for_reopen(self):
        pool = ManualThreadPool()
        diagnostics = Mock()
        diagnostics.run.return_value = ()
        dialog = ReadinessDialog(
            AppSettings(), diagnostics, thread_pool=pool, suspended=True
        )
        dialog.show()
        dialog.close()
        dialog.resume_checks(AppSettings())
        self.assertEqual(pool.tasks, [])
        dialog.update_settings(AppSettings())
        dialog.show()
        pool.run_next()
        self.application.processEvents()
        self.assertTrue(dialog.reading_button.isVisible())

    def test_cancelled_probe_cannot_restore_stale_readiness(self):
        pool = ManualThreadPool()
        diagnostics = type(
            "Diagnostics",
            (),
            {
                "run": lambda _self, _settings, *, cancellation=None: (
                    DiagnosticResult("Capture", "ok", "Ready"),
                )
            },
        )()
        dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)

        dialog.cancel_checks()
        pool.run_next()
        self.application.processEvents()

        self.assertEqual(dialog.table.rowCount(), 0)
        self.assertIn("No readiness result", dialog.summary.text())
        self.assertFalse(dialog.remediation_button.isEnabled())
        dialog.deleteLater()

    def test_closed_probe_cannot_publish_late_results(self):
        for action in ("close", "reject", "accept", "escape"):
            with self.subTest(action=action):
                pool = ManualThreadPool()
                diagnostics = Mock()
                diagnostics.run.return_value = (DiagnosticResult("OCR", "ok", "Ready"),)
                dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)
                dialog.show()
                if action == "escape":
                    QTest.keyClick(dialog, Qt.Key.Key_Escape)
                else:
                    getattr(dialog, action)()
                self.assertFalse(dialog.runner.active)
                pool.run_next()
                self.application.processEvents()
                self.assertFalse(dialog.isVisible())
                self.assertEqual(dialog.table.rowCount(), 0)
                self.assertTrue(dialog.reading_button.isHidden())
                self.assertTrue(
                    diagnostics.run.call_args.kwargs["cancellation"].is_set()
                )
                dialog.deleteLater()

    def test_malformed_probe_result_is_a_visible_retryable_failure(self):
        for result in (None, [], (object(),)):
            with self.subTest(result=result):
                pool = ManualThreadPool()
                diagnostics = Mock()
                diagnostics.run.return_value = result
                dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)
                pool.run_next()
                self.application.processEvents()
                self.assertIn("Checks failed", dialog.summary.text())
                self.assertIn("malformed", dialog.summary.text())
                self.assertEqual(dialog.table.rowCount(), 0)
                self.assertTrue(dialog.refresh_button.isEnabled())
                self.assertFalse(dialog.remediation_button.isEnabled())
                self.assertTrue(dialog.reading_button.isHidden())
                diagnostics.run.return_value = (DiagnosticResult("OCR", "ok", "Ready"),)
                dialog.refresh_button.click()
                self.assertFalse(dialog.refresh_button.isEnabled())
                self.assertFalse(dialog.progress.isHidden())
                pool.run_next()
                self.application.processEvents()
                self.assertEqual(
                    [
                        (
                            dialog.table.item(row, 1).text(),
                            dialog.table.item(row, 2).text(),
                        )
                        for row in range(dialog.table.rowCount())
                    ],
                    [("OCR", "Ready")],
                )
                self.assertFalse(dialog.reading_button.isHidden())
                self.assertTrue(dialog.progress.isHidden())
                dialog.close()
                dialog.deleteLater()

    def test_selects_first_blocking_error_and_emits_only_its_remediation(self):
        pool = ManualThreadPool()
        diagnostics = type(
            "Diagnostics",
            (),
            {
                "run": lambda _self, _settings, *, cancellation=None: (
                    DiagnosticResult("Tesseract OCR", "error", "Install it"),
                    DiagnosticResult(
                        "Character voices",
                        "warning",
                        "Missing reference",
                        "voices",
                    ),
                    DiagnosticResult(
                        "Capture source",
                        "error",
                        "Select a window",
                        "settings",
                    ),
                )
            },
        )()
        settings_requests = []
        voice_requests = []
        dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)
        dialog.settings_requested.connect(lambda: settings_requests.append(True))
        dialog.voices_requested.connect(lambda: voice_requests.append(True))
        dialog.show()

        self.assertFalse(dialog.remediation_button.isEnabled())
        self.assertIn("Wait", dialog.remediation_reason.text())
        pool.run_next()
        self.application.processEvents()

        self.assertEqual(dialog.table.currentRow(), 0)
        self.assertIn("Cannot start reading", dialog.summary.text())
        self.assertFalse(dialog.remediation_button.isEnabled())
        dialog.table.selectRow(1)
        self.assertEqual(dialog.remediation_button.text(), "Open Settings")
        self.assertEqual(dialog.check_name.text(), "Capture source")
        self.assertEqual(dialog.remediation_reason.text(), "Select a window")
        self.assertEqual(
            dialog.remediation_button.property("vnttsActionIcon"), "settings"
        )
        self.assertTrue(dialog.remediation_button.isEnabled())
        dialog.remediation_button.click()
        self.assertEqual(settings_requests, [True])
        self.assertEqual(voice_requests, [])
        self.assertFalse(dialog.isVisible())

        dialog.show()
        dialog.table.setFocus()
        QTest.keyClick(dialog.table, Qt.Key.Key_Down)
        self.assertEqual(dialog.table.currentRow(), 2)
        self.assertEqual(dialog.remediation_button.text(), "Open Voices")
        self.assertEqual(
            dialog.remediation_button.property("vnttsActionIcon"), "audio-lines"
        )
        dialog.remediation_button.setFocus()
        QTest.keyClick(dialog.remediation_button, Qt.Key.Key_Return)
        self.assertEqual(voice_requests, [True])
        self.assertFalse(dialog.isVisible())
        self.assertIn(
            "Resolve the errors before reading", dialog.remediation_reason.text()
        )

        dialog.table.selectRow(0)
        self.assertFalse(dialog.remediation_button.isEnabled())
        self.assertIn("No automatic fix", dialog.remediation_reason.text())
        dialog.refresh()
        dialog.remediation_button.click()
        self.assertEqual(settings_requests, [True])
        self.assertEqual(voice_requests, [True])
        self.assertTrue(dialog.remediation_button.isHidden())
        dialog.deleteLater()

    def test_external_ocr_and_audio_errors_name_next_action_without_false_button(self):
        pool = ManualThreadPool()
        diagnostics = type(
            "Diagnostics",
            (),
            {
                "run": lambda _self, _settings, *, cancellation=None: (
                    DiagnosticResult(
                        "Tesseract OCR", "error", "not found", "external-ocr"
                    ),
                    DiagnosticResult(
                        "Audio output", "error", "no device", "external-audio"
                    ),
                )
            },
        )()
        dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)
        pool.run_next()
        self.application.processEvents()

        self.assertEqual(dialog.table.currentRow(), 0)
        self.assertIn(
            "Tesseract OCR library with language data", dialog.remediation_reason.text()
        )
        self.assertEqual(dialog.remediation_button.text(), "Tesseract install guide")
        self.assertEqual(
            dialog.remediation_button.property("vnttsActionIcon"), "circle-help"
        )
        self.assertTrue(dialog.remediation_button.isDefault())
        self.assertFalse(dialog.copy_selected.autoDefault())
        with patch(
            "vntts.readiness_ui.QDesktopServices.openUrl", return_value=True
        ) as open_url:
            dialog.remediation_button.click()
        self.assertEqual(
            open_url.call_args.args[0].toString(),
            "https://tesseract-ocr.github.io/tessdoc/Installation.html",
        )
        with patch("vntts.readiness_ui.QDesktopServices.openUrl", return_value=False):
            dialog.remediation_button.click()
        self.assertIn("Could not open", dialog.remediation_reason.text())
        dialog.table.selectRow(1)
        self.assertIn("system sound settings", dialog.remediation_reason.text())
        self.assertTrue(dialog.remediation_button.isHidden())
        dialog.show()
        self.application.processEvents()
        self.assertFalse(dialog.selected_details.isVisibleTo(dialog))
        dialog.details_toggle.click()
        self.assertTrue(dialog.selected_details.isVisibleTo(dialog))
        dialog.deleteLater()

    def test_ocr_recovery_uses_configured_language(self):
        pool = ManualThreadPool()
        diagnostics = type(
            "Diagnostics",
            (),
            {
                "run": lambda _self, _settings, *, cancellation=None: (
                    DiagnosticResult(
                        "Tesseract OCR", "error", "not found", "external-ocr"
                    ),
                )
            },
        )()
        dialog = ReadinessDialog(
            AppSettings(ocr_language="jpn"), diagnostics, thread_pool=pool
        )
        pool.run_next()
        self.application.processEvents()
        self.assertIn("Japanese (jpn)", dialog.remediation_reason.text())
        self.assertNotIn("English", dialog.remediation_reason.text())
        dialog.update_settings(AppSettings(ocr_language="eng+jpn"))
        pool.run_next()
        self.application.processEvents()
        self.assertIn("English (eng), Japanese (jpn)", dialog.remediation_reason.text())
        dialog.deleteLater()

    def test_ready_row_explains_that_no_action_is_needed(self):
        pool = ManualThreadPool()
        diagnostics = type(
            "Diagnostics",
            (),
            {
                "run": lambda _self, _settings, *, cancellation=None: (
                    DiagnosticResult("Audio output", "ok", "Speakers"),
                )
            },
        )()
        dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)

        pool.run_next()
        self.application.processEvents()

        self.assertEqual(dialog.table.currentRow(), 0)
        self.assertFalse(dialog.remediation_button.isEnabled())
        self.assertIn("no remediation is needed", dialog.remediation_reason.text())
        self.assertTrue(dialog.table.accessibleName())
        self.assertTrue(dialog.remediation_reason.accessibleName())
        self.assertTrue(dialog.remediation_button.accessibleName())
        dialog.resize(520, 360)
        dialog.show()
        self.application.processEvents()
        self.assertTrue(dialog.table.isVisibleTo(dialog))
        self.assertFalse(dialog.remediation_reason.isVisibleTo(dialog))
        self.assertFalse(dialog.selected_details.isVisibleTo(dialog))
        self.assertTrue(dialog.reading_button.isVisibleTo(dialog))
        self.assertLessEqual(
            dialog.reading_button.mapTo(
                dialog, dialog.reading_button.rect().topRight()
            ).x(),
            dialog.contentsRect().right(),
        )
        dialog.deleteLater()

    def test_success_opens_reading_but_errors_hide_that_route(self):
        pool = ManualThreadPool()

        class Diagnostics:
            results = (DiagnosticResult("Audio output", "ok", "Speakers"),)

            def run(self, _settings, *, cancellation=None):
                return self.results

        diagnostics = Diagnostics()
        dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)
        requested = []
        dialog.reading_requested.connect(lambda: requested.append(True))
        pool.run_next()
        self.application.processEvents()
        dialog.show()
        self.assertTrue(dialog.reading_button.isVisibleTo(dialog))
        dialog.reading_button.click()
        self.assertEqual(requested, [True])
        self.assertFalse(dialog.isVisible())

        diagnostics.results = (
            DiagnosticResult(
                "Character voices", "warning", "Narrator fallback", "voices"
            ),
        )
        dialog.refresh()
        pool.run_next()
        self.application.processEvents()
        dialog.show()
        self.assertTrue(dialog.reading_button.isVisibleTo(dialog))
        self.assertTrue(dialog.reading_button.isDefault())
        self.assertFalse(dialog.remediation_button.isDefault())
        self.assertEqual(dialog.totals.text(), "1 warning")
        self.assertIn("Narrator fallback", dialog.remediation_reason.text())
        QTest.keyClick(dialog.table, Qt.Key.Key_Return)
        self.assertEqual(requested, [True, True])

        diagnostics.results = (DiagnosticResult("Tesseract OCR", "error", "Missing"),)
        dialog.refresh()
        pool.run_next()
        self.application.processEvents()
        dialog.show()
        self.assertFalse(dialog.reading_button.isVisibleTo(dialog))
        dialog.close()
        dialog.deleteLater()

    def test_failed_probe_has_recovery_without_stale_action(self):
        pool = ManualThreadPool()
        diagnostics = Mock()
        diagnostics.run.return_value = (
            DiagnosticResult(
                "Character voices", "warning", "Narrator fallback", "voices"
            ),
        )
        dialog = ReadinessDialog(AppSettings(), diagnostics, thread_pool=pool)
        pool.run_next()
        self.application.processEvents()
        self.assertFalse(dialog.reading_button.isHidden())
        self.assertTrue(dialog.remediation_button.isEnabled())

        diagnostics.run.side_effect = RuntimeError("device probe failed")
        dialog.refresh_button.click()
        pool.run_next()
        self.application.processEvents()

        self.assertIn("device probe failed", dialog.summary.text())
        self.assertTrue(dialog.refresh_button.isEnabled())
        self.assertFalse(dialog.remediation_button.isEnabled())
        self.assertTrue(dialog.reading_button.isHidden())
        self.assertEqual(dialog.table.rowCount(), 0)
        self.assertFalse(dialog.copy_selected.isEnabled())
        self.assertFalse(dialog.copy_all.isEnabled())
        self.assertIn("Select a warning or error", dialog.remediation_reason.text())

        diagnostics.run.side_effect = None
        dialog.refresh_button.click()
        pool.run_next()
        self.application.processEvents()
        self.assertEqual(dialog.table.item(0, 2).text(), "Narrator fallback")
        self.assertFalse(dialog.reading_button.isHidden())
        self.assertTrue(dialog.remediation_button.isEnabled())
        dialog.deleteLater()


if __name__ == "__main__":
    unittest.main()
