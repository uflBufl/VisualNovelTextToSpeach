import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QKeySequence, QTextCursor  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QTabWidget  # noqa: E402

from vntts.support import (  # noqa: E402
    GameImportLog,
    NativeSpeechLog,
    RuntimeSupportLog,
)
from vntts.support_ui import SupportCenterDialog  # noqa: E402


class FakeEventLog:
    def __init__(self, entries=()):
        self.entries = list(entries)

    def snapshot(self):
        return list(self.entries)


def event(index):
    return {
        "recorded_at": (
            datetime(2026, 8, 22, 12, tzinfo=timezone.utc) + timedelta(seconds=index)
        ).isoformat(),
        "level": "status",
        "message": f"event {index}",
    }


class SupportCenterDialogTest(unittest.TestCase):
    def setUp(self):
        self.error_log = FakeEventLog()
        error_patch = patch("vntts.support.application_error_log", self.error_log)
        error_patch.start()
        self.addCleanup(error_patch.stop)
        self.native_log = NativeSpeechLog()
        self.game_import_log = GameImportLog()
        native_patch = patch("vntts.support.native_speech_log", self.native_log)
        game_import_patch = patch("vntts.support.game_import_log", self.game_import_log)
        native_patch.start()
        game_import_patch.start()
        self.addCleanup(native_patch.stop)
        self.addCleanup(game_import_patch.stop)

    def test_runtime_log_includes_application_errors_native_timings_and_game_imports(
        self,
    ):
        dialog = SupportCenterDialog(FakeEventLog())
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        self.error_log.entries.append(
            {"level": "error", "message": "Preparation catalog could not be opened"}
        )
        self.native_log.add("moss-native", "MOSS native: gen_s=1.25")
        self.game_import_log.record("folder-result", missing=["game configuration"])
        dialog.refresh()
        text = dialog.events.toPlainText()
        self.assertIn("Preparation catalog could not be opened", text)
        self.assertIn("MOSS native: gen_s=1.25", text)
        self.assertIn("Game import: folder-result", text)
        self.assertIn("missing=['game configuration']", text)

    def test_previous_session_and_event_timestamps_are_not_current_status(self):
        entry = event(0)
        dialog = SupportCenterDialog(FakeEventLog([entry]))
        report = {"status": "finished", "started_at": "2026-08-21T10:00:00+00:00"}
        dialog.reading_status_provider = lambda: report
        dialog.refresh()
        self.assertIn(entry["recorded_at"], dialog.events.toPlainText())
        self.assertIn("Last completed session", dialog.reading_status.text())
        self.assertIn(report["started_at"], dialog.reading_status.text())
        self.assertTrue(dialog.reading_start.isEnabled())
        self.assertFalse(dialog.reading_stop.isEnabled())
        report["status"] = "recording"
        dialog.refresh_reading_session()
        self.assertIn("Current session", dialog.reading_status.text())
        self.assertFalse(dialog.reading_start.isEnabled())
        self.assertTrue(dialog.reading_stop.isEnabled())
        dialog.close()
        dialog.deleteLater()

    def test_report_privacy_is_visible_beside_export_without_empty_report_tab(self):
        dialog = SupportCenterDialog(FakeEventLog())

        self.assertIn("review the ZIP", dialog.privacy_note.text())
        self.assertIn("excludes screenshots", dialog.privacy_note.toolTip())
        self.assertTrue(dialog.privacy_note.wordWrap())
        self.assertEqual(dialog.findChildren(QTabWidget), [])
        self.assertFalse(dialog.export_button.isDefault())
        requested = []
        dialog.export_requested.connect(lambda: requested.append(True))
        dialog.show()
        dialog.events.setFocus()
        QTest.keyClick(dialog.events, Qt.Key.Key_Return)
        self.assertEqual(requested, [])
        dialog.close()
        dialog.deleteLater()

    def test_copy_reading_report_uses_current_context_on_every_click(self):
        dialog = SupportCenterDialog(FakeEventLog())
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        report = "Reading stopped\nGame: fixture"
        dialog.reading_report_provider = lambda: report
        dialog.copy_reading_report_button.click()
        self.assertEqual(self.application.clipboard().text(), report)
        report = "Speaking\nMira: A new line.\nAudio: prepared"
        dialog.copy_reading_report_button.click()
        self.assertEqual(self.application.clipboard().text(), report)
        self.assertIn(
            "review it before sharing", dialog.copy_reading_report_button.toolTip()
        )

    def test_reading_report_expands_refreshes_and_preserves_unchanged_selection(self):
        dialog = SupportCenterDialog(FakeEventLog())
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        report = "Current dialogue\nMira: " + "complete dialogue text " * 40
        dialog.reading_report_provider = lambda: report
        dialog.resize(620, 600)
        dialog.show()
        self.application.processEvents()
        self.assertTrue(dialog.reading_report_view.isHidden())
        dialog.reading_report_toggle.click()
        self.application.processEvents()
        view = dialog.reading_report_view
        self.assertTrue(view.isVisible())
        self.assertEqual(view.toPlainText(), report)
        cursor = view.textCursor()
        cursor.setPosition(2)
        cursor.setPosition(10, QTextCursor.MoveMode.KeepAnchor)
        view.setTextCursor(cursor)
        selection = cursor.selectedText()
        dialog.refresh()
        self.assertEqual(view.textCursor().selectedText(), selection)
        self.assertEqual(dialog.body_scroll.horizontalScrollBar().maximum(), 0)
        self.assertEqual(view.horizontalScrollBar().maximum(), 0)
        report = "Speaking\nAda: The current line.\nStory: fixture:2"
        dialog.refresh()
        self.assertEqual(view.toPlainText(), report)
        dialog.reading_report_toggle.click()
        report = "Reading stopped"
        dialog.refresh()
        self.assertNotEqual(view.toPlainText(), report)
        dialog.reading_report_toggle.click()
        self.assertEqual(view.toPlainText(), report)

    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def test_new_events_preserve_manual_selection_until_requested(self):
        log = FakeEventLog(event(index) for index in range(100))
        dialog = SupportCenterDialog(log)
        self.assertEqual(dialog.windowTitle(), "Support and logs")
        dialog.show()
        self.application.processEvents()
        dialog.refresh()
        cursor = dialog.events.textCursor()
        cursor.setPosition(2)
        cursor.setPosition(9, QTextCursor.MoveMode.KeepAnchor)
        dialog.events.setTextCursor(cursor)
        original_selection = cursor.selectedText()
        original_geometry = dialog.events.geometry()

        log.entries.append(event(100))
        dialog.refresh()

        self.assertEqual(dialog.events.textCursor().selectedText(), original_selection)
        self.assertTrue(dialog.new_events_button.isVisible())
        self.assertEqual(dialog.pending_event_count, 1)
        dialog.events.copy()
        self.assertEqual(self.application.clipboard().text(), original_selection)
        self.application.processEvents()
        self.assertEqual(dialog.events.geometry(), original_geometry)
        dialog.show_new_events()
        self.application.processEvents()
        self.assertFalse(dialog.new_events_button.isVisible())
        self.assertEqual(
            dialog.events.verticalScrollBar().value(),
            dialog.events.verticalScrollBar().maximum(),
        )
        dialog.close()
        dialog.deleteLater()

    def test_log_rotation_is_visible_without_forcing_manual_viewport(self):
        log = FakeEventLog(event(index) for index in range(100))
        dialog = SupportCenterDialog(log)
        dialog.show()
        self.application.processEvents()
        dialog.refresh()
        dialog.events.verticalScrollBar().setValue(0)

        log.entries = [event(30), event(31)]
        dialog.refresh()

        self.assertIn("event 30", dialog.events.toPlainText())
        self.assertTrue(dialog.new_events_button.isVisible())
        self.assertEqual(dialog.pending_event_count, 2)
        dialog.close()
        dialog.deleteLater()

    def test_bounded_log_rollover_preserves_selection_and_counts_only_new_events(self):
        start = datetime(2026, 8, 22, 12, tzinfo=timezone.utc)
        clock = iter(start + timedelta(seconds=index) for index in (2, 4, 6, 8, 10))
        log = RuntimeSupportLog(maximum_entries=3, clock=lambda: next(clock))
        self.error_log.entries = [event(1), event(3), event(5)]
        log.add("status", "Evicted event 🎵")
        log.add("status", "Retained event 🎵\r\nCopy this detail")
        log.add("status", "Retained tail")
        dialog = SupportCenterDialog(log)
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        dialog.show()
        dialog.events.moveCursor(QTextCursor.MoveOperation.Start)
        self.assertTrue(dialog.events.find("Copy this detail"))

        log.add("status", "One new event")
        dialog.refresh()

        self.assertEqual(dialog.events.textCursor().selectedText(), "Copy this detail")
        self.assertNotIn("Evicted event", dialog.events.toPlainText())
        self.assertEqual(dialog.pending_event_count, 1)
        self.assertEqual(dialog.new_events_button.text(), "1 new event")

        log.add("status", "Another new event")
        dialog.refresh()

        self.assertFalse(dialog.events.textCursor().hasSelection())
        self.assertEqual(dialog.pending_event_count, 2)

    def test_export_progress_cancel_failure_and_retry_are_local(self):
        dialog = SupportCenterDialog(FakeEventLog())
        requested = []
        dialog.export_requested.connect(lambda: requested.append(True))

        dialog.request_export()

        self.assertEqual(requested, [True])
        self.assertFalse(dialog.export_button.isEnabled())
        self.assertIn("Choosing", dialog.operation_status.toPlainText())
        dialog.set_export_result(None, "Support report export cancelled.")
        self.assertTrue(dialog.export_button.isEnabled())
        self.assertIn("cancelled", dialog.operation_status.toPlainText())

        dialog.request_export()
        dialog.set_export_started()
        self.assertIn("Creating support report", dialog.operation_status.toPlainText())
        dialog.request_diagnostics()
        dialog.set_launcher_result("diagnostics", False, "Diagnostics unavailable")
        self.assertIn("Creating support report", dialog.operation_status.toPlainText())
        self.assertIn("Diagnostics unavailable", dialog.operation_status.toPlainText())
        self.assertFalse(dialog.export_button.isEnabled())
        dialog.set_export_result(False, "disk full")
        self.assertTrue(dialog.export_button.isEnabled())
        self.assertIn("disk full", dialog.operation_status.toPlainText())

        dialog.request_export()
        dialog.set_export_result(True, "/tmp/support.zip")
        self.assertTrue(dialog.export_button.isEnabled())
        dialog.request_settings_folder()
        dialog.set_launcher_result("settings-folder", True, "Settings folder opened")
        self.assertIn("/tmp/support.zip", dialog.operation_status.toPlainText())
        dialog.close()
        dialog.deleteLater()

    def test_long_export_error_is_copyable_without_growing_the_window(self):
        dialog = SupportCenterDialog(FakeEventLog(event(i) for i in range(10)))
        font = dialog.font()
        font.setPointSize(16)
        dialog.setFont(font)
        dialog.resize(620, 420)
        dialog.show()
        self.application.processEvents()
        original_size = dialog.size()
        original_geometry = dialog.events.geometry()
        error = "<b>Unreadable log</b>: " + "long-folder/" * 100
        path = "/Volumes/Reports/" + "session/" * 100 + "support.zip"
        for successful, message in ((False, error), (True, path)):
            with self.subTest(successful=successful):
                dialog.set_export_result(successful, message)
                self.application.processEvents()
                self.assertEqual(dialog.size(), original_size)
                self.assertEqual(dialog.events.geometry(), original_geometry)
                self.assertIn(message, dialog.operation_status.toPlainText())
                self.assertGreater(
                    dialog.operation_status.verticalScrollBar().maximum(), 0
                )
                dialog.operation_status.setFocus()
                QTest.keySequence(
                    dialog.operation_status,
                    QKeySequence(QKeySequence.StandardKey.SelectAll),
                )
                QTest.keySequence(
                    dialog.operation_status, QKeySequence(QKeySequence.StandardKey.Copy)
                )
                self.assertIn(message, self.application.clipboard().text())
                self.assertTrue(dialog.export_button.isEnabled())
                dialog.hide()
                dialog.show()
                self.assertIn(message, dialog.operation_status.toPlainText())
        dialog.close()
        dialog.deleteLater()

    def test_launchers_have_independent_local_result_and_retry_states(self):
        dialog = SupportCenterDialog(FakeEventLog())
        diagnostics = []
        settings = []
        dialog.diagnostics_requested.connect(lambda: diagnostics.append(True))
        dialog.settings_folder_requested.connect(lambda: settings.append(True))
        dialog.resize(620, 420)
        dialog.layout().activate()
        initial_size = dialog.size()

        dialog.diagnostics_button.setFocus()
        QTest.keyClick(dialog.diagnostics_button, Qt.Key.Key_Return)

        self.assertEqual(diagnostics, [True])
        self.assertFalse(dialog.diagnostics_button.isEnabled())
        self.assertTrue(dialog.export_button.isEnabled())
        self.assertTrue(dialog.settings_button.isEnabled())
        self.assertIn("Opening live diagnostics", dialog.operation_status.toPlainText())
        dialog.set_launcher_result(
            "diagnostics", False, "Unable to open live diagnostics"
        )
        self.assertTrue(dialog.diagnostics_button.isEnabled())
        self.assertIn("retry", dialog.operation_status.toPlainText())

        dialog.settings_button.click()
        self.assertEqual(settings, [True])
        self.assertFalse(dialog.settings_button.isEnabled())
        self.assertTrue(dialog.diagnostics_button.isEnabled())
        dialog.set_launcher_result(
            "settings-folder", True, "Settings folder opened: /tmp/settings"
        )
        self.assertTrue(dialog.settings_button.isEnabled())
        self.assertIn("/tmp/settings", dialog.operation_status.toPlainText())
        for button in (
            dialog.diagnostics_button,
            dialog.export_button,
            dialog.settings_button,
        ):
            self.assertTrue(button.accessibleName())
            self.assertFalse(button.shortcut().isEmpty())
            self.assertIn(
                button.shortcut().toString(QKeySequence.SequenceFormat.NativeText),
                button.toolTip(),
            )
        self.assertEqual(dialog.size(), initial_size)
        dialog.close()
        dialog.deleteLater()


if __name__ == "__main__":
    unittest.main()
