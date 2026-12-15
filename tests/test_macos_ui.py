import os
import unittest
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeySequence  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QPushButton  # noqa: E402

from tests.qt_task_fixtures import flush_deferred_deletes  # noqa: E402
from vntts.macos_ui import MacOSPermissionsDialog, privacy_urls  # noqa: E402


class MacOSPermissionsDialogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(flush_deferred_deletes)

    def test_permissions_fit_in_two_rows_and_wrap_actions_with_large_text(self):
        provider = Mock(return_value={"screen_capture": True, "accessibility": True})
        dialog = MacOSPermissionsDialog(status_provider=provider)
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        dialog.show()
        self.application.processEvents()
        form = dialog.permission_fields.layout()
        screen_controls = form.itemAt(1).widget()
        accessibility_controls = form.itemAt(3).widget()
        screen_label = form.labelForField(screen_controls)
        accessibility_label = form.labelForField(accessibility_controls)
        self.assertTrue(dialog.error_panel.isHidden())
        self.assertTrue(dialog.request_status.isHidden())
        self.assertTrue(dialog.note.isHidden())
        self.assertAlmostEqual(
            screen_label.geometry().center().y(),
            screen_controls.geometry().center().y(),
            delta=3,
        )
        self.assertAlmostEqual(
            accessibility_label.geometry().center().y(),
            accessibility_controls.geometry().center().y(),
            delta=3,
        )
        self.assertLess(dialog.height(), 180)

        font = dialog.font()
        font.setPointSize(18)
        dialog.setFont(font)
        dialog.resize(500, dialog.height())
        provider.return_value = {"screen_capture": False, "accessibility": False}
        dialog.refresh()
        self.application.processEvents()

        self.assertGreater(screen_controls.y(), screen_label.y())
        self.assertGreater(accessibility_controls.y(), accessibility_label.y())
        for label in (screen_label, accessibility_label):
            self.assertGreaterEqual(label.height(), label.sizeHint().height())
        self.assertLessEqual(
            accessibility_controls.geometry().right(),
            dialog.permission_fields.width(),
        )

    def test_dialog_shows_status_and_refreshes_after_request(self):
        status_provider = Mock(
            side_effect=[
                {"screen_capture": False, "accessibility": None},
                {"screen_capture": True, "accessibility": False},
            ]
        )
        screen_request = Mock()
        dialog = MacOSPermissionsDialog(
            status_provider=status_provider,
            screen_request=screen_request,
        )

        self.assertEqual(dialog.screen_status.text(), "Not granted")
        self.assertEqual(dialog.accessibility_status.text(), "Could not check")
        self.assertTrue(dialog.note.isHidden())
        self.assertTrue(dialog.error_panel.isHidden())
        self.assertTrue(dialog.request_accessibility_button.isHidden())

        dialog.request_screen()

        screen_request.assert_called_once_with()
        self.assertEqual(dialog.screen_status.text(), "Granted")
        self.assertEqual(dialog.accessibility_status.text(), "Not granted")
        self.assertTrue(dialog.request_screen_button.isHidden())
        self.assertEqual(dialog.open_screen_button.text(), "Manage in Settings")
        self.assertFalse(dialog.request_accessibility_button.isHidden())
        self.assertEqual(dialog.open_accessibility_button.text(), "Open Settings")
        self.assertFalse(dialog.note.isHidden())
        self.assertIn("Restart VNTTS", dialog.note.text())
        dialog.deleteLater()

    def test_dialog_opens_specific_system_settings_page(self):
        url_opener = Mock(return_value=True)
        dialog = MacOSPermissionsDialog(
            status_provider=lambda: {
                "screen_capture": False,
                "accessibility": False,
            },
            url_opener=url_opener,
        )
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        dialog.show()
        self.application.processEvents()
        size_before = dialog.size()

        dialog.open_settings("accessibility")
        self.application.processEvents()

        opened_url = url_opener.call_args.args[0]
        self.assertEqual(opened_url.toString(), privacy_urls["accessibility"])
        self.assertTrue(dialog.error_panel.isHidden())
        self.assertEqual(dialog.size(), size_before)

    def test_request_preserves_permission_state_during_pending_and_failure(self):
        dialog_holder = {}

        def failing_request():
            dialog = dialog_holder["dialog"]
            self.assertFalse(dialog.request_screen_button.isEnabled())
            self.assertEqual(dialog.screen_status.text(), "Not granted")
            self.assertEqual(
                dialog.request_status.text(),
                "Requesting permission…",
            )
            raise RuntimeError("native request failed")

        dialog = MacOSPermissionsDialog(
            status_provider=lambda: {
                "screen_capture": False,
                "accessibility": False,
            },
            screen_request=failing_request,
        )
        dialog_holder["dialog"] = dialog

        dialog.request_screen()

        self.assertTrue(dialog.request_screen_button.isEnabled())
        self.assertTrue(dialog.request_status.isHidden())
        self.assertEqual(
            dialog.error_title.text(),
            "Could not request Screen Recording permission",
        )
        self.assertEqual(dialog.error_details.toPlainText(), "native request failed")
        self.assertIn("Open Settings", dialog.error_guidance.text())
        self.assertEqual(dialog.accessibility_status.text(), "Not granted")
        self.assertEqual(
            dialog.screen_status.accessibleName(),
            "Screen recording permission status",
        )
        dialog.deleteLater()

    def test_status_refreshes_after_returning_from_system_settings(self):
        status_provider = Mock(
            side_effect=[
                {"screen_capture": False, "accessibility": False},
                {"screen_capture": True, "accessibility": False},
            ]
        )
        dialog = MacOSPermissionsDialog(
            status_provider=status_provider,
            url_opener=Mock(return_value=True),
        )

        dialog.open_settings("screen_capture")
        QApplication.sendEvent(dialog, QEvent(QEvent.Type.WindowActivate))
        self.application.processEvents()

        self.assertEqual(dialog.screen_status.text(), "Granted")
        self.assertFalse(dialog.note.isHidden())
        self.assertTrue(dialog.error_panel.isHidden())
        self.assertEqual(status_provider.call_count, 2)
        dialog.deleteLater()

    def test_return_from_screen_settings_explains_restart_if_status_stays_denied(self):
        dialog = MacOSPermissionsDialog(
            status_provider=lambda: {"screen_capture": False, "accessibility": True},
            url_opener=Mock(return_value=True),
        )
        self.addCleanup(dialog.deleteLater)
        dialog.open_settings("screen_capture")
        QApplication.sendEvent(dialog, QEvent(QEvent.Type.WindowActivate))
        self.application.processEvents()

        self.assertEqual(dialog.screen_status.text(), "Not granted")
        self.assertTrue(dialog.error_panel.isHidden())
        self.assertFalse(dialog.note.isHidden())
        self.assertIn("If you changed Screen Recording", dialog.note.text())

    def test_status_provider_failure_is_reported_without_modal_dialog(self):
        dialog = MacOSPermissionsDialog(
            status_provider=Mock(side_effect=RuntimeError("status unavailable")),
        )

        self.assertEqual(
            dialog.screen_status.text(),
            "Could not check",
        )
        self.assertEqual(
            dialog.accessibility_status.text(),
            "Could not check",
        )
        self.assertTrue(dialog.request_screen_button.isHidden())
        self.assertTrue(dialog.request_accessibility_button.isHidden())
        self.assertEqual(dialog.error_title.text(), "Could not check permissions")
        self.assertIn("Refresh status", dialog.error_guidance.text())
        self.assertEqual(
            dialog.error_details.toPlainText().count("status unavailable"), 1
        )
        dialog.deleteLater()

    def test_native_request_refreshes_again_on_return(self):
        provider = Mock(
            side_effect=[
                {"screen_capture": False, "accessibility": False},
                {"screen_capture": False, "accessibility": False},
                {"screen_capture": True, "accessibility": False},
            ]
        )
        dialog = MacOSPermissionsDialog(status_provider=provider, screen_request=Mock())
        dialog.request_screen()
        self.assertEqual(dialog.screen_status.text(), "Not granted")
        QApplication.sendEvent(dialog, QEvent(QEvent.Type.WindowActivate))
        self.application.processEvents()
        self.assertEqual(dialog.screen_status.text(), "Granted")
        QApplication.sendEvent(dialog, QEvent(QEvent.Type.WindowActivate))
        self.application.processEvents()
        self.assertEqual(provider.call_count, 3)
        dialog.deleteLater()

    def test_settings_failure_preserves_known_permission_and_allows_retry(self):
        for failure in (False, RuntimeError("Settings service unavailable")):
            with self.subTest(failure=failure):
                opener = (
                    Mock(side_effect=failure)
                    if isinstance(failure, Exception)
                    else Mock(return_value=failure)
                )
                dialog = MacOSPermissionsDialog(
                    status_provider=lambda: {
                        "screen_capture": False,
                        "accessibility": True,
                    },
                    url_opener=opener,
                )
                self.addCleanup(dialog.deleteLater)
                self.addCleanup(dialog.close)
                dialog.show()
                self.application.processEvents()
                QTest.mouseClick(
                    dialog.open_accessibility_button, Qt.MouseButton.LeftButton
                )
                self.assertEqual(dialog.accessibility_status.text(), "Granted")
                self.assertTrue(dialog.request_accessibility_button.isHidden())
                self.assertEqual(
                    dialog.error_title.text(),
                    "Could not open Accessibility settings",
                )
                self.assertIn("System Settings", dialog.error_guidance.text())
                self.assertEqual(
                    dialog.error_details.isHidden(), not isinstance(failure, Exception)
                )
                self.assertFalse(dialog._refresh_on_activate)
                QTest.mouseClick(dialog.refresh_button, Qt.MouseButton.LeftButton)
                self.assertFalse(dialog.error_panel.isHidden())
                QTest.mouseClick(
                    dialog.open_accessibility_button, Qt.MouseButton.LeftButton
                )
                self.assertFalse(dialog.error_panel.isHidden())
                self.assertEqual(opener.call_count, 2)
                opener.side_effect = None
                opener.return_value = True
                QTest.mouseClick(
                    dialog.open_accessibility_button, Qt.MouseButton.LeftButton
                )
                self.assertTrue(dialog.error_panel.isHidden())
                self.assertEqual(dialog.error_details.toPlainText(), "")
                self.assertTrue(dialog._refresh_on_activate)

    def test_request_failure_stays_visible_until_same_request_succeeds(self):
        for permission, title in (
            ("screen_capture", "Screen Recording"),
            ("accessibility", "Accessibility"),
        ):
            with self.subTest(permission=permission):
                request = Mock(side_effect=RuntimeError("native request failed"))
                statuses = {"screen_capture": False, "accessibility": False}
                dialog = MacOSPermissionsDialog(
                    status_provider=lambda: statuses,
                    screen_request=request
                    if permission == "screen_capture"
                    else Mock(),
                    accessibility_request=(
                        request if permission == "accessibility" else Mock()
                    ),
                )
                self.addCleanup(dialog.deleteLater)
                self.addCleanup(dialog.close)
                dialog.show()
                self.application.processEvents()
                button = (
                    dialog.request_screen_button
                    if permission == "screen_capture"
                    else dialog.request_accessibility_button
                )
                QTest.mouseClick(button, Qt.MouseButton.LeftButton)
                self.assertEqual(
                    dialog.error_title.text(), f"Could not request {title} permission"
                )
                QTest.mouseClick(dialog.refresh_button, Qt.MouseButton.LeftButton)
                self.assertFalse(dialog.error_panel.isHidden())

                def retry():
                    self.assertFalse(dialog.error_panel.isHidden())
                    self.assertEqual(
                        dialog.error_details.toPlainText(), "native request failed"
                    )
                    self.assertFalse(dialog.request_status.isHidden())
                    raise RuntimeError("native request failed again")

                request.side_effect = retry
                QTest.mouseClick(button, Qt.MouseButton.LeftButton)
                self.assertEqual(
                    dialog.error_details.toPlainText(), "native request failed again"
                )
                request.side_effect = None
                QTest.mouseClick(button, Qt.MouseButton.LeftButton)
                self.assertTrue(dialog.error_panel.isHidden())
                self.assertTrue(dialog.request_status.isHidden())

                request.side_effect = RuntimeError("native request failed")
                QTest.mouseClick(button, Qt.MouseButton.LeftButton)
                self.assertFalse(dialog.error_panel.isHidden())
                statuses[permission] = True
                QTest.mouseClick(dialog.refresh_button, Qt.MouseButton.LeftButton)
                self.assertTrue(dialog.error_panel.isHidden())

    def test_short_diagnostic_fits_without_scrollbar_or_extra_retry_button(self):
        provider = Mock(return_value={"screen_capture": False, "accessibility": False})
        dialog = MacOSPermissionsDialog(status_provider=provider)
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        dialog.show()
        self.application.processEvents()
        height_without_error = dialog.height()
        provider.side_effect = RuntimeError("status unavailable")

        QTest.mouseClick(dialog.refresh_button, Qt.MouseButton.LeftButton)
        self.application.processEvents()

        self.assertFalse(dialog.error_panel.isHidden())
        self.assertFalse(dialog.error_details.isHidden())
        self.assertTrue(dialog.error_details.isReadOnly())
        self.assertEqual(dialog.error_details.toPlainText(), "status unavailable")
        self.assertEqual(dialog.error_details.verticalScrollBar().maximum(), 0)
        self.assertLess(
            dialog.error_details.height(),
            dialog.error_details.fontMetrics().lineSpacing() * 3,
        )
        self.assertGreater(dialog.height(), height_without_error)
        self.assertNotIn(
            "Try again", [button.text() for button in dialog.findChildren(QPushButton)]
        )

        provider.side_effect = None
        QTest.mouseClick(dialog.refresh_button, Qt.MouseButton.LeftButton)
        self.application.processEvents()
        self.assertTrue(dialog.error_panel.isHidden())
        self.assertEqual(dialog.height(), height_without_error)

    def test_pending_request_guards_other_actions_and_restores_controls_on_failure(
        self,
    ):
        provider = Mock(return_value={"screen_capture": False, "accessibility": False})
        other_request = Mock()
        opener = Mock(return_value=True)

        def request():
            self.assertFalse(dialog.permission_fields.isEnabled())
            self.assertFalse(dialog.refresh_button.isEnabled())
            dialog.request_accessibility()
            dialog.request_screen()
            dialog.open_settings("accessibility")
            dialog.refresh()
            QApplication.sendEvent(dialog, QEvent(QEvent.Type.WindowActivate))
            self.application.processEvents()
            self.assertEqual(provider.call_count, 1)
            self.assertFalse(dialog.request_status.isHidden())
            self.assertEqual(dialog.request_status.text(), "Requesting permission…")
            raise RuntimeError("native request failed")

        dialog = MacOSPermissionsDialog(
            status_provider=provider,
            screen_request=request,
            accessibility_request=other_request,
            url_opener=opener,
        )
        dialog.open_settings("screen_capture")
        dialog.request_screen()
        other_request.assert_not_called()
        self.assertEqual(opener.call_count, 1)
        self.assertTrue(dialog.permission_fields.isEnabled())
        self.assertTrue(dialog.refresh_button.isEnabled())
        self.assertFalse(dialog._request_active)
        self.assertEqual(
            dialog.error_title.text(),
            "Could not request Screen Recording permission",
        )
        self.assertEqual(dialog.error_details.toPlainText(), "native request failed")
        dialog.deleteLater()

    def test_long_error_stays_scrollable_and_clears_after_refresh(self):
        error = "Native permission service unavailable. " * 40
        provider = Mock(
            side_effect=[
                RuntimeError(error),
                {"screen_capture": True, "accessibility": None},
            ]
        )
        dialog = MacOSPermissionsDialog(status_provider=provider)
        dialog.show()
        self.application.processEvents()
        self.assertLessEqual(dialog.width(), 640)
        self.assertTrue(dialog.error_details.isReadOnly())
        self.assertGreater(dialog.error_details.verticalScrollBar().maximum(), 0)
        self.assertIn(error, dialog.error_details.toPlainText())
        dialog.error_details.setFocus()
        scrollbar = dialog.error_details.verticalScrollBar()
        for _ in range(40):
            QTest.keyClick(dialog.error_details, Qt.Key.Key_PageDown)
            if scrollbar.value() == scrollbar.maximum():
                break
        self.assertEqual(scrollbar.value(), scrollbar.maximum())
        QTest.keySequence(dialog.error_details, QKeySequence.StandardKey.SelectAll)
        QTest.keySequence(dialog.error_details, QKeySequence.StandardKey.Copy)
        self.assertEqual(
            self.application.clipboard().text(), dialog.error_details.toPlainText()
        )
        QTest.mouseClick(dialog.refresh_button, Qt.MouseButton.LeftButton)
        self.assertEqual(dialog.error_details.toPlainText(), "")
        self.assertTrue(dialog.error_panel.isHidden())
        self.assertTrue(dialog.note.isHidden())
        self.assertEqual(dialog.screen_status.text(), "Granted")
        self.assertEqual(dialog.accessibility_status.text(), "Could not check")
        self.assertTrue(dialog.request_accessibility_button.isHidden())
        self.assertEqual(dialog.open_accessibility_button.text(), "Open Settings")
        dialog.close()
        dialog.deleteLater()

    def test_keyboard_reaches_and_activates_permission_actions(self):
        screen_request, accessibility_request = Mock(), Mock()
        opener = Mock(return_value=True)
        provider = Mock(return_value={"screen_capture": False, "accessibility": False})
        dialog = MacOSPermissionsDialog(
            status_provider=provider,
            screen_request=screen_request,
            accessibility_request=accessibility_request,
            url_opener=opener,
        )
        dialog.show()
        self.application.processEvents()
        controls = [
            dialog.request_screen_button,
            dialog.open_screen_button,
            dialog.request_accessibility_button,
            dialog.open_accessibility_button,
            dialog.refresh_button,
            dialog.findChild(QDialogButtonBox).button(
                QDialogButtonBox.StandardButton.Close
            ),
        ]
        controls[0].setFocus()
        for control in controls:
            self.assertIs(self.application.focusWidget(), control)
            QTest.keyClick(control, Qt.Key.Key_Tab)
        for control in reversed(controls):
            QTest.keyClick(self.application.focusWidget(), Qt.Key.Key_Backtab)
            self.assertIs(self.application.focusWidget(), control)
        for control in controls[:4]:
            QTest.keyClick(control, Qt.Key.Key_Space)
            self.assertTrue(control.accessibleDescription())
        screen_request.assert_called_once_with()
        accessibility_request.assert_called_once_with()
        self.assertEqual(
            [call.args[0].toString() for call in opener.call_args_list],
            [privacy_urls["screen_capture"], privacy_urls["accessibility"]],
        )
        calls_before_refresh = provider.call_count
        QTest.keyClick(dialog.refresh_button, Qt.Key.Key_Space)
        self.assertEqual(provider.call_count, calls_before_refresh + 1)
        self.assertEqual(dialog.error_details.toPlainText(), "")
        QTest.keyClick(controls[-1], Qt.Key.Key_Space)
        self.assertFalse(dialog.isVisible())
        dialog.deleteLater()

    def test_escape_can_close_during_request_without_restarting_it(self):
        def request():
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
            self.assertFalse(dialog.isVisible())

        dialog = MacOSPermissionsDialog(
            status_provider=lambda: {"screen_capture": False, "accessibility": False},
            screen_request=request,
        )
        dialog.show()
        self.application.processEvents()
        dialog.request_screen()
        self.assertFalse(dialog.isVisible())
        self.assertTrue(dialog.permission_fields.isEnabled())
        dialog.deleteLater()


if __name__ == "__main__":
    unittest.main()
