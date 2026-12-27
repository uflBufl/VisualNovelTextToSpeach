import os
import sys
import unittest
from ctypes import addressof
from ctypes.wintypes import MSG
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QByteArray, QEvent, QPoint, QPointF, Qt, QTimer  # noqa: E402
from PySide6.QtGui import (  # noqa: E402
    QFont,
    QKeySequence,
    QTextCursor,
    QWheelEvent,
)
from PySide6.QtTest import QSignalSpy, QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QFormLayout,
    QGroupBox,
    QLabel,
    QSizePolicy,
)
from shiboken6 import VoidPtr  # noqa: E402

from tests.qt_task_fixtures import ManualThreadPool  # noqa: E402
from tests.qt_window_fixtures import observe_window_shows  # noqa: E402
from tests.voice_manifest_fixtures import write_manifest  # noqa: E402
from vntts.capture.window import WindowCaptureError, WindowInfo  # noqa: E402
from vntts.dashboard_ui import (  # noqa: E402
    CompactController,
    ControlDashboard,
    configure_floating_window,
)
from vntts.diagnostics import DiagnosticSnapshot  # noqa: E402
from vntts.history import DialogueHistory  # noqa: E402
from vntts.reading.sequence.status import LiveSequenceStatus  # noqa: E402
from vntts.reading.status import (  # noqa: E402
    FOCUS_LOST,
    FOCUS_RESTORED,
    OUTPUT_CHANGED,
    RuntimeControlState,
)
from vntts.release_backends import POCKET_18M_MODEL  # noqa: E402
from vntts.settings import AppSettings  # noqa: E402
from vntts.voice_library import VoiceLibrary  # noqa: E402


class ControlDashboardTest(unittest.TestCase):
    def test_first_reading_offers_compact_guidance_and_keyboard_setup(self):
        dashboard = ControlDashboard(AppSettings())
        self.addCleanup(dashboard.deleteLater)
        self.addCleanup(dashboard.close)
        dashboard.show_reading()
        dashboard.resize(480, 440)
        dashboard.show()
        self.application.processEvents()
        requested = QSignalSpy(dashboard.reading_setup_requested)

        card = dashboard.first_reading_card
        button = dashboard.first_reading_button
        self.assertTrue(card.isVisibleTo(dashboard))
        self.assertLess(card.height(), dashboard.content_scroll.height())
        self.assertIn("dialogue scene", dashboard.first_reading_guidance.text())
        self.assertIn("preview", dashboard.first_reading_guidance.text())
        self.assertTrue(button.isDefault())
        self.assertTrue(button.accessibleDescription())
        for widget in (
            dashboard.empty_line,
            dashboard.dialogue_card,
            dashboard.capture_toolbar,
            dashboard.reading_status_bar,
            dashboard.reading_controls,
        ):
            self.assertFalse(widget.isVisibleTo(dashboard))
        self.assertFalse(dashboard.prepare_reading_button.isDefault())
        button.setFocus()
        self.assertTrue(button.hasFocus())
        QTest.keyClick(button, Qt.Key.Key_Return)
        self.assertEqual(requested.count(), 1)
        self.assertTrue(card.isVisibleTo(dashboard))

    def test_first_reading_yields_to_setup_completion_and_runtime_blockers(self):
        dashboard = ControlDashboard(AppSettings())
        self.addCleanup(dashboard.deleteLater)
        self.addCleanup(dashboard.close)
        dashboard.show_reading()
        dashboard.show()
        for state in (
            RuntimeControlState(ready=True),
            RuntimeControlState(can_initialize=True),
            RuntimeControlState(starting=True, transition="starting"),
            RuntimeControlState(transition="stopping"),
            RuntimeControlState(loading_voice=True),
            RuntimeControlState(output_available=False),
            RuntimeControlState(window_hint="Selected game window is unavailable."),
            RuntimeControlState(
                unavailable_reason="Screen capture permission missing",
                needs_readiness_check=True,
            ),
        ):
            with self.subTest(state=state):
                dashboard.set_runtime_controls(state)
                self.assertTrue(dashboard.first_reading_card.isHidden())
                self.assertTrue(dashboard.capture_toolbar.isVisibleTo(dashboard))
                self.assertTrue(dashboard.reading_state.isVisibleTo(dashboard))
                self.assertTrue(dashboard.reading_controls.isVisibleTo(dashboard))
                self.assertFalse(dashboard.first_reading_button.isDefault())
                dashboard.set_runtime_controls(RuntimeControlState())
                self.assertFalse(dashboard.first_reading_card.isHidden())

        dashboard.set_configuration(AppSettings(onboarding_completed=True))
        self.assertTrue(dashboard.first_reading_card.isHidden())
        self.assertTrue(dashboard.empty_line.isVisibleTo(dashboard))
        self.assertTrue(dashboard.prepare_reading_button.isVisibleTo(dashboard))
        self.assertTrue(dashboard.prepare_reading_button.isDefault())
        dashboard.set_configuration(AppSettings(onboarding_completed=False))
        self.assertFalse(dashboard.first_reading_card.isHidden())
        dashboard.set_loading(True)
        self.assertTrue(dashboard.first_reading_card.isHidden())
        self.assertEqual(dashboard.reading_state.text(), "Loading speech engine")
        dashboard.set_loading(False)
        self.assertFalse(dashboard.first_reading_card.isHidden())

    def test_focus_game_on_start_is_local_opt_in_for_macos_window_capture(self):
        with patch("vntts.dashboard_ui.sys.platform", "darwin"):
            dashboard = ControlDashboard(AppSettings(capture_mode="window"))
            self.assertFalse(dashboard.focus_game_on_start.isChecked())
            self.assertTrue(dashboard.focus_game_on_start.isVisible())
            self.assertIn(
                dashboard.focus_game_on_start, dashboard.options_menu.actions()
            )
            dashboard.focus_game_on_start.setChecked(True)
            dashboard.set_runtime_controls(RuntimeControlState(ready=True, live=True))
            self.assertFalse(dashboard.focus_game_on_start.isEnabled())
            dashboard.set_runtime_controls(RuntimeControlState(ready=True))
            self.assertTrue(dashboard.focus_game_on_start.isEnabled())
            dashboard.set_configuration(AppSettings(capture_mode="screen"))
            self.assertFalse(dashboard.focus_game_on_start.isVisible())
            dashboard.close()
            fresh = ControlDashboard(AppSettings(capture_mode="window"))
            self.assertFalse(fresh.focus_game_on_start.isChecked())
            fresh.close()
        with patch("vntts.dashboard_ui.sys.platform", "linux"):
            dashboard = ControlDashboard(AppSettings(capture_mode="window"))
            self.assertFalse(dashboard.focus_game_on_start.isVisible())
            dashboard.close()

    def test_reading_notice_survives_status_updates_and_clears_with_runtime_state(self):
        dashboard = ControlDashboard(AppSettings())
        dashboard.show_reading()
        notice = "Automatic continuation paused. Advance in the game. <retry>"
        dashboard.set_runtime_controls(
            RuntimeControlState(ready=True, live=True, reading_notice=notice)
        )
        dashboard.set_status("Reading current line")
        dashboard.set_runtime_controls(
            RuntimeControlState(
                ready=True, live=True, speaking=True, reading_notice=notice
            )
        )
        self.assertEqual(dashboard.reading_notice.text(), notice)
        self.assertEqual(dashboard.reading_notice.textFormat(), Qt.TextFormat.PlainText)
        self.assertFalse(dashboard.reading_notice.isHidden())
        self.assertTrue(dashboard.reading_notice.accessibleName())
        self.assertIn(notice, dashboard.reading_report())
        dashboard.set_runtime_controls(RuntimeControlState(ready=True, live=True))
        self.assertTrue(dashboard.reading_notice.isHidden())
        self.assertEqual(dashboard.reading_notice.text(), "")
        self.assertNotIn(notice, dashboard.reading_report())
        dashboard.deleteLater()

    def test_game_window_picker_refreshes_without_switching_until_user_activates(self):
        game = WindowInfo(7, "Game", 100)
        provider = Mock(return_value=[game])
        dashboard = ControlDashboard(
            AppSettings(capture_mode="window", game_window_title="Game"),
            window_provider=provider,
        )
        requested = []
        dashboard.game_window_requested.connect(requested.append)
        provider.assert_not_called()
        with patch("PySide6.QtWidgets.QComboBox.showPopup"):
            dashboard.game_window.showPopup()
        provider.assert_called_once_with()
        self.assertEqual(dashboard.game_window.currentData(), game)
        self.assertEqual(requested, [])
        dashboard.set_runtime_controls(RuntimeControlState(ready=True, live=True))
        self.assertTrue(dashboard.game_window.isEnabled())
        dashboard.game_window.activated.emit(0)
        self.assertEqual(requested, [game])
        dashboard.set_configuration(
            AppSettings(capture_mode="window", game_window_title="Game")
        )
        self.assertEqual(requested, [game])
        dashboard.deleteLater()

    def test_game_window_keyboard_navigation_requires_explicit_commit(self):
        first = WindowInfo(7, "Game", 100)
        second = WindowInfo(8, "Other game", 101)
        dashboard = ControlDashboard(
            AppSettings(
                capture_mode="window",
                game_window_title="Game",
                onboarding_completed=True,
            ),
            window_provider=lambda: [first, second],
        )
        dashboard.show_reading()
        dashboard.show()
        requested = []
        dashboard.game_window_requested.connect(requested.append)
        dashboard.game_window.setFocus()
        QTest.keyClick(dashboard.game_window, Qt.Key.Key_Down)
        self.assertTrue(dashboard.game_window.view().isVisible())
        self.assertEqual(requested, [])
        QTest.keyClick(dashboard.game_window.view(), Qt.Key.Key_Down)
        self.assertEqual(requested, [])
        QTest.keyClick(dashboard.game_window.view(), Qt.Key.Key_Return)
        self.assertEqual(requested, [second])
        self.assertFalse(dashboard.game_window.view().isVisible())
        wheel = QWheelEvent(
            QPointF(5, 5),
            QPointF(5, 5),
            QPoint(),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        self.application.sendEvent(dashboard.game_window, wheel)
        self.assertEqual(requested, [second])
        dashboard.close()
        dashboard.deleteLater()

    def test_game_window_picker_explains_missing_and_ambiguous_windows(self):
        windows = [WindowInfo(7, "Game", 100), WindowInfo(8, "GAME", 101)]
        provider = Mock(return_value=windows)
        dashboard = ControlDashboard(
            AppSettings(capture_mode="window", game_window_title="Closed game"),
            window_provider=provider,
        )
        requested = []
        dashboard.game_window_requested.connect(requested.append)
        dashboard.refresh_windows()
        self.assertEqual(
            dashboard.game_window.currentText(), "Closed game (unavailable)"
        )
        for row, window in enumerate(windows):
            self.assertIn(str(window.process_id), dashboard.game_window.itemText(row))
            dashboard.game_window.activated.emit(row)
        self.assertEqual(requested, windows)
        requested.clear()
        unavailable = dashboard.game_window.findText("Closed game (unavailable)")
        self.assertFalse(dashboard.game_window.model().item(unavailable).isEnabled())
        dashboard.game_window.activated.emit(unavailable)
        provider.return_value = []
        dashboard.refresh_windows()
        self.assertIn("Start the game", dashboard.game_window.accessibleDescription())
        provider.side_effect = WindowCaptureError("Capture permission missing")
        dashboard.refresh_windows()
        self.assertIn("permission", dashboard.game_window.toolTip())
        self.assertIn(
            "Grant capture permission", dashboard.game_window.accessibleDescription()
        )
        self.assertEqual(requested, [])
        dashboard.deleteLater()

    def test_refresh_keeps_closed_selected_window_unavailable_when_its_twin_survives(
        self,
    ):
        selected = WindowInfo(8, "Game", 101)
        other = WindowInfo(9, "Game", 101)
        settings = AppSettings(capture_mode="window", game_window_title="Game")
        dashboard = ControlDashboard(
            settings,
            window_provider=lambda: [other],
            selected_window_provider=lambda: selected,
        )
        self.addCleanup(dashboard.deleteLater)
        dashboard.refresh_windows()
        dashboard.set_configuration(settings)
        picker = dashboard.game_window
        self.assertEqual(picker.currentText(), "Game (unavailable)")
        self.assertFalse(picker.model().item(picker.currentIndex()).isEnabled())
        requested = []
        dashboard.game_window_requested.connect(requested.append)
        picker.activated.emit(picker.find_window(other))
        self.assertEqual(requested, [other])

    def test_primary_reading_controls_stay_put_when_status_and_dialogue_change(self):
        dashboard = ControlDashboard(AppSettings(capture_mode="window"))
        dashboard.show_reading()
        dashboard.set_runtime_controls(RuntimeControlState(can_initialize=True))
        dashboard.resize(860, 560)
        dashboard.show()
        self.application.processEvents()
        widgets = (
            dashboard.live_button,
            dashboard.history_button,
            dashboard.game_window,
        )
        positions = [
            widget.mapTo(dashboard, widget.rect().topLeft()) for widget in widgets
        ]
        viewport = dashboard.content_scroll
        self.assertLess(positions[2].y(), viewport.mapTo(dashboard, QPoint()).y())
        self.assertGreater(
            positions[0].y(),
            viewport.mapTo(dashboard, viewport.rect().bottomLeft()).y(),
        )
        for state, status in (
            (RuntimeControlState(ready=True), "Ready"),
            (
                RuntimeControlState(ready=True, starting=True, transition="starting"),
                "Starting",
            ),
            (RuntimeControlState(ready=True, transition="stopping"), "Stopping"),
            (RuntimeControlState(ready=True, live=True), "A long status " * 80),
            (RuntimeControlState(ready=True, live=True, speaking=True), "Speaking"),
            (RuntimeControlState(ready=True, paused=True), "Paused"),
            (RuntimeControlState(ready=True), ""),
        ):
            dashboard.set_runtime_controls(state)
            dashboard.set_status(status)
            dashboard.set_dialogue("Speaker", "A long dialogue " * 80)
            self.application.processEvents()
            self.assertEqual(
                [
                    widget.mapTo(dashboard, widget.rect().topLeft())
                    for widget in widgets
                ],
                positions,
            )
            self.assertEqual(
                dashboard.pause_button.isVisibleTo(dashboard), state.can_pause
            )
            self.assertEqual(
                dashboard.read_button.isVisibleTo(dashboard), state.can_read
            )
            self.assertTrue(dashboard.live_button.text())
            self.assertTrue(dashboard.compact_button.isVisibleTo(dashboard))
            self.assertTrue(dashboard.dialogue_card.isVisibleTo(dashboard))
        dashboard.close()
        dashboard.deleteLater()

    def test_recent_dialogue_keeps_prior_lines_and_follows_spoken_parts(self):
        dashboard = ControlDashboard(AppSettings())
        self.addCleanup(dashboard.deleteLater)
        dashboard.show_reading()
        self.assertTrue(dashboard.recent_toggle.isHidden())
        history = DialogueHistory()
        for speaker, text in (
            ("Narrator", "Oldest line"),
            ("<Marcus>", "A <literal> & B"),
            ("Hoffman", "Same words."),
            ("Marcus", "Same words."),
        ):
            history.add(speaker, text)
        dashboard.set_recent_dialogue(history.previous_lines(3))
        dashboard.set_dialogue("Marcus", "First part. Second part.")
        expected = dashboard.recent_dialogue.toPlainText()
        self.assertNotIn("Oldest line", expected)
        self.assertIn("<Marcus>", expected)
        self.assertIn("A <literal> & B", expected)
        self.assertEqual(expected.count("Same words."), 2)
        self.assertLess(expected.index("<Marcus>"), expected.index("Hoffman"))
        changes = QSignalSpy(dashboard.recent_dialogue.textChanged)
        for ordinal, text in enumerate(("First part.", "Second part."), 1):
            history.add("Marcus", text, utterance=("game", 1), ordinal=ordinal)
            dashboard.set_recent_dialogue(history.previous_lines(3))
            self.assertEqual(dashboard.recent_dialogue.toPlainText(), expected)
        dashboard.set_dialogue("Hoffman", "Next line.")
        self.assertEqual(changes.count(), 0)
        history.add("Hoffman", "Next line.", utterance=("game", 2))
        dashboard.set_recent_dialogue(history.previous_lines(3))
        self.assertEqual(changes.count(), 1)
        self.assertIn(
            "First part. Second part.", dashboard.recent_dialogue.toPlainText()
        )
        dashboard.set_recent_dialogue([])
        self.assertTrue(dashboard.recent_toggle.isHidden())
        self.assertTrue(dashboard.recent_dialogue.isHidden())
        self.assertEqual(dashboard.recent_dialogue.toPlainText(), "")

    def test_live_history_reserves_space_and_keeps_selection_during_ocr_updates(self):
        dashboard = ControlDashboard(AppSettings())
        self.addCleanup(dashboard.deleteLater)
        self.addCleanup(dashboard.close)
        dashboard.set_live(True)
        dashboard.set_dialogue("Ada", "First line.")
        dashboard.show()
        history = DialogueHistory()
        history.changed_handler = lambda: dashboard.set_recent_dialogue(
            history.previous_lines(3)
        )
        self.application.processEvents()
        self.assertTrue(dashboard.recent_dialogue.isVisible())
        self.assertEqual(dashboard.recent_dialogue.toPlainText(), "")
        before = dashboard.dialogue_card.geometry()
        history.add("Ada", "First line.", utterance=("game", 1))
        dashboard.set_dialogue("Ada", "First line")
        self.application.processEvents()
        self.assertEqual(dashboard.recent_dialogue.toPlainText(), "")
        self.assertEqual(dashboard.dialogue_card.geometry(), before)
        history.add("Ada", "Second line.", utterance=("game", 2))
        self.application.processEvents()
        self.assertEqual(dashboard.dialogue_card.geometry(), before)
        panel = dashboard.recent_dialogue
        panel.selectAll()
        selection = panel.textCursor().selectedText()
        self.assertIn("First line.", selection)
        for text in ("Second", "Second line.", "Second line. More."):
            dashboard.set_dialogue("Ada", text)
        history.add("Ada", "More.", utterance=("game", 2), ordinal=2)
        self.assertEqual(panel.textCursor().selectedText(), selection)

    def test_recent_dialogue_retains_reading_position_until_latest(self):
        dashboard = ControlDashboard(AppSettings())
        self.addCleanup(dashboard.deleteLater)
        self.addCleanup(dashboard.close)
        dashboard.show_reading()
        dashboard.set_live(True)
        dashboard.resize(920, 540)
        dashboard.show()
        history = DialogueHistory()
        panel = dashboard.recent_dialogue
        scroll = panel.verticalScrollBar()

        def append():
            history.add("Ada", "The last train. " * 100)
            dashboard.set_recent_dialogue(history.previous_lines(3))
            self.application.processEvents()

        for _ in range(4):
            append()
        self.assertGreater(scroll.maximum(), 0)
        self.assertEqual(scroll.value(), scroll.maximum())
        toggle_position = dashboard.recent_toggle.mapTo(dashboard, QPoint())
        second = QTextCursor(panel.document().findBlockByNumber(1))
        scroll.setValue(scroll.value() + panel.cursorRect(second).top() + 42)
        self.assertTrue(dashboard.recent_latest.isVisible())
        append()
        self.assertEqual(
            dashboard.recent_toggle.mapTo(dashboard, QPoint()), toggle_position
        )
        first = QTextCursor(panel.document().begin())
        self.assertEqual(panel.cursorRect(first).top(), -42)
        self.assertEqual(panel.document().blockCount(), 3)
        append()
        self.assertEqual(scroll.value(), 0)
        dashboard.recent_latest.click()
        self.assertTrue(dashboard.recent_latest.isHidden())
        self.assertEqual(scroll.value(), scroll.maximum())
        append()
        self.assertEqual(scroll.value(), scroll.maximum())

    def test_narrow_history_stays_in_place_when_line_audio_appears(self):
        dashboard = ControlDashboard(AppSettings())
        self.addCleanup(dashboard.deleteLater)
        self.addCleanup(dashboard.close)
        dashboard.resize(490, 600)
        dashboard.set_live(True)
        dashboard.set_dialogue("Ada", "Wait.")
        history = DialogueHistory()
        for line in ("One.", "Two.", "Three."):
            history.add("Ada", line)
        dashboard.set_recent_dialogue(history.previous_lines(3))
        dashboard.show()
        self.application.processEvents()
        dashboard.recent_toggle.click()
        self.application.processEvents()
        panel = dashboard.recent_dialogue
        before = panel.geometry()
        self.assertTrue(panel.isVisible())
        self.assertTrue(dashboard.dialogue_card.isHidden())
        self.assertEqual(panel.verticalScrollBar().maximum(), 0)
        dashboard.set_runtime_controls(
            RuntimeControlState(
                ready=True,
                live=True,
                speaking=True,
                speaking_character="Ada",
                speaking_text="Wait.",
                audio_source="Live TTS (pocket-tts)",
            )
        )
        self.application.processEvents()
        self.assertFalse(dashboard.line_audio_summary.isHidden())
        self.assertTrue(panel.isVisible())
        self.assertEqual(panel.geometry(), before)
        dashboard.set_dialogue("Ada", "Wait. Listen.")
        self.application.processEvents()
        self.assertTrue(dashboard.line_audio_summary.isHidden())
        self.assertEqual(panel.geometry(), before)
        dashboard.recent_toggle.click()
        self.assertTrue(dashboard.dialogue_card.isVisible())
        self.assertEqual(dashboard.dialogue.toPlainText(), "Wait. Listen.")

    def test_recent_dialogue_reflows_and_hides_independently_of_full_history(self):
        dashboard = ControlDashboard(AppSettings(capture_mode="window"))
        self.addCleanup(dashboard.deleteLater)
        self.addCleanup(dashboard.close)
        dashboard.show_reading()
        dashboard.set_dialogue("Marcus", "Current line.")
        dashboard.set_runtime_controls(RuntimeControlState(ready=True, live=True))
        history = DialogueHistory()
        history.add("Narrator", "Earlier. " * 100)
        dashboard.set_recent_dialogue(history.recent())
        dashboard.show()
        self.application.processEvents()
        self.assertTrue(dashboard.recent_dialogue.isReadOnly())
        toggle = dashboard.recent_toggle
        self.assertEqual(toggle.text(), "Recent lines")
        self.assertEqual(toggle.property("vnttsActionIcon"), "panel-right-active")
        self.assertIn("Hide the right panel", toggle.accessibleDescription())
        self.assertEqual(dashboard.history_button.text(), "Full history…")
        self.assertEqual(
            dashboard.history_button.property("vnttsActionIcon"), "external-link"
        )
        self.assertIn("separate window", dashboard.history_button.toolTip())
        self.assertGreater(
            dashboard.recent_dialogue.geometry().left(),
            dashboard.dialogue_card.geometry().right(),
        )
        dashboard.resize(480, 440)
        self.application.processEvents()
        self.assertLessEqual(dashboard.width(), 480)
        self.assertTrue(dashboard.recent_dialogue.isHidden())
        self.assertTrue(dashboard.dialogue_card.isVisible())
        stop = dashboard.live_button.mapTo(dashboard, QPoint())
        pause = dashboard.pause_button.mapTo(dashboard, QPoint())
        self.assertTrue(dashboard.live_button.isEnabled())
        self.assertTrue(dashboard.history_button.isVisibleTo(dashboard))
        self.assertEqual(toggle.text(), "Recent lines")
        self.assertEqual(toggle.property("vnttsActionIcon"), "list")
        self.assertIn("here", toggle.toolTip())
        toggle.setFocus()
        QTest.keyClick(toggle, Qt.Key.Key_Space)
        self.assertEqual(toggle.text(), "Current line")
        self.assertEqual(toggle.property("vnttsActionIcon"), "chevron-left")
        self.assertEqual(toggle.accessibleName(), toggle.text())
        history.add("Hoffman", "Next.")
        dashboard.set_recent_dialogue(history.recent())
        self.application.processEvents()
        self.assertEqual(stop, dashboard.live_button.mapTo(dashboard, QPoint()))
        self.assertEqual(pause, dashboard.pause_button.mapTo(dashboard, QPoint()))
        self.assertTrue(dashboard.dialogue_card.isHidden())
        self.assertTrue(dashboard.recent_dialogue.isVisibleTo(dashboard))
        self.assertIn("Next.", dashboard.recent_dialogue.toPlainText())
        dashboard.recent_toggle.click()
        self.assertTrue(dashboard.dialogue_card.isVisible())
        self.assertEqual(dashboard.dialogue.toPlainText(), "Current line.")
        dashboard.resize(950, 620)
        self.application.processEvents()
        self.assertTrue(dashboard.recent_dialogue.isVisible())
        self.assertEqual(toggle.property("vnttsActionIcon"), "panel-right-active")
        dashboard.recent_toggle.click()
        self.assertEqual(toggle.property("vnttsActionIcon"), "panel-right")
        self.assertIn("on the right", toggle.toolTip())
        for width in (480, 950):
            dashboard.resize(width, 620)
            self.application.processEvents()
            self.assertTrue(dashboard.recent_dialogue.isHidden())

    def test_reading_controls_fit_narrow_window(self):
        dashboard = ControlDashboard(AppSettings(capture_mode="window"))
        dashboard.show_reading()
        dashboard.set_ready(True)
        dashboard.resize(480, 440)
        dashboard.show()
        self.application.processEvents()
        self.assertLessEqual(dashboard.width(), 480)
        primary_position = dashboard.live_button.mapTo(
            dashboard, dashboard.live_button.rect().topLeft()
        )
        self.application.processEvents()
        self.assertEqual(
            dashboard.live_button.mapTo(
                dashboard, dashboard.live_button.rect().topLeft()
            ),
            primary_position,
        )
        for widget in (
            dashboard.game_window,
            dashboard.live_button,
            dashboard.read_button,
            dashboard.compact_button,
            dashboard.auto_advance_check,
        ):
            self.assertTrue(widget.isVisibleTo(dashboard))
            self.assertTrue(
                dashboard.rect().contains(
                    widget.mapTo(dashboard, widget.rect().bottomRight())
                )
            )
        self.assertEqual(dashboard.live_button.text(), "Start reading")
        self.assertLess(
            dashboard.live_button.geometry().right(),
            dashboard.read_button.geometry().left(),
        )
        dashboard.set_runtime_controls(RuntimeControlState(ready=True, live=True))
        self.application.processEvents()
        self.assertEqual(dashboard.live_button.text(), "Stop reading")
        self.assertEqual(dashboard.pause_button.text(), "Pause")
        self.assertLess(
            dashboard.live_button.geometry().right(),
            dashboard.pause_button.geometry().left(),
        )
        history = dashboard.history_button
        self.assertEqual(history.text(), "Full history…")
        self.assertLess(
            dashboard.pause_button.mapTo(
                dashboard, dashboard.pause_button.rect().topRight()
            ).x(),
            history.mapTo(dashboard, QPoint()).x(),
        )
        self.assertLessEqual(dashboard.width(), 480)
        dashboard.set_runtime_controls(
            RuntimeControlState(ready=True, live=True, indexed_current=True)
        )
        self.application.processEvents()
        self.assertLessEqual(dashboard.width(), 480)
        self.assertTrue(history.isVisible())
        self.assertEqual(history.accessibleName(), "Full history…")
        self.assertFalse(history.icon().isNull())
        self.assertLess(
            dashboard.read_button.mapTo(
                dashboard, dashboard.read_button.rect().topRight()
            ).x(),
            history.mapTo(dashboard, QPoint()).x(),
        )
        dashboard.resize(920, 600)
        self.application.processEvents()
        self.assertEqual(history.text(), "Full history…")
        dashboard.close()
        dashboard.deleteLater()

    def test_idle_reading_hides_redundant_reason_but_keeps_blockers(self):
        dashboard = ControlDashboard(AppSettings(capture_mode="window"))
        dashboard.show_reading()
        dashboard.show()
        dashboard.set_runtime_controls(
            RuntimeControlState(
                can_initialize=True,
                unavailable_reason="Start narration when you are ready.",
            )
        )
        self.assertTrue(dashboard.action_reason.isHidden())
        self.assertTrue(dashboard.live_button.isVisibleTo(dashboard))
        dashboard.set_runtime_controls(
            RuntimeControlState(
                unavailable_reason="Capture permission missing",
                needs_readiness_check=True,
            )
        )
        self.assertTrue(dashboard.action_reason.isVisibleTo(dashboard))
        self.assertEqual(dashboard.action_reason.text(), "Capture permission missing")
        self.assertEqual(dashboard.prepare_reading_button.text(), "Check readiness")
        self.assertTrue(dashboard.prepare_reading_button.isVisibleTo(dashboard))
        dashboard.close()
        dashboard.deleteLater()

    def test_setup_replaces_inactive_transport_with_screen_capture(self):
        dashboard = ControlDashboard(
            AppSettings(capture_mode="screen", onboarding_completed=True)
        )
        dashboard.show_reading()
        dashboard.resize(480, 440)
        dashboard.show()
        dashboard.set_runtime_controls(RuntimeControlState())
        self.application.processEvents()
        self.assertTrue(dashboard.live_button.isHidden())
        self.assertTrue(dashboard.pause_button.isHidden())
        self.assertTrue(dashboard.read_button.isHidden())
        self.assertTrue(dashboard.prepare_reading_button.isVisibleTo(dashboard))
        self.assertEqual(dashboard.prepare_reading_button.text(), "Set up and start")
        self.assertTrue(dashboard.capture_source_label.isVisibleTo(dashboard))
        self.assertEqual(dashboard.capture_source_label.text(), "Capture source")
        self.assertTrue(dashboard.game_window.isVisibleTo(dashboard))
        self.assertEqual(dashboard.game_window.currentText(), "Screen region")
        self.assertIn("reading areas", dashboard.reading_hint.text())
        self.assertTrue(dashboard.reading_hint.isVisibleTo(dashboard))
        self.assertTrue(dashboard.prepare_reading_button.isDefault())
        dashboard.close()
        dashboard.deleteLater()

    def test_capture_source_switches_between_screen_and_window_in_place(self):
        game = WindowInfo(7, "Game", 100)
        dashboard = ControlDashboard(
            AppSettings(capture_mode="screen"), window_provider=lambda: [game]
        )
        requested = []
        dashboard.screen_capture_requested.connect(lambda: requested.append("screen"))
        dashboard.game_window_requested.connect(requested.append)
        dashboard.show_reading()
        dashboard.set_runtime_controls(RuntimeControlState(ready=True))
        dashboard.show()
        self.application.processEvents()
        geometry = dashboard.game_window.geometry()
        dashboard.refresh_windows()
        self.assertEqual(dashboard.game_window.currentData(), "screen")
        dashboard.game_window.activated.emit(dashboard.game_window.findText("Game"))
        self.assertEqual(requested, [game])
        dashboard.set_configuration(
            AppSettings(capture_mode="window", game_window_title="Game")
        )
        self.application.processEvents()
        self.assertEqual(dashboard.game_window.geometry(), geometry)
        self.assertEqual(dashboard.game_window.currentData(), game)
        dashboard.game_window.activated.emit(dashboard.game_window.findData("screen"))
        self.assertEqual(requested, [game, "screen"])
        dashboard.set_configuration(AppSettings(capture_mode="screen"))
        self.application.processEvents()
        self.assertEqual(dashboard.game_window.geometry(), geometry)
        self.assertEqual(dashboard.game_window.currentText(), "Screen region")
        self.assertTrue(dashboard.game_window.isVisibleTo(dashboard))
        dashboard.close()
        dashboard.deleteLater()

    def test_pause_control_resumes_interrupted_audio_after_output_returns(self):
        dashboard = ControlDashboard(AppSettings())
        compact = CompactController(platform="win32")
        for controls in (dashboard, compact):
            with self.subTest(controls=type(controls).__name__):
                requested = []
                controls.pause_requested.connect(lambda: requested.append("pause"))
                controls.set_runtime_controls(
                    RuntimeControlState(ready=True, output_available=False)
                )
                status = (
                    controls.reading_state if controls is dashboard else controls.mode
                )
                self.assertEqual(
                    status.text(),
                    "Waiting for audio output."
                    if controls is dashboard
                    else "No audio output",
                )
                for available in (False, True):
                    state = RuntimeControlState(
                        ready=True,
                        output_interrupted=True,
                        output_available=available,
                    )
                    controls.set_runtime_controls(state)
                    self.assertEqual(
                        controls.pause_button.text(),
                        "Resume" if controls is dashboard else "",
                    )
                    self.assertFalse(controls.pause_button.isHidden())
                    self.assertEqual(
                        controls.pause_button.accessibleName(), "Resume speech"
                    )
                    self.assertEqual(
                        controls.pause_button.property("vnttsActionIcon"), "play"
                    )
                    self.assertEqual(controls.pause_button.isEnabled(), available)
                    expected_status = (
                        (
                            "Output available. Resume to hear this line from the start."
                            if available
                            else "Audio output disconnected. Reading paused."
                        )
                        if controls is dashboard
                        else ("Paused" if available else "No audio output")
                    )
                    self.assertEqual(status.text(), expected_status)
                    self.assertIn(
                        "interrupted" if available else "Connect an audio output",
                        controls.pause_button.toolTip(),
                    )
                    controls.pause_button.click()
                self.assertEqual(requested, ["pause"])
                controls.set_runtime_controls(
                    RuntimeControlState(ready=True, live=True)
                )
                self.assertEqual(controls.pause_button.accessibleName(), "Pause speech")
                self.assertEqual(
                    controls.pause_button.property("vnttsActionIcon"), "pause"
                )
                controls.pause_button.click()
                self.assertEqual(requested, ["pause", "pause"])
        dashboard.deleteLater()
        compact.deleteLater()

    def test_line_info_keeps_dialogue_controls_and_recovery_visible(self):
        dashboard = ControlDashboard(AppSettings())
        dashboard.show_reading()
        dashboard.show()
        dashboard.set_dialogue("Speaker", "A line")
        dashboard.set_runtime_controls(
            RuntimeControlState(
                ready=True,
                speaking_character="Speaker",
                speaking_text="A line",
                audio_source="Live TTS (pocket-tts)",
                playback_voice="Speaker",
            )
        )
        dashboard.dialogue_info_button.click()
        self.assertTrue(dashboard.current_audio.isVisibleTo(dashboard))
        dashboard.set_sequence_status(
            LiveSequenceStatus(
                "audio-manual",
                "desynchronized",
                chapter="1",
                sequence=3,
                recovery_required=True,
                guidance="Select the visible story position.",
            )
        )
        dashboard.dialogue_info_button.click()
        self.assertTrue(dashboard.dialogue.isVisibleTo(dashboard))
        self.assertTrue(dashboard.current_audio.isHidden())
        self.assertTrue(dashboard.story_context.isVisibleTo(dashboard))
        self.assertTrue(dashboard.sequence_notice.isVisibleTo(dashboard))
        self.assertTrue(dashboard.sequence_resync_button.isVisibleTo(dashboard))
        dashboard.set_runtime_controls(RuntimeControlState(can_initialize=True))
        self.assertFalse(dashboard.sequence_resync_button.isVisibleTo(dashboard))
        dashboard.close()
        dashboard.deleteLater()

    def test_discovery_failure_clears_stale_windows_and_explains_empty_popup(self):
        provider = Mock(return_value=[WindowInfo(7, "Game", 100)])
        dashboard = ControlDashboard(
            AppSettings(capture_mode="window"), window_provider=provider
        )
        self.assertEqual(
            dashboard.game_window.placeholderText(), "Select capture source"
        )
        dashboard.refresh_windows()
        self.assertTrue(dashboard.game_window_model.item(0).isEnabled())
        for error in (
            OSError("Permission denied"),
            WindowCaptureError("Capture unavailable"),
        ):
            provider.side_effect = error
            dashboard.refresh_windows()
            self.assertEqual(dashboard.game_window.count(), 2)
            self.assertIn(str(error), dashboard.game_window.itemText(0))
            self.assertFalse(dashboard.game_window_model.item(0).isEnabled())
            self.assertIsNone(dashboard.game_window.itemData(0))
        provider.side_effect = None
        provider.return_value = []
        dashboard.refresh_windows()
        self.assertIn("No game windows found", dashboard.game_window.itemText(0))
        self.assertFalse(dashboard.game_window_model.item(0).isEnabled())
        self.assertEqual(dashboard.game_window.currentIndex(), -1)
        dashboard.set_configuration(AppSettings(onboarding_completed=True))
        self.assertEqual(dashboard.game_window.currentData(), "screen")
        self.assertFalse(dashboard.game_window.isHidden())
        self.assertEqual(dashboard.capture_source_label.text(), "Capture source")
        dashboard.deleteLater()

    def test_compact_show_callback_does_not_outlive_window(self):
        self.application.processEvents()
        compact = CompactController()
        with patch("sys.excepthook") as exception_hook:
            compact.show_for_game()
            font = QFont(compact.font())
            font.setPointSizeF(24.0)
            compact.setFont(font)
            compact.close()
            compact.deleteLater()
            self.application.sendPostedEvents(compact, QEvent.Type.DeferredDelete)
            self.application.processEvents()
        exception_hook.assert_not_called()

    def test_compact_open_and_reopen_on_cocoa_do_not_raise_the_floating_panel(self):
        compact = CompactController(platform="darwin")
        with (
            patch.object(QApplication, "platformName", return_value="cocoa"),
            patch("vntts.dashboard_ui.configure_floating_window") as configure,
            patch.object(compact, "raise_") as raise_panel,
        ):
            for _ in range(2):
                compact.show_for_game()
                self.application.processEvents()
                self.assertTrue(compact.isVisible())
                configure.assert_called_once_with(compact)
                configure.reset_mock()
                raise_panel.assert_not_called()
                compact.hide()
        compact.close()

    def test_open_document_temporarily_replaces_the_line_on_the_dashboard(self):
        dashboard = ControlDashboard(AppSettings())
        self.addCleanup(dashboard.close)
        dashboard.set_dialogue("Ada", "Look here.")
        initial_height = dashboard.dialogue.maximumHeight()
        dashboard.set_runtime_controls(
            RuntimeControlState(
                ready=True,
                live=True,
                anecdote_active=True,
                document_title="Letter",
                speaking=True,
                speaking_character="Narrator",
                speaking_text="Dear Ada,\nHello!",
            )
        )
        self.assertEqual(dashboard.reading_state.text(), "Reading document")
        self.assertEqual(dashboard.speaker.text(), "Narrator")
        self.assertEqual(dashboard.dialogue.toPlainText(), "Dear Ada,\nHello!")
        self.assertGreater(dashboard.dialogue.maximumHeight(), initial_height)
        dashboard.set_runtime_controls(
            RuntimeControlState(
                ready=True,
                live=True,
                anecdote_active=True,
                reading_notice="Choose a route.",
            )
        )
        self.assertEqual(dashboard.reading_state.text(), "Waiting for you")
        self.assertEqual(dashboard.speaker.text(), "Ada")
        self.assertEqual(dashboard.dialogue.toPlainText(), "Look here.")
        self.assertEqual(dashboard.dialogue.maximumHeight(), initial_height)

    def test_auto_advance_control_shows_key_and_capture_policy(self):
        with patch(
            "vntts.reading.auto_advance_policy.get_macos_permission_status",
            return_value={"accessibility": True},
        ):
            dashboard = ControlDashboard(
                AppSettings(
                    capture_mode="window",
                    game_window_title="Game",
                    auto_advance_enabled=True,
                    auto_advance_key="right",
                )
            )
        requested = []
        dashboard.auto_advance_requested.connect(requested.append)
        self.assertEqual(
            dashboard.auto_advance_check.text(), "Auto advance after speech"
        )
        self.assertIn("presses Right arrow", dashboard.auto_advance_check.toolTip())
        self.assertIn(
            "clicks the current text once", dashboard.auto_advance_check.toolTip()
        )
        self.assertTrue(dashboard.auto_advance_check.isChecked())
        dashboard.auto_advance_check.setChecked(False)
        self.assertEqual(requested, [False])

        dashboard.set_auto_advance_configuration(
            AppSettings(capture_mode="screen", auto_advance_enabled=True)
        )
        self.assertFalse(dashboard.auto_advance_check.isEnabled())
        self.assertTrue(dashboard.auto_advance_check.isChecked())
        self.assertIn("selected game window", dashboard.auto_advance_reason.text())
        self.assertIn("Saved preference: on", dashboard.auto_advance_reason.text())
        self.assertIn("selected game window", dashboard.auto_advance_check.toolTip())
        self.assertEqual(requested, [False])
        dashboard.set_auto_advance_configuration(
            AppSettings(
                capture_mode="window",
                game_window_title="Game",
                auto_advance_enabled=True,
                read_screen_pages=True,
            )
        )
        self.assertFalse(dashboard.auto_advance_check.isEnabled())
        self.assertTrue(dashboard.auto_advance_check.isChecked())
        self.assertIn(
            "Scroll and turn pages yourself", dashboard.auto_advance_reason.text()
        )
        self.assertEqual(requested, [False])
        dashboard.deleteLater()

    def test_auto_advance_follows_main_buttons_in_keyboard_order(self):
        dashboard = ControlDashboard(AppSettings(capture_mode="window"))
        dashboard.show_reading()
        dashboard.set_ready(True)
        dashboard.show()
        dashboard.history_button.setEnabled(True)
        dashboard.history_button.setFocus()
        self.application.processEvents()

        QTest.keyClick(dashboard.history_button, Qt.Key.Key_Tab)
        self.assertTrue(dashboard.auto_advance_check.hasFocus())
        requested = []
        dashboard.auto_advance_requested.connect(requested.append)
        QTest.keyClick(dashboard.auto_advance_check, Qt.Key.Key_Space)
        self.assertEqual(requested, [False])
        dashboard.close()
        dashboard.deleteLater()

    def test_macos_floating_window_capture_requires_explicit_opt_in(self):
        appkit = SimpleNamespace(
            NSWindowCollectionBehaviorMoveToActiveSpace=1,
            NSWindowCollectionBehaviorFullScreenPrimary=2,
            NSWindowCollectionBehaviorCanJoinAllSpaces=4,
            NSWindowCollectionBehaviorFullScreenAuxiliary=8,
            NSFloatingWindowLevel=9,
            NSWindowSharingNone=0,
            NSWindowSharingReadOnly=1,
        )
        for value, expected in (("0", 0), ("1", 1)):
            with self.subTest(allow_screen_capture=value):
                native_window = Mock()
                native_window.collectionBehavior.return_value = 3
                native_view = Mock()
                native_view.window.return_value = native_window
                objc = SimpleNamespace(objc_object=Mock(return_value=native_view))
                window = Mock()
                window.winId.return_value = 123
                with (
                    patch.dict(sys.modules, {"AppKit": appkit, "objc": objc}),
                    patch.dict(os.environ, {"VNTTS_ALLOW_SCREEN_CAPTURE": value}),
                    patch.object(QApplication, "platformName", return_value="cocoa"),
                ):
                    self.assertTrue(
                        configure_floating_window(window, platform="darwin")
                    )

                native_window.setSharingType_.assert_called_once_with(expected)

    def test_structured_identity_is_selectable_escaped_and_copies_plain_text(self):
        settings = AppSettings(speech_backend="moss-tts")
        dashboard = ControlDashboard(settings)
        narrator = '<Centurion> & "child"'
        dashboard.set_speech_identity(settings, narrator=narrator)
        label = dashboard.speech_narrator
        self.assertEqual(label.textFormat(), Qt.TextFormat.PlainText)
        self.assertEqual(label.text(), narrator)
        self.assertEqual(dashboard.speech_engine.text(), "MOSS")
        dashboard.show_voices()
        dashboard.show()
        self.application.processEvents()
        label.setFocus()
        label.setSelection(0, len(narrator))
        QTest.keyClick(label, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(self.application.clipboard().text(), narrator)
        dashboard.copy_speech_configuration_button.click()
        expected = f"Narrator: {narrator}\nEngine: MOSS\nModel: {dashboard.speech_model.text()}"
        self.assertEqual(self.application.clipboard().text(), expected)
        for form in dashboard.findChildren(QFormLayout):
            for row in range(form.rowCount()):
                item = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
                if item is not None and isinstance(item.widget(), QLabel):
                    self.assertEqual(
                        item.widget().font().bold(), form.parentWidget().font().bold()
                    )
                    self.assertNotEqual(
                        item.widget().sizePolicy().horizontalPolicy(),
                        QSizePolicy.Policy.Ignored,
                    )
        dashboard.close()
        dashboard.deleteLater()

    def voices_browser(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        library = VoiceLibrary(root / "library")
        self.enterContext(
            patch("vntts.voice_roles.application_voice_library", return_value=library)
        )
        self.enterContext(
            patch("vntts.voice_roles.find_default_voice_manifest", return_value=None)
        )
        dashboard = ControlDashboard(
            AppSettings(voice_manifest=str(write_manifest(root / "voices")))
        )
        self.addCleanup(dashboard.deleteLater)
        self.addCleanup(dashboard.hide)
        browser = dashboard.character_browser
        pool = ManualThreadPool()
        browser.runner.thread_pool = pool
        dashboard.show_reading()
        dashboard.show()
        self.assertFalse(pool.tasks)
        dashboard.show_voices()
        return dashboard, browser, library, pool

    def test_voices_browser_filters_aliases_and_opens_only_on_request(self):
        dashboard, browser, library, pool = self.voices_browser()
        library.select("Selone", route="narrator", method="manual")
        before = library.bindings()
        opened = []
        browser.requested.connect(opened.append)
        pool.run_next()
        self.application.processEvents()
        self.assertGreater(dashboard.speech_model.width(), 0)
        self.assertGreater(dashboard.speech_engine.width(), 0)
        browser.search.setText("unlisted")
        QTest.keyClick(browser.search, Qt.Key.Key_Return)
        self.assertTrue(browser.empty.isVisible())
        self.assertTrue(browser.search.isVisible())
        browser.search.setText("adERYN")
        self.assertEqual(browser.count.text(), "1")
        self.assertEqual(opened, [])
        QTest.keyClick(browser.search, Qt.Key.Key_Return)
        self.assertEqual(opened, ["Rhiannon"])
        browser.search.setText("selone")
        item = browser.characters.currentItem()
        self.assertIn("Uses narrator", item.text())
        QTest.mouseClick(
            browser.characters.viewport(),
            Qt.MouseButton.LeftButton,
            pos=browser.characters.visualItemRect(item).center(),
        )
        self.assertEqual(opened, ["Rhiannon", "Selone"])
        self.assertEqual(library.bindings(), before)

    def test_voices_browser_ignores_old_catalog_and_retains_saved_roles_on_error(self):
        dashboard, browser, library, pool = self.voices_browser()
        dashboard.set_configuration(AppSettings(voice_manifest=None))
        pool.run_next()
        self.application.processEvents()
        self.assertTrue(browser.runner.active)
        self.assertEqual(browser.characters.count(), 0)
        pool.run_next()
        self.application.processEvents()
        self.assertIn("No characters", browser.empty.text())
        self.assertFalse(browser.search.isVisible())
        self.assertTrue(dashboard.voice_libraries_button.isVisible())
        library.select("Selone", route="narrator", method="manual")
        dashboard.set_configuration(
            AppSettings(voice_manifest=str(library.root / "missing.json"))
        )
        with self.assertLogs("vntts.voice_roles", level="ERROR"):
            pool.run_next()
        self.application.processEvents()
        self.assertTrue(browser.warning.isVisible())
        self.assertEqual(browser.characters.count(), 1)
        self.assertIn("Selone", browser.characters.currentItem().text())

    def test_story_discovery_never_opens_an_orphan_coverage_window(self):

        from vntts.pregeneration.jobs.setup import (
            ContentDiscovery,
            PregenerationJobStore,
        )
        from vntts.pregeneration.jobs.sources import SourceScan
        from vntts.pregeneration.ui.dialog import OfflineAudioPreparationDialog

        with TemporaryDirectory() as directory:
            dashboard = ControlDashboard(AppSettings())
            dashboard.show()
            self.application.processEvents()
            with observe_window_shows(self.application) as shown:
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(),
                    discovery=lambda: ContentDiscovery(()),
                    job_store=PregenerationJobStore(Path(directory) / "jobs"),
                    parent=dashboard,
                )
                dashboard.embed_preparation(dialog)
                self.application.processEvents()
                # Empty Stories intentionally offers the source menu once.
                self.assertEqual(shown, [dialog.selection_panel.game_source_menu])
                dialog.selection_panel.game_source_menu.close()
                shown.clear()
                for _ in range(2):
                    dialog.sources._set_loading(True)
                    dialog.sources._discovery_finished(
                        SourceScan(ContentDiscovery(())), None
                    )
                    self.application.processEvents()
                    self.assertEqual(shown, [])
            dialog.reject()
            dashboard.close()
            dashboard.deleteLater()

    def test_playback_status_is_short_and_exact_diagnostics_remain_copyable(self):
        message = "Audio source for Cornerstone: Generated audio (line private-id)\nRecorded with: moss-tts; model: private-model; voice ID: private-voice"
        summary = "Cornerstone: Prepared recording"
        dashboard = ControlDashboard(AppSettings())
        dashboard.set_status(message)
        self.assertEqual(dashboard.status.text(), summary)
        self.assertEqual(dashboard.status.toolTip(), message)
        dashboard.copy_status_button.click()
        self.assertEqual(self.application.clipboard().text(), message)
        self.assertFalse(dashboard.status.isHidden())
        self.assertFalse(dashboard.copy_status_button.isHidden())
        dashboard.set_status("")
        self.assertEqual(dashboard.status.toolTip(), "")
        self.assertTrue(dashboard.status.isHidden())
        self.assertTrue(dashboard.copy_status_button.isHidden())
        dashboard.deleteLater()

    def test_long_status_stays_compact_but_copy_preserves_exact_error_and_compute(self):
        dashboard = ControlDashboard(AppSettings())
        message = "Unable to load model: " + "a" * 500 + "\nRetry after downloading."
        compute = "Compute: GPU: RTX 2070 SUPER (37 GPU layers); audio model/codec: CPU"
        dashboard.set_status(message)
        dashboard.set_speech_runtime(compute)
        summary = dashboard.status.text()
        self.assertTrue(summary.startswith("Unable to load model:"))
        self.assertLess(len(summary), len(message))
        self.assertIn("Copy status", summary)
        dashboard.copy_status_button.click()
        self.assertEqual(self.application.clipboard().text(), message)
        self.assertIn(message, dashboard.reading_report())
        self.assertIn(compute, dashboard.reading_report())
        dashboard.deleteLater()

    def test_optional_dialogue_scrolls_and_copies_exact_details(self):
        dashboard = ControlDashboard(AppSettings())
        dashboard.show_reading()
        dashboard.set_ready(True)
        dashboard.set_dialogue("Hotelier", "Your room is ready.")
        source = (
            "Generated audio (line opaque-id)\nRecorded with: moss-tts; model: openmoss-cpp:sha256:"
            + "a" * 64
        )
        dashboard.set_diagnostic(
            DiagnosticSnapshot(None, character="Hotelier", audio_source=source)
        )
        dashboard.resize(620, 560)
        dashboard.show()
        self.application.processEvents()
        dashboard.content_scroll.ensureWidgetVisible(dashboard.dialogue)
        self.assertTrue(
            dashboard.content_scroll.viewport()
            .rect()
            .contains(
                dashboard.dialogue.mapTo(
                    dashboard.content_scroll.viewport(),
                    dashboard.dialogue.rect().center(),
                )
            )
        )
        self.assertNotIn("opaque-id", dashboard.audio_source.text())
        self.assertIn(source, dashboard.reading_report())
        dashboard.close()
        dashboard.deleteLater()

    def test_reading_setup_tracks_configuration_and_retains_specific_errors(self):
        dashboard = ControlDashboard(AppSettings(onboarding_completed=True))
        dashboard.set_ready(False)
        self.assertEqual(dashboard.prepare_reading_button.text(), "Set up and start")
        self.assertTrue(dashboard.action_reason.isHidden())
        self.assertFalse(dashboard.live_button.isEnabled())
        dashboard.set_ready(
            False, reason="Speech model failed to load. Check readiness."
        )
        dashboard.set_loading(False)
        self.assertIn("failed to load", dashboard.action_reason.text())
        requested = []
        dashboard.readiness_requested.connect(lambda: requested.append("readiness"))
        dashboard.reading_setup_requested.connect(lambda: requested.append("engine"))
        dashboard.set_runtime_controls(
            RuntimeControlState(
                unavailable_reason="Screen capture permission is missing. Check readiness.",
                needs_readiness_check=True,
            )
        )
        self.assertEqual(dashboard.prepare_reading_button.text(), "Check readiness")
        self.assertFalse(dashboard.action_reason.isHidden())
        self.assertIn(
            "Screen capture permission is missing", dashboard.action_reason.text()
        )
        self.assertFalse(dashboard.prepare_reading_button.isHidden())
        self.assertTrue(dashboard.prepare_reading_button.isDefault())
        self.assertFalse(dashboard.live_button.isEnabled())
        dashboard.prepare_reading_button.click()
        self.assertEqual(requested, ["readiness"])
        dashboard.set_configuration(AppSettings(onboarding_completed=False))
        dashboard.set_ready(False)
        self.assertEqual(dashboard.prepare_reading_button.text(), "Set up and start")
        self.assertTrue(dashboard.action_reason.isHidden())
        self.assertEqual(dashboard.action_reason.text(), "")
        self.assertFalse(dashboard.prepare_reading_button.isHidden())
        self.assertTrue(dashboard.first_reading_button.isDefault())
        self.assertFalse(dashboard.live_button.isEnabled())
        dashboard.first_reading_button.click()
        self.assertEqual(requested, ["readiness", "engine"])
        dashboard.deleteLater()

    def test_cold_reading_starts_from_read_without_an_extra_setup_action(self):
        dashboard = ControlDashboard(AppSettings(onboarding_completed=True))
        compact = CompactController(platform="win32")
        for controls in (dashboard, compact):
            with self.subTest(controls=type(controls).__name__):
                requested = []
                controls.live_requested.connect(lambda: requested.append("read"))
                controls.set_runtime_controls(RuntimeControlState(can_initialize=True))
                self.assertFalse(controls.read_button.isEnabled())
                self.assertTrue(controls.live_button.isEnabled())
                self.assertEqual(
                    controls.live_button.isDefault(), controls is dashboard
                )
                self.assertEqual(
                    controls.live_button.text(),
                    "Start reading" if controls is dashboard else "",
                )
                self.assertEqual(
                    controls.reading_state.text()
                    if controls is dashboard
                    else controls.mode.text(),
                    "Ready to start" if controls is dashboard else "Ready",
                )
                self.assertFalse(controls.read_button.isEnabled())
                self.assertFalse(controls.pause_button.isEnabled())
                self.assertIn("prepares", controls.live_button.toolTip())
                self.assertIn("then starts", controls.live_button.toolTip())
                self.assertIn("prepares", controls.live_button.accessibleDescription())
                reason = (
                    controls.action_reason.text()
                    if controls is dashboard
                    else controls.action_reason.toPlainText()
                )
                self.assertEqual(
                    reason,
                    controls.live_button.toolTip() if controls is dashboard else "",
                )
                self.assertNotIn("unavailable", reason.casefold())
                controls.live_button.click()
                self.assertEqual(requested, ["read"])
                if controls is dashboard:
                    self.assertTrue(dashboard.prepare_reading_button.isHidden())
                    self.assertFalse(dashboard.prepare_reading_button.isDefault())
                    dashboard.set_configuration(AppSettings(onboarding_completed=True))
                    dashboard.set_loading(False)
                    self.assertEqual(dashboard.action_reason.text(), reason)
                    self.assertEqual(dashboard.reading_state.text(), "Ready to start")

                controls.set_runtime_controls(
                    RuntimeControlState(unavailable_reason="Speech engine is loading.")
                )
                self.assertFalse(controls.live_button.isEnabled())
                self.assertFalse(controls.read_button.isEnabled())
                self.assertFalse(controls.pause_button.isEnabled())
                self.assertIn("loading", controls.live_button.toolTip())

                controls.set_runtime_controls(RuntimeControlState(ready=True))
                self.assertTrue(controls.live_button.isEnabled())
                self.assertTrue(controls.read_button.isEnabled())
                self.assertFalse(controls.pause_button.isEnabled())
                self.assertEqual(controls.live_button.toolTip(), "Start reading")
                self.assertEqual(
                    controls.live_button.accessibleDescription(),
                    "Primary action: start following text in the game",
                )
        dashboard.deleteLater()
        compact.deleteLater()

    def test_full_dialogue_wraps_and_copies_without_growing_with_content(self):
        for point_size in (14, 28):
            with self.subTest(point_size=point_size):
                dashboard = ControlDashboard(AppSettings())
                font = QFont(dashboard.dialogue.font())
                font.setPointSize(point_size)
                dashboard.dialogue.setFont(font)
                dashboard.show_reading()
                dashboard.set_ready(True)
                dashboard.set_dialogue("Cornerstone", "One\nTwo\nThree\nFour")
                dashboard.show()
                self.application.processEvents()
                short_size = dashboard.size()
                field_height = dashboard.dialogue.height()
                self.assertEqual(dashboard.dialogue.verticalScrollBar().maximum(), 0)
                self.assertLessEqual(
                    field_height,
                    dashboard.dialogue.fontMetrics().lineSpacing() * 4 + 16,
                )
                text = "<A literal phrase> & a long sentence that wraps. " * 80
                dashboard.set_dialogue("Cornerstone", text)
                self.application.processEvents()
                self.assertEqual(dashboard.dialogue.toPlainText(), text)
                self.assertEqual(dashboard.size(), short_size)
                self.assertEqual(dashboard.dialogue.height(), field_height)
                self.assertGreater(dashboard.dialogue.verticalScrollBar().maximum(), 0)
                self.assertEqual(dashboard.dialogue.horizontalScrollBar().maximum(), 0)
                self.assertTrue(dashboard.dialogue.isReadOnly())
                self.assertTrue(dashboard.dialogue.tabChangesFocus())
                dashboard.content_scroll.ensureWidgetVisible(dashboard.dialogue)
                dashboard.dialogue.setFocus()
                QTest.keySequence(
                    dashboard.dialogue, QKeySequence.StandardKey.SelectAll
                )
                QTest.keySequence(dashboard.dialogue, QKeySequence.StandardKey.Copy)
                self.assertEqual(self.application.clipboard().text(), text)
                self.assertIn(text, dashboard.reading_report())
                dashboard.close()
                dashboard.deleteLater()

    def test_dialogue_refresh_preserves_selection_until_the_text_changes(self):
        dashboard = ControlDashboard(AppSettings())
        dashboard.show_reading()
        text = "A long shared prefix. " * 40 + "First ending."
        dashboard.set_dialogue("Cornerstone", text)
        dashboard.show()
        self.application.processEvents()
        cursor = dashboard.dialogue.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.movePosition(
            QTextCursor.MoveOperation.PreviousWord, QTextCursor.MoveMode.KeepAnchor
        )
        dashboard.dialogue.setTextCursor(cursor)
        dashboard.dialogue.ensureCursorVisible()
        selection = dashboard.dialogue.textCursor().selectedText()
        scroll_position = dashboard.dialogue.verticalScrollBar().value()
        self.assertTrue(selection)
        self.assertGreater(scroll_position, 0)
        dashboard.set_dialogue("Cornerstone", text)
        dashboard.set_live(True)
        dashboard.set_ready(True)
        self.application.processEvents()
        self.assertEqual(dashboard.dialogue.textCursor().selectedText(), selection)
        self.assertEqual(
            dashboard.dialogue.verticalScrollBar().value(), scroll_position
        )
        replacement = text.removesuffix("First ending.") + "Second ending."
        dashboard.set_dialogue("Cornerstone", replacement)
        self.application.processEvents()
        self.assertEqual(dashboard.dialogue.toPlainText(), replacement)
        self.assertFalse(dashboard.dialogue.textCursor().hasSelection())
        self.assertEqual(dashboard.dialogue.verticalScrollBar().value(), 0)
        dashboard.close()
        dashboard.deleteLater()

    def test_recognition_remains_separate_from_the_selected_full_dialogue(self):
        dashboard = ControlDashboard(AppSettings())
        canonical = "Your room is ready. Please follow me to the elevator."
        dashboard.set_dialogue("Hotelier", canonical)
        dashboard.set_recognition("Your room is rea")
        self.assertEqual(dashboard.dialogue.toPlainText(), canonical)
        self.assertTrue(dashboard.recognition_area.isHidden())
        self.assertIn(canonical, dashboard.reading_report())
        self.assertIn(
            "Last recognized on screen:\nYour room is rea", dashboard.reading_report()
        )
        dashboard.deleteLater()

    def wait_for_recognition_timeout(self, dashboard):
        if not dashboard._recognition_persistent:
            self.assertTrue(QSignalSpy(dashboard._recognition_timer.timeout).wait(2000))

    def test_persistent_uncertain_and_empty_recognition_offer_one_action(self):
        dashboard = ControlDashboard(AppSettings())
        requests = []
        dashboard.check_dialogue_area_requested.connect(lambda: requests.append(True))
        dashboard.set_runtime_controls(RuntimeControlState(ready=True, live=True))
        dashboard._recognition_timer.setInterval(1)
        for text, uncertain in (("<A literal phrase> & unfinished", True), ("", False)):
            with self.subTest(text=text):
                dashboard.set_recognition(None)
                dashboard.set_recognition(text, uncertain=uncertain)
                self.wait_for_recognition_timeout(dashboard)
                self.assertTrue(dashboard.recognition_area.isHidden())
                dashboard.set_recognition(text, uncertain=uncertain)
                self.assertFalse(dashboard.recognition_area.isHidden())
                self.assertEqual(dashboard.recognition.toPlainText(), text)
                self.assertIn("Check", dashboard.recognition_note.text())
                self.assertEqual(
                    dashboard.check_dialogue_area_button.text(), "Check reading areas"
                )
                dashboard.check_dialogue_area_button.click()
        self.assertEqual(requests, [True, True])
        self.assertIn("No text was recognized.", dashboard.reading_report())
        dashboard.set_recognition(None)
        self.assertTrue(dashboard.recognition_area.isHidden())
        self.assertNotIn("Last recognized on screen:", dashboard.reading_report())
        dashboard.deleteLater()

    def test_ocr_issue_waits_until_live_reading_can_act_and_yields_to_story_recovery(
        self,
    ):
        dashboard = ControlDashboard(AppSettings())
        dashboard._recognition_timer.setInterval(1)
        live = RuntimeControlState(ready=True, live=True)
        for state in (
            RuntimeControlState(ready=True),
            replace(live, paused=True),
            replace(live, speaking=True),
            replace(live, queued=True),
            replace(live, waiting_for_game=True),
        ):
            with self.subTest(state=state):
                dashboard.set_runtime_controls(state)
                dashboard.set_recognition("", uncertain=True)
                dashboard.set_recognition("", uncertain=True)
                self.assertFalse(dashboard._recognition_timer.isActive())
                dashboard.set_runtime_controls(live)
                self.assertTrue(dashboard.recognition_area.isHidden())
        dashboard.set_recognition("", uncertain=True)
        dashboard.set_recognition("", uncertain=True)
        self.wait_for_recognition_timeout(dashboard)
        self.assertFalse(dashboard.recognition_area.isHidden())
        self.assertIn("No text found", dashboard.recognition_note.text())
        dashboard.set_sequence_status(
            LiveSequenceStatus(
                "audio-manual",
                "desynchronized",
                recovery_required=True,
                guidance="Choose the visible story line.",
                expected_candidate_count=2,
            )
        )
        self.assertTrue(dashboard.recognition_area.isHidden())
        self.assertFalse(dashboard.sequence_notice.isHidden())
        self.assertFalse(dashboard.story_actions.isHidden())
        self.assertFalse(dashboard.sequence_resync_button.isHidden())
        self.assertFalse(dashboard.sequence_expected_button.isHidden())
        dashboard.set_sequence_status(LiveSequenceStatus("audio-manual", "locked"))
        self.assertFalse(dashboard.recognition_area.isHidden())
        dashboard.set_recognition("A clear dialogue")
        self.assertTrue(dashboard.recognition_area.isHidden())
        dashboard.deleteLater()

    def test_reading_status_hides_duplicate_ocr_and_routine_audio_but_keeps_errors(
        self,
    ):
        dashboard = ControlDashboard(AppSettings())
        dashboard.show_reading()
        for message in (
            FOCUS_LOST,
            FOCUS_RESTORED,
            OUTPUT_CHANGED,
            "OCR uncertain: Waiting for readable text. Check the reading areas.",
            "Audio source for Speaker: Generated audio (line private-id)\nRecorded with: moss-tts; model: model",
        ):
            dashboard.set_status(message)
            self.assertTrue(dashboard.status.isHidden())
            self.assertTrue(dashboard.copy_status_button.isHidden())
            self.assertIn(message, dashboard.reading_report())
            dashboard.show_stories()
            self.assertFalse(dashboard.status.isHidden())
            dashboard.show_reading()
        dashboard.set_status(f"{FOCUS_LOST}. Confirm the next line before resuming.")
        self.assertFalse(dashboard.status.isHidden())
        dashboard.set_status("Audio output disconnected. Choose an output in Settings.")
        self.assertFalse(dashboard.status.isHidden())
        self.assertFalse(dashboard.copy_status_button.isHidden())
        dashboard.deleteLater()

    def test_recognition_refresh_preserves_selection_and_scroll(self):
        dashboard = ControlDashboard(AppSettings())
        dashboard.show_reading()
        dashboard.set_runtime_controls(RuntimeControlState(ready=True, live=True))
        dashboard._recognition_timer.setInterval(1)
        text = "A long recognized phrase. " * 80 + "Unfinished ending"
        dashboard.set_recognition(text, uncertain=True)
        dashboard.set_recognition(text, uncertain=True)
        self.wait_for_recognition_timeout(dashboard)
        dashboard.show()
        self.application.processEvents()
        cursor = dashboard.recognition.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.movePosition(
            QTextCursor.MoveOperation.PreviousWord, QTextCursor.MoveMode.KeepAnchor
        )
        dashboard.recognition.setTextCursor(cursor)
        dashboard.recognition.ensureCursorVisible()
        selection = dashboard.recognition.textCursor().selectedText()
        scroll_position = dashboard.recognition.verticalScrollBar().value()
        dashboard.set_recognition(text, uncertain=True)
        self.assertEqual(dashboard.recognition.textCursor().selectedText(), selection)
        self.assertEqual(
            dashboard.recognition.verticalScrollBar().value(), scroll_position
        )
        dashboard.set_recognition("A changed observation")
        self.assertFalse(dashboard.recognition.textCursor().hasSelection())
        self.assertTrue(dashboard.recognition_area.isHidden())
        dashboard.close()
        dashboard.deleteLater()

    def test_recognition_pending_warning_cannot_return_after_reset_or_stop(self):
        dashboard = ControlDashboard(AppSettings())
        dashboard._recognition_timer.setInterval(1)
        for reset in (
            lambda: dashboard.set_recognition(None),
            lambda: dashboard.set_live(False),
        ):
            dashboard.set_live(True)
            dashboard.set_recognition("Uncertain", uncertain=True)
            dashboard.set_recognition("Uncertain", uncertain=True)
            reset()
            self.assertFalse(dashboard._recognition_timer.isActive())
            dashboard._recognition_timer.timeout.emit()
            self.assertTrue(dashboard.recognition_area.isHidden())
            self.assertNotIn("Last recognized on screen:", dashboard.reading_report())
        dashboard.set_recognition("New observation before the live notification")
        dashboard.set_live(True)
        self.assertIn(
            "New observation before the live notification", dashboard.reading_report()
        )
        dashboard.deleteLater()

    def test_recognition_wraps_and_copies_at_large_fonts_without_growing_window(self):
        for point_size in (14, 28):
            with self.subTest(point_size=point_size):
                dashboard = ControlDashboard(AppSettings())
                dashboard.setFont(QFont(dashboard.font().family(), point_size))
                dashboard.show_reading()
                dashboard.set_dialogue("Hotelier", "The complete selected dialogue.")
                dashboard.set_runtime_controls(
                    RuntimeControlState(ready=True, live=True)
                )
                dashboard._recognition_timer.setInterval(1)
                dashboard.set_recognition("First line\nSecond line", uncertain=True)
                dashboard.set_recognition("First line\nSecond line", uncertain=True)
                self.wait_for_recognition_timeout(dashboard)
                dashboard.resize(860, 560)
                dashboard.show()
                self.application.processEvents()
                window_size = dashboard.size()
                field_height = dashboard.recognition.height()
                self.assertEqual(dashboard.recognition.verticalScrollBar().maximum(), 0)
                self.assertLessEqual(
                    field_height,
                    dashboard.recognition.fontMetrics().lineSpacing() * 2 + 16,
                )
                text = "<A literal phrase> & a sentence that wraps. " * 80
                dashboard.set_recognition(text, uncertain=True)
                self.application.processEvents()
                self.assertEqual(dashboard.recognition.toPlainText(), text)
                self.assertEqual(dashboard.size(), window_size)
                self.assertEqual(dashboard.recognition.height(), field_height)
                self.assertGreater(
                    dashboard.recognition.verticalScrollBar().maximum(), 0
                )
                self.assertEqual(
                    dashboard.recognition.horizontalScrollBar().maximum(), 0
                )
                self.assertTrue(dashboard.recognition.isReadOnly())
                self.assertTrue(dashboard.recognition.tabChangesFocus())
                dashboard.content_scroll.ensureWidgetVisible(dashboard.recognition)
                dashboard.recognition.setFocus()
                QTest.keySequence(
                    dashboard.recognition, QKeySequence.StandardKey.SelectAll
                )
                QTest.keySequence(dashboard.recognition, QKeySequence.StandardKey.Copy)
                self.assertEqual(self.application.clipboard().text(), text)
                self.assertEqual(
                    dashboard.dialogue.toPlainText(), "The complete selected dialogue."
                )
                dashboard.close()
                dashboard.deleteLater()

    def test_line_info_uses_actual_playback_and_resets_with_dialogue(self):
        dashboard = ControlDashboard(AppSettings())
        dashboard.set_dialogue("Tennant", "Good evening. Welcome back.")
        dashboard.set_diagnostic(
            DiagnosticSnapshot(
                None,
                character="Tennant",
                voice="Wrong future voice",
                audio_source="Original game audio",
            )
        )
        self.assertTrue(dashboard.dialogue_info_button.isHidden())
        runtime = RuntimeControlState(
            ready=True,
            speaking_character="Tennant",
            speaking_text="Good evening.",
            audio_source="Live TTS (pocket-tts)",
            playback_voice="Tennant voice",
        )
        dashboard.set_runtime_controls(runtime)
        self.assertFalse(dashboard.dialogue_info_button.isHidden())
        self.assertFalse(dashboard.line_audio_summary.isHidden())
        self.assertTrue(dashboard.current_audio.isHidden())
        dashboard.dialogue_info_button.click()
        self.assertFalse(dashboard.current_audio.isHidden())
        self.assertEqual(dashboard.audio_source.text(), "New speech")
        self.assertEqual(dashboard.voice.text(), "Tennant voice")
        dashboard.set_diagnostic(
            DiagnosticSnapshot(
                None, character="Other", audio_source="Original game audio"
            )
        )
        self.assertEqual(dashboard.audio_source.text(), "New speech")
        dashboard.set_runtime_controls(RuntimeControlState(ready=True))
        self.assertFalse(dashboard.current_audio.isHidden())
        dashboard.set_dialogue("Tennant", "Good evening. Welcome back.")
        self.assertFalse(dashboard.current_audio.isHidden())
        dashboard.set_runtime_controls(replace(runtime, speaking_character="Other"))
        self.assertTrue(dashboard.dialogue_info_button.isHidden())
        dashboard.set_runtime_controls(runtime)
        dashboard.dialogue_info_button.click()
        dashboard.set_dialogue("Tennant", "A new line.")
        self.assertTrue(dashboard.dialogue_info_button.isHidden())
        self.assertTrue(dashboard.current_audio.isHidden())
        self.assertTrue(dashboard.line_audio_summary.isHidden())
        self.assertFalse(dashboard.dialogue_info_button.isChecked())
        self.assertEqual(dashboard.voice.text(), "")
        self.assertEqual(dashboard.audio_source.text(), "")
        dashboard.deleteLater()

    def test_line_info_clears_on_new_session_target_and_mismatched_text(self):
        dashboard = ControlDashboard(AppSettings())
        dashboard.set_dialogue("Tennant", "You’re here.")
        runtime = RuntimeControlState(
            ready=True,
            speaking_character="Tennant",
            speaking_text="You're here.",
            audio_source="Original game audio",
            playback_voice="Game voice",
        )
        dashboard.set_runtime_controls(runtime)
        self.assertFalse(dashboard.dialogue_info_button.isHidden())
        dashboard.set_live(True)
        self.assertTrue(dashboard.dialogue_info_button.isHidden())
        dashboard.set_runtime_controls(runtime)
        dashboard.set_live(False)
        self.assertFalse(dashboard.dialogue_info_button.isHidden())
        dashboard.set_configuration(
            AppSettings(capture_mode="window", game_window_title="Another game")
        )
        self.assertTrue(dashboard.dialogue_info_button.isHidden())
        dashboard.set_runtime_controls(runtime)
        dashboard.set_runtime_controls(
            replace(runtime, speaking_text="A different line.")
        )
        self.assertTrue(dashboard.dialogue_info_button.isHidden())
        dashboard.deleteLater()

    def test_reading_report_keeps_complete_plain_text_support_context(self):
        dashboard = ControlDashboard(
            AppSettings(
                speech_backend="pocket-tts",
                capture_mode="window",
                game_window_title="Game",
            )
        )
        dashboard.set_speech_runtime("Compute: CPU; codec: CPU")
        dashboard.set_diagnostic(
            DiagnosticSnapshot(
                None, confidence=87.4, capture_ms=10, ocr_ms=21, last_first_audio_ms=123
            )
        )
        report = dashboard.reading_report()
        for text in (
            "New speech narrator: Alba",
            "Capture: Game",
            "Engine:",
            "OCR confidence: 87.4%",
            "Latest latency: capture 10 ms, OCR 21 ms, first audio 123 ms",
            "Compute: CPU; codec: CPU",
            "Audio policy:",
            "OCR: eng",
        ):
            self.assertIn(text, report)
        self.assertNotIn("<b>", report)
        self.assertFalse(hasattr(dashboard, "details_toggle"))
        self.assertFalse(hasattr(dashboard, "moss_runtime_button"))
        dashboard.deleteLater()

    def test_narrator_technical_identity_is_kept_in_support_report(self):
        identity = "a" * 64
        diagnostic = f"Player candidate Centurion {identity[:12]}; voice ID: player-candidate:{identity}"
        dashboard = ControlDashboard(AppSettings(speech_backend="moss-tts"))
        dashboard.set_speech_identity(
            AppSettings(speech_backend="moss-tts"), narrator=diagnostic
        )
        self.assertEqual(dashboard.speech_narrator.text(), "Centurion")
        self.assertEqual(dashboard.speech_engine.text(), "MOSS")
        self.assertTrue(dashboard.speech_model.text())
        self.assertIn(diagnostic, dashboard.reading_report())
        dashboard.deleteLater()

    def test_missing_window_keeps_start_and_shows_one_hint_under_the_picker(self):
        settings = AppSettings(
            capture_mode="window",
            game_window_title="Saved game",
            onboarding_completed=True,
        )
        dashboard = ControlDashboard(settings)
        dashboard.show_reading()
        requested = []
        dashboard.live_requested.connect(lambda: requested.append("start"))
        hint = "Open the game or choose another window."
        for state in (
            RuntimeControlState(can_initialize=True),
            RuntimeControlState(ready=True),
        ):
            dashboard.set_runtime_controls(replace(state, window_hint=hint))
            dashboard.set_configuration(settings)
            dashboard.set_loading(False)
            self.assertTrue(dashboard.reading_state.isVisibleTo(dashboard))
            self.assertEqual(dashboard.reading_state.text(), hint)
            self.assertTrue(dashboard.action_reason.isHidden())
            self.assertTrue(dashboard.prepare_reading_button.isHidden())
            self.assertEqual(dashboard.game_window.currentText(), "Saved game")
            self.assertTrue(dashboard.live_button.isDefault())
            self.assertTrue(dashboard.live_button.isEnabled())
            dashboard.live_button.click()
            dashboard.set_runtime_controls(state)
            self.assertNotEqual(dashboard.reading_state.text(), hint)
        self.assertEqual(requested, ["start", "start"])
        dashboard.set_runtime_controls(
            RuntimeControlState(live=True, waiting_for_game=True, window_hint=hint)
        )
        self.assertEqual(dashboard.reading_state.text(), hint)
        self.assertTrue(dashboard.action_reason.isHidden())
        self.assertEqual(dashboard.live_button.text(), "Stop reading")
        self.assertEqual(dashboard.live_button.accessibleName(), "Stop reading")
        dashboard.deleteLater()

    def test_dirty_banner_tracks_changes_separately_from_background_activity(self):
        dashboard = ControlDashboard(AppSettings())
        dashboard.set_voice_editor_busy(False)
        self.assertTrue(dashboard.voice_edit_status.isHidden())
        dashboard.set_voice_editor_dirty(True)
        self.assertFalse(dashboard.voice_edit_status.isHidden())
        dashboard.set_voice_editor_busy(True)
        self.assertIn("working", dashboard.voice_edit_status.text())
        dashboard.set_voice_editor_busy(False)
        self.assertIn("unsaved", dashboard.voice_edit_status.text())
        dashboard.show_voices()
        self.assertTrue(dashboard.voice_edit_status.isHidden())
        dashboard.show_stories()
        self.assertFalse(dashboard.voice_edit_status.isHidden())
        dashboard.set_voice_editor_dirty(False)
        self.assertTrue(dashboard.voice_edit_status.isHidden())
        dashboard.deleteLater()

    def test_removed_voice_editor_has_no_pending_banner_after_navigation(self):
        dashboard = ControlDashboard(AppSettings())
        for busy in (False, True):
            with self.subTest(busy=busy):
                panel = QGroupBox("Voice editor")
                dashboard.embed_narrator(panel)
                dashboard.set_voice_editor_dirty(True)
                dashboard.set_voice_editor_busy(busy)
                dashboard.show_stories()
                self.assertFalse(dashboard.voice_edit_status.isHidden())
                dashboard.show_voices()
                dashboard.remove_narrator(panel)
                for section in (
                    dashboard.show_stories,
                    dashboard.show_voices,
                    dashboard.show_reading,
                    dashboard.show_stories,
                ):
                    section()
                    self.assertTrue(dashboard.voice_edit_status.isHidden())
                panel.deleteLater()
        dashboard.deleteLater()

    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def test_preparation_is_embedded_only_in_stories_not_a_separate_window(self):
        dashboard = ControlDashboard(AppSettings())
        panel = QGroupBox("Selected story preparation")
        dashboard.embed_preparation(panel)
        dashboard.resize(660, 520)
        dashboard.setFont(QFont("Arial", 16))
        dashboard.show()
        for index in range(3):
            dashboard.sections.setCurrentIndex(index)
            self.application.processEvents()
            self.assertEqual(panel.isVisibleTo(dashboard), index == 0)
            self.assertFalse(panel.isWindow())
            self.assertIs(panel.window(), dashboard)
        dashboard.show_stories()
        self.assertTrue(panel.isVisibleTo(dashboard))
        dashboard.close()
        dashboard.deleteLater()

    def test_live_state_and_diagnostics_are_visible(self):
        dashboard = ControlDashboard(AppSettings())
        snapshot = DiagnosticSnapshot(
            None,
            character="Selone",
            confidence=95,
            voice="Selone (reverse-1999-selone)",
            capture_ms=20,
            ocr_ms=110,
            last_first_audio_ms=240,
            speech_queue_depth=1,
            audio_source="MOSS fresh generation (voice Selone)",
        )

        dashboard.set_ready(True)
        dashboard.set_live(True)
        dashboard.set_diagnostic(snapshot)

        self.assertTrue(dashboard._live)
        self.assertFalse(dashboard.speaker.isVisibleTo(dashboard))
        self.assertIn(
            "MOSS fresh generation (voice Selone)", dashboard.reading_report()
        )
        self.assertTrue(dashboard.dialogue_info_button.isHidden())
        self.assertIn("first audio 240 ms", dashboard.reading_report())
        self.assertIn("queue 1", dashboard.reading_report())
        self.assertTrue(dashboard.live_button.isDefault())
        self.assertIn("Reading is active", dashboard.action_reason.text())
        dashboard.deleteLater()

    def test_reading_state_distinguishes_waiting_speaking_paused_and_stopped(self):
        dashboard = ControlDashboard(AppSettings())
        dashboard.set_dialogue("Selone", "I have returned.")
        for state, expected, dialogue_title in (
            (
                RuntimeControlState(ready=True, live=True),
                "Waiting for text",
                "Last detected line",
            ),
            (
                RuntimeControlState(ready=True, live=True, speaking=True),
                "Reading current line",
                "Current line",
            ),
            (
                RuntimeControlState(ready=True, live=True, paused=True),
                "Reading paused",
                "Current line",
            ),
            (
                RuntimeControlState(ready=True, speaking=True),
                "Reading current line",
                "Current line",
            ),
            (
                RuntimeControlState(ready=True),
                "Reading stopped",
                "Last detected line",
            ),
        ):
            dashboard.set_runtime_controls(state)
            self.assertEqual(dashboard.reading_state.text(), expected)
            self.assertEqual(dashboard.dialogue_card.title(), dialogue_title)
            self.assertEqual(dashboard.speaker.text(), "Selone")
            self.assertEqual(dashboard.dialogue.toPlainText(), "I have returned.")
            self.assertFalse(dashboard.dialogue_card.isHidden())
            if state.live:
                self.assertFalse(dashboard.read_button.isEnabled())
                self.assertIn("Stop reading", dashboard.read_button.toolTip())
            if state.speaking:
                self.assertEqual(dashboard.live_button.accessibleName(), "Stop reading")
        dashboard.set_live(True)
        self.assertIn("current speech", dashboard.live_button.accessibleDescription())
        self.assertTrue(dashboard.live_button.isDefault())
        dashboard.set_dialogue(None, None)
        self.assertEqual(dashboard.dialogue_card.title(), "Current line")
        dashboard.deleteLater()

    def test_model_button_follows_live_model_instead_of_backend_or_offline_choice(self):
        settings = AppSettings(speech_backend="pocket-tts", tts_model=POCKET_18M_MODEL)
        dashboard = ControlDashboard(settings)
        self.addCleanup(dashboard.deleteLater)
        dashboard.show_reading()
        button = dashboard.speech_settings_button
        requested = QSignalSpy(dashboard.speech_settings_requested)
        self.assertEqual(button.text(), "Pocket TTS 18M")
        dashboard.set_configuration(settings.with_live_model("pocket-tts"))
        self.assertEqual(button.text(), "Pocket TTS")
        dashboard.set_configuration(settings.updated(live_model_selected=False))
        self.assertEqual(button.text(), "Choose model")
        button.click()
        self.assertEqual(requested.count(), 1)
        dashboard.set_loading(True)
        self.assertFalse(button.isEnabled())
        dashboard.set_loading(False)
        self.assertTrue(button.isEnabled())

    def test_focus_changes_keep_one_status_and_stationary_reading_controls(self):
        dashboard = ControlDashboard(AppSettings(capture_mode="window"))
        self.addCleanup(dashboard.close)
        dashboard.show_reading()
        dashboard.focus_game_on_start.setVisible(True)
        dashboard.set_live(True)
        dashboard.show()
        live = RuntimeControlState(ready=True, live=True)
        waiting = replace(live, waiting_for_game=True)
        for width in (860, 480):
            dashboard.resize(width, 550)
            position = None
            for state, message, title in (
                (waiting, FOCUS_LOST, "Waiting for game"),
                (replace(waiting, speaking=True), FOCUS_LOST, "Speaking"),
                (live, FOCUS_RESTORED, "Waiting for text"),
                (replace(live, speaking=True), "", "Reading current line"),
                (replace(waiting, paused=True), "Reading paused", "Reading paused"),
            ):
                dashboard.set_status(message)
                dashboard.set_runtime_controls(state)
                self.application.processEvents()
                self.assertTrue(dashboard.status.isHidden())
                self.assertEqual(dashboard.reading_state.text(), title)
                self.assertGreater(dashboard.reading_state.width(), 0)
                self.assertEqual(
                    dashboard.show_game_button.isVisible(),
                    state.waiting_for_game and not state.paused,
                )
                self.assertEqual(dashboard.speaking_icon.isVisible(), state.speaking)
                current = (
                    dashboard.content_scroll.geometry(),
                    dashboard.live_button.pos(),
                    dashboard.pause_button.pos(),
                )
                if position is None:
                    position = current
                self.assertEqual(current, position)
        dashboard.set_runtime_controls(waiting)
        dashboard.show_manual_focus_hint()
        self.assertTrue(dashboard.show_game_button.isHidden())
        self.assertIn("Return to the game", dashboard.reading_state.text())
        dashboard.set_runtime_controls(live)
        dashboard.set_runtime_controls(waiting)
        self.assertTrue(dashboard.show_game_button.isVisible())
        dashboard.set_runtime_controls(replace(waiting, output_available=False))
        self.assertIn("audio output", dashboard.reading_state.text())
        self.assertTrue(dashboard.show_game_button.isHidden())
        self.assertFalse(dashboard.speech_settings_button.isEnabled())
        dashboard.set_runtime_controls(RuntimeControlState(ready=True))
        self.assertTrue(dashboard.speech_settings_button.isEnabled())

    def test_current_line_info_does_not_mislabel_recordings(self):
        dashboard = ControlDashboard(AppSettings(speech_backend="pocket-tts"))
        dashboard.set_dialogue("Speaker", "A line")
        recorded = RuntimeControlState(
            ready=True,
            speaking_character="Speaker",
            speaking_text="A line",
            playback_voice="Alba",
            audio_source="Generated audio (line 1)\nRecorded with: moss-tts; model: custom-model",
        )
        dashboard.set_runtime_controls(recorded)
        self.assertNotIn("Alba", dashboard.voice.text())
        self.assertEqual(dashboard.audio_source.text(), "Prepared recording")
        self.assertFalse(dashboard.line_audio_summary.isHidden())
        self.assertTrue(dashboard.current_audio.isHidden())
        dashboard.dialogue_info_button.click()
        self.assertFalse(dashboard.current_audio.isHidden())
        self.assertIn("MOSS", dashboard.audio_engine.text())
        self.assertEqual(dashboard.audio_model.text(), "custom-model")
        self.assertTrue(dashboard.dialogue_card.isAncestorOf(dashboard.current_audio))
        dashboard.set_runtime_controls(
            replace(recorded, audio_source="Original game audio (line 1)")
        )
        self.assertEqual(dashboard.audio_source.text(), "Original game audio")
        self.assertTrue(dashboard.audio_engine.isHidden())
        self.assertTrue(dashboard.audio_model.isHidden())
        dashboard.deleteLater()

    def test_disabled_controls_explain_recovery_and_keep_setup_available(self):
        dashboard = ControlDashboard(AppSettings())

        dashboard.set_status("Speech model failed to load")

        self.assertFalse(dashboard.live_button.isEnabled())
        self.assertIn("Speech model failed to load", dashboard.status.text())
        self.assertTrue(dashboard.action_reason.isHidden())
        self.assertEqual(
            dashboard.live_button.toolTip(), "Finish setup before reading."
        )
        self.assertTrue(dashboard.narrator_voice_button.isEnabled())
        self.assertTrue(
            all(
                button.isEnabled()
                for button in (
                    dashboard.settings_button,
                    dashboard.help_button,
                    dashboard.options_button,
                    dashboard.speech_settings_button,
                )
            )
        )
        self.assertEqual(
            {group.title() for group in dashboard.findChildren(QGroupBox)},
            {"Current line"},
        )
        dashboard.deleteLater()

    def test_status_preserves_specific_reading_blocker_on_both_controls(self):
        for controls in (
            ControlDashboard(AppSettings()),
            CompactController(platform="win32"),
        ):
            with self.subTest(controls=type(controls).__name__):
                reason = "Select the game window to continue."
                controls.set_ready(False, reason=reason)
                if isinstance(controls, CompactController):
                    controls.set_warning("Prepared audio failed.")
                    actual_reason = controls.action_reason.toPlainText()
                else:
                    controls.set_status("Prepared audio is active.")
                    actual_reason = controls.action_reason.text()
                self.assertEqual(actual_reason, reason)
                self.assertEqual(controls.live_button.toolTip(), reason)
                self.assertFalse(controls.live_button.isEnabled())
                controls.deleteLater()

    def test_loading_speech_engine_is_obvious_and_blocks_conflicting_actions(self):
        dashboard = ControlDashboard(AppSettings())
        dashboard.show_reading()
        dashboard.show()
        self.application.processEvents()

        dashboard.set_loading(True)
        dashboard.set_runtime_controls(
            RuntimeControlState(unavailable_reason="Speech engine is loading.")
        )

        self.assertTrue(dashboard.loading_panel.isVisibleTo(dashboard))
        self.assertFalse(dashboard.prepare_reading_button.isVisibleTo(dashboard))
        self.assertTrue(dashboard.live_button.isVisibleTo(dashboard))
        self.assertEqual(dashboard.live_button.text(), "Loading voice")
        self.assertEqual(dashboard.live_button.accessibleName(), "Loading voice")
        self.assertEqual(dashboard.reading_state.text(), "Loading speech engine")
        self.assertFalse(dashboard.action_reason.isVisibleTo(dashboard))
        self.assertIn("unlock", dashboard.action_reason.text())
        self.assertNotIn("Check readiness", dashboard.action_reason.text())
        dashboard.set_status("Loading speech model")
        self.assertIn("unlock", dashboard.action_reason.text())
        self.assertEqual(
            (
                dashboard.loading_progress.minimum(),
                dashboard.loading_progress.maximum(),
            ),
            (0, 0),
        )
        self.assertIn("unlock automatically", dashboard.loading_message.text())
        self.assertTrue(
            all(not button.isEnabled() for button in dashboard.loading_blocked_buttons)
        )
        self.assertTrue(dashboard.help_button.isEnabled())
        self.assertFalse(dashboard.live_button.isEnabled())
        self.assertFalse(dashboard.read_button.isEnabled())
        self.assertFalse(dashboard.pause_button.isEnabled())

        dashboard.set_loading(False)

        self.assertTrue(dashboard.loading_panel.isHidden())
        self.assertEqual(dashboard.reading_state.text(), "Not ready")
        self.assertTrue(dashboard.action_reason.isVisibleTo(dashboard))
        self.assertTrue(dashboard.options_button.isEnabled())
        self.assertTrue(dashboard.narrator_voice_button.isEnabled())
        dashboard.close()
        dashboard.deleteLater()

    def test_stories_tab_only_contains_the_embedded_library(self):
        dashboard = ControlDashboard(AppSettings())
        library = QLabel("Story library")
        dashboard.embed_preparation(library)
        dashboard.show()
        self.application.processEvents()
        self.assertEqual(dashboard.sections.tabText(0), "Stories")
        self.assertEqual(dashboard.stories_stack.count(), 1)
        self.assertTrue(library.isVisibleTo(dashboard))
        self.assertFalse(dashboard.live_button.isVisibleTo(dashboard))
        dashboard.show_voices()
        self.assertTrue(dashboard.narrator_voice_button.isVisibleTo(dashboard))
        self.assertFalse(library.isVisibleTo(dashboard))
        dashboard.show_stories()
        self.assertTrue(library.isVisibleTo(dashboard))
        dashboard.remove_preparation(library)
        self.assertEqual(dashboard.stories_stack.count(), 0)
        dashboard.close()
        dashboard.deleteLater()

    def test_reading_surface_has_only_contextual_line_info(self):
        dashboard = ControlDashboard(AppSettings())
        dashboard.show_reading()
        dashboard.show()
        dashboard.set_dialogue("Speaker", "A line")
        dashboard.set_runtime_controls(
            RuntimeControlState(
                ready=True,
                speaking_character="Speaker",
                speaking_text="A line",
                playback_voice="Voice",
                audio_source="Live TTS (pocket-tts)",
            )
        )
        self.application.processEvents()
        self.assertFalse(hasattr(dashboard, "details_content"))
        self.assertFalse(hasattr(dashboard, "configuration"))
        self.assertTrue(dashboard.dialogue_info_button.isVisibleTo(dashboard))
        self.assertFalse(dashboard.current_audio.isVisibleTo(dashboard))
        dashboard.dialogue_info_button.click()
        self.assertTrue(dashboard.current_audio.isVisibleTo(dashboard))
        self.assertTrue(dashboard.dialogue.isVisibleTo(dashboard))
        for widget in (
            dashboard.live_button,
            dashboard.read_button,
            dashboard.compact_button,
        ):
            self.assertTrue(widget.isVisibleTo(dashboard))
        dashboard.close()
        dashboard.deleteLater()

    def test_contextual_commands_are_keyboard_accessible_in_a_narrow_window(self):
        dashboard = ControlDashboard(AppSettings(onboarding_completed=True))
        self.addCleanup(dashboard.deleteLater)
        self.addCleanup(dashboard.close)
        requests = []
        dashboard.settings_requested.connect(lambda: requests.append("settings"))
        dashboard.help_menu.addAction("Support and logs")
        dashboard.set_status("Reading setup cancelled.")
        menu_opened = []
        dashboard.help_menu.aboutToShow.connect(lambda: menu_opened.append(True))
        dashboard.resize(620, 440)
        dashboard.show()
        self.application.processEvents()

        self.assertTrue(dashboard.settings_button.isVisibleTo(dashboard))
        self.assertTrue(dashboard.help_button.isVisibleTo(dashboard))
        tabs = dashboard.sections.tabBar()
        tabs_top = tabs.mapTo(dashboard, tabs.rect().topLeft()).y()
        copy = dashboard.copy_status_button
        self.assertTrue(copy.isVisibleTo(dashboard))
        self.assertLess(copy.mapTo(dashboard, copy.rect().bottomRight()).y(), tabs_top)
        self.assertGreater(
            dashboard.settings_button.mapTo(dashboard, QPoint()).x(),
            tabs.mapTo(dashboard, tabs.rect().bottomRight()).x(),
        )
        settings_top = dashboard.settings_button.mapTo(dashboard, QPoint()).y()
        for button in (dashboard.settings_button, dashboard.help_button):
            self.assertTrue(button.isVisibleTo(dashboard))
            self.assertEqual(button.mapTo(dashboard, QPoint()).y(), settings_top)
            self.assertEqual(button.height(), dashboard.settings_button.height())
            self.assertGreaterEqual(button.height(), button.sizeHint().height())
            self.assertLessEqual(
                settings_top, tabs.mapTo(dashboard, tabs.rect().bottomRight()).y()
            )
        self.assertFalse(dashboard.options_button.isVisibleTo(dashboard))
        self.assertFalse(dashboard.speech_settings_button.isVisibleTo(dashboard))
        self.assertFalse(dashboard.voice_libraries_button.isVisibleTo(dashboard))
        dashboard.settings_button.setFocus()
        QTest.keyClick(dashboard.settings_button, Qt.Key.Key_Space)
        self.assertEqual(requests, ["settings"])
        QTest.keyClick(dashboard.settings_button, Qt.Key.Key_Tab)
        self.assertIs(self.application.focusWidget(), dashboard.help_button)
        QTimer.singleShot(0, dashboard.help_menu.close)
        QTest.keyClick(dashboard.help_button, Qt.Key.Key_Space)
        self.assertEqual(menu_opened, [True])

        dashboard.show_reading()
        self.application.processEvents()
        self.assertIs(dashboard.options_button.menu(), dashboard.options_menu)
        for menu in (dashboard.game_setup_menu, dashboard.ocr_menu):
            self.assertIn(menu.menuAction(), dashboard.options_menu.actions())
        self.assertIsInstance(dashboard.history_button, type(dashboard.read_button))
        for widget in (
            dashboard.game_window,
            dashboard.speech_settings_button,
            dashboard.options_button,
            dashboard.history_button,
            dashboard.settings_button,
            dashboard.help_button,
        ):
            self.assertTrue(widget.isVisibleTo(dashboard))
            self.assertTrue(
                dashboard.rect().contains(
                    widget.mapTo(dashboard, widget.rect().topLeft())
                )
            )
            self.assertTrue(
                dashboard.rect().contains(
                    widget.mapTo(dashboard, widget.rect().bottomRight())
                )
            )
        dashboard.show_voices()
        self.application.processEvents()
        self.assertTrue(dashboard.voice_libraries_button.isVisibleTo(dashboard))
        self.assertFalse(dashboard.voice_libraries_button.isEnabled())
        self.assertFalse(dashboard.options_button.isVisibleTo(dashboard))
        self.assertFalse(dashboard.speech_settings_button.isVisibleTo(dashboard))
        dashboard.set_loading(True)
        self.assertFalse(dashboard.settings_button.isEnabled())
        self.assertTrue(dashboard.help_button.isEnabled())
        self.assertTrue(dashboard.options_button.isEnabled())
        self.assertFalse(dashboard.speech_settings_button.isEnabled())
        dashboard.set_loading(False)
        self.assertTrue(dashboard.settings_button.isEnabled())

    def test_sequence_diagnostics_are_available_in_support_report(self):
        dashboard = ControlDashboard(AppSettings())
        dashboard.set_sequence_status(
            LiveSequenceStatus(
                "audio-manual",
                "locked",
                chapter="chapter",
                sequence=41,
                event_id="event",
                line_id="line",
                speaker="Speaker",
                text="Canonical",
                expected_audio_route="prepared",
                actual_audio_route="game",
                ocr_activity="OCR idle",
                next_event_count=2,
            )
        )
        report = dashboard.reading_report()
        for text in (
            "Cursor state: locked",
            "Event / line: Chapter chapter; event / line",
            "Canonical dialogue: Speaker: Canonical",
            "Expected audio: prepared",
            "Actual audio: game",
            "OCR activity: OCR idle",
        ):
            self.assertIn(text, report)
        dashboard.set_sequence_status(LiveSequenceStatus("off", "off"))
        self.assertNotIn("Event / line:", dashboard.reading_report())
        dashboard.deleteLater()

    def test_primary_live_action_is_keyboard_operable(self):
        dashboard = ControlDashboard(AppSettings())
        dashboard.show_reading()
        requests = []
        dashboard.live_requested.connect(lambda: requests.append("live"))
        dashboard.set_ready(True)
        dashboard.live_button.setFocus()

        QTest.keyClick(dashboard.live_button, Qt.Key.Key_Return)

        self.assertEqual(requests, ["live"])
        self.assertIn("Primary action", dashboard.live_button.accessibleDescription())
        self.assertTrue(dashboard.action_reason.accessibleName())
        dashboard.deleteLater()

    def test_configuration_shows_policy_and_missing_generated_audio(self):
        dashboard = ControlDashboard(
            AppSettings(
                audio_source_policy="live-tts-only",
                generated_audio_manifest="missing/generated.json",
            )
        )

        self.assertIn("Live TTS only", dashboard.reading_report())
        self.assertIn(
            "Prepared recordings: missing; open Settings",
            dashboard.reading_report(),
        )
        dashboard.deleteLater()

    def test_story_resync_is_visible_for_sequence_audio_modes(self):
        dashboard = ControlDashboard(AppSettings())

        dashboard.set_configuration(
            AppSettings(
                live_sequence_mode="audio-manual",
                live_sequence_plan="live-sequence.json",
                story_index="story-index.jsonl",
            )
        )
        dashboard.set_ready(True)

        self.assertTrue(dashboard.sequence_resync_button.isEnabled())
        self.assertIn(
            "anchor or recover",
            dashboard.sequence_resync_button.accessibleDescription(),
        )

        dashboard.set_configuration(
            AppSettings(
                live_sequence_mode="audio-auto",
                live_sequence_plan="live-sequence.json",
                story_index="story-index.jsonl",
            )
        )

        self.assertIn(
            "Story order: Canonical audio; guarded automatic advance",
            dashboard.reading_report(),
        )
        dashboard.deleteLater()

    def test_sequence_card_keeps_block_reason_and_recovery_visible(self):
        dashboard = ControlDashboard(AppSettings(live_sequence_mode="audio-manual"))
        dashboard.set_ready(True)

        dashboard.set_sequence_status(
            LiveSequenceStatus(
                "audio-manual",
                "desynchronized",
                chapter="314601",
                story_title="Rhiannon's story",
                sequence=41,
                event_id="event-41",
                line_id="reverse1999:314601:41",
                speaker="Rhiannon",
                text="Canonical text.",
                reason="unexpected-transition",
                next_event_count=2,
                recovery_required=True,
                guidance="Set the visible story position to resume.",
                expected_audio_route="Generated audio (manifest declaration)",
                actual_audio_route="generated-audio",
                ocr_activity="Full OCR idle in locked routing; 1 frame recognized",
                expected_candidate_count=2,
            )
        )

        self.assertIn("desynchronized", dashboard.reading_report())
        self.assertEqual("Line 41", dashboard.sequence_position.text())
        self.assertIn("314601", dashboard.reading_report())
        self.assertEqual(dashboard.story_title.text(), "Rhiannon's story")
        self.assertFalse(dashboard.story_context.isHidden())
        self.assertIn("event-41", dashboard.reading_report())
        self.assertIn("Rhiannon: Canonical text.", dashboard.reading_report())
        self.assertEqual(
            dashboard.sequence_notice.text(),
            "Set the visible story position to resume.",
        )
        self.assertIn("Generated audio", dashboard.reading_report())
        self.assertIn("Actual audio: generated-audio", dashboard.reading_report())
        self.assertIn("OCR idle", dashboard.reading_report())
        self.assertTrue(dashboard.sequence_expected_button.isEnabled())
        self.assertEqual(
            "Choose next line...", dashboard.sequence_expected_button.text()
        )
        self.assertIn("font-weight", dashboard.sequence_resync_button.styleSheet())
        dashboard.show_stories()
        dashboard.show_reading()
        self.assertEqual(dashboard.story_title.text(), "Rhiannon's story")
        dashboard.set_sequence_status(
            LiveSequenceStatus("audio-manual", "unsynchronized")
        )
        self.assertEqual(dashboard.story_title.text(), "No story position yet")
        self.assertEqual(dashboard.sequence_position.text(), "Not located")
        self.assertTrue(dashboard.story_context.isHidden())
        dashboard.set_sequence_status(
            LiveSequenceStatus("audio-manual", "locked", chapter="2", sequence=1)
        )
        self.assertEqual(dashboard.story_title.text(), "Story title not recorded")
        self.assertFalse(dashboard.story_context.isHidden())
        dashboard.set_sequence_status(LiveSequenceStatus("off", "off"))
        self.assertEqual(dashboard.sequence_position.text(), "Not located")
        self.assertTrue(dashboard.story_context.isHidden())
        self.assertTrue(dashboard.story_actions.isHidden())
        self.assertFalse(dashboard.sequence_expected_button.isEnabled())
        dashboard.deleteLater()

    def test_sequence_unavailable_notice_remains_visible_with_sequence_off(self):
        dashboard = ControlDashboard(AppSettings())
        dashboard.show_reading()
        dashboard.show()
        dashboard.set_ready(True)
        notice = "Reading matches lines from the screen. Sequence is not ready."
        dashboard.set_sequence_status(
            LiveSequenceStatus("audio-manual", "locked", expected_candidate_count=1)
        )
        dashboard.set_sequence_status(
            LiveSequenceStatus("off", "off", reason="not-ready", guidance=notice)
        )
        dashboard.set_ready(True)
        self.assertTrue(dashboard.sequence_notice.isVisibleTo(dashboard))
        self.assertEqual(dashboard.sequence_notice.text(), notice)
        self.assertTrue(dashboard.story_actions.isHidden())
        self.assertTrue(dashboard.sequence_expected_button.isHidden())
        self.assertFalse(dashboard.sequence_expected_button.isEnabled())
        self.assertFalse(dashboard.sequence_resync_button.isEnabled())
        dashboard.set_sequence_status(
            LiveSequenceStatus(
                "audio-auto", "unavailable", reason="not-ready", guidance=notice
            )
        )
        self.assertTrue(dashboard.sequence_notice.isVisibleTo(dashboard))
        self.assertTrue(dashboard.story_actions.isHidden())
        self.assertFalse(dashboard.sequence_resync_button.isEnabled())
        dashboard.set_sequence_status(LiveSequenceStatus("off", "off"))
        self.assertTrue(dashboard.sequence_notice.isHidden())
        self.assertEqual(dashboard.sequence_notice.text(), "")
        dashboard.close()
        dashboard.deleteLater()

    def test_story_position_recovery_actions_do_not_require_technical_details(self):
        dashboard = ControlDashboard(AppSettings(live_sequence_mode="audio-manual"))
        dashboard.show_reading()
        dashboard.show()
        dashboard.set_ready(True)
        dashboard.set_sequence_status(
            LiveSequenceStatus(
                "audio-manual",
                "desynchronized",
                recovery_required=True,
                guidance="Current line does not match the saved position.",
                expected_candidate_count=1,
            )
        )
        self.application.processEvents()
        self.assertTrue(dashboard.sequence_notice.isVisibleTo(dashboard))
        self.assertTrue(dashboard.story_actions.isVisibleTo(dashboard))
        self.assertTrue(dashboard.sequence_resync_button.isVisibleTo(dashboard))
        self.assertTrue(dashboard.sequence_resync_button.isEnabled())
        self.assertTrue(dashboard.sequence_expected_button.isVisibleTo(dashboard))
        requested = []
        dashboard.sequence_expected_requested.connect(lambda: requested.append(True))
        dashboard.sequence_expected_button.click()
        self.assertEqual(requested, [True])
        self.assertTrue(dashboard.sequence_expected_button.isVisibleTo(dashboard))
        dashboard.set_sequence_status(LiveSequenceStatus("audio-manual", "locked"))
        self.assertFalse(dashboard.sequence_notice.isVisibleTo(dashboard))
        self.assertNotIn("needs attention", dashboard.reading_report())
        self.assertTrue(dashboard.story_actions.isVisibleTo(dashboard))
        dashboard.set_sequence_status(LiveSequenceStatus("off", "off"))
        self.assertFalse(dashboard.sequence_expected_button.isVisibleTo(dashboard))
        self.assertFalse(dashboard.story_actions.isVisibleTo(dashboard))
        self.assertFalse(dashboard.sequence_resync_button.isEnabled())
        dashboard.close()
        dashboard.deleteLater()

    def test_close_quits_by_default_instead_of_hiding_silently(self):
        dashboard = ControlDashboard(AppSettings(keep_running_on_close=False))
        quit_requests = []
        dashboard.quit_requested.connect(lambda: quit_requests.append(True))
        dashboard.show()

        dashboard.close()

        self.assertEqual(quit_requests, [True])
        self.assertFalse(dashboard.isVisible())
        dashboard.deleteLater()

    def test_background_mode_is_explicit(self):
        dashboard = ControlDashboard(AppSettings(keep_running_on_close=True))
        background_events = []
        dashboard.hidden_to_background.connect(lambda: background_events.append(True))
        dashboard.show()

        dashboard.close()

        self.assertEqual(background_events, [True])
        self.assertFalse(dashboard.isVisible())
        dashboard.keep_running_on_close = False
        dashboard.close()
        dashboard.deleteLater()

    def test_compact_shows_only_actual_spoken_line_and_retains_it_until_reset(self):
        controller = CompactController(platform="darwin")
        controller.set_ready(True)
        self.assertTrue(controller.speaker.isHidden())
        self.assertTrue(controller.dialogue.isHidden())
        self.assertTrue(controller.last_line.isHidden())
        controller.set_runtime_controls(
            RuntimeControlState(
                ready=True,
                live=True,
                speaking=True,
                speaking_character='<Selone> & "child"',
                speaking_text="A <literal> line.\nNext line.",
            )
        )
        self.assertEqual(controller.speaker.toPlainText(), '<Selone> & "child"')
        self.assertEqual(
            controller.dialogue.toPlainText(), "A <literal> line.\nNext line."
        )
        self.assertTrue(controller.last_line.isHidden())
        controller.set_runtime_controls(
            RuntimeControlState(ready=True, paused=True, speaking=True)
        )
        self.assertEqual(controller.mode.text(), "Paused")
        self.assertTrue(controller.last_line.isHidden())
        controller.set_runtime_controls(RuntimeControlState(ready=True, paused=True))
        self.assertFalse(controller.last_line.isHidden())
        controller.set_runtime_controls(RuntimeControlState(ready=True, live=True))
        self.assertFalse(controller.last_line.isHidden())
        self.assertEqual(controller.last_line.text(), "Last line")
        self.assertEqual(
            controller.dialogue.toPlainText(), "A <literal> line.\nNext line."
        )
        self.assertTrue(controller.dialogue.property("previousLine"))
        controller.reset_session()
        self.assertTrue(controller.dialogue.isHidden())
        self.assertEqual(controller.dialogue.toPlainText(), "")
        controller.close()
        controller.deleteLater()

    def test_compact_header_actions_stay_in_place_and_open_reading(self):
        controller = CompactController(platform="darwin")
        controller.show()
        positions = None
        requests = []
        controller.full_requested.connect(lambda: requests.append("full"))
        for state in (
            RuntimeControlState(ready=True),
            RuntimeControlState(ready=True, live=True),
            RuntimeControlState(ready=True, speaking=True, speaking_text="A line"),
            RuntimeControlState(ready=True, paused=True),
            RuntimeControlState(ready=True, transition="starting"),
            RuntimeControlState(ready=True, transition="stopping"),
        ):
            controller.set_runtime_controls(state)
            self.application.processEvents()
            for button in (
                controller.live_button,
                controller.pause_button,
                controller.full_button,
            ):
                self.assertEqual(button.text(), "")
                self.assertEqual(button.size(), controller.full_button.size())
                self.assertTrue(button.accessibleName())
                self.assertTrue(button.toolTip())
            self.assertFalse(controller.live_button.isDefault())
            current = [
                button.mapTo(controller, QPoint())
                for button in (
                    controller.live_button,
                    controller.pause_button,
                    controller.full_button,
                )
            ]
            if positions is not None:
                self.assertEqual(current, positions)
            positions = current
        self.assertEqual(controller.full_button.text(), "")
        self.assertEqual(controller.full_button.accessibleName(), "Open Reading")
        self.assertEqual(controller.full_button.toolTip(), "Open Reading")
        self.assertTrue(controller.pause_button.isVisibleTo(controller))
        controller.full_button.click()
        self.assertEqual(requests, ["full"])
        self.assertTrue(
            controller.testAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)
        )
        self.assertTrue(
            controller.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        )
        controller.close()
        controller.deleteLater()

    def test_compact_keeps_window_and_line_anchored_through_playback(self):
        controller = CompactController()
        self.addCleanup(controller.deleteLater)
        self.addCleanup(controller.close)
        controller.set_ready(True)
        controller.move(80, 60)
        controller.resize(controller.minimumWidth() + 40, controller.height())
        controller.show()
        self.application.processEvents()
        initial = controller.geometry()
        live = RuntimeControlState(ready=True, live=True)
        speech = replace(
            live, speaking=True, speaking_character="Marcus", speaking_text="Wait!"
        )
        positions = None
        for state in (
            RuntimeControlState(loading_voice=True),
            live,
            speech,
            replace(speech, paused=True),
            live,
            replace(live, waiting_for_game=True),
            replace(speech, speaking_text="A much longer line. " * 40),
            replace(speech, output_available=False, output_interrupted=True),
            replace(live, indexed_current=True),
            RuntimeControlState(ready=True),
        ):
            controller.set_runtime_controls(state)
            self.application.processEvents()
            self.assertEqual(controller.geometry(), initial, controller.mode.text())
            if controller.dialogue.isVisible():
                current = [
                    widget.mapTo(controller, QPoint())
                    for widget in (
                        controller.speaker_portrait,
                        controller.speaker,
                        controller.dialogue,
                    )
                ]
                if positions is not None:
                    self.assertEqual(current, positions)
                positions = current
        controller.set_warning("Reading interrupted. " * 20)
        controller.set_sequence_status(
            LiveSequenceStatus("audio-manual", "locked", expected_candidate_count=1)
        )
        self.application.processEvents()
        self.assertEqual(controller.geometry(), initial)
        controller.reset_session()
        self.application.processEvents()
        self.assertEqual(controller.geometry(), initial)
        self.assertTrue(controller.placeholder.isVisible())
        self.assertEqual(controller.speaker.accessibleDescription(), "")

    def test_compact_runtime_states_show_one_actionable_notice(self):
        controller = CompactController(platform="win32")
        cases = (
            (RuntimeControlState(ready=True), "Ready", ""),
            (RuntimeControlState(can_initialize=True), "Ready", ""),
            (RuntimeControlState(ready=True, live=True), "Waiting for next line", ""),
            (
                RuntimeControlState(
                    ready=True, live=True, speaking=True, waiting_for_game=True
                ),
                "Speaking",
                "",
            ),
            (RuntimeControlState(loading_voice=True), "Loading voice", ""),
            (
                RuntimeControlState(finding_current_line=True),
                "Finding current line",
                "Keep the line visible",
            ),
            (RuntimeControlState(transition="starting"), "Starting", ""),
            (RuntimeControlState(transition="stopping"), "Stopping", ""),
            (
                RuntimeControlState(ready=True, output_available=False),
                "No audio output",
                "Connect an audio output",
            ),
            (
                RuntimeControlState(ready=True, output_interrupted=True),
                "Paused",
                "Resume restarts",
            ),
            (
                RuntimeControlState(ready=True, live=True, waiting_for_game=True),
                "Return to the game",
                "",
            ),
            (
                RuntimeControlState(finding_current_line=True, waiting_for_game=True),
                "Return to the game",
                "",
            ),
            (
                RuntimeControlState(
                    window_hint="Open Reading and choose the game window."
                ),
                "No game window",
                "choose the game window",
            ),
        )
        for state, mode, notice in cases:
            with self.subTest(mode=mode):
                controller.set_runtime_controls(state)
                self.assertEqual(controller.mode.text(), mode)
                self.assertIn(notice, controller.action_reason.toPlainText())
                self.assertEqual(controller.action_reason.isHidden(), not bool(notice))
        controller.deleteLater()

    def test_compact_read_once_tracks_manual_indexed_capability(self):
        controller = CompactController(platform="win32")
        controller.set_runtime_controls(RuntimeControlState(ready=True, live=True))
        self.assertTrue(controller.read_button.isHidden())
        controller.set_runtime_controls(
            RuntimeControlState(ready=True, live=True, indexed_current=True)
        )
        self.assertFalse(controller.read_button.isHidden())
        self.assertTrue(controller.read_button.isEnabled())
        self.assertEqual(controller.read_button.text(), "Indexed line")
        requested = []
        controller.read_requested.connect(lambda: requested.append("read"))
        controller.read_button.click()
        self.assertEqual(requested, ["read"])
        controller.deleteLater()

    def test_sequence_recovery_guidance_survives_available_candidates_on_both_surfaces(
        self,
    ):
        dashboard = ControlDashboard(AppSettings(live_sequence_mode="audio-manual"))
        compact = CompactController(platform="win32")
        for surface in (dashboard, compact):
            surface.set_ready(True)
            self.addCleanup(surface.deleteLater)
        for reason, indexed, guidance in (
            ("playback-failed", None, "Replay the visible line."),
            (
                "candidate-miss",
                "outside",
                "Read the indexed line and continue manually.",
            ),
        ):
            with self.subTest(reason=reason):
                status = LiveSequenceStatus(
                    "audio-manual",
                    "locked",
                    reason=reason,
                    recovery_required=True,
                    guidance=guidance,
                    indexed_current_event_id=indexed,
                    expected_candidate_count=1,
                )
                for surface in (dashboard, compact):
                    surface.set_sequence_status(status)
                    self.assertFalse(surface.sequence_expected_button.isHidden())
                self.assertEqual(dashboard.sequence_notice.text(), guidance)
                self.assertEqual(compact.action_reason.toPlainText(), guidance)
        for surface in (dashboard, compact):
            surface.set_sequence_status(
                LiveSequenceStatus(
                    "audio-manual", "unavailable", expected_candidate_count=1
                )
            )
            self.assertTrue(surface.sequence_expected_button.isHidden())
        self.assertTrue(dashboard.sequence_notice.isHidden())
        self.assertTrue(compact.action_reason.isHidden())

    def test_compact_sequence_candidate_and_recovery_actions_are_contextual(self):
        controller = CompactController(platform="win32")
        controller.set_ready(True)
        controller.set_sequence_status(
            LiveSequenceStatus("audio-manual", "locked", expected_candidate_count=1)
        )
        self.assertFalse(controller.sequence_expected_button.isHidden())
        self.assertTrue(controller.action_reason.isHidden())
        self.assertEqual(controller.sequence_expected_button.text(), "Use next line")
        requests = []
        controller.sequence_expected_requested.connect(lambda: requests.append(True))
        controller.sequence_expected_button.click()
        self.assertEqual(requests, [True])
        controller.set_sequence_status(
            LiveSequenceStatus(
                "audio-manual",
                "desynchronized",
                recovery_required=True,
                expected_candidate_count=2,
            )
        )
        self.assertEqual(controller.sequence_expected_button.text(), "Choose line...")
        self.assertEqual(
            controller.action_reason.toPlainText(), "Choose the line on screen."
        )
        controller.set_runtime_controls(
            RuntimeControlState(ready=True, transition="stopping")
        )
        self.assertFalse(controller.sequence_expected_button.isEnabled())
        self.assertIn("Choose the line", controller.action_reason.toPlainText())
        controller.set_ready(True)
        controller.set_sequence_status(
            LiveSequenceStatus("audio-manual", "desynchronized", recovery_required=True)
        )
        self.assertTrue(controller.sequence_expected_button.isHidden())
        self.assertEqual(
            controller.action_reason.toPlainText(),
            "Open Reading to find the current line.",
        )
        controller.set_sequence_status(LiveSequenceStatus("off", "off"))
        self.assertTrue(controller.action_reason.isHidden())
        controller.deleteLater()

    def test_compact_warning_stays_literal_deduplicates_and_clears(self):
        controller = CompactController(platform="win32")
        controller.set_ready(True)
        warning = '<Voice> failed & "retry"\nOpen Reading.'
        controller.set_warning(warning)
        self.assertEqual(controller.action_reason.toPlainText(), warning)
        self.assertTrue(controller.action_reason.isReadOnly())
        controller.set_runtime_controls(RuntimeControlState(unavailable_reason=warning))
        self.assertEqual(controller.action_reason.toPlainText(), warning)
        controller.set_runtime_controls(RuntimeControlState(ready=True, live=True))
        self.assertEqual(controller.action_reason.toPlainText(), warning)
        controller.clear_warning("Other warning")
        self.assertEqual(controller.action_reason.toPlainText(), warning)
        controller.clear_warning(warning)
        self.assertTrue(controller.action_reason.isHidden())
        controller.set_runtime_controls(
            RuntimeControlState(
                ready=True,
                reading_notice="Automatic continuation paused. Advance in the game.",
            )
        )
        self.assertIn("Advance in the game", controller.action_reason.toPlainText())
        controller.set_runtime_controls(RuntimeControlState(ready=True))
        self.assertTrue(controller.action_reason.isHidden())
        controller.set_warning(warning)
        controller.reset_session()
        self.assertTrue(controller.action_reason.isHidden())
        controller.deleteLater()

    def test_compact_long_fields_stay_bounded_and_keyboard_copy_preserves_text(self):
        base_font = QApplication.font()
        for scale in (1.0, 2.0):
            with self.subTest(scale=scale):
                controller = CompactController(platform="win32")
                font = QFont(base_font)
                font.setPointSizeF(
                    (font.pointSizeF() if font.pointSizeF() > 0 else 12) * scale
                )
                controller.setFont(font)
                controller.set_runtime_controls(
                    RuntimeControlState(
                        ready=True,
                        speaking=True,
                        speaking_character="Selone",
                        speaking_text="A line",
                    )
                )
                controller.set_warning("Playback failed")
                controller.show()
                controller.activateWindow()
                self.application.processEvents()
                short_size = controller.size()
                message = "\n".join(
                    f"<Failure> & detail {index}" for index in range(80)
                )
                speaker = "Long speaker name " * 100
                dialogue = "A dialogue line " * 500
                controller.set_runtime_controls(
                    RuntimeControlState(
                        ready=True,
                        speaking=True,
                        speaking_character=speaker,
                        speaking_text=dialogue,
                    )
                )
                controller.set_warning(message)
                self.application.processEvents()
                self.assertEqual(controller.speaker.accessibleDescription(), speaker)
                self.assertFalse(controller.speaker.verticalScrollBar().isVisible())
                self.assertEqual(controller.speaker.property("visible_lines"), 2)
                self.assertEqual(controller.width(), short_size.width())
                self.assertLessEqual(
                    controller.height(),
                    short_size.height()
                    + controller.dialogue.fontMetrics().lineSpacing() * 4,
                )
                for field, value in (
                    (controller.action_reason, message),
                    (controller.speaker, speaker),
                    (controller.dialogue, dialogue),
                ):
                    field.setFocus()
                    self.application.processEvents()
                    self.assertTrue(field.hasFocus())
                    self.assertIs(controller.message_focus_frame.widget(), field)
                    self.assertTrue(controller.message_focus_frame.isVisible())
                    QTest.keyClick(field, Qt.Key.Key_PageDown)
                    self.assertGreater(field.verticalScrollBar().maximum(), 0)
                    QTest.keySequence(
                        field, QKeySequence(QKeySequence.StandardKey.SelectAll)
                    )
                    QTest.keySequence(
                        field, QKeySequence(QKeySequence.StandardKey.Copy)
                    )
                    self.assertEqual(self.application.clipboard().text(), value)
                    QTest.keyClick(field, Qt.Key.Key_X)
                    self.assertEqual(field.toPlainText(), value)
                reached = {controller.focusWidget()}
                for _ in range(8):
                    QTest.keyClick(controller.focusWidget(), Qt.Key.Key_Tab)
                    reached.add(controller.focusWidget())
                self.assertTrue(
                    {
                        controller.live_button,
                        controller.pause_button,
                        controller.full_button,
                        controller.speaker,
                        controller.dialogue,
                        controller.action_reason,
                    }.issubset(reached)
                )
                controller.full_button.setFocus()
                self.application.processEvents()
                self.assertFalse(controller.message_focus_frame.isVisible())
                controller.close()
                controller.deleteLater()

    def test_compact_visible_font_change_keeps_bounded_fields_and_header_reachable(
        self,
    ):
        controller = CompactController(platform="win32")
        controller.set_runtime_controls(
            RuntimeControlState(
                ready=True,
                speaking=True,
                speaking_character="Long speaker " * 50,
                speaking_text="Long spoken dialogue " * 500,
            )
        )
        controller.set_warning("Failure details " * 500)
        controller.show()
        self.application.processEvents()
        font = QFont(controller.font())
        font.setPointSizeF((font.pointSizeF() if font.pointSizeF() > 0 else 12) * 2)
        controller.setFont(font)
        for _ in range(2):
            self.application.processEvents()
        for field in (
            controller.speaker,
            controller.dialogue,
            controller.action_reason,
        ):
            self.assertLessEqual(
                field.height(),
                field.fontMetrics().lineSpacing() * field.property("visible_lines")
                + 12,
            )
            self.assertGreater(field.verticalScrollBar().maximum(), 0)
        for button in (
            controller.live_button,
            controller.pause_button,
            controller.full_button,
        ):
            self.assertTrue(
                controller.rect().contains(
                    button.mapTo(controller, button.rect().bottomRight())
                )
            )
        self.assertGreater(
            controller.dialogue.geometry().top(), controller.speaker.geometry().bottom()
        )
        controller.close()
        controller.deleteLater()

    def test_reading_and_compact_transport_actions_work_with_tab_and_space(self):
        dashboard = ControlDashboard(AppSettings())
        dashboard.show_reading()
        compact = CompactController(platform="win32")
        for controls in (dashboard, compact):
            self.addCleanup(controls.deleteLater)
            self.addCleanup(controls.close)
            with self.subTest(controls=type(controls).__name__):
                requested = []
                controls.pause_requested.connect(lambda: requested.append("pause"))
                controls.live_requested.connect(lambda: requested.append("stop"))
                controls.set_runtime_controls(RuntimeControlState(ready=True))
                controls.show()
                controls.activateWindow()
                self.application.processEvents()
                controls.live_button.setFocus()
                self.assertTrue(controls.live_button.hasFocus())
                QTest.keyClick(controls.live_button, Qt.Key.Key_Tab)
                self.assertIs(
                    self.application.focusWidget(),
                    controls.read_button
                    if controls is dashboard
                    else controls.full_button,
                )

                controls.set_runtime_controls(
                    RuntimeControlState(ready=True, live=True, speaking=True)
                )
                self.application.processEvents()
                self.assertFalse(controls.read_button.isVisibleTo(controls))
                controls.live_button.setFocus()
                QTest.keyClick(controls.live_button, Qt.Key.Key_Tab)
                self.assertTrue(controls.pause_button.hasFocus())
                QTest.keyClick(controls.pause_button, Qt.Key.Key_Space)
                self.assertEqual(requested, ["pause"])

                controls.set_runtime_controls(
                    RuntimeControlState(ready=True, live=True, paused=True)
                )
                self.application.processEvents()
                self.assertTrue(controls.pause_button.hasFocus())
                QTest.keyClick(controls.pause_button, Qt.Key.Key_Space)
                self.assertEqual(requested, ["pause", "pause"])
                QTest.keyClick(
                    controls.pause_button,
                    Qt.Key.Key_Tab,
                    Qt.KeyboardModifier.ShiftModifier,
                )
                self.assertTrue(controls.live_button.hasFocus())
                QTest.keyClick(controls.live_button, Qt.Key.Key_Space)
                self.assertEqual(requested, ["pause", "pause", "stop"])
                controls.close()

    def test_windows_compact_transport_clicks_do_not_activate_the_panel(self):
        compact = CompactController(platform="win32")
        self.addCleanup(compact.deleteLater)
        self.addCleanup(compact.close)
        compact.set_runtime_controls(RuntimeControlState(ready=True, live=True))
        compact.show()
        self.application.processEvents()
        message = MSG()
        message.message = 0x0021  # WM_MOUSEACTIVATE
        event_type = QByteArray(b"windows_generic_MSG")
        for control in (compact.live_button, compact.pause_button, compact.full_button):
            with (
                self.subTest(control=control.accessibleName()),
                patch("vntts.dashboard_ui.QCursor") as cursor,
            ):
                cursor.pos.return_value = control.mapToGlobal(control.rect().center())
                handled, result = compact.nativeEvent(
                    event_type, VoidPtr(addressof(message))
                )
                if control is compact.full_button:
                    self.assertFalse(handled)
                else:
                    self.assertEqual((handled, result), (True, 3))  # MA_NOACTIVATE
                    self.assertEqual(control.focusPolicy(), Qt.FocusPolicy.TabFocus)

    def test_runtime_capability_state_matches_dashboard_and_compact_controls(self):
        dashboard = ControlDashboard(AppSettings())
        compact = CompactController(platform="win32")
        cases = (
            (
                "configured cold start",
                RuntimeControlState(can_initialize=True),
                (False, True, False),
            ),
            (
                "cold start while stopping",
                RuntimeControlState(can_initialize=True, transition="stopping"),
                (False, False, False),
            ),
            (
                "identifying current chapter",
                RuntimeControlState(ready=True, starting=True),
                (False, True, False),
            ),
            (
                "loading with active speech",
                RuntimeControlState(ready=False, speaking=True),
                (False, True, True),
            ),
            (
                "idle",
                RuntimeControlState(ready=True),
                (True, True, False),
            ),
            (
                "idle without output",
                RuntimeControlState(ready=True, output_available=False),
                (True, False, False),
            ),
            (
                "cold without output",
                RuntimeControlState(can_initialize=True, output_available=False),
                (False, False, False),
            ),
            (
                "active without output",
                RuntimeControlState(ready=True, live=True, output_available=False),
                (False, True, True),
            ),
            (
                "cancel without output",
                RuntimeControlState(
                    ready=True,
                    transition="starting",
                    output_available=False,
                ),
                (False, True, False),
            ),
            (
                "live",
                RuntimeControlState(ready=True, live=True),
                (False, True, True),
            ),
            (
                "speaking",
                RuntimeControlState(ready=True, speaking=True),
                (False, True, True),
            ),
            (
                "paused",
                RuntimeControlState(ready=True, paused=True),
                (False, True, True),
            ),
            (
                "unplugged while manually paused",
                RuntimeControlState(ready=True, paused=True, output_available=False),
                (False, True, False),
            ),
            (
                "paused while unavailable",
                RuntimeControlState(ready=False, paused=True),
                (False, True, True),
            ),
            (
                "starting while paused",
                RuntimeControlState(ready=False, paused=True, transition="starting"),
                (False, True, False),
            ),
            (
                "stopping while paused",
                RuntimeControlState(ready=False, paused=True, transition="stopping"),
                (False, False, False),
            ),
            (
                "queued",
                RuntimeControlState(ready=True, queued=True),
                (False, True, True),
            ),
        )
        for name, state, expected in cases:
            with self.subTest(state=name):
                dashboard.set_runtime_controls(state)
                compact.set_runtime_controls(state)
                dashboard_state = tuple(
                    button.isEnabled()
                    for button in (
                        dashboard.read_button,
                        dashboard.live_button,
                        dashboard.pause_button,
                    )
                )
                compact_state = tuple(
                    button.isEnabled()
                    for button in (
                        compact.read_button,
                        compact.live_button,
                        compact.pause_button,
                    )
                )
                self.assertEqual(dashboard_state, expected)
                self.assertEqual(compact_state, expected)
                self.assertEqual(
                    dashboard.live_button.text(),
                    "Cancel"
                    if state.transition == "starting"
                    else "Stopping..."
                    if state.transition == "stopping"
                    else "Stop reading"
                    if state.active
                    else "Start reading",
                )
                self.assertEqual(compact.live_button.text(), "")
                self.assertEqual(
                    dashboard.live_button.accessibleName(),
                    compact.live_button.accessibleName(),
                )
                self.assertEqual(
                    dashboard.pause_button.text(),
                    "Resume" if state.paused or state.output_interrupted else "Pause",
                )
                self.assertEqual(compact.pause_button.text(), "")
                for button in (dashboard.pause_button, compact.pause_button):
                    self.assertEqual(button.accessibleName(), state.pause_label)
                    self.assertTrue(button.accessibleDescription())
                    self.assertTrue(button.toolTip())
        dashboard.deleteLater()
        compact.deleteLater()

    def test_dashboard_and_compact_controls_fit_scaled_fonts(self):
        base_font = QApplication.font()
        base_size = base_font.pointSizeF()
        if base_size <= 0:
            base_size = 12.0
        for scale in (1.0, 1.5, 2.0):
            with self.subTest(scale=scale):
                font = QFont(base_font)
                font.setPointSizeF(base_size * scale)
                dashboard = ControlDashboard(AppSettings())
                dashboard.show_reading()
                dashboard.setFont(font)
                dashboard.resize(620, 340)
                dashboard.set_ready(
                    False, reason="Screen capture permission is missing."
                )
                dashboard.show()
                compact = CompactController(platform="win32")
                compact.setFont(font)
                compact.show()
                self.application.processEvents()

                self.assertTrue(dashboard.action_reason.isVisibleTo(dashboard))
                self.assertGreaterEqual(
                    dashboard.content_scroll.verticalScrollBar().maximum(), 0
                )
                self.assertTrue(compact.action_reason.isVisibleTo(compact))
                width = compact.width()
                for state in (
                    RuntimeControlState(ready=True, indexed_current=True, live=True),
                    RuntimeControlState(
                        ready=True, indexed_current=True, finding_current_line=True
                    ),
                    RuntimeControlState(
                        ready=True, indexed_current=True, window_hint="Choose game"
                    ),
                ):
                    compact.set_runtime_controls(state)
                    self.application.processEvents()
                    self.assertEqual(compact.width(), width)
                    self.assertGreaterEqual(
                        compact.mode.width(), compact.mode.sizeHint().width()
                    )
                    self.assertGreaterEqual(
                        compact.read_button.width(),
                        compact.read_button.sizeHint().width(),
                    )
                    self.assertLess(
                        compact.mode.geometry().right(),
                        compact.read_button.geometry().left(),
                    )
                    self.assertLess(
                        compact.read_button.geometry().right(),
                        compact.live_button.geometry().left(),
                    )
                self.assertLessEqual(
                    compact.full_button.geometry().right(),
                    compact.contentsRect().right(),
                )
                self.assertTrue(compact.pause_button.isVisibleTo(compact))
                self.assertLess(
                    compact.live_button.geometry().right(),
                    compact.pause_button.geometry().left(),
                )
                self.assertLess(
                    compact.pause_button.geometry().right(),
                    compact.full_button.geometry().left(),
                )
                self.assertIs(
                    compact.live_button.nextInFocusChain(), compact.pause_button
                )

                dashboard.close()
                dashboard.deleteLater()
                compact.close()
                compact.deleteLater()

    def test_other_platforms_do_not_enable_macos_compact_window_behavior(self):
        controller = CompactController(platform="win32")

        self.assertFalse(
            controller.testAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)
        )
        controller.deleteLater()

    def test_reading_control_tooltips_preserve_current_capability_reasons(self):
        dashboard = ControlDashboard(AppSettings())
        compact = CompactController(platform="win32")
        for controls in (dashboard, compact):
            with self.subTest(controls=type(controls).__name__):
                controls.set_runtime_controls(
                    RuntimeControlState(ready=True, live=True)
                )
                self.assertIn("Stop reading and speech", controls.read_button.toolTip())
                controls.set_runtime_controls(
                    RuntimeControlState(
                        ready=True, starting=True, transition="starting"
                    )
                )
                self.assertIn("Cancel", controls.live_button.toolTip())
                self.assertIn("Cancel start", controls.read_button.toolTip())
                controls.set_runtime_controls(
                    RuntimeControlState(ready=True, transition="stopping")
                )
                self.assertIn("stop", controls.live_button.toolTip())
                self.assertIn("stopping", controls.read_button.toolTip())
                self.assertFalse(controls.live_button.isEnabled())
                controls.set_runtime_controls(
                    RuntimeControlState(
                        unavailable_reason="Choose the saved game window"
                    )
                )
                self.assertEqual(
                    controls.live_button.toolTip(), "Choose the saved game window"
                )
                if controls is dashboard:
                    self.assertTrue(dashboard.prepare_reading_button.isDefault())
                    self.assertFalse(dashboard.live_button.isDefault())
                controls.set_runtime_controls(RuntimeControlState(ready=True))
                self.assertEqual(controls.live_button.toolTip(), "Start reading")
                self.assertEqual(
                    controls.read_button.toolTip(),
                    "Read the current line on screen once.",
                )
                self.assertTrue(controls.live_button.isEnabled())
                self.assertTrue(controls.read_button.isEnabled())
        dashboard.deleteLater()
        compact.deleteLater()

    def test_short_window_scrolls_dialogue_instead_of_clipping_controls(self):
        dashboard = ControlDashboard(
            AppSettings(
                capture_mode="window",
                game_window_title="A game with a long window title",
            )
        )
        dashboard.show_reading()
        dashboard.set_dialogue("Speaker", "A long dialogue. " * 80)
        dashboard.setMinimumHeight(200)
        dashboard.resize(720, 200)
        dashboard.show()
        self.application.processEvents()
        self.assertGreater(dashboard.content_scroll.verticalScrollBar().maximum(), 0)
        self.assertIn("OCR: eng", dashboard.reading_report())
        dashboard.close()
        dashboard.deleteLater()


if __name__ == "__main__":
    unittest.main()
