import os
import unittest
from dataclasses import replace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QDir, QFile, QObject, QPoint, Qt, Signal
from PySide6.QtGui import QFont, QPalette, QTextCursor
from PySide6.QtWidgets import QApplication

from tests.qt_task_fixtures import flush_deferred_deletes
from vntts.dashboard_ui import CompactController, ControlDashboard
from vntts.history import DialogueHistory
from vntts.reading.status import RuntimeControlState
from vntts.settings import AppSettings
from vntts.theme import apply_north_theme, install_north_theme, set_north_theme_mode


class NorthThemeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(flush_deferred_deletes)
        propagation = Qt.ApplicationAttribute.AA_UseStyleSheetPropagationInWidgetStyles
        self.addCleanup(
            self.app.setAttribute, propagation, self.app.testAttribute(propagation)
        )
        self.addCleanup(self.app.setStyleSheet, self.app.styleSheet())
        self.addCleanup(self.app.setPalette, self.app.palette())
        self.addCleanup(QDir.setSearchPaths, "north", QDir.searchPaths("north"))
        apply_north_theme(self.app, Qt.ColorScheme.Dark)
        self.reader = ControlDashboard(AppSettings(capture_mode="window"))
        self.addCleanup(self.reader.deleteLater)
        self.addCleanup(self.reader.hide)
        self.reader.show_reading()

    def test_queued_system_change_respects_manual_choice_and_return_to_system(self):
        class PlatformHints(QObject):
            colorSchemeChanged = Signal(Qt.ColorScheme)
            scheme = Qt.ColorScheme.Dark

            def colorScheme(self):
                return self.scheme

            def setColorScheme(self, value):
                # Simulate platforms where native overrides are unsupported.
                self.requested = value

        hints = PlatformHints()
        app = self.app
        self.addCleanup(
            app.setProperty, "northThemeMode", app.property("northThemeMode")
        )
        with (
            patch.object(app, "styleHints", return_value=hints),
            patch.object(app, "setStyle"),
        ):
            install_north_theme(app)
            self.reader.show()
            hints.scheme = Qt.ColorScheme.Light
            hints.colorSchemeChanged.emit(hints.scheme)
            set_north_theme_mode(app, "dark")
            app.processEvents()
            self.assertLess(self.reader.palette().window().color().lightness(), 128)
            self.assertEqual(hints.requested, Qt.ColorScheme.Dark)
            set_north_theme_mode(app, "system")
            app.processEvents()
            self.assertEqual(hints.requested, Qt.ColorScheme.Unknown)
            self.assertGreater(self.reader.palette().window().color().lightness(), 128)
            hints.scheme = Qt.ColorScheme.Dark
            hints.colorSchemeChanged.emit(hints.scheme)
            app.processEvents()  # Apply the queued scheme change.
            self.assertLess(app.palette().window().color().lightness(), 128)
            app.processEvents()  # Deliver the new palette to visible widgets.
            self.assertLess(self.reader.palette().window().color().lightness(), 128)

    def test_child_controls_inherit_scaled_fonts_without_bold_body_text(self):
        self.reader.show()
        self.app.processEvents()
        original_weight = self.reader.font().weight()
        font = self.reader.font()
        font.setPointSize(20)
        self.reader.setFont(font)
        for scheme in (Qt.ColorScheme.Dark, Qt.ColorScheme.Light):
            with self.subTest(scheme=scheme):
                apply_north_theme(self.app, scheme)
                self.app.processEvents()
                self.assertEqual(self.reader.settings_button.font().pointSize(), 20)
                self.assertEqual(self.reader.voice.font().pointSize(), 20)
                self.assertEqual(self.reader.dialogue.font().weight(), original_weight)

    def test_compact_wrapped_dialogue_scrolls_only_when_it_overflows(self):
        compact = CompactController(platform="win32")
        self.addCleanup(compact.deleteLater)
        self.addCleanup(compact.hide)
        compact.setFont(QFont("Arial", 18))
        compact.resize(compact.minimumWidth(), compact.height())
        state = RuntimeControlState(
            ready=True,
            live=True,
            speaking=True,
            speaking_character="Vertin",
            speaking_text=(
                "Well, I know very little about theatre, but the story you were "
                "just acting out was definitely intriguing."
            ),
        )
        compact.set_runtime_controls(state)
        compact.show()
        self.app.processEvents()

        dialogue = compact.dialogue
        self.assertEqual(dialogue.verticalScrollBar().maximum(), 0)
        self.assertFalse(dialogue.horizontalScrollBar().isVisible())
        height = dialogue.viewport().height()
        long_text = f"{state.speaking_text}\n{'W' * 100}\nLast line."
        compact.set_runtime_controls(replace(state, speaking_text=long_text))
        self.app.processEvents()
        self.assertGreater(dialogue.verticalScrollBar().maximum(), 0)
        self.assertFalse(dialogue.horizontalScrollBar().isVisible())
        self.assertEqual(dialogue.viewport().height(), height)
        dialogue.moveCursor(QTextCursor.MoveOperation.End)
        self.assertTrue(dialogue.viewport().rect().contains(dialogue.cursorRect()))
        self.assertEqual(dialogue.toPlainText(), long_text)

        compact.set_runtime_controls(state)
        self.app.processEvents()
        self.assertEqual(dialogue.verticalScrollBar().maximum(), 0)

    def test_open_windows_follow_the_palette_without_resetting_reading(self):
        compact = CompactController()
        self.addCleanup(compact.deleteLater)
        self.addCleanup(compact.hide)
        state = RuntimeControlState(
            ready=True,
            live=True,
            speaking=True,
            speaking_character="Marcus",
            speaking_text="The last train leaves at dawn.",
        )
        history = DialogueHistory()
        history.add("Narrator", "She checked the clock.")
        self.reader.set_recent_dialogue(history.snapshot())
        self.reader.set_dialogue(state.speaking_character, state.speaking_text)
        for window in (self.reader, compact):
            window.set_runtime_controls(state)
            window.show()
        self.app.processEvents()
        self.reader.recent_toggle.click()
        for scheme in (Qt.ColorScheme.Light, Qt.ColorScheme.Dark):
            with self.subTest(scheme=scheme):
                apply_north_theme(self.app, scheme)
                self.app.processEvents()
                light = scheme == Qt.ColorScheme.Light
                palette = self.reader.palette()
                self.assertEqual(palette.window().color().lightness() > 128, light)
                self.assertEqual(palette.text().color().lightness() < 128, light)
                self.assertEqual(
                    self.reader.live_button.palette().buttonText().color().lightness()
                    > 128,
                    light,
                )
                self.assertEqual(
                    compact.dialogue.palette().color(QPalette.ColorRole.Text),
                    compact.palette().color(QPalette.ColorRole.Text),
                )
                compact.set_runtime_controls(RuntimeControlState(ready=True))
                self.assertEqual(
                    compact.dialogue.palette().text().color(),
                    compact.palette().color(
                        QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText
                    ),
                )
                compact.set_runtime_controls(state)
                self.assertEqual(
                    compact.dialogue.palette().text().color(), palette.text().color()
                )
                self.assertTrue(self.reader.speaking_icon.isVisible())
                self.assertFalse(self.reader.speaking_icon.pixmap().isNull())
                self.assertTrue(self.reader.recent_dialogue.isHidden())
                self.assertEqual(
                    self.reader.dialogue.toPlainText(), state.speaking_text
                )
        self.reader.set_runtime_controls(RuntimeControlState(ready=True, paused=True))
        self.assertTrue(self.reader.speaking_icon.isHidden())
        self.reader.recent_toggle.click()
        self.assertIn(
            "She checked the clock.", self.reader.recent_dialogue.toPlainText()
        )

    def test_short_reading_window_has_one_scrollable_text_panel_at_a_time(self):
        state = RuntimeControlState(
            ready=True,
            live=True,
            speaking=True,
            speaking_character="Ada",
            speaking_text="The last train leaves at dawn. " * 50,
            audio_source="New speech",
        )
        self.reader.set_dialogue(state.speaking_character, state.speaking_text)
        self.reader.set_runtime_controls(state)
        history = DialogueHistory()
        history.add("Ada", "The platform is just across the bridge. " * 50)
        self.reader.set_recent_dialogue(history.snapshot())
        self.reader.resize(600, 450)
        self.reader.show()
        for field in (self.reader.dialogue, self.reader.recent_dialogue):
            self.app.processEvents()
            self.assertTrue(field.isVisible())
            self.assertGreater(field.verticalScrollBar().maximum(), 0)
            self.assertEqual(
                self.reader.content_scroll.verticalScrollBar().maximum(), 0
            )
            self.reader.recent_toggle.click()

    def test_navigation_recomputes_tab_widths_across_compact_and_full_layouts(self):
        self.reader.show()
        bar = self.reader.sections.tabBar()
        for width, scheme in (
            (420, Qt.ColorScheme.Dark),
            (860, Qt.ColorScheme.Light),
            (420, Qt.ColorScheme.Light),
            (860, Qt.ColorScheme.Dark),
        ):
            apply_north_theme(self.app, scheme)
            self.reader.resize(width, 560)
            self.app.processEvents()
            for index in range(bar.count()):
                self.assertGreaterEqual(
                    bar.tabRect(index).width(), bar.tabSizeHint(index).width()
                )

    def test_narrow_controls_keep_their_positions_and_have_packaged_indicators(self):
        for icon in ("chevron-down", "chevron-up", "check"):
            self.assertTrue(QFile.exists(f"north:{icon}.svg"))
        self.reader.resize(480, 440)
        self.reader.set_ready(True)
        self.reader.show()
        self.app.processEvents()
        origin = self.reader.game_window.mapTo(self.reader, QPoint())
        self.reader.set_status("Starting reading")
        self.reader.set_runtime_controls(RuntimeControlState(ready=True, live=True))
        self.app.processEvents()
        self.assertEqual(self.reader.width(), 480)
        corner = self.reader.sections.cornerWidget()
        self.assertTrue(self.reader.sections.rect().contains(corner.geometry()))
        for action in (self.reader.settings_button, self.reader.help_button):
            self.assertTrue(corner.rect().contains(action.geometry()))
        self.assertEqual(self.reader.game_window.mapTo(self.reader, QPoint()), origin)
        self.assertTrue(self.reader.copy_status_button.isVisible())
        self.assertTrue(self.reader.pause_button.isVisible())
        self.assertFalse(self.reader.read_button.isVisible())
