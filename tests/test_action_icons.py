import os
import subprocess
import sys
import textwrap
import unittest
from importlib.resources import files
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QEvent, QSize  # noqa: E402
from PySide6.QtGui import QAction, QColor, QIcon, QPalette, QPixmapCache  # noqa: E402
from PySide6.QtSvg import QSvgRenderer  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from tests.qt_task_fixtures import flush_deferred_deletes  # noqa: E402
from vntts.action_icons import _icon_svg, action_icon, set_action_icon  # noqa: E402
from vntts.dashboard_ui import (  # noqa: E402
    CompactController,
    ControlDashboard,
)
from vntts.reading.status import RuntimeControlState  # noqa: E402
from vntts.settings import AppSettings  # noqa: E402


class ActionIconsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(flush_deferred_deletes)

    def test_cold_button_callbacks_render_without_python_svg_bindings(self):
        script = textwrap.dedent("""
            import sys
            from PySide6.QtGui import QColor, QPalette, QPixmapCache
            from PySide6.QtWidgets import QApplication, QPushButton
            from vntts.action_icons import set_action_icon

            app = QApplication([])
            button = QPushButton("Continue")
            button.clicked.connect(lambda: set_action_icon(button, "clock"))
            QPixmapCache.clear()
            button.click()
            assert not button.icon().pixmap(64).isNull()
            original = button.icon().cacheKey()
            palette = button.palette()
            palette.setColor(QPalette.ColorRole.ButtonText, QColor("#2367ab"))
            QPixmapCache.clear()
            button.setPalette(palette)
            assert button.icon().cacheKey() != original
            assert not button.icon().pixmap(64).isNull()
            assert "PySide6.QtSvg" not in sys.modules
        """)
        result = subprocess.run(
            [sys.executable, "-X", "faulthandler", "-c", script],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_reuses_rendered_modes_after_a_palette_change(self):
        QPixmapCache.clear()
        palette = QPalette(self.application.palette())
        role = QPalette.ColorRole.ButtonText
        palette.setColor(QPalette.ColorGroup.Active, role, QColor(53, 95, 162, 213))
        first = action_icon("play", palette)
        with patch("vntts.action_icons._icon_svg", wraps=_icon_svg) as render:
            repeated = action_icon("play", palette)
            render.assert_not_called()
            self.assertEqual(first.pixmap(64).toImage(), repeated.pixmap(64).toImage())
            palette.setColor(QPalette.ColorGroup.Active, role, QColor(53, 95, 162, 82))
            faded = action_icon("play", palette)
            render.assert_called_once()
            self.assertNotEqual(first.pixmap(64).toImage(), faded.pixmap(64).toImage())
            self.assertEqual(
                first.pixmap(64, QIcon.Mode.Disabled).toImage(),
                faded.pixmap(64, QIcon.Mode.Disabled).toImage(),
            )

            QPixmapCache.clear()
            render.reset_mock()
            restored = action_icon("play", palette)
            self.assertTrue(render.called)
            self.assertEqual(restored.pixmap(64).toImage(), faded.pixmap(64).toImage())

    def test_bundled_icons_are_valid_and_render_visible_pixels(self):
        assets = files("vntts").joinpath("icons", "lucide")
        self.assertIn("ISC License", assets.joinpath("LICENSE").read_text())
        icons = [path for path in assets.iterdir() if path.name.endswith(".svg")]
        self.assertTrue(icons)
        for path in icons:
            with self.subTest(icon=path.name):
                self.assertTrue(QSvgRenderer(path.read_bytes()).isValid())
                image = action_icon(path.name.removesuffix(".svg")).pixmap(24).toImage()
                self.assertTrue(
                    any(
                        image.pixelColor(x, y).alpha()
                        for x in range(24)
                        for y in range(24)
                    )
                )

    def test_reapplying_same_icon_preserves_qt_icon(self):
        for control in (QPushButton(), QAction()):
            with self.subTest(control=type(control).__name__):
                set_action_icon(control, "play")
                original = control.icon().cacheKey()
                set_action_icon(control, "play")
                self.assertEqual(control.icon().cacheKey(), original)
                set_action_icon(control, "pause")
                self.assertNotEqual(control.icon().cacheKey(), original)

    def test_existing_icon_follows_light_dark_and_disabled_palette(self):
        original = self.application.palette()
        button = QPushButton("Play")
        set_action_icon(button, "play")
        self.addCleanup(button.deleteLater)
        try:
            for foreground, disabled in (
                ("#172839", "#697887"),
                ("#eef3fa", "#a1a4a8"),
            ):
                palette = QPalette(original)
                palette.setColor(QPalette.ColorRole.ButtonText, QColor(foreground))
                palette.setColor(
                    QPalette.ColorGroup.Disabled,
                    QPalette.ColorRole.ButtonText,
                    QColor(disabled),
                )
                self.application.setPalette(palette)
                self.application.processEvents()
                for mode, expected in (
                    (QIcon.Mode.Normal, foreground),
                    (QIcon.Mode.Disabled, disabled),
                ):
                    with self.subTest(foreground=foreground, mode=mode):
                        image = button.icon().pixmap(QSize(48, 48), mode).toImage()
                        colors = {
                            image.pixelColor(x, y).name()
                            for x in range(48)
                            for y in range(48)
                            if image.pixelColor(x, y).alpha() == 255
                        }
                        self.assertEqual(colors, {expected})
        finally:
            self.application.setPalette(original)
            self.application.processEvents()

    def test_menu_icons_follow_palette_and_latest_action_until_deleted(self):
        original = self.application.palette()
        action = QAction("Read")
        set_action_icon(action, "play")
        try:
            self.assertTrue(action.isIconVisibleInMenu())
            for icon, foreground in (("play", "#172839"), ("square", "#eef3fa")):
                set_action_icon(action, icon)
                palette = QPalette(original)
                palette.setColor(QPalette.ColorRole.ButtonText, QColor(foreground))
                self.application.setPalette(palette)
                self.application.processEvents()
                for mode in (
                    QIcon.Mode.Normal,
                    QIcon.Mode.Disabled,
                    QIcon.Mode.Selected,
                ):
                    self.assertEqual(
                        action.icon().pixmap(QSize(24, 24), mode).toImage(),
                        action_icon(icon).pixmap(QSize(24, 24), mode).toImage(),
                    )
        finally:
            action.deleteLater()
            QCoreApplication.sendPostedEvents(action, QEvent.Type.DeferredDelete)
            self.application.setPalette(original)
            self.application.processEvents()

    def test_icons_can_be_copied_and_modified_independently(self):
        original = action_icon("play")
        before = original.pixmap(24).toImage()
        copied = QIcon(original)
        copied.addPixmap(action_icon("square").pixmap(24))
        self.assertEqual(original.pixmap(24).toImage(), before)
        self.assertNotEqual(copied.pixmap(24).toImage(), before)

    def test_native_palette_alpha_is_preserved_for_disabled_icons(self):
        original = self.application.palette()
        palette = QPalette(original)
        palette.setColor(QPalette.ColorRole.ButtonText, QColor(255, 255, 255, 216))
        palette.setColor(
            QPalette.ColorGroup.Disabled,
            QPalette.ColorRole.ButtonText,
            QColor(255, 255, 255, 63),
        )
        try:
            self.application.setPalette(palette)
            icon = action_icon("square")
            for mode, expected_alpha in (
                (QIcon.Mode.Normal, 216),
                (QIcon.Mode.Disabled, 63),
            ):
                image = icon.pixmap(QSize(48, 48), mode).toImage()
                self.assertAlmostEqual(
                    max(
                        image.pixelColor(x, y).alpha()
                        for x in range(48)
                        for y in range(48)
                    ),
                    expected_alpha,
                    delta=1,
                )
        finally:
            self.application.setPalette(original)
            self.application.processEvents()

    def test_full_and_compact_reading_icons_follow_the_available_action(self):
        dashboard = ControlDashboard(AppSettings())
        compact = CompactController()
        try:
            for state, live_icon, pause_icon in (
                (RuntimeControlState(ready=True), "play", "pause"),
                (RuntimeControlState(ready=True, live=True), "square", "pause"),
                (RuntimeControlState(ready=True, paused=True), "square", "play"),
                (RuntimeControlState(transition="starting"), "x", "pause"),
                (RuntimeControlState(transition="stopping"), "square", "pause"),
            ):
                for window in (dashboard, compact):
                    with self.subTest(state=state, window=type(window).__name__):
                        window.set_runtime_controls(state)
                        for button, expected in (
                            (window.live_button, live_icon),
                            (window.pause_button, pause_icon),
                            (window.read_button, "volume-2"),
                        ):
                            self.assertEqual(
                                button.icon().pixmap(24).toImage(),
                                action_icon(expected).pixmap(24).toImage(),
                            )
        finally:
            dashboard.deleteLater()
            compact.deleteLater()
