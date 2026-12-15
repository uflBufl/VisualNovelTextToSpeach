"""Bundled Lucide icons using ordinary Qt icons and the button palette."""

from functools import lru_cache
from importlib.resources import files

from PySide6.QtCore import QEvent, QObject, Slot
from PySide6.QtGui import (
    QAction,
    QColor,
    QIcon,
    QPalette,
    QPixmap,
    QPixmapCache,
)
from PySide6.QtWidgets import QAbstractButton, QApplication


@lru_cache(maxsize=128)
def _icon_svg(name: str) -> bytes:
    svg = files("vntts").joinpath("icons", "lucide", f"{name}.svg").read_bytes()
    # The SVG image plugin rasterizes at the intrinsic size. Keep the Lucide
    # viewBox in its original coordinates and request a 64-pixel image.
    return svg.replace(b'width="24"', b'width="64"', 1).replace(
        b'height="24"', b'height="64"', 1
    )


def _icon_pixmap(name: str, color: QColor) -> QPixmap:
    # Let Qt bound the native images and retire them with the GUI. A palette
    # change commonly leaves some modes or the entire icon unchanged.
    rgb = color.name()
    opacity = color.alphaF()
    key = f"vntts:lucide:64:{name}:{rgb}:{opacity}"
    pixmap = QPixmap()
    if QPixmapCache.find(key, pixmap):
        return pixmap
    # Decode inside Qt. Constructing a Python QSvgRenderer in a button or
    # palette callback can crash PySide while it initializes the wrapper.
    svg = _icon_svg(name).replace(b"currentColor", rgb.encode("ascii"))
    svg = svg.replace(b"<svg", f'<svg opacity="{opacity}"'.encode("ascii"), 1)
    pixmap.loadFromData(svg)
    QPixmapCache.insert(key, pixmap)
    return pixmap


def action_icon(name: str, palette: QPalette | None = None) -> QIcon:
    palette = palette or QApplication.palette()
    icon = QIcon()
    # Native pixmap icons avoid PySide's unsafe Python QIconEngine.clone lifetime.
    for mode, group, role in (
        (QIcon.Mode.Normal, QPalette.ColorGroup.Active, QPalette.ColorRole.ButtonText),
        (
            QIcon.Mode.Disabled,
            QPalette.ColorGroup.Disabled,
            QPalette.ColorRole.ButtonText,
        ),
        (
            QIcon.Mode.Selected,
            QPalette.ColorGroup.Active,
            QPalette.ColorRole.HighlightedText,
        ),
    ):
        icon.addPixmap(_icon_pixmap(name, palette.color(group, role)), mode)
    return icon


class _IconPaletteFilter(QObject):
    @Slot(QPalette)
    def update_action_palette(self, palette: QPalette) -> None:
        action = self.parent()
        if isinstance(action, QAction):
            name = action.property("vnttsActionIcon")
            if isinstance(name, str):
                action.setIcon(action_icon(name, palette))

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.PaletteChange and isinstance(
            watched, QAbstractButton
        ):
            name = watched.property("vnttsActionIcon")
            if isinstance(name, str):
                watched.setIcon(action_icon(name, watched.palette()))
        return False


def set_action_icon(button: QAbstractButton | QAction, name: str) -> None:
    current = button.property("vnttsActionIcon")
    if current == name:
        return
    icon = action_icon(name, None if isinstance(button, QAction) else button.palette())
    if current is None:
        observer = _IconPaletteFilter(button)
        if isinstance(button, QAction):
            application = QApplication.instance()
            assert isinstance(application, QApplication)
            application.paletteChanged.connect(observer.update_action_palette)
        else:
            button.installEventFilter(observer)
    button.setProperty("vnttsActionIcon", name)
    if isinstance(button, QAction):
        button.setIconVisibleInMenu(True)
    button.setIcon(icon)
