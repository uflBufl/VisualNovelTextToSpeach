"""Compact, verified role portraits with theme-independent North fallbacks."""

from __future__ import annotations

import hashlib
import re
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, cast

from PySide6.QtCore import QObject, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QIcon,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QLabel
from vntts_artifacts.voice_manifest import normalize_character_name

from vntts.async_ui import LatestTaskRunner
from vntts.character_portraits import character_portraits

if TYPE_CHECKING:
    from vntts.reading.content.story_content import GameContent

_BACKGROUNDS = ("#c6d6e8", "#c9dcd5", "#d8cfe1", "#ddcfbf", "#c6dbe0")
_INK = "#25364b"


def _read_image(path: Path, sha256: str) -> QImage:
    try:
        if path.is_symlink() or not path.is_file():
            return QImage()
        data = path.read_bytes()
    except OSError:
        return QImage()
    if (
        not data.startswith(b"\x89PNG\r\n\x1a\n")
        or hashlib.sha256(data).hexdigest() != sha256
    ):
        return QImage()
    return QImage.fromData(data)


def _load_images(
    index: Path, checksum: str, upgrade: bool
) -> dict[str, tuple[str, QImage]]:
    portraits = character_portraits(index, checksum, upgrade=upgrade)
    images: dict[str, tuple[str, QImage]] = {}
    for identity, portrait in (portraits or {}).items():
        image = _read_image(Path(portrait.path), portrait.sha256)
        if not image.isNull():
            images[identity] = portrait.sha256, image
    return images


class RolePortraits(QObject):
    """Share decoded thumbnails from the active game across desktop views."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.runner = LatestTaskRunner(self)
        self.runner.finished.connect(self._loaded)
        self._source: tuple[Path, str] | None = None
        self.images: dict[str, tuple[str, QImage]] = {}

    def set_source(
        self,
        content: GameContent | None,
        *,
        upgrade: bool = False,
        refresh: bool = False,
    ) -> None:
        source = (
            (content.catalog_story_index, content.catalog_story_index_sha256)
            if content and "reverse1999" in (content.provider_id, content.game_id)
            else None
        )
        if source == self._source and not refresh:
            return
        self.runner.cancel()
        if source != self._source and self.images:
            self.images = {}
            self.changed.emit()
        self._source = source
        if source:
            self.runner.start(_load_images, *source, upgrade)

    def _loaded(self, result: object, error: Exception | None) -> None:
        self.images = {} if error else cast(dict[str, tuple[str, QImage]], result)
        self.changed.emit()


@cache
def role_portraits() -> RolePortraits:
    return RolePortraits()


def role_icon(name: str, *, size: int) -> QIcon:
    pixmap = role_portrait(
        name, size=size, narrator=normalize_character_name(name) == "narrator"
    )
    icon = QIcon(pixmap)
    icon.addPixmap(pixmap, QIcon.Mode.Selected)
    return icon


class SpeakerPortrait(QLabel):
    """Keep reading controls still when a portrait replaces a monogram."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.setFixedSize(size, size)
        self._name = ""
        self.hide()
        role_portraits().changed.connect(self._refresh)

    def set_speaker(self, name: str) -> None:
        if self._name != name:
            self._name = name
            self.setVisible(bool(name))
            self._refresh()

    def _refresh(self) -> None:
        if self._name:
            self.setPixmap(
                role_portrait(
                    self._name,
                    size=self.width(),
                    narrator=normalize_character_name(self._name) == "narrator",
                )
            )
        else:
            self.clear()


def _monogram(name: str) -> str:
    words = re.findall(r"[^\W_]+", name, re.UNICODE)
    return (
        (words[0][0] + (words[-1][0] if len(words) > 1 else "")).upper()[:2]
        if words
        else "?"
    )


def role_portrait(
    name: str,
    image_path: str | None = None,
    image_sha256: str | None = None,
    *,
    size: int = 32,
    narrator: bool = False,
) -> QPixmap:
    """Return a rounded square; only decode the exact bytes whose hash matched."""
    screen = QGuiApplication.primaryScreen()
    ratio = max(2.0, screen.devicePixelRatio() if screen is not None else 2.0)
    pixmap = QPixmap(round(size * ratio), round(size * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    portrait = QImage()
    if not narrator:
        imported = role_portraits().images.get(normalize_character_name(name))
        if imported and (not image_path or imported[0] == image_sha256):
            portrait = imported[1]
        elif image_path and image_sha256:
            portrait = _read_image(Path(image_path), image_sha256)

    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        bounds = QRectF(0, 0, size, size)
        clip = QPainterPath()
        clip.addRoundedRect(bounds, size * 0.22, size * 0.22)
        painter.setClipPath(clip)
        color_index = hashlib.sha256(name.strip().casefold().encode()).digest()[0]
        painter.fillRect(bounds, QColor(_BACKGROUNDS[color_index % len(_BACKGROUNDS)]))
        if not portrait.isNull():
            # Centre-crop without changing the source aspect ratio.
            side = min(portrait.width(), portrait.height())
            source = QRectF(
                (portrait.width() - side) / 2,
                (portrait.height() - side) / 2,
                side,
                side,
            )
            painter.drawImage(bounds, portrait, source)
        elif narrator:
            pen = QPen(QColor(_INK), size * 0.065)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            for x, height in ((0.29, 0.18), (0.43, 0.40), (0.57, 0.56), (0.71, 0.28)):
                painter.drawLine(
                    int(size * x),
                    int(size * (0.5 - height / 2)),
                    int(size * x),
                    int(size * (0.5 + height / 2)),
                )
        else:
            font = QFont(QGuiApplication.font())
            font.setPixelSize(round(size * 0.39))
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            painter.setPen(QColor(_INK))
            painter.drawText(bounds, Qt.AlignmentFlag.AlignCenter, _monogram(name))
    finally:
        painter.end()
    return pixmap
