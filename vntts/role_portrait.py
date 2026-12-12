"""Compact, verified role portraits with theme-independent North fallbacks."""

import hashlib
import re
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)

_BACKGROUNDS = ("#c6d6e8", "#c9dcd5", "#d8cfe1", "#ddcfbf", "#c6dbe0")
_INK = "#25364b"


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
    portrait = QPixmap()
    if image_path and image_sha256 and not narrator:
        try:
            data = Path(image_path).read_bytes()
        except OSError:
            pass
        else:
            if hashlib.sha256(data).hexdigest() == image_sha256:
                portrait.loadFromData(data)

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
            painter.drawPixmap(bounds, portrait, source)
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
