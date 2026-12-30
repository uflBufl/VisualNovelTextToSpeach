"""A sequence readable from the client area and from a letterboxed H.264 frame."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from PIL import Image

if TYPE_CHECKING:
    from PySide6.QtGui import QPainter


@dataclass(frozen=True)
class Stage:
    number: int
    size: tuple[int, int]
    scale: float
    flash: bool


# Zoom just the UI at constant client size. This does not change Windows DPI.
NORMAL = (480, 270)
TALL = (480, 360)
STAGES = tuple(
    Stage(group * 3 + step, size, scale, step == 1)
    for group, (size, scale) in enumerate(
        ((NORMAL, 1.0), (TALL, 1.0), (TALL, 1.5), (NORMAL, 1.0))
    )
    for step in range(3)
)


def paint(painter: "QPainter", stage: Stage) -> None:
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor

    width, height = stage.size
    bright, dark = QColor("#ecfdf5"), QColor("#1c2a42")
    painter.fillRect(0, 0, width, height, dark)
    painter.fillRect(0, 0, width, height // 5, bright if stage.flash else dark)
    painter.setPen(dark if stage.flash else bright)
    font = painter.font()
    font.setPixelSize(round(16 * stage.scale))
    painter.setFont(font)
    painter.drawText(
        QRectF(0, 0, width, height / 5),
        Qt.AlignmentFlag.AlignCenter,
        f"Window capture   {stage.number + 1}/{len(STAGES)}   {stage.scale:.0%}",
    )
    # Each bit has a complementary cell, so an empty frame cannot encode zero.
    for bit in range(4):
        x = width / 2 + (bit - 1.5) * 0.30 * height
        y = 0.37 if stage.number & (1 << bit) else 0.63
        painter.fillRect(
            QRectF(x - height / 10, (y - 0.1) * height, height / 5, height / 5),
            bright,
        )
    bar = 0.4 * height * stage.scale
    painter.fillRect(
        QRectF((width - bar) / 2, 0.82 * height, bar, height * 0.10), bright
    )


def read_stage(image: Image.Image) -> Stage:
    """Sample relative to height. Both fixture aspect ratios fit without cropping."""
    gray = image if image.mode == "L" else image.convert("L")
    width, height = gray.size

    def light(x: float, y: float) -> bool:
        point = round(width / 2 + x * height), round(y * height)
        return cast(int, gray.getpixel(point)) > 128

    number = 0
    for bit, x in enumerate((-0.45, -0.15, 0.15, 0.45)):
        upper = light(x, 0.37)
        if upper == light(x, 0.63):
            raise ValueError("Missing or corrupt window marker")
        number |= int(upper) << bit
    if number >= len(STAGES):
        raise ValueError(f"Unknown window marker {number}")
    stage = STAGES[number]
    if light(0, 0.035) != stage.flash:
        raise ValueError(f"Wrong flash at marker {number}")
    if (
        not light(0, 0.87)
        or light(0.25, 0.87) != (stage.scale > 1)
        or light(0.35, 0.87)
    ):
        raise ValueError(f"Wrong UI scale at marker {number}")
    return stage
