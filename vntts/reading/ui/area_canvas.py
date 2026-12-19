"""Edit reading areas directly on a frozen, aspect-fitted image."""

from __future__ import annotations

from dataclasses import replace

from PIL import Image
from PySide6.QtCore import QPointF, QRectF, QSizeF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFocusEvent,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QSizePolicy,
    QSpinBox,
    QWidget,
)

from vntts.ocr.regions import DialogRegion
from vntts.qt_images import pixmap_from_pil
from vntts.reading.areas import ReadingAreas

_DIALOGUE = QColor("#76e3f7")
_SCENE = QColor("#ffd28a")
_MIN_SIZE = 20  # Source pixels, independent of preview size and display scale.
_HIT_MARGIN = 12
_ARROWS = {
    Qt.Key.Key_Left: QPointF(-1, 0),
    Qt.Key.Key_Right: QPointF(1, 0),
    Qt.Key.Key_Up: QPointF(0, -1),
    Qt.Key.Key_Down: QPointF(0, 1),
}
_CURSORS = {
    "": Qt.CursorShape.CrossCursor,
    "move": Qt.CursorShape.OpenHandCursor,
    "w": Qt.CursorShape.SizeHorCursor,
    "e": Qt.CursorShape.SizeHorCursor,
    "n": Qt.CursorShape.SizeVerCursor,
    "s": Qt.CursorShape.SizeVerCursor,
    "nw": Qt.CursorShape.SizeFDiagCursor,
    "se": Qt.CursorShape.SizeFDiagCursor,
    "ne": Qt.CursorShape.SizeBDiagCursor,
    "sw": Qt.CursorShape.SizeBDiagCursor,
}


def _name(scene: bool) -> str:
    return "Scene area" if scene else "Dialogue box"


def _rect(region: DialogRegion) -> QRectF:
    return QRectF(region.left, region.top, region.width, region.height)


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


class ReadingAreaCanvas(QWidget):
    changed = Signal()
    editingFinished = Signal()
    activeChanged = Signal()

    def __init__(
        self,
        background: Image.Image,
        areas: ReadingAreas,
        parent: QWidget | None = None,
        *,
        suggested_scene: DialogRegion | None = None,
    ) -> None:
        super().__init__(parent)
        self._image = pixmap_from_pil(background)
        self._suggested_scene = suggested_scene
        self.areas = areas.with_scene_enabled(areas.enabled, suggested_scene)
        self.active_scene = areas.enabled
        self._history: list[tuple[ReadingAreas, bool]] = []
        self._editing = False
        self._drag: tuple[QPointF, QRectF, str] | None = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName(_name(self.active_scene))
        self.setAccessibleDescription(
            "Space switches areas. Arrow keys move. Shift resizes. "
            "Hold Alt for one pixel. F2 edits coordinates."
        )

    @property
    def can_undo(self) -> bool:
        return bool(self._history)

    def _activate(self, scene: bool) -> None:
        if self.active_scene != scene:
            self.active_scene = scene
            self.setAccessibleName(_name(scene))
            self.activeChanged.emit()
            self.update()

    def _change(self, areas: ReadingAreas, scene: bool) -> None:
        if areas == self.areas:
            return
        if not self._editing:
            self._history.append((self.areas, self.active_scene))
            self._editing = True
        self.areas = areas
        self._activate(scene)
        self.changed.emit()
        self.update()

    def _finish(self) -> None:
        self._drag = None
        if self._editing:
            self._editing = False
            if self._history[-1][0] == self.areas:
                self._history.pop()
            self.editingFinished.emit()

    def undo(self) -> None:
        if self._history:
            self._drag = None
            self._editing = False
            self.areas, scene = self._history.pop()
            self._activate(scene)
            self.changed.emit()
            self.editingFinished.emit()
            self.update()

    def set_scene_enabled(self, enabled: bool) -> None:
        self._finish()
        self._change(
            self.areas.with_scene_enabled(enabled, self._suggested_scene), enabled
        )
        self._finish()

    def _region(self, scene: bool) -> DialogRegion:
        if scene:
            assert self.areas.scene is not None
            return self.areas.scene
        return self.areas.dialogue

    def _fit(self, box: QRectF, *, moving: bool = False) -> None:
        # Keep the moving box's size fixed, even when it hits the other box.
        scene = self.active_scene
        outer = QRectF(0, 0, 1, 1)
        if self.areas.enabled and not scene:
            outer = _rect(self._region(True))
        inner = _rect(self.areas.dialogue) if scene else None
        if moving:
            left, top = outer.left(), outer.top()
            right, bottom = outer.right() - box.width(), outer.bottom() - box.height()
            if inner is not None:
                left = max(left, inner.right() - box.width())
                top = max(top, inner.bottom() - box.height())
                right = min(right, inner.left())
                bottom = min(bottom, inner.top())
            box.moveTo(_clamp(box.x(), left, right), _clamp(box.y(), top, bottom))
        else:
            fitted = box if outer.contains(box) else box.intersected(outer)
            if inner is not None and not fitted.contains(inner):
                fitted = fitted.united(inner)
            if fitted.isEmpty():
                return
            if fitted is not box:
                # Qt reconstructs both spans even when only one axis was clipped.
                if (fitted.left(), fitted.right()) == (box.left(), box.right()):
                    fitted.setWidth(box.width())
                if (fitted.top(), fitted.bottom()) == (box.top(), box.bottom()):
                    fitted.setHeight(box.height())
                box = fitted
        region = DialogRegion(
            box.x(),
            box.y(),
            1 - box.x() if box.right() > 1 else box.width(),
            1 - box.y() if box.bottom() > 1 else box.height(),
        )
        if scene:
            self._change(replace(self.areas, scene=region), True)
        else:
            self._change(replace(self.areas, dialogue=region), False)

    def _adjust(self, box: QRectF, part: str, delta: QPointF) -> None:
        if part == "move":
            self._fit(box.translated(delta), moving=True)
            return
        box = QRectF(box)
        # Existing areas may be smaller than the minimum for a new selection.
        width = min(box.width(), _MIN_SIZE / self._image.width())
        height = min(box.height(), _MIN_SIZE / self._image.height())
        if "w" in part and delta.x():
            box.setLeft(min(box.left() + delta.x(), box.right() - width))
        if "e" in part and delta.x():
            box.setRight(max(box.right() + delta.x(), box.left() + width))
        if "n" in part and delta.y():
            box.setTop(min(box.top() + delta.y(), box.bottom() - height))
        if "s" in part and delta.y():
            box.setBottom(max(box.bottom() + delta.y(), box.top() + height))
        self._fit(box)

    def _frame(self) -> QRectF:
        size = QSizeF(self._image.size()).scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio
        )
        frame = QRectF(0, 0, size.width(), size.height())
        frame.moveCenter(QRectF(self.rect()).center())
        return frame

    def _box(self, scene: bool) -> QRectF:
        area, frame = self._region(scene), self._frame()
        return QRectF(
            frame.x() + area.left * frame.width(),
            frame.y() + area.top * frame.height(),
            area.width * frame.width(),
            area.height * frame.height(),
        )

    def _tag(self, scene: bool) -> QRectF:
        box = self._box(scene)
        width = self.fontMetrics().horizontalAdvance(_name(scene)) + 16
        height = self.fontMetrics().height() + 6
        x = _clamp(box.left() + 13, 0, self.width() - width)
        y = box.top() if scene or box.top() < height else box.top() - height
        tag = QRectF(x, min(y, self.height() - height), width, height)
        if not scene and self.areas.enabled:
            other = self._tag(True)
            if tag.intersects(other):
                tag.moveTop(other.bottom() + 2)
        return tag

    def _hit(self, point: QPointF) -> tuple[bool, str]:
        visible = (False, True) if self.areas.enabled else (False,)
        for scene in visible:
            if self._tag(scene).contains(point):
                return scene, "move"
        # Overlapping edges belong to the active box. Either tag remains selectable.
        for scene in sorted(visible, key=lambda value: value != self.active_scene):
            box = self._box(scene)
            margin = _HIT_MARGIN
            if not box.adjusted(-margin, -margin, margin, margin).contains(point):
                continue
            part = ""
            if abs(point.y() - box.top()) <= margin:
                part = "n"
            elif abs(point.y() - box.bottom()) <= margin:
                part = "s"
            if abs(point.x() - box.left()) <= margin:
                part += "w"
            elif abs(point.x() - box.right()) <= margin:
                part += "e"
            if part:
                return scene, part
        for scene in visible:
            if self._box(scene).contains(point):
                return scene, "move"
        return self.active_scene, ""

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._finish()
        point = event.position()
        scene, part = self._hit(point)
        if not part and not self._frame().contains(point):
            return
        self._activate(scene)
        self._drag = point, _rect(self._region(scene)), part
        if part == "move":
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def _drag_to(self, point: QPointF) -> None:
        assert self._drag is not None
        start, box, part = self._drag
        frame = self._frame()
        delta = point - start
        dx, dy = delta.x() / frame.width(), delta.y() / frame.height()
        if delta.isNull() and not self._editing:
            return
        if part:
            self._adjust(box, part, QPointF(dx, dy))
        else:
            origin = QPointF(
                (start.x() - frame.x()) / frame.width(),
                (start.y() - frame.y()) / frame.height(),
            )
            drawn = QRectF(origin, origin + QPointF(dx, dy)).normalized()
            bounds = (
                _rect(self._region(True))
                if self.areas.enabled and not self.active_scene
                else QRectF(0, 0, 1, 1)
            )
            drawn = drawn.intersected(bounds)
            if (
                drawn.width() * self._image.width() >= _MIN_SIZE
                and drawn.height() * self._image.height() >= _MIN_SIZE
            ):
                self._fit(drawn)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag:
            self._drag_to(event.position())
        else:
            self.setCursor(_CURSORS[self._hit(event.position())[1]])

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag and event.button() == Qt.MouseButton.LeftButton:
            self._drag_to(event.position())
            self._finish()
            self.setCursor(_CURSORS[self._hit(event.position())[1]])

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = Qt.Key(event.key())
        if event.matches(QKeySequence.StandardKey.Undo):
            self.undo()
        elif key == Qt.Key.Key_F2:
            self.show_coordinates()
        elif key == Qt.Key.Key_Space and self.areas.enabled:
            self._finish()
            self._activate(not self.active_scene)
        elif key in _ARROWS and not self._drag:
            modifiers = event.modifiers()
            step = 1 if modifiers & Qt.KeyboardModifier.AltModifier else 5
            delta = _ARROWS[key] * step
            part = "move"
            if modifiers & Qt.KeyboardModifier.ShiftModifier:
                part = "nw" if modifiers & Qt.KeyboardModifier.ControlModifier else "se"
            self._adjust(
                _rect(self._region(self.active_scene)),
                part,
                QPointF(
                    delta.x() / self._image.width(), delta.y() / self._image.height()
                ),
            )
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() in _ARROWS and not event.isAutoRepeat() and not self._drag:
            self._finish()
        else:
            super().keyReleaseEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:
        self._finish()
        super().focusOutEvent(event)

    def show_coordinates(self) -> None:
        self._finish()
        editor = QDialog(self)
        editor.setWindowTitle(f"{_name(self.active_scene)} coordinates")
        editor.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        form = QFormLayout(editor)
        width, height = self._image.width(), self._image.height()
        region = self._region(self.active_scene)
        frame = {"left": 0, "top": 0, "width": width, "height": height}
        pixels = region.capture_box(frame)
        outer = frame
        if self.areas.enabled and not self.active_scene:
            outer = self._region(True).capture_box(frame)
        inner = self.areas.dialogue.capture_box(frame) if self.active_scene else None
        fields = {}
        axes = (("left", "width"), ("top", "height"))
        sizes = {"left": width, "top": height, "width": width, "height": height}
        for key, size in sizes.items():
            label = key.title()
            control = QSpinBox()
            control.setRange(0, size)
            control.setValue(pixels[key])
            control.setAccessibleName(f"{label} in pixels")
            form.addRow(f"{label} (px)", control)
            fields[key] = control

        def set_limits() -> None:
            for start, span in axes:
                end = outer[start] + outer[span]
                minimum = min(_MIN_SIZE, pixels[span])
                latest = end - minimum
                if inner:
                    latest = min(latest, inner[start])
                fields[start].setRange(outer[start], latest)
                position = fields[start].value()
                if inner:
                    minimum = max(minimum, inner[start] + inner[span] - position)
                fields[span].setRange(minimum, end - position)

        set_limits()
        fields["left"].valueChanged.connect(set_limits)
        fields["top"].valueChanged.connect(set_limits)

        def apply() -> None:
            # A pixel position and span on the same axis share rounded edges.
            values = region.to_json()
            for start, span in axes:
                position, size = fields[start].value(), fields[span].value()
                if (position, size) != (pixels[start], pixels[span]):
                    values[start] = position / sizes[start]
                    values[span] = size / sizes[span]
            self._fit(
                QRectF(values["left"], values["top"], values["width"], values["height"])
            )
            self._finish()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        form.addRow(buttons)
        buttons.accepted.connect(editor.accept)
        buttons.rejected.connect(editor.reject)
        editor.accepted.connect(apply)
        editor.open()
        fields["left"].setFocus()
        fields["left"].selectAll()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        frame = self._frame()
        painter.drawPixmap(frame, self._image, QRectF(self._image.rect()))
        shade = QPainterPath()
        shade.addRect(frame)
        shade.addRect(self._box(self.areas.enabled))
        painter.fillPath(shade, QColor(5, 12, 31, 136))
        visible = (
            (not self.active_scene, self.active_scene)
            if self.areas.enabled
            else (False,)
        )
        for scene in visible:
            color = _SCENE if scene else _DIALOGUE
            box = self._box(scene)
            active = scene == self.active_scene
            style = Qt.PenStyle.SolidLine if active else Qt.PenStyle.DashLine
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(12, 24, 40, 145), 3, style))
            border = box.intersected(QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5))
            painter.drawRect(border)
            painter.setPen(QPen(color, 2, style))
            painter.drawRect(border)
            if active:
                painter.setBrush(color)
                painter.setPen(QPen(QColor(12, 24, 40, 160), 1))
                for x in (box.left(), box.center().x(), box.right()):
                    for y in (box.top(), box.center().y(), box.bottom()):
                        if QPointF(x, y) != box.center():
                            # Full-frame selections still need all eight handles.
                            cx = _clamp(x, 6, self.width() - 6)
                            cy = _clamp(y, 6, self.height() - 6)
                            handle = QRectF(cx - 5.5, cy - 5.5, 11, 11)
                            painter.drawRoundedRect(handle, 2, 2)
        for scene in visible:
            tag = self._tag(scene)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_SCENE if scene else _DIALOGUE)
            painter.drawRoundedRect(tag, 4, 4)
            painter.setPen(QColor("#0c1828"))
            painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, _name(scene))
        painter.end()
