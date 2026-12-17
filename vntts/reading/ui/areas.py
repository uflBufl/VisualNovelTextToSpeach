"""Reading area selection and the shared, screenshot-free setup summary."""

from dataclasses import dataclass, replace

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPen, QResizeEvent
from PySide6.QtWidgets import (
    QBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from vntts.action_icons import set_action_icon
from vntts.ocr.regions import DialogRegion


@dataclass(frozen=True)
class ReadingAreas:
    dialogue: DialogRegion
    scene: DialogRegion | None
    enabled: bool

    def with_scene_enabled(
        self, enabled: bool, suggested_scene: DialogRegion | None = None
    ) -> "ReadingAreas":
        if not enabled:
            return replace(self, enabled=False)
        # Suggest a scene below common menu bars, including top-aligned dialogue.
        scene = self.scene or suggested_scene or DialogRegion(0.04, 0.15, 0.92, 0.80)
        return ReadingAreas(self.dialogue, scene, True).fit_scene_to_dialogue()

    def fit_scene_to_dialogue(self) -> "ReadingAreas":
        """Expand a saved scene only when needed after a dialogue-only edit."""
        scene, inner = self.scene, self.dialogue
        if not scene or scene.contains(inner):
            return self
        return replace(self, scene=scene.enclosing(inner))


class _AreaMap(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(116, 68)
        self.areas: ReadingAreas | None = None

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#243145"))
        painter.drawRoundedRect(self.rect(), 6, 6)
        frame = self.rect().adjusted(5, 5, -5, -5)

        def draw(region: DialogRegion, color: QColor, style: Qt.PenStyle) -> None:
            painter.setPen(QPen(color, 1.5, style))
            color.setAlpha(40)
            painter.setBrush(color)
            painter.drawRect(
                QRectF(
                    frame.left() + frame.width() * region.left,
                    frame.top() + frame.height() * region.top,
                    frame.width() * region.width,
                    frame.height() * region.height,
                )
            )

        if self.areas:
            if self.areas.enabled and self.areas.scene:
                draw(self.areas.scene, QColor("#ffd28a"), Qt.PenStyle.SolidLine)
            draw(self.areas.dialogue, QColor("#76e3f7"), Qt.PenStyle.DashLine)


class ReadingAreasSummary(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.diagram = _AreaMap()
        self.status = QLabel(wordWrap=True)
        font = self.status.font()
        font.setBold(True)
        self.status.setFont(font)
        self.hint = QLabel(wordWrap=True)
        self.edit_button = QPushButton()
        self.edit_button.setAutoDefault(False)
        set_action_icon(self.edit_button, "scan")
        text = QVBoxLayout()
        text.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        text.setSpacing(3)
        text.addWidget(self.status)
        text.addWidget(self.hint)
        row = QHBoxLayout()
        row.setSpacing(14)
        row.addWidget(self.diagram)
        row.addLayout(text, 1)
        self.content = QBoxLayout(QBoxLayout.Direction.TopToBottom, self)
        self.content.setContentsMargins(0, 0, 0, 0)
        self.content.setSpacing(10)
        self.content.addLayout(row, 1)
        self.content.addWidget(self.edit_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.update_areas(None, None, False)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.content.setDirection(
            QBoxLayout.Direction.TopToBottom
            if self.width() < 580
            else QBoxLayout.Direction.LeftToRight
        )

    def update_areas(
        self,
        dialogue: DialogRegion | None,
        scene: DialogRegion | None,
        enabled: bool,
        *,
        anecdotes: bool = False,
    ) -> None:
        both = enabled and scene is not None
        self.diagram.areas = ReadingAreas(dialogue, scene, both) if dialogue else None
        self.diagram.setVisible(dialogue is not None)
        self.diagram.update()
        self.edit_button.setText(
            "Edit reading areas…" if dialogue else "Set reading areas…"
        )
        if dialogue is None:
            self.status.setText("No reading areas selected")
            self.hint.setText("Show a line in the game to select the dialogue box.")
        elif both:
            self.status.setText("Dialogue and scene text")
            self.hint.setText(
                "Reading detects anecdote pages automatically."
                if anecdotes
                else "Scene text is read when the dialogue box is empty."
            )
        else:
            self.status.setText("Dialogue only")
            self.hint.setText(
                "Enable scene text to read anecdotes."
                if anecdotes
                else "Add a scene area to read captions outside the dialogue box."
                if scene is None
                else "Your scene area is saved for later."
            )
        self.edit_button.setAccessibleDescription(self.status.text())
