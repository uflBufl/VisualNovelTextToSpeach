"""Mouse-transparent instructions on the frozen calibration image."""

from PySide6.QtCore import QRect, Qt
from PySide6.QtWidgets import QFrame, QGridLayout, QLabel, QVBoxLayout, QWidget

STORY_READING_LABEL = "Read text outside the dialogue box"
STORY_READING_HINT = "Look for story text only within the story area you select."


class SelectionHelp(QFrame):
    def __init__(self, parent: QWidget, *, story: bool, macos: bool) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setObjectName("calibrationHelp")
        self.setStyleSheet(
            "QFrame#calibrationHelp { background: rgba(18, 18, 18, 230); border-radius: 6px; }"
            "QLabel { color: white; background: transparent; }"
        )
        self.guidance = (
            "Drag around the part of the scene where story text can appear. "
            "Include the yellow dialogue box and leave menus outside."
            if story
            else "Drag around the whole dialogue box. Include the speaker name and "
            "continue indicator if present. Leave room for longer lines."
        )
        self.heading = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.shortcuts = QGridLayout()
        self.shortcuts.setHorizontalSpacing(14)
        self.shortcuts.setVerticalSpacing(3)
        self.panel_layout = QVBoxLayout(self)
        self.panel_layout.setContentsMargins(12, 8, 12, 8)
        self.panel_layout.setSpacing(6)
        self.panel_layout.addWidget(self.heading)
        divider = QFrame()
        divider.setFixedHeight(1)
        divider.setStyleSheet("background: rgba(255, 255, 255, 60);")
        self.panel_layout.addWidget(divider)
        self.panel_layout.addLayout(self.shortcuts)
        self.fine_key = "Option" if macos else "Alt"
        self._contents: tuple[bool, str | None] | None = None
        self._labels: list[QLabel] = []
        self._columns = 0

    def position_over(self, area: QRect, selection: QRect, error: str | None) -> None:
        selected = not selection.isEmpty()
        if self._contents != (selected, error):
            self._contents = (selected, error)
            self.heading.setText(error or self.guidance)
            keys = [("Enter", "Review" if selected else "Use suggested area")]
            if selected:
                keys.extend(
                    [
                        ("Arrows", "Move"),
                        ("Shift + arrows", "Resize"),
                        (f"Hold {self.fine_key}", "1 px steps"),
                    ]
                )
            keys.append(("F2", "Coordinates"))
            if selected:
                keys.append(("R", "Reset"))
            keys.append(("Esc", "Cancel"))
            while len(self._labels) < len(keys):
                self._labels.append(QLabel(self, textFormat=Qt.TextFormat.RichText))
            for label in self._labels[len(keys) :]:
                self.shortcuts.removeWidget(label)
                label.hide()
            for label, (key, action) in zip(self._labels, keys, strict=False):
                label.setText(f"<b>{key}</b>&nbsp; {action}")
                label.show()
            parent = self.parentWidget()
            if parent is not None:
                parent.setAccessibleDescription(
                    " ".join(
                        [
                            self.heading.text(),
                            *(f"{key}: {action}." for key, action in keys),
                        ]
                    )
                )
            self._columns = 0

        margin = min(16, area.width() // 16, area.height() // 16)
        width = max(
            1,
            min(
                area.width() - 2 * margin,
                75 * self.fontMetrics().horizontalAdvance("M"),
            ),
        )
        labels = [label for label in self._labels if not label.isHidden()]
        spacing = self.shortcuts.horizontalSpacing()
        cell_width = max(label.sizeHint().width() for label in labels) + spacing
        columns = max(1, min(len(labels), (width - 24 + spacing) // cell_width))
        if columns != self._columns:
            for index, label in enumerate(labels):
                self.shortcuts.addWidget(label, *divmod(index, columns))
            self._columns = columns
        height = min(area.height(), self.panel_layout.heightForWidth(width))
        top = QRect(margin, margin, width, height)
        bottom = QRect(top)
        bottom.moveBottom(area.bottom() - margin)
        if selection.intersected(top).height() > selection.intersected(bottom).height():
            top = bottom
        if self.geometry() != top:
            self.setGeometry(top)
