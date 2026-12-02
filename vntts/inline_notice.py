"""Inline feedback for actions that block reading setup."""

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent
from PySide6.QtWidgets import QHBoxLayout, QLabel, QStyle, QWidget


class InlineNotice(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._appearance: tuple[QStyle.StandardPixmap, int, float] | None = None
        self._accent: QColor | None = None
        self.icon = QLabel()
        self.label = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        font = QFont()
        font.setBold(True)
        self.label.setFont(font)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self.label, 1)
        self.hide()

    def show_message(
        self,
        message: str,
        symbol: QStyle.StandardPixmap = QStyle.StandardPixmap.SP_MessageBoxWarning,
        *,
        visible: bool = True,
    ) -> None:
        show = bool(message) and visible
        size = max(20, self.label.fontMetrics().height())
        appearance = (symbol, size, self.devicePixelRatioF())
        if show and self._appearance != appearance:
            self._appearance = appearance
            self._accent = {
                QStyle.StandardPixmap.SP_MessageBoxWarning: QColor("#cd911e"),
                QStyle.StandardPixmap.SP_MessageBoxCritical: QColor("#ba5148"),
            }.get(symbol)
            self.icon.setPixmap(
                self.style()
                .standardIcon(symbol)
                .pixmap(QSize(size, size), self.devicePixelRatioF())
            )
            self.update()
        if self.label.text() != message:
            self.label.setText(message)
        self.label.setVisible(show)
        self.setVisible(show)

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        if self._accent:
            tint = QColor(self._accent)
            tint.setAlpha(26)
            painter = QPainter(self)
            painter.fillRect(self.rect(), tint)
            painter.fillRect(0, 0, 3, self.height(), self._accent)
