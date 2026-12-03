"""Inline warnings and errors for the desktop interface."""

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent
from PySide6.QtWidgets import QHBoxLayout, QLabel, QStyle, QWidget

WARNING_ACCENT = QColor("#cd911e")
ERROR_ACCENT = QColor("#ba5148")


def notice_tint(accent: QColor) -> QColor:
    tint = QColor(accent)
    tint.setAlpha(26)
    return tint


class NoticeFrame(QWidget):
    """Shared icon, accent and inset for inline feedback."""

    def __init__(self, content: QWidget) -> None:
        super().__init__()
        self._appearance: tuple[QStyle.StandardPixmap, int, float] | None = None
        self._accent: QColor | None = None
        self.icon = QLabel()
        self.icon.hide()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignTop)
        layout.addWidget(content, 1)
        self.hide()

    def set_symbol(self, symbol: QStyle.StandardPixmap | None) -> None:
        if symbol is None:
            if self._appearance is not None:
                self.icon.hide()
                self._appearance = None
                self._accent = None
                self.update()
            return
        size = max(20, self.fontMetrics().height())
        appearance = (symbol, size, self.devicePixelRatioF())
        if self._appearance != appearance:
            self._appearance = appearance
            self._accent = {
                QStyle.StandardPixmap.SP_MessageBoxWarning: WARNING_ACCENT,
                QStyle.StandardPixmap.SP_MessageBoxCritical: ERROR_ACCENT,
            }.get(symbol)
            self.icon.setPixmap(
                self.style()
                .standardIcon(symbol)
                .pixmap(QSize(size, size), self.devicePixelRatioF())
            )
            self.icon.show()
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        if self._accent:
            painter = QPainter(self)
            painter.fillRect(self.rect(), notice_tint(self._accent))
            painter.fillRect(0, 0, 3, self.height(), self._accent)


class InlineNotice(NoticeFrame):
    def __init__(self) -> None:
        label = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        super().__init__(label)
        self.label = label
        font = QFont()
        font.setBold(True)
        self.label.setFont(font)

    def show_message(
        self,
        message: str,
        symbol: QStyle.StandardPixmap = QStyle.StandardPixmap.SP_MessageBoxWarning,
        *,
        visible: bool = True,
    ) -> None:
        show = bool(message) and visible
        if show:
            self.set_symbol(symbol)
        if self.label.text() != message:
            self.label.setText(message)
        self.label.setVisible(show)
        self.setVisible(show)
