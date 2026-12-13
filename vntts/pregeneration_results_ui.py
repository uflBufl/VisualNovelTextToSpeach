"""Segmented status summary for Stories audio."""

from math import ceil

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QResizeEvent, QTextDocument
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget


class _AudioCount(QLabel):
    """Keep the color marker, value and caption on a single tooltip target."""

    def __init__(self, caption: str, color: str, hint: str, parent: QWidget) -> None:
        super().__init__(parent, wordWrap=True)
        self._caption = caption
        self._color = QColor(color)
        self.setContentsMargins(16, 0, 0, 0)
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setAccessibleDescription(hint)
        self.setToolTip(f"<b>{caption}</b><br>{hint}")

    def _markup(self, count: int) -> str:
        return f"<big><b>{count:,}</b></big>&nbsp; {self._caption}"

    def set_count(self, count: int) -> None:
        self.setText(self._markup(count))
        self.setAccessibleName(f"{self._caption}: {count:,}")

    def measure(self, sample: int, available: int) -> int:
        # Use the same rich text as the visible label, including the larger digits.
        text = QTextDocument()
        text.setDocumentMargin(0)
        text.setDefaultFont(self.font())
        text.setHtml(self._markup(sample))
        inset = self.contentsMargins().left()
        width = ceil(text.idealWidth()) + inset
        if width > available:
            # At large font sizes even a full-width counter can need a second line.
            text.setTextWidth(max(1, available - inset))
            self.setMinimumHeight(ceil(text.size().height()))
        else:
            self.setMinimumHeight(0)
        return width

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self._color)
            painter.drawEllipse(0, (self.height() - 8) // 2, 8, 8)


class StoryGenerationSummary(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setProperty("storyDetails", True)
        self.setContentsMargins(12, 10, 12, 10)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.total = QLabel()
        self.total.setStyleSheet("font-weight: 600")
        layout.addWidget(self.total)

        bar = QWidget()
        bar.setFixedHeight(7)
        self.bar = QHBoxLayout(bar)
        self.bar.setContentsMargins(0, 0, 0, 0)
        self.bar.setSpacing(0)
        layout.addWidget(bar)

        self.legend = QGridLayout()
        self.legend.setHorizontalSpacing(12)
        self.legend.setVerticalSpacing(8)
        self.labels: dict[str, _AudioCount] = {}
        self.counts: dict[str, int] = {}
        self._arrangement: tuple[tuple[str, ...], int, int] | None = None
        self._digits = 0
        self.segments: list[QWidget] = []
        for caption, color, hint in (
            ("Game audio", "#618da7", "Original recordings from the game."),
            (
                "Skipped audio events",
                "#a08ac0",
                "Sound-only events with no spoken text or available game audio.",
            ),
            ("Generated audio", "#629d55", "Recordings saved by VNTTS."),
            (
                "Fallback to live TTS",
                "#c9934e",
                "Lines VNTTS will synthesize during reading.",
            ),
            ("Failed", "#c86564", "Lines whose recordings still need recovery."),
            ("Queued", "#808b9d", "Lines waiting for a generated recording."),
        ):
            segment = QWidget()
            segment.setStyleSheet(f"background-color: {color}")
            self.bar.addWidget(segment)
            self.segments.append(segment)

            self.labels[caption] = _AudioCount(caption, color, hint, self)
        layout.addLayout(self.legend)
        self.hide()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._arrange_legend()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self._arrangement = None
            self._arrange_legend()

    def _arrange_legend(self) -> None:
        if not self.counts:
            return
        available = self.contentsRect().width()
        arrangement = (tuple(self.counts), self._digits, available)
        if self._arrangement == arrangement:
            return
        self._arrangement = arrangement
        # Reserve enough digits for the entire job so ticks don't move the labels.
        sample = 10**self._digits - 1
        width = max(
            self.labels[name].measure(sample, available) for name in self.counts
        )
        gap = self.legend.horizontalSpacing()
        capacity = max(1, (available + gap) // (width + gap))
        rows = ceil(len(self.counts) / capacity)
        columns = ceil(len(self.counts) / rows)
        for label in self.labels.values():
            self.legend.removeWidget(label)
        for column in range(max(columns, self.legend.columnCount())):
            self.legend.setColumnStretch(column, int(column < columns))
        for index, name in enumerate(self.counts):
            self.legend.addWidget(self.labels[name], *divmod(index, columns))

    def update_counts(
        self,
        *,
        total: int,
        original: int,
        skipped: int,
        generated: int,
        fallback: int,
        failed: int = 0,
        queued: int | None = None,
    ) -> None:
        generating = queued is not None
        self._digits = len(str(total))
        self.counts.clear()
        self.total.setVisible(not generating)
        self.total.setText(f"{total:,} {'line' if total == 1 else 'lines'}")
        for index, (segment, (caption, label), count) in enumerate(
            zip(
                self.segments,
                self.labels.items(),
                (original, skipped, generated, fallback, failed, queued or 0),
                strict=True,
            )
        ):
            visible = (
                count > 0 or caption in {"Generated audio", "Queued"}
                if generating
                else index < 4
            )
            if visible:
                self.counts[caption] = count
                label.set_count(count)
            label.setVisible(visible)
            segment.setToolTip(f"{caption} ({count:,})")
            self.bar.setStretch(index, count)
            segment.setVisible(count > 0)
        self._arrange_legend()
        self.show()
