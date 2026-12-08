"""Compact coverage summary for saved Stories audio."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget


class StoryGenerationSummary(QWidget):
    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.total = QLabel()
        self.total.setStyleSheet("font-weight: 600")
        layout.addWidget(self.total)

        bar = QWidget()
        bar.setFixedHeight(7)
        self.bar = QHBoxLayout(bar)
        self.bar.setContentsMargins(0, 0, 0, 0)
        self.bar.setSpacing(0)
        layout.addWidget(bar)

        legend = QHBoxLayout()
        self.values: dict[str, QLabel] = {}
        self.segments: list[QWidget] = []
        for caption, color, hint in (
            ("Game audio", "#618da7", "Original recordings from the game."),
            (
                "Skipped audio events",
                "palette(mid)",
                "Sound-only events with no spoken text or available game audio.",
            ),
            ("Generated audio", "#629d55", "Recordings saved by VNTTS."),
            (
                "Fallback to live TTS",
                "#c9934e",
                "Lines VNTTS will synthesize during reading.",
            ),
        ):
            segment = QWidget()
            segment.setStyleSheet(f"background-color: {color}")
            segment.setToolTip(caption)
            self.bar.addWidget(segment)
            self.segments.append(segment)

            number = QLabel()
            number.setStyleSheet(
                f"font-weight: 600; border-left: 3px solid {color}; padding-left: 5px"
            )
            number.setAccessibleName(caption)
            number.setAccessibleDescription(hint)
            number.setToolTip(hint)
            self.values[caption] = number
            label = QLabel(caption, wordWrap=True)
            label.setToolTip(hint)
            metric = QVBoxLayout()
            metric.setSpacing(2)
            metric.addWidget(number)
            metric.addWidget(label)
            metric.setAlignment(Qt.AlignmentFlag.AlignTop)
            legend.addLayout(metric, 1)
        layout.addLayout(legend)
        self.hide()

    def update_counts(
        self,
        *,
        total: int,
        original: int,
        skipped: int,
        generated: int,
        fallback: int,
    ) -> None:
        self.total.setText(f"{total:,} {'line' if total == 1 else 'lines'}")
        for index, (segment, (caption, label), count) in enumerate(
            zip(
                self.segments,
                self.values.items(),
                (original, skipped, generated, fallback),
                strict=True,
            )
        ):
            label.setText(f"{count:,}")
            segment.setToolTip(f"{caption} ({count:,})")
            self.bar.setStretch(index, count)
            segment.setVisible(count > 0)
        self.show()
