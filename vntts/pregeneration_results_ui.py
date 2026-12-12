"""Segmented status summary for Stories audio."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget


class StoryGenerationSummary(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setProperty("storyDetails", True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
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

        self.legend = QGridLayout()
        self.legend.setVerticalSpacing(2)
        self.values: dict[str, QLabel] = {}
        self.segments: list[QWidget] = []
        self.captions: list[QLabel] = []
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
            ("Failed", "#c86564", "Lines whose recordings still need recovery."),
            ("Queued", "#626972", "Lines waiting for a generated recording."),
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
            column = len(self.values)
            self.values[caption] = number
            label = QLabel(caption, wordWrap=True)
            label.setToolTip(hint)
            self.legend.addWidget(number, 0, column)
            self.legend.addWidget(label, 1, column, Qt.AlignmentFlag.AlignTop)
            self.captions.append(label)
        layout.addLayout(self.legend)
        self.hide()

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
        self.total.setVisible(not generating)
        self.total.setText(f"{total:,} {'line' if total == 1 else 'lines'}")
        for index, (segment, caption_label, (caption, number), count) in enumerate(
            zip(
                self.segments,
                self.captions,
                self.values.items(),
                (original, skipped, generated, fallback, failed, queued or 0),
                strict=True,
            )
        ):
            visible = (
                count > 0 or caption in {"Generated audio", "Queued"}
                if generating
                else index < 4
            )
            self.legend.setColumnStretch(index, int(visible))
            caption_label.setVisible(visible)
            number.setVisible(visible)
            number.setText(f"{count:,}" if visible else "")
            segment.setToolTip(f"{caption} ({count:,})")
            self.bar.setStretch(index, count)
            segment.setVisible(count > 0)
        self.show()
