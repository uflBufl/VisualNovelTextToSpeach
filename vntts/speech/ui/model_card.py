"""Presentation of one concrete speech model in the shared Qt catalog."""

import re
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QAction, QFont, QPalette
from PySide6.QtWidgets import (
    QBoxLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from vntts.action_icons import set_action_icon
from vntts.section_button import FlatButton

if TYPE_CHECKING:
    from vntts.speech.catalog import SpeechModelDetails, SpeechModelThroughput


def catalog_title(text: str) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setForegroundRole(QPalette.ColorRole.Text)
    font = label.font()
    font.setPointSizeF(font.pointSizeF() * 1.15)
    font.setWeight(QFont.Weight.DemiBold)
    label.setFont(font)
    return label


def _caption(text: str, *, wrap: bool = True) -> QLabel:
    label = QLabel(text, wordWrap=wrap)
    label.setTextFormat(Qt.TextFormat.PlainText)
    font = label.font()
    if font.pointSizeF() > 0:
        font.setPointSizeF(max(9, font.pointSizeF() - 1))
    label.setFont(font)
    return label


def _voices(backend: str, voices: str) -> tuple[str, bool]:
    if voices.endswith(" voices"):
        return voices.removesuffix(" voices") + " built-in voices", True
    if voices == "1 narrator":
        return "1 built-in narrator", True
    if backend == "zonos3-mini":
        return "Generated voice", True
    if voices == "None":
        return "Recording required", False
    return "Built-in voices unknown", False


def _metric(model: str, field: str, value: str, caption: str, tip: str) -> QWidget:
    cell = QWidget()
    layout = QVBoxLayout(cell)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    number = QLabel(value)
    number.setForegroundRole(QPalette.ColorRole.Text)
    font = number.font()
    font.setWeight(QFont.Weight.DemiBold)
    number.setFont(font)
    number.setAccessibleDescription(f"{model}, {field}")
    for label in (number, _caption(caption)):
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setToolTip(tip)
        layout.addWidget(label)
    return cell


class _LicenseLink(QLabel):
    def __init__(self, url: str) -> None:
        super().__init__(f'<a href="{url}">License</a>')
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setOpenExternalLinks(True)
        self.setTextInteractionFlags(
            self.textInteractionFlags()
            | Qt.TextInteractionFlag.LinksAccessibleByKeyboard
        )

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange:
            # Qt resolves the link color when it builds the rich-text document.
            markup = self.text()
            self.clear()
            self.setText(markup)


class ModelCard(QFrame):
    """Keep assignment and installation controls alive across sort and reflow."""

    def __init__(
        self,
        backend: str,
        name: str,
        data: "SpeechModelDetails",
        timing: "SpeechModelThroughput | None",
        system_ram_gib: float,
    ) -> None:
        super().__init__()
        self.setProperty("modelCard", True)
        self.setAccessibleName(name)
        self.sort_values = {
            "time": timing.seconds_per_audio_minute if timing else None,
            "memory": data.memory.loaded_gib if data.memory else None,
        }
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._body = QVBoxLayout(self)
        self._body.setContentsMargins(13, 10, 13, 10)
        self._body.setSpacing(8)
        self._main = QHBoxLayout()
        self._main.setSpacing(10)
        self._body.addLayout(self._main)

        self.identity = QWidget()
        identity = QHBoxLayout(self.identity)
        identity.setContentsMargins(0, 0, 0, 0)
        identity.setSpacing(10)
        self.mark = QLabel(name[:1].upper())
        self.mark.setProperty("modelMark", backend)
        self.mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        font = self.mark.font()
        font.setWeight(QFont.Weight.DemiBold)
        font.setPixelSize(19)
        self.mark.setFont(font)
        self.mark.setFixedSize(38, 38)
        identity.addWidget(self.mark, 0, Qt.AlignmentFlag.AlignTop)
        self._summary = QVBoxLayout()
        self._summary.setSpacing(4)
        identity.addLayout(self._summary, 1)
        self._add_title(name)
        hardware = data.hardware.partition(" (")[0]
        voices, self.without_recording = _voices(backend, data.built_in_voices)
        self.metadata = tuple(
            _caption(value) for value in (data.languages, hardware, voices)
        )
        self._metadata_row = QHBoxLayout()
        self._metadata_row.setSpacing(12)
        for field in self.metadata:
            # Copyable wrapping labels ignore their preferred horizontal size.
            self._metadata_row.addWidget(field, field.sizeHint().width())
        self._summary.addLayout(self._metadata_row)
        if data.custom_model:
            self._summary.addWidget(_caption(data.custom_model))
        self._main.addWidget(self.identity, 1)

        self.speed = _metric(
            name,
            "Time for 1 min of audio",
            f"{timing.seconds_per_audio_minute:g} s" if timing else "—",
            "per min of audio",
            f"Measured on {timing.hardware}. Benchmark input: {timing.voice}"
            if timing
            else "Generation time has not been measured on this platform.",
        )
        memory = data.memory
        tip = (
            memory.source
            if memory
            else "Loaded memory is unmeasured for this model and runtime."
        )
        if memory and memory.startup_peak_gib is not None:
            tip += f" Loading peaked at ~{memory.startup_peak_gib:g} GiB."
        self.memory = _metric(
            name,
            "Loaded memory",
            f"~{memory.loaded_gib:g} GiB" if memory else "—",
            memory.pool if memory else "Loaded memory",
            tip,
        )
        self.files = QWidget()
        actions = QVBoxLayout(self.files)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(3)
        self.download = QPushButton("Download")
        set_action_icon(self.download, "download")
        self.manage = QPushButton("Manage")
        self.remove = QAction("Remove…", self.manage)
        set_action_icon(self.remove, "trash-2")
        for button in (self.download, self.manage):
            button.setAutoDefault(False)
            button.setAccessibleName(f"{button.text()} {name}")
            actions.addWidget(button)
        size = _caption(data.size if data.size != "Unknown" else "Size unknown")
        size.setAlignment(Qt.AlignmentFlag.AlignCenter)
        size.setAccessibleName(f"{name}, model files: {size.text()}")
        actions.addWidget(size)
        self._metrics = QHBoxLayout()
        self._metrics.setSpacing(10)
        for column in (self.speed, self.memory, self.files):
            self._metrics.addWidget(column, 0, Qt.AlignmentFlag.AlignVCenter)
        self._main.addLayout(self._metrics)

        self.status = _caption("")
        self._summary.addWidget(self.status)
        self._extra = QVBoxLayout()
        self._extra.setSpacing(7)
        self._body.addLayout(self._extra)
        if data.setup_notice:
            self._extra.addWidget(_caption(data.setup_notice))
        if (
            memory
            and memory.pool != "VRAM"
            and system_ram_gib
            and system_ram_gib - memory.loaded_gib < 2
        ):
            self._extra.addWidget(_caption("May leave little memory for other apps"))
        if data.attribution and data.license_url:
            self._add_credit(data.attribution, data.license_url)
        notes = []
        if data.voice_notes:
            notes.append(data.voice_notes)
        elif data.voice_cloning == "Optional download":
            notes.append(
                "Voice cloning is an optional download that requires Hugging Face sign-in."
            )
        if hardware != data.hardware:
            notes.append(data.hardware)
        self.details = _caption("\n".join(notes))
        self.details.hide()
        self.info.setVisible(bool(notes))
        self.info.toggled.connect(self.details.setVisible)
        self._extra.addWidget(self.details)

    def _add_title(self, name: str) -> None:
        # Preserve the full catalog label for accessible names and actions.
        match = re.fullmatch(r"(.+) (?:\((.+)\)|(18M|v\d+(?:\.\d+)*))", name)
        title = match[1] if match else name
        variant = (match[2] or match[3]) if match else ""
        row = QHBoxLayout()
        row.setSpacing(6)
        self.title = catalog_title(title)
        row.addWidget(self.title)
        self.variant = _caption(variant, wrap=False)
        self.variant.setProperty("modelVariant", True)
        row.addWidget(self.variant, 0, Qt.AlignmentFlag.AlignVCenter)
        if not variant:
            self.variant.hide()
        self.info = FlatButton("")
        self.info.setProperty("modelInfo", True)
        self.info.setCheckable(True)
        self.info.setAccessibleName(f"Details for {name}")
        self.info.setToolTip("Show or hide model details")
        set_action_icon(self.info, "info")
        row.addWidget(self.info)
        row.addStretch()
        self._summary.addLayout(row)

    def _add_credit(self, attribution: str, url: str) -> None:
        credit = QHBoxLayout()
        credit.setSpacing(10)
        credit.addWidget(_caption(attribution, wrap=False))
        link = _LicenseLink(url)
        credit.addWidget(link)
        credit.addStretch()
        self._extra.addLayout(credit)

    def add_option(self, widget: QWidget) -> None:
        self._summary.addWidget(widget)

    def wide_identity_width(self) -> int:
        # A long custom model path may wrap. The title, metadata and role
        # controls determine when to move the metrics below the identity.
        text = sum(field.sizeHint().width() for field in self.metadata)
        text += (len(self.metadata) - 1) * self._metadata_row.spacing()
        margins = self._body.contentsMargins()
        return (
            margins.left()
            + margins.right()
            + 2 * self.frameWidth()
            + max(
                self.identity.minimumSizeHint().width(),
                self.mark.width() + self._main.spacing() + text,
            )
            + self._main.spacing()
            + self._metrics.spacing()
            * (int(not self.speed.isHidden()) + int(not self.memory.isHidden()))
        )

    def arrange(self, compact: bool, widths: tuple[int, int, int]) -> None:
        self._main.setDirection(
            QBoxLayout.Direction.TopToBottom
            if compact
            else QBoxLayout.Direction.LeftToRight
        )
        self._extra.setContentsMargins(0 if compact else 48, 0, 0, 0)
        for i, (column, width) in enumerate(
            zip((self.speed, self.memory, self.files), widths, strict=True)
        ):
            stretch = compact and column is not self.files
            column.setMinimumWidth(0 if stretch else width)
            self._metrics.setStretch(i, int(stretch))
