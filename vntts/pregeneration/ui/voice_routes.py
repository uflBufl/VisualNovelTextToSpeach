"""Character routing rows and the voice list layout."""

from dataclasses import dataclass
from pathlib import Path
from typing import cast

from PySide6.QtCore import (
    QEvent,
    QObject,
    QSize,
    Qt,
    QTimer,
)
from PySide6.QtGui import QIcon, QResizeEvent
from PySide6.QtWidgets import (
    QGridLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QStyle,
    QWidget,
)

from vntts.content_revision import SourceSignature, reusable_file_signature
from vntts.document_identity import sha256_file
from vntts.pregeneration.jobs.voices import VoiceGroup
from vntts.role_portrait import role_portrait
from vntts.speech.voice_candidate import VoiceCandidate
from vntts.voices import normalize_character_name, voice_source_label


@dataclass(frozen=True)
class VoiceRouteRow:
    """Visible and accessible data for one character, independent of the plan."""

    group_id: str
    character: str
    routing_role: str
    route: str
    columns: tuple[str, str, str, str, str]
    reference_details: str
    suggested_link: bool
    portrait_image: str | None
    portrait_image_sha256: str | None
    portrait_revision: SourceSignature | str | None

    def item(self) -> QListWidgetItem:
        display_role, voice, status, lines, _explanation = self.columns
        attention = self.route == "needs-audition"
        prefix = (
            "REVIEW VOICE: "
            if attention
            else "POSSIBLE SAME PERSON: "
            if self.suggested_link
            else ""
        )
        item = QListWidgetItem(
            f"{prefix}{display_role} -> {voice} | {status} | {lines} "
            f"line{'s' if lines != '1' else ''}\n{self.reference_details}"
        )
        if prefix:
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            action = (
                "Select this role and click Change voice to choose a "
                "character voice. Continuing without a choice uses Narrator."
                if attention
                else "Optional: open More actions and choose Link same person."
            )
            item.setData(Qt.ItemDataRole.AccessibleDescriptionRole, action)
        item.setData(Qt.ItemDataRole.UserRole, self.routing_role)
        item.setData(int(Qt.ItemDataRole.UserRole) + 1, self.group_id)
        item.setData(int(Qt.ItemDataRole.UserRole) + 2, self.columns)
        item.setData(int(Qt.ItemDataRole.UserRole) + 3, self.reference_details)
        item.setData(int(Qt.ItemDataRole.UserRole) + 4, self.route)
        item.setIcon(
            QIcon(
                role_portrait(
                    self.character,
                    self.portrait_image,
                    self.portrait_image_sha256,
                    size=34,
                )
            )
        )
        return item


def voice_route_row(
    group: VoiceGroup,
    *,
    status: str,
    suggested_link: bool,
    narrator: str | None,
    saved_narrator: bool,
) -> VoiceRouteRow:
    routing_role = group.routing_role or group.character
    display_role = (
        f"{routing_role} (same person as {group.character})"
        if normalize_character_name(routing_role)
        != normalize_character_name(group.character)
        else group.character
    )
    lines = len(group.line_ids)
    if group.route in {"needs-audition", "narrator"}:
        route = "Narrator required" if narrator is None else f"Narrator ({narrator})"
    else:
        route = group.source_character or group.source_speaker or "No voice"
    candidate = next(
        (
            value
            for value in (*group.candidate_inventory, group.narrator_candidate)
            if value is not None and value.source_id == group.source_id
        ),
        None,
    )
    if route.startswith("Player candidate "):
        route = voice_source_label(route)
    explanation = (
        "Choose a narrator voice before generation"
        if group.route in {"narrator", "needs-audition"} and narrator is None
        else _voice_resolution_label(group.resolution)
    )
    reference = _voice_reference_details(group, candidate, explanation, saved_narrator)
    reference_details = f"{display_role}: {reference}" if reference else display_role
    # Portraits can disappear or be replaced without changing the voice plan.
    revision = None
    if group.portrait_image and group.portrait_image_sha256:
        path = Path(group.portrait_image)
        try:
            revision = reusable_file_signature(path) or sha256_file(path)
        except OSError:
            pass
    return VoiceRouteRow(
        group.group_id,
        group.character,
        routing_role,
        group.route,
        (display_role, route, status, str(lines), explanation),
        reference_details,
        suggested_link,
        group.portrait_image,
        group.portrait_image_sha256,
        revision,
    )


def _voice_reference_details(
    group: VoiceGroup,
    candidate: VoiceCandidate | None,
    explanation: str,
    saved_narrator: bool,
) -> str:
    if group.route in {"narrator", "needs-audition"}:
        if not saved_narrator:
            return ""
        candidate = group.narrator_candidate
        references = len(candidate.reference_sha256s) if candidate is not None else 0
    else:
        references = len(group.reference_sha256s)
    duration = (
        f", {candidate.reference_duration_seconds:.1f} s total"
        if candidate is not None and candidate.reference_duration_seconds is not None
        else ""
    )
    return (
        f"{references} reference recording{'s' if references != 1 else ''}{duration}. {explanation}".rstrip()
        if references
        else explanation
    )


def _voice_resolution_label(resolution: str) -> str:
    return {
        "ambiguous-voice-evidence": "Several plausible game voices; choose one to replace Narrator fallback",
        "automatic-narrator-fallback": "No usable character voice; using narrator",
        "linked-reference-needs-preview": "Only a reference under another name is available; preview it before use",
    }.get(resolution, "")


class VoiceRouteList(QListWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setProperty("voiceRoutes", True)
        self.header = QWidget()
        self._columns = self.column_layout(self.header)
        for column, title in enumerate(
            ("Character", "Voice", "Preview", "Selected by", "Lines")
        ):
            label = QLabel(title)
            font = label.font()
            font.setBold(True)
            label.setFont(font)
            if column == 2:
                label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self._preview_heading = label
            elif column == 4:
                label.setAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                self._lines_heading = label
            else:
                label.setWordWrap(True)
                label.setSizePolicy(
                    QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
                )
            self._columns.addWidget(label, 0, column)
        self._row_resize_timer = QTimer(self)
        self._row_resize_timer.setSingleShot(True)
        self._row_resize_timer.timeout.connect(self.resize_rows)

    @staticmethod
    def column_layout(parent: QWidget) -> QGridLayout:
        layout = QGridLayout(parent)
        layout.setHorizontalSpacing(12)
        for column, stretch in enumerate((3, 3, 0, 2, 1)):
            layout.setColumnStretch(column, stretch)
        return layout

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.LayoutRequest:
            # A batch of cards can post one request per row in the same event turn.
            self._row_resize_timer.start()
        if event.type() in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonDblClick,
        ):
            group_id = watched.property("voice_group_id")
            for row in range(self.count()):
                item = self.item(row)
                if item.data(int(Qt.ItemDataRole.UserRole) + 1) == group_id:
                    self.setCurrentItem(item)
                    self.setFocus(Qt.FocusReason.MouseFocusReason)
                    if event.type() == QEvent.Type.MouseButtonDblClick:
                        self.itemDoubleClicked.emit(item)
                        return True
                    break
        return super().eventFilter(watched, event)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.resize_rows()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self.resize_rows()

    def resize_rows(self) -> None:
        self._row_resize_timer.stop()
        if not self.count() or (first := self.itemWidget(self.item(0))) is None:
            return
        viewport = self.viewport().geometry()
        # Qt starts each item widget just after its portrait. Every role has
        # the same square thumbnail, including roles without an image.
        padding = self.style().pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin) + 1
        insets = []
        for row in range(self.count()):
            icon = self.item(row).icon()
            inset = (
                0
                if icon.isNull()
                else icon.actualSize(self.iconSize()).width() + 2 * padding
            )
            insets.append(inset)
        portrait = max(insets)
        horizontal, vertical = 10, 6
        self._columns.setContentsMargins(
            viewport.left() + portrait + horizontal,
            0,
            self.width() - viewport.right() - 1 + horizontal,
            0,
        )
        button = first.findChild(QPushButton, "voice_preview_button")
        assert button is not None
        metrics = button.fontMetrics()
        text_width = max(metrics.horizontalAdvance(text) for text in ("Play", "Stop"))
        preview_width = max(
            self._preview_heading.sizeHint().width(),
            button.sizeHint().width()
            - metrics.horizontalAdvance(button.text())
            + text_width,
        )
        lines_width = self._lines_heading.sizeHint().width()
        self._columns.setColumnMinimumWidth(2, preview_width)
        row_floor = max(self.fontMetrics().height(), button.sizeHint().height())
        if portrait:
            row_floor = max(row_floor, self.iconSize().height())
        ordinary_height = row_floor + 2 * vertical
        for row, inset in enumerate(insets):
            item = self.item(row)
            card = self.itemWidget(item)
            if card is not None and (layout := card.layout()) is not None:
                grid = cast(QGridLayout, layout)
                grid.setContentsMargins(
                    horizontal + portrait - inset, vertical, horizontal, vertical
                )
                for column, minimum in ((2, preview_width), (4, lines_width)):
                    if grid.columnMinimumWidth(column) != minimum:
                        grid.setColumnMinimumWidth(column, minimum)
                height = max(
                    layout.totalHeightForWidth(viewport.width() - inset),
                    ordinary_height,
                )
                hint = QSize(viewport.width(), height)
                if hint != item.sizeHint():
                    item.setSizeHint(hint)
        self.setMinimumHeight(4 * ordinary_height + 2 * self.frameWidth())
