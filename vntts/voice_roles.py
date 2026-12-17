"""Browse available voice roles without starting a preview or changing a voice."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, cast

from PySide6.QtCore import (
    QEvent,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QRect,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QFont,
    QFontMetrics,
    QHideEvent,
    QIcon,
    QKeyEvent,
    QPainter,
    QPalette,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from vntts.action_icons import action_icon
from vntts.async_ui import LatestTaskRunner
from vntts.game_content_importer import GameContentImportError, Reverse1999GameImporter
from vntts.role_portrait import role_icon, role_portraits
from vntts.voice_library import VoiceBinding
from vntts.voices import (
    CharacterVoiceRegistry,
    application_voice_library,
    find_default_voice_manifest,
    is_narrator,
    is_voice_library_reference_character,
    normalize_character_name,
    voice_binding_label,
    voice_source_label,
)

if TYPE_CHECKING:
    from vntts.pregeneration.jobs.setup import GameContent


def available_roles(
    registry: CharacterVoiceRegistry, bindings: Iterable[VoiceBinding]
) -> set[str]:
    return {
        *(binding.role for binding in bindings),
        *(
            voice.character
            for voice in registry.unique_voices()
            if not voice.character.startswith(
                ("Game narrator ", "Game voice ", "Game reference ")
            )
            and not is_voice_library_reference_character(voice.character)
            and voice_source_label(voice.character) == voice.character
        ),
    }


def character_names(roles: Iterable[str]) -> list[str]:
    names: dict[str, str] = {}
    for role in roles:
        identity = normalize_character_name(role)
        if identity and not is_narrator(role) and role.strip() != "???":
            name = role.strip()
            if len(name) > 2 and name[0] == name[-1] == '"':
                name = name[1:-1].strip()
            names.setdefault(identity, name)
    return sorted(names.values(), key=str.casefold)


class VoiceMode(StrEnum):
    AUTOMATIC = "Automatic"
    MANUAL = "Manual"
    NO_VOICE = "No voice"


@dataclass(frozen=True)
class CharacterEntry:
    name: str
    aliases: tuple[str, ...]
    recordings: int
    status: str
    mode: VoiceMode = VoiceMode.AUTOMATIC
    game_voice: bool = False

    @property
    def voice_details(self) -> str:
        if self.status:
            return f"{self.mode} · {self.status}"
        if self.game_voice:
            return f"{self.mode} · Game voice"
        if self.recordings:
            unit = "recording" if self.recordings == 1 else "recordings"
            return f"{self.mode} · {self.recordings} {unit}"
        return self.mode


def load_characters(
    manifest: str | None, content: GameContent | None = None
) -> tuple[list[CharacterEntry], str]:
    path = manifest or find_default_voice_manifest()
    warnings = []
    try:
        registry = (
            CharacterVoiceRegistry.from_file(path) if path else CharacterVoiceRegistry()
        )
    except OSError, ValueError:
        logging.getLogger(__name__).exception("Unable to load imported voice catalog")
        registry = CharacterVoiceRegistry()
        warnings.append("Could not load imported voices. Check Voice libraries.")
    bindings = application_voice_library().bindings()
    roles = available_roles(registry, bindings)
    game_voices: set[str] = set()
    if content is not None:
        for selection in content.selections:
            roles.update(selection.playback_speakers)
            roles.update(selection.speakers)
        if "reverse1999" in (content.provider_id, content.game_id):
            try:
                names, game_voices = Reverse1999GameImporter().cached_character_voices()
                roles.update(names)
            except GameContentImportError, OSError, ValueError:
                logging.getLogger(__name__).exception("Unable to load game voices")
                warnings.append("Could not load game voices. Refresh Stories to retry.")
    choices = {
        normalize_character_name(binding.role): binding
        for binding in bindings
        if binding.variant_key is None
    }
    counts = Counter(
        voice.donor_id for voice in registry.unique_voices() if voice.references
    )
    entries = []
    for name in character_names(roles):
        identity = normalize_character_name(name)
        match = registry.voices.get(identity)
        binding = choices.get(identity)
        recordings = counts[match.donor_id if match else f"character:{identity}"]
        if binding and binding.provenance.get("method") == "manual":
            mode = VoiceMode.MANUAL
        elif binding:
            mode = (
                VoiceMode.AUTOMATIC if binding.route == "voice" else VoiceMode.NO_VOICE
            )
        elif match or recordings or identity in game_voices:
            mode = VoiceMode.AUTOMATIC
        else:
            mode = VoiceMode.NO_VOICE
        label = voice_binding_label(binding)
        if mode == VoiceMode.NO_VOICE or (binding and binding.route == "narrator"):
            status = "Uses narrator"
        elif label:
            status = f"Uses {label}"
        else:
            status = ""
        entries.append(
            CharacterEntry(
                name,
                match.aliases if match else (),
                recordings,
                status,
                mode,
                game_voice=identity in game_voices and not match,
            )
        )
    return entries, " ".join(warnings)


class _CharacterDelegate(QStyledItemDelegate):
    """Keep the character, current voice and action readable at narrow widths."""

    def __init__(self, view: QListWidget) -> None:
        super().__init__(view)
        self.arrow = action_icon("chevron-right", view.palette())

    def sizeHint(
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> QSize:
        return QSize(240, max(54, option.fontMetrics.height() * 2 + 16))

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        entry = index.data(Qt.ItemDataRole.UserRole)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        palette = option.palette
        foreground = palette.color(
            QPalette.ColorRole.HighlightedText if selected else QPalette.ColorRole.Text
        )
        secondary = palette.color(
            QPalette.ColorRole.HighlightedText
            if selected
            else QPalette.ColorRole.WindowText
        )
        bounds = option.rect.adjusted(2, 2, -2, -2)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if selected or hovered:
            painter.setBrush(
                palette.brush(
                    QPalette.ColorRole.Highlight
                    if selected
                    else QPalette.ColorRole.AlternateBase
                )
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(bounds, 8, 8)
        icon = index.data(Qt.ItemDataRole.DecorationRole)
        icon.paint(painter, QRect(bounds.left() + 10, bounds.center().y() - 18, 36, 36))
        icon_mode = QIcon.Mode.Selected if selected else QIcon.Mode.Normal
        self.arrow.paint(
            painter,
            QRect(bounds.right() - 26, bounds.center().y() - 8, 16, 16),
            Qt.AlignmentFlag.AlignCenter,
            icon_mode,
        )
        left = bounds.left() + 58
        width = max(0, bounds.right() - left - 36)
        line = option.fontMetrics.height() + 2
        name_font = QFont(option.font)
        name_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(name_font)
        painter.setPen(foreground)
        painter.drawText(
            QRect(left, bounds.center().y() - line, width, line),
            Qt.AlignmentFlag.AlignVCenter,
            QFontMetrics(name_font).elidedText(
                entry.name, Qt.TextElideMode.ElideRight, width
            ),
        )
        painter.setFont(option.font)
        painter.setPen(secondary)
        painter.drawText(
            QRect(left, bounds.center().y() + 1, width, line),
            Qt.AlignmentFlag.AlignVCenter,
            option.fontMetrics.elidedText(
                entry.voice_details, Qt.TextElideMode.ElideRight, width
            ),
        )
        painter.restore()


class CharacterBrowser(QWidget):
    requested = Signal(str)

    def __init__(self, libraries: QPushButton) -> None:
        super().__init__()
        self._manifest: str | None = None
        self._content: GameContent | None = None
        self.entries: tuple[CharacterEntry, ...] = ()
        self.runner = LatestTaskRunner(self)
        self.runner.finished.connect(self._loaded)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        title = QLabel("Characters")
        title.setProperty("roleCaption", True)
        header.addWidget(title)
        self.count = QLabel()
        self.count.setProperty("roleCount", True)
        header.addWidget(self.count)
        header.addStretch()
        header.addWidget(libraries)
        layout.addLayout(header)
        self.warning = QLabel(wordWrap=True)
        self.warning.hide()
        layout.addWidget(self.warning)
        self.search = QLineEdit()
        self.search.setAccessibleName("Find character")
        self.search.setPlaceholderText("Search by name, alias or voice")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        self.search.returnPressed.connect(self._open_selected)
        self.filters = QWidget()
        filters_layout = QHBoxLayout(self.filters)
        filters_layout.setContentsMargins(0, 0, 0, 0)
        self.all_characters = QPushButton("All")
        self.mode_buttons = {mode: QPushButton(mode.value) for mode in VoiceMode}
        self.mode_buttons[VoiceMode.AUTOMATIC].setToolTip(
            "The app selects a voice from available recordings."
        )
        self.mode_buttons[VoiceMode.MANUAL].setToolTip(
            "You chose a voice for this character, including explicit narrator choices."
        )
        self.mode_buttons[VoiceMode.NO_VOICE].setToolTip(
            "No character voice is available. The narrator reads these lines."
        )
        self.filter_group = QButtonGroup(self)
        for button in (self.all_characters, *self.mode_buttons.values()):
            button.setCheckable(True)
            self.filter_group.addButton(button)
            filters_layout.addWidget(button)
        self.all_characters.setChecked(True)
        self.filter_group.buttonClicked.connect(self._filter)
        filters_layout.addWidget(self.search, 1)
        layout.addWidget(self.filters)
        self.characters = QListWidget()
        role_portraits().changed.connect(self._refresh_portraits)
        self._character_delegate = _CharacterDelegate(self.characters)
        self.characters.setItemDelegate(self._character_delegate)
        self.characters.setMouseTracking(True)
        self.characters.setProperty("voiceRoles", True)
        self.characters.setAccessibleName("Characters")
        self.characters.setIconSize(QSize(36, 36))
        self.characters.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.characters.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.characters.setCursor(Qt.CursorShape.PointingHandCursor)
        self.characters.itemClicked.connect(self._open_selected)
        self.characters.installEventFilter(self)
        layout.addWidget(self.characters, 1)
        self.empty = QLabel(wordWrap=True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.empty, 1)
        self._message("Loading characters…")

    def set_manifest(self, manifest: str | None) -> None:
        if self._manifest != manifest:
            self._manifest = manifest
            self.all_characters.setChecked(True)
            self.search.clear()
            self.entries = ()
            self.characters.clear()
            if self.isVisible():
                self._refresh()

    def set_game_content(self, content: GameContent | None) -> None:
        self._content = content
        self.entries = ()
        self.characters.clear()
        if self.isVisible():
            self._refresh()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._refresh()

    def hideEvent(self, event: QHideEvent) -> None:
        self.runner.cancel()
        super().hideEvent(event)

    def _refresh(self) -> None:
        if not self.characters.count():
            self.warning.hide()
            self._message("Loading characters…")
        self.runner.start(load_characters, self._manifest, self._content)

    def _message(self, text: str) -> None:
        self.empty.setText(text)
        self.empty.setVisible(bool(text))
        self.characters.setVisible(not text)
        self.search.setVisible(bool(self.characters.count()))
        self.count.setVisible(bool(self.characters.count()))
        self.filters.setVisible(bool(self.characters.count()))

    def _loaded(self, result: object, error: Exception | None) -> None:
        current = self.characters.currentItem()
        previous = current.data(Qt.ItemDataRole.UserRole).name if current else None
        self.characters.clear()
        self.entries = ()
        if error:
            self.warning.hide()
            self._message(
                "Could not load characters. Check the voice library and try again."
            )
            return
        entries, warning = cast(tuple[list[CharacterEntry], str], result)
        self.entries = tuple(entries)
        self.warning.setText(warning)
        self.warning.setVisible(bool(warning))
        for entry in entries:
            item = QListWidgetItem(f"{entry.name} · {entry.voice_details}")
            details = [entry.voice_details]
            if entry.aliases:
                details.append("Also known as " + ", ".join(entry.aliases))
            item.setIcon(role_icon(entry.name, size=36))
            item.setData(Qt.ItemDataRole.UserRole, entry)
            description = " · ".join([entry.name, *details])
            item.setToolTip(description + "\nOpen to listen to or change this voice")
            item.setData(Qt.ItemDataRole.AccessibleTextRole, description)
            self.characters.addItem(item)
            if entry.name == previous:
                self.characters.setCurrentItem(item)
        counts = Counter(entry.mode for entry in entries)
        for mode, button in self.mode_buttons.items():
            button.setText(f"{mode} ({counts[mode]})")
        self._filter()

    def _refresh_portraits(self) -> None:
        for row in range(self.characters.count()):
            item = self.characters.item(row)
            item.setIcon(role_icon(item.data(Qt.ItemDataRole.UserRole).name, size=36))

    def _filter(self) -> None:
        query = self.search.text().strip().casefold()
        mode = next(
            (mode for mode, button in self.mode_buttons.items() if button.isChecked()),
            None,
        )
        matches = []
        for index in range(self.characters.count()):
            item = self.characters.item(index)
            entry = item.data(Qt.ItemDataRole.UserRole)
            match = (mode is None or entry.mode == mode) and (
                not query
                or any(
                    query in name.casefold()
                    for name in (entry.name, *entry.aliases, entry.voice_details)
                )
            )
            item.setHidden(not match)
            if match:
                matches.append(item)
        self.count.setText(str(len(matches)))
        if not self.characters.count():
            self._message(
                "No characters available"
                if self.warning.text()
                else "No characters yet. Import a game in Stories or add a voice library."
            )
        elif not matches:
            self._message(
                "No matching characters"
                if query
                else "No manual choices yet. Open a character to choose a voice."
                if mode == VoiceMode.MANUAL
                else "All characters have a voice."
                if mode == VoiceMode.NO_VOICE
                else "No automatic voices available."
            )
        else:
            self._message("")
            if self.characters.currentItem() not in matches:
                self.characters.setCurrentItem(matches[0])

    def _open_selected(self) -> None:
        item = self.characters.currentItem()
        if item and not item.isHidden():
            self.requested.emit(item.data(Qt.ItemDataRole.UserRole).name)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.characters and event.type() == QEvent.Type.PaletteChange:
            self._character_delegate.arrow = action_icon(
                "chevron-right", self.characters.palette()
            )
        if (
            watched is self.characters
            and isinstance(event, QKeyEvent)
            and event.type() == QEvent.Type.KeyPress
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        ):
            self._open_selected()
            return True
        return super().eventFilter(watched, event)
