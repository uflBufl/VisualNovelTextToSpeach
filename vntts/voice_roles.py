"""Browse available voice roles without starting a preview or changing a voice."""

import logging
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtGui import QHideEvent, QIcon, QKeyEvent, QShowEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from vntts.async_ui import LatestTaskRunner
from vntts.role_portrait import role_portrait
from vntts.voice_library import VoiceBinding
from vntts.voices import (
    CharacterVoiceRegistry,
    application_voice_library,
    find_default_voice_manifest,
    is_narrator,
    is_voice_library_reference_character,
    normalize_character_name,
    voice_source_label,
)


def available_roles(
    registry: CharacterVoiceRegistry, bindings: Iterable[VoiceBinding]
) -> set[str]:
    return {
        *(binding.role for binding in bindings),
        *(
            voice.character
            for voice in registry.unique_voices()
            if not voice.character.startswith(("Game narrator ", "Game voice "))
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


@dataclass(frozen=True)
class CharacterEntry:
    name: str
    aliases: tuple[str, ...]
    recordings: int
    status: str


def load_characters(manifest: str | None) -> tuple[list[CharacterEntry], str]:
    path = manifest or find_default_voice_manifest()
    warning = ""
    try:
        registry = (
            CharacterVoiceRegistry.from_file(path) if path else CharacterVoiceRegistry()
        )
    except OSError, ValueError:
        logging.getLogger(__name__).exception("Unable to load imported voice catalog")
        registry = CharacterVoiceRegistry()
        warning = "Could not load imported voices. Check Voice libraries."
    bindings = application_voice_library().bindings()
    routes = {
        normalize_character_name(binding.role): binding.route
        for binding in bindings
        if binding.variant_key is None
    }
    counts = Counter(
        voice.donor_id for voice in registry.unique_voices() if voice.references
    )
    entries = []
    for name in character_names(available_roles(registry, bindings)):
        identity = normalize_character_name(name)
        match = registry.voices.get(identity)
        entries.append(
            CharacterEntry(
                name,
                match.aliases if match else (),
                counts[match.donor_id if match else f"character:{identity}"],
                {"narrator": "Uses narrator", "voice": "Saved voice"}.get(
                    routes.get(identity, ""), ""
                ),
            )
        )
    return entries, warning


class CharacterBrowser(QWidget):
    requested = Signal(str)

    def __init__(self, libraries: QPushButton) -> None:
        super().__init__()
        self._manifest: str | None = None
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
        self.search.setPlaceholderText("Find a character by name or alias")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        self.search.returnPressed.connect(self._open_selected)
        layout.addWidget(self.search)
        self.characters = QListWidget()
        self.characters.setProperty("voiceRoles", True)
        self.characters.setAccessibleName("Characters")
        self.characters.setIconSize(QSize(32, 32))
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
            self.search.clear()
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
        self.runner.start(load_characters, self._manifest)

    def _message(self, text: str) -> None:
        self.empty.setText(text)
        self.empty.setVisible(bool(text))
        self.characters.setVisible(not text)
        self.search.setVisible(bool(self.characters.count()))
        self.count.setVisible(bool(self.characters.count()))

    def _loaded(self, result: object, error: Exception | None) -> None:
        current = self.characters.currentItem()
        previous = current.data(Qt.ItemDataRole.UserRole).name if current else None
        self.characters.clear()
        if error:
            self.warning.hide()
            self._message(
                "Could not load characters. Check the voice library and try again."
            )
            return
        entries, warning = cast(tuple[list[CharacterEntry], str], result)
        self.warning.setText(warning)
        self.warning.setVisible(bool(warning))
        for entry in entries:
            portrait = role_portrait(entry.name, None, None, size=32)
            icon = QIcon(portrait)
            icon.addPixmap(portrait, QIcon.Mode.Selected)
            details = []
            if entry.status:
                details.append(entry.status)
            if entry.recordings > 1:
                details.append(f"{entry.recordings} recordings")
            item = QListWidgetItem("   ·   ".join([entry.name, *details]))
            item.setIcon(icon)
            item.setData(Qt.ItemDataRole.UserRole, entry)
            item.setToolTip(f"Listen to or change the voice for {entry.name}")
            self.characters.addItem(item)
            if entry.name == previous:
                self.characters.setCurrentItem(item)
        self._filter()

    def _filter(self) -> None:
        query = self.search.text().strip().casefold()
        matches = []
        for index in range(self.characters.count()):
            item = self.characters.item(index)
            entry = item.data(Qt.ItemDataRole.UserRole)
            match = any(
                query in name.casefold() for name in (entry.name, *entry.aliases)
            )
            item.setHidden(not match)
            if match:
                matches.append(item)
        self.count.setText(str(len(matches)))
        if not self.characters.count():
            self._message(
                "No saved character voices"
                if self.warning.text()
                else "No characters yet. Add a voice library or choose voices while preparing a story."
            )
        elif not matches:
            self._message("No matching characters")
        else:
            self._message("")
            if self.characters.currentItem() not in matches:
                self.characters.setCurrentItem(matches[0])

    def _open_selected(self) -> None:
        item = self.characters.currentItem()
        if item and not item.isHidden():
            self.requested.emit(item.data(Qt.ItemDataRole.UserRole).name)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            watched is self.characters
            and isinstance(event, QKeyEvent)
            and event.type() == QEvent.Type.KeyPress
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        ):
            self._open_selected()
            return True
        return super().eventFilter(watched, event)
