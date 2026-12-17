import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QPushButton

from vntts.voice_library import VoiceBinding, VoiceLibrary
from vntts.voice_roles import (
    CharacterBrowser,
    CharacterEntry,
    VoiceMode,
    load_characters,
)
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class CharacterBrowserTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.browser = CharacterBrowser(QPushButton("Voice libraries"))
        self.addCleanup(self.browser.deleteLater)
        self.browser._loaded(
            (
                [
                    CharacterEntry(
                        "Alice", ("The traveler",), 3, "Uses narrator", VoiceMode.MANUAL
                    ),
                    CharacterEntry("Bob", (), 1, "Original character voice"),
                    CharacterEntry("Carol", (), 1, "Uses Alice", VoiceMode.MANUAL),
                    CharacterEntry(
                        "Intern", (), 0, "Uses narrator", VoiceMode.NO_VOICE
                    ),
                ],
                "",
            ),
            None,
        )

    def visible_names(self):
        return [
            self.browser.characters.item(index).data(Qt.ItemDataRole.UserRole).name
            for index in range(self.browser.characters.count())
            if not self.browser.characters.item(index).isHidden()
        ]

    def test_manual_filter_combines_with_alias_and_current_voice_search(self):
        self.browser.mode_buttons[VoiceMode.MANUAL].click()
        self.assertEqual(self.visible_names(), ["Alice", "Carol"])
        self.browser.search.setText("traveler")
        self.assertEqual(self.visible_names(), ["Alice"])
        self.browser.search.setText("narrator")
        self.assertEqual(self.visible_names(), ["Alice"])
        self.browser.search.setText("alice")
        self.assertEqual(self.visible_names(), ["Alice", "Carol"])
        self.browser.search.setText("bob")
        self.assertEqual(self.visible_names(), [])
        self.assertEqual(self.browser.empty.text(), "No matching characters")
        self.browser.all_characters.click()
        self.assertEqual(self.visible_names(), ["Bob"])

    def test_modes_partition_all_characters_and_allow_opening_unvoiced_roles(self):
        opened = Mock()
        self.browser.requested.connect(opened)
        for mode, names in (
            (VoiceMode.AUTOMATIC, ["Bob"]),
            (VoiceMode.MANUAL, ["Alice", "Carol"]),
            (VoiceMode.NO_VOICE, ["Intern"]),
        ):
            button = self.browser.mode_buttons[mode]
            self.assertEqual(button.text(), f"{mode} ({len(names)})")
            button.click()
            self.assertEqual(self.visible_names(), names)
            self.assertEqual(self.browser.count.text(), str(len(names)))
        self.browser._open_selected()
        opened.assert_called_once_with("Intern")
        self.browser.all_characters.click()
        self.assertEqual(self.visible_names(), ["Alice", "Bob", "Carol", "Intern"])

    def test_enter_opens_visible_character_and_never_opens_hidden_selection(self):
        opened = Mock()
        self.browser.requested.connect(opened)
        self.browser.search.setText("carol")
        event = QKeyEvent(
            QKeyEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier
        )
        self.assertTrue(self.browser.eventFilter(self.browser.characters, event))
        opened.assert_called_once_with("Carol")
        self.browser.search.setText("missing")
        self.browser._open_selected()
        opened.assert_called_once()

    def test_refresh_preserves_search_filter_and_selection(self):
        self.browser.mode_buttons[VoiceMode.MANUAL].click()
        self.browser.search.setText("alice")
        self.browser.characters.setCurrentRow(2)
        entries = [
            self.browser.characters.item(index).data(Qt.ItemDataRole.UserRole)
            for index in range(self.browser.characters.count())
        ]
        self.browser._loaded((entries, ""), None)
        self.assertTrue(self.browser.mode_buttons[VoiceMode.MANUAL].isChecked())
        self.assertEqual(self.browser.search.text(), "alice")
        self.assertEqual(
            self.browser.characters.currentItem().data(Qt.ItemDataRole.UserRole).name,
            "Carol",
        )

    def test_accessible_description_identifies_manual_route_and_alias(self):
        item = self.browser.characters.item(0)
        description = item.data(Qt.ItemDataRole.AccessibleTextRole)
        self.assertIn("Manual", description)
        self.assertIn("Uses narrator", description)
        self.assertIn("The traveler", description)


class CharacterLoadingTest(unittest.TestCase):
    def test_game_inventory_includes_unprepared_characters_and_reset_is_reversible(
        self,
    ):
        library = VoiceLibrary(Path(self.enterContext(TemporaryDirectory())))
        content = SimpleNamespace(
            provider_id="reverse1999",
            game_id=None,
            selections=(
                SimpleNamespace(
                    playback_speakers=("X", "Innkeeper", "Narrator", "???"),
                    speakers=("X", "Innkeeper"),
                ),
                SimpleNamespace(playback_speakers=("Guard",), speakers=()),
            ),
        )
        self.enterContext(
            patch("vntts.voice_roles.application_voice_library", return_value=library)
        )
        self.enterContext(
            patch("vntts.voice_roles.find_default_voice_manifest", return_value=None)
        )
        importer = self.enterContext(patch("vntts.voice_roles.Reverse1999GameImporter"))
        importer.return_value.cached_character_voices.return_value = (
            ("X", "Regulus", "Guard"),
            {"x", "regulus", "guard"},
        )

        def modes():
            entries, warning = load_characters(None, content)
            self.assertFalse(warning)
            return {entry.name: entry.mode for entry in entries}

        automatic = modes()
        self.assertEqual(
            automatic,
            {
                "X": VoiceMode.AUTOMATIC,
                "Guard": VoiceMode.AUTOMATIC,
                "Regulus": VoiceMode.AUTOMATIC,
                "Innkeeper": VoiceMode.NO_VOICE,
            },
        )
        self.assertEqual(library.bindings(), ())
        library.select("X", route="voice", source_id="character:x", method="manual")
        library.select("Innkeeper", route="narrator", method="manual")
        self.assertEqual(
            modes(), {**automatic, "X": VoiceMode.MANUAL, "Innkeeper": VoiceMode.MANUAL}
        )
        library.clear("X")
        library.clear("Innkeeper")
        self.assertEqual(modes(), automatic)

    def test_imported_roles_aliases_and_fallback_survive_game_catalog_error(self):
        content = SimpleNamespace(
            provider_id="reverse1999",
            game_id=None,
            selections=(SimpleNamespace(playback_speakers=("Guest",), speakers=()),),
        )
        registry = CharacterVoiceRegistry(
            (
                CharacterVoice("Bob", "bob", aliases=("Bobby",)),
                CharacterVoice("Game reference 123", "test"),
            )
        )
        with (
            patch("vntts.voice_roles.Reverse1999GameImporter") as importer,
            patch("vntts.voice_roles.application_voice_library") as library,
            patch.object(CharacterVoiceRegistry, "from_file", return_value=registry),
            self.assertLogs("vntts.voice_roles", level="ERROR"),
        ):
            importer.return_value.cached_character_voices.side_effect = OSError
            library.return_value.bindings.return_value = ()
            entries, warning = load_characters("voices.json", content)
        self.assertIn("game voices", warning)
        self.assertEqual(
            [(e.name, e.mode) for e in entries],
            [("Bob", VoiceMode.AUTOMATIC), ("Guest", VoiceMode.NO_VOICE)],
        )
        self.assertEqual(entries[0].aliases, ("Bobby",))

    def test_manual_choices_include_narrator_and_identify_replacement(self):
        bindings = (
            VoiceBinding("Alice", None, "narrator", (), None, {"method": "manual"}),
            VoiceBinding(
                "Bob",
                None,
                "voice",
                (),
                "character:alice",
                {"method": "manual", "evidence": {"source_character": "Alice"}},
            ),
            VoiceBinding(
                "Carol", None, "voice", (), "character:carol", {"method": "automatic"}
            ),
        )
        library = Mock()
        library.bindings.return_value = bindings
        with (
            patch("vntts.voice_roles.find_default_voice_manifest", return_value=None),
            patch("vntts.voice_roles.application_voice_library", return_value=library),
        ):
            entries, warning = load_characters(None)
        self.assertEqual(warning, "")
        self.assertEqual(
            [(entry.name, entry.status, entry.mode) for entry in entries],
            [
                ("Alice", "Uses narrator", VoiceMode.MANUAL),
                ("Bob", "Uses Alice", VoiceMode.MANUAL),
                ("Carol", "Uses Carol", VoiceMode.AUTOMATIC),
            ],
        )
        library.bindings.assert_called_once_with()

    def test_catalog_failure_keeps_saved_choices_available(self):
        library = Mock()
        library.bindings.return_value = (
            VoiceBinding("Alice", None, "narrator", (), None, {"method": "manual"}),
        )
        with (
            patch.object(CharacterVoiceRegistry, "from_file", side_effect=OSError),
            patch("vntts.voice_roles.application_voice_library", return_value=library),
            self.assertLogs("vntts.voice_roles", level="ERROR"),
        ):
            entries, warning = load_characters("missing.json")
        self.assertTrue(warning)
        self.assertEqual(entries[0].name, "Alice")
        self.assertEqual(entries[0].mode, VoiceMode.MANUAL)
