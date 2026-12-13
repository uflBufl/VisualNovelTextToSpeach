import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QPushButton

from vntts.voice_library import VoiceBinding
from vntts.voice_roles import CharacterBrowser, CharacterEntry, load_characters
from vntts.voices import CharacterVoiceRegistry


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
                        "Alice", ("The traveler",), 3, "Uses narrator", True
                    ),
                    CharacterEntry("Bob", (), 1, "Original character voice"),
                    CharacterEntry("Carol", (), 1, "Uses Alice", True),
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

    def test_saved_filter_combines_with_alias_and_current_voice_search(self):
        self.browser.saved_choices.click()
        self.assertEqual(self.visible_names(), ["Alice", "Carol"])
        self.browser.search.setText("traveler")
        self.assertEqual(self.visible_names(), ["Alice"])
        self.browser.search.setText("narrator")
        self.assertEqual(self.visible_names(), ["Alice"])
        self.browser.search.setText("alice")
        self.assertEqual(self.visible_names(), ["Alice", "Carol"])
        self.browser.search.setText("bob")
        self.assertEqual(self.visible_names(), [])
        self.assertEqual(self.browser.empty.text(), "No matching saved choices")
        self.browser.all_characters.click()
        self.assertEqual(self.visible_names(), ["Bob"])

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
        self.browser.saved_choices.click()
        self.browser.search.setText("alice")
        self.browser.characters.setCurrentRow(2)
        entries = [
            self.browser.characters.item(index).data(Qt.ItemDataRole.UserRole)
            for index in range(self.browser.characters.count())
        ]
        self.browser._loaded((entries, ""), None)
        self.assertTrue(self.browser.saved_choices.isChecked())
        self.assertEqual(self.browser.search.text(), "alice")
        self.assertEqual(
            self.browser.characters.currentItem().data(Qt.ItemDataRole.UserRole).name,
            "Carol",
        )

    def test_accessible_description_identifies_saved_route_and_alias(self):
        item = self.browser.characters.item(0)
        description = item.data(Qt.ItemDataRole.AccessibleTextRole)
        self.assertIn("Saved", description)
        self.assertIn("Uses narrator", description)
        self.assertIn("The traveler", description)


class CharacterLoadingTest(unittest.TestCase):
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
            [(entry.name, entry.status, entry.saved) for entry in entries],
            [
                ("Alice", "Uses narrator", True),
                ("Bob", "Uses Alice", True),
                ("Carol", "Uses Carol", False),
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
        self.assertTrue(entries[0].saved)
