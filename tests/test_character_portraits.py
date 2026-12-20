import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tests.qt_task_fixtures import ManualThreadPool  # noqa: E402
from vntts.dashboard_ui import (  # noqa: E402
    CompactController,
    ControlDashboard,
)
from vntts.document_identity import sha256_file  # noqa: E402
from vntts.history import DialogueHistory  # noqa: E402
from vntts.history_ui import DialogueHistoryDialog  # noqa: E402
from vntts.reading.content.story_content import GameContent  # noqa: E402
from vntts.reading.status import RuntimeControlState  # noqa: E402
from vntts.role_portrait import role_portrait, role_portraits  # noqa: E402
from vntts.settings import AppSettings  # noqa: E402
from vntts.voice_roles import CharacterEntry  # noqa: E402


class CharacterPortraitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        directory = self.root / "game-content" / "reverse1999" / "reverse1999"
        self.index = directory / "story-index.jsonl"
        self.folder = directory / "portraits"
        self.folder.mkdir(parents=True)
        self.index.write_text("{}\n")
        self.content = GameContent(
            "reverse1999",
            "Reverse: 1999",
            None,
            self.index,
            sha256_file(self.index),
            (),
        )
        self.face = self.folder / "story-27.png"
        image = QImage(32, 32, QImage.Format.Format_ARGB32)
        image.fill(QColor("green"))
        self.assertTrue(image.save(str(self.face)))
        self.document = {
            "schema": "r1999.story-portraits",
            "schema_version": 1,
            "story_index_sha256": self.content.story_index_sha256,
            "portraits": {self.face.name: sha256_file(self.face)},
            "characters": {"An-an Lee": self.face.name},
        }
        self.library = role_portraits()
        self.library.set_source(None)
        self.pool = ManualThreadPool()
        self.enterContext(patch.object(self.library.runner, "thread_pool", self.pool))
        self.enterContext(
            patch(
                "vntts.character_portraits.get_local_data_directory",
                return_value=self.root,
            )
        )
        self.addCleanup(self.library.set_source, None)

    def publish(self):
        (self.folder / "characters.json").write_text(json.dumps(self.document))

    def load(self, **kwargs):
        self.library.set_source(self.content, refresh=True, **kwargs)
        self.pool.run_next()
        self.application.processEvents()

    def assert_face(self, pixmap):
        image = pixmap.toImage()
        self.assertEqual(
            image.pixelColor(image.width() // 2, image.height() // 2), QColor("green")
        )

    def test_existing_install_is_upgraded_once_without_decoding_any_voice(self):
        def upgrade(index):
            self.assertEqual(index, self.index)
            self.publish()

        with patch(
            "r1999extractor.story_portraits.prepare_story_portraits",
            side_effect=upgrade,
        ) as prepare:
            self.load(upgrade=True)
            self.assert_face(role_portrait("An-an Lee"))
            self.load(upgrade=True)
            prepare.assert_called_once_with(self.index)

    def test_selected_external_catalog_never_triggers_extraction(self):
        self.content = replace(self.content, story_index=self.root / "other.jsonl")
        with patch("r1999extractor.story_portraits.prepare_story_portraits") as prepare:
            self.load(upgrade=True)
            prepare.assert_not_called()
        self.assertFalse(self.library.images)

    def test_unrelated_or_ambiguous_faces_are_never_assigned(self):
        fallback = role_portrait("An-an Lee").toImage()
        self.document["portraits"]["story-28.png"] = "0" * 64
        self.document["characters"].update(
            {
                "An An Lee": "story-28.png",
                "Narrator": self.face.name,
                "???": self.face.name,
                "Elsewhere": "../escape.png",
            }
        )
        self.document["portraits"]["../escape.png"] = "1" * 64
        self.publish()
        self.load()
        self.assertFalse(self.library.images)
        self.document["characters"] = {"An-an Lee": self.face.name}
        self.publish()
        self.face.write_bytes(b"replaced")
        self.load()
        self.assertEqual(role_portrait("An-an Lee").toImage(), fallback)

    def test_late_result_is_discarded_when_switching_games(self):
        self.publish()
        self.library.set_source(self.content)
        self.library.set_source(None)
        self.pool.run_next()
        self.application.processEvents()
        self.assertFalse(self.library.images)
        self.content = replace(self.content, story_index_sha256="b" * 64)
        self.load()
        self.assertFalse(self.library.images)

    def test_open_views_refresh_portraits_in_place_and_reuse_loaded_images(self):
        dashboard = ControlDashboard(AppSettings(), window_provider=lambda: ())
        compact = CompactController()
        history = DialogueHistory()
        history.add("An-an Lee", "First")
        history.add("Unknown", "Second")
        dialog = DialogueHistoryDialog(history, lambda *_: None)
        for widget in (dashboard, compact, dialog):
            self.addCleanup(widget.deleteLater)
        dashboard.set_dialogue("An-an Lee", "First")
        initials = dashboard.speaker_portrait.pixmap().toImage()
        compact.set_runtime_controls(
            RuntimeControlState(speaking_character="An-an Lee", speaking_text="First")
        )
        browser = dashboard.character_browser
        browser._loaded(([CharacterEntry("An-an Lee", (), 0, "Automatic")], ""), None)
        browser.search.setText("An-an")
        dialog.entries.setCurrentRow(0)
        self.publish()
        self.load()
        self.face.unlink()
        self.assert_face(role_portrait("AN-AN LEE"))
        self.assert_face(dashboard.speaker_portrait.pixmap())
        self.assert_face(compact.speaker_portrait.pixmap())
        self.assert_face(browser.characters.item(0).icon().pixmap(36))
        self.assert_face(dialog.entries.item(0).icon().pixmap(30))
        self.assertEqual(browser.search.text(), "An-an")
        self.assertEqual(dialog.entries.currentRow(), 0)
        self.assertEqual(dialog.current_entry().text, "First")
        self.library.set_source(None)
        self.assertEqual(dashboard.speaker_portrait.pixmap().toImage(), initials)
