"""Exercise both entry points in a process with no game extractor."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch


class OptionalGameSupportTest(unittest.TestCase):
    def test_text_only_reading_without_the_extractor(self):
        result = subprocess.run(
            [sys.executable, "-m", "tests.test_optional_game_support"],
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
            capture_output=True,
            text=True,
            timeout=45,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def check_reading(root):
    from PIL import Image
    from PySide6.QtWidgets import QApplication
    from vntts_artifacts.story_index import write_story_index_document

    from vntts.main import read_dialog

    assert "vntts.games.reverse1999.importer" not in sys.modules
    assert "vntts.games.reverse1999.voices" not in sys.modules
    from vntts.app import TrayApplication
    from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
    from vntts.ocr.result import OCRResult
    from vntts.reading.content.story_index import open_reading_catalog
    from vntts.settings import AppSettings

    path = root / "story-index.jsonl"
    write_story_index_document(
        path,
        {"game": "Visual novel", "language": "en"},
        [
            {
                "record_type": "line",
                "line_id": "line",
                "chapter": "1",
                "sequence": 1,
                "speaker": "Lucy",
                "voice_character": "Lucy",
                "text": "Hello there.",
                "kind": "dialogue",
                "source_audio_status": "absent",
                "speakable": True,
            }
        ],
    )
    catalog = open_reading_catalog(path)
    assert catalog.live_voice_references is None
    line = catalog.store.line_for_id("line")
    settings = AppSettings(
        capture_mode="screen",
        discover_text_layouts=False,
        screenshot_directory=str(root),
    )
    app = QApplication([])
    tray = TrayApplication(app, settings)
    try:
        dialog = tray.open_pregeneration(show=False)
        dialog.sources.set_enabled(True)
        panel = dialog.selection_panel
        assert panel.import_index_action.isEnabled()
        assert not panel.detect_game_action.isEnabled()
        assert not panel.import_game_folder_action.isEnabled()
        with (
            patch(
                "vntts.dialog_capture.capture_dialog",
                return_value=(Image.new("RGB", (480, 110)), None),
            ),
            patch(
                "vntts.dialog_capture.recognize_screenshot_result",
                return_value=OCRResult(line.speaker, line.text, 95.0, "fixture", 1),
            ),
        ):
            router = Mock()
            read_dialog(router, root)
            router.speak.assert_called_once_with("Lucy", "Hello there.")
            backend = Mock()
            backend.prepare_playback.return_value = PreparedPlayback(
                object(), 0.0, None, "test", "test"
            )
            backend.play_prepared.return_value = PlaybackOutcome(
                PlaybackStatus.COMPLETED, 1.0
            )
            tray.controller.voice_router = backend
            tray.controller.test_current_dialog(prepare_live=lambda: None)
            backend.prepare_playback.assert_called_once_with("Lucy", "Hello there.")
            backend.play_prepared.assert_called_once()
    finally:
        tray.shutdown()


if __name__ == "__main__":
    sys.modules["r1999extractor"] = None
    with TemporaryDirectory() as directory:
        root = Path(directory)
        os.environ.update(
            VNTTS_SETTINGS_FILE=str(root / "settings.json"),
            VNTTS_DIALOG_REGION_FILE=str(root / "capture.json"),
        )
        with (
            patch("vntts.application_directories.user_config_path", return_value=root),
            patch("vntts.application_directories.user_data_path", return_value=root),
        ):
            check_reading(root)
