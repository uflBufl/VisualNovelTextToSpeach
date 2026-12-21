"""Check real imports in isolation from the desktop tests' module cache."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class ReadingImportTest(unittest.TestCase):
    def test_advance_and_ocr_contracts_do_not_load_reader_or_native_input(self):
        self.run_probe("""
from vntts.reading.advance.request import AutoAdvanceAttempt
from vntts.reading.live_ocr.contracts import RecognizedDialog, SilentDialogRoute

for name in ("vntts.reading.live", "vntts.reading.advance.coordinator",
             "vntts.reading.live_ocr.worker", "vntts.reading.live_ocr.dialogue",
             "vntts.reading.auto_advance", "pynput"):
    if name in sys.modules:
        raise AssertionError(f"Importing reading contracts loaded {name}")
""")

    def test_document_selection_is_independent_of_live_playback(self):
        self.run_probe("""
from vntts.reading.map_text import MapReader
from vntts.reading.scene_documents import SceneDocuments

for name in ("vntts.reading.document_playback", "vntts.reading.audio_backend",
             "vntts.reading.live", "vntts.reading.speech"):
    if name in sys.modules:
        raise AssertionError(f"Recognizing a document loaded {name}")
""")

    def test_recording_library_does_not_load_reading_or_playback_policy(self):
        self.run_probe("""
from vntts.generated_audio import GeneratedAudioLibrary

for name in ("vntts.reading.audio_backend", "vntts.reading.route_playback",
             "vntts.reading.matching.matcher"):
    if name in sys.modules:
        raise AssertionError(f"Opening the recording library loaded {name}")
""")

    def test_route_playback_does_not_load_source_selection_or_recording_library(self):
        self.run_probe("""
from time import monotonic
from tests.audio.output_fixtures import FakeAudioOutput
from vntts.audio.playback import PlaybackStatus
from vntts.reading.audio_routes import AudioRouteTrace, PreparedSourceAudioPassThrough, SourceAudioRoute
from vntts.reading.route_playback import AudioRoutePlaybackOwner

player = AudioRoutePlaybackOwner(
    None, audio_output=FakeAudioOutput(), playback_latency="low", clock=monotonic
)
route = SourceAudioRoute(
    PreparedSourceAudioPassThrough("line", None),
    AudioRouteTrace(None, "game", "exact", None, None, "line", "source-audio-declared-available"),
)
assert player.play_route(route).status is PlaybackStatus.PASSTHROUGH_UNOBSERVED

for name in ("vntts.reading.audio_backend", "vntts.reading.matching.matcher",
             "vntts.generated_audio"):
    if name in sys.modules:
        raise AssertionError(f"Loading route playback loaded {name}")
""")

    def test_story_inputs_load_without_the_sqlite_catalog_or_chapter_matcher(self):
        self.run_probe("""
from vntts.reading import dialogue, dialogue_keys
from vntts.reading.content import dialogue_projection, original_speech, story_content, story_selections, story_source

for name in ("vntts.reading.matching.matcher", "vntts.story_catalog", "vntts.reading.content.story_cache",
             "vntts.reading.content.story_index"):
    if name in sys.modules:
        raise AssertionError(f"Story inputs loaded {name}")
""")

    def test_catalog_search_does_not_load_matching_or_voice_warmup(self):
        self.run_probe("""
from pathlib import Path
from unittest.mock import patch
from vntts_artifacts.story_index import write_story_index_document
from vntts.dialogue_search import IndexedDialogueStore, MemoryDialogueStore
from vntts.reading.content.story_index import open_reading_catalog
from vntts.reading.dialogue import StoryMatchingCancelled

path = Path("story-index.jsonl")
write_story_index_document(
    path, {"game": "Visual novel", "language": "en"},
    [
        {"record_type": "line", "line_id": name, "chapter": "1", "sequence": sequence,
         "speaker": "Ada", "voice_character": "Ada", "text": text, "kind": "dialogue",
         "collection_kind": "main_story", "speakable": True}
        for sequence, (name, text) in enumerate((("reply", "It's time."), ("sign", "?!")), 1)
    ],
)
memory = open_reading_catalog(path).store
assert isinstance(memory, MemoryDialogueStore)
with patch("vntts.reading.content.story_cache.story_catalog_minimum_bytes", 0):
    indexed = open_reading_catalog(path).store
assert isinstance(indexed, IndexedDialogueStore)
with indexed.catalog:
    for store in (memory, indexed):
        reply, sign = store.chapter_rows("1")
        assert store.exact_rows("It’s time", speaker="ada", normalized=True) == (reply,)
        assert store.exact_rows("? !") == (sign,)
        assert not store.exact_rows("?!", normalized=True)
        try:
            with store.query(lambda: True):
                raise AssertionError("Cancelled query was executed")
        except StoryMatchingCancelled:
            pass
for name in ("vntts.reading.matching.matcher", "vntts.reading.voice_warmup"):
    if name in sys.modules:
        raise AssertionError(f"Reading the dialogue catalog loaded {name}")
""")

    def test_reading_loads_without_qt_or_the_application_controller(self):
        self.run_probe("""
import importlib
import pkgutil

import vntts.reading

modules = pkgutil.walk_packages(vntts.reading.__path__, "vntts.reading.")
for module in modules:
    if not module.name.startswith("vntts.reading.ui."):
        importlib.import_module(module.name)

for name in ("PySide6", "vntts.app", "vntts.controller", "vntts.controller_components"):
    if name in sys.modules:
        raise AssertionError(f"Reading loaded {name} without a desktop caller")
""")

    def test_reading_startup_and_shutdown_do_not_load_preparation(self):
        self.run_probe("""
from unittest.mock import patch
from PySide6.QtWidgets import QApplication

from vntts.app import TrayApplication
from vntts.games.reverse1999 import importer
from vntts.settings import AppSettings

app = QApplication([])
tray = TrayApplication(app, AppSettings(capture_mode="window"))
try:
    with patch("vntts.app.check_audio_runtime"):
        tray.start()
        app.processEvents()
    if tray.pregeneration_dialog is not None or tray._voice_auditions is not None:
        raise AssertionError("Reading eagerly created preparation services")
finally:
    tray.shutdown()
""")

    def test_live_voice_can_use_saved_subtitles_without_preparation(self):
        self.run_probe("""
import hashlib
import wave
from pathlib import Path
from unittest.mock import patch

from vntts.reference_transcripts import ReferenceTranscriber
from vntts.speech.asr_model import ManagedAsrModelError
from vntts.voice_library import VoiceBinding
from vntts.voices import CharacterVoice

path = Path("reference.wav")
with wave.open(str(path), "wb") as audio:
    audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
    audio.writeframes(bytes(48000))
binding = VoiceBinding(
    "Guest", None, "voice", (hashlib.sha256(path.read_bytes()).hexdigest(),), None,
    {"evidence": {"source_excerpts": ["Welcome back."]}},
)
voice = CharacterVoice(
    "Guest", "guest", path, pending_subtitles=(binding, ReferenceTranscriber())
)
with patch("vntts.speech.asr_model.resolve_managed_asr_model",
           side_effect=ManagedAsrModelError("Offline")):
    if voice.conditioning_transcript != "Welcome back.":
        raise AssertionError("Live voice lost the saved subtitle")
""")

    def run_probe(self, probe):
        source = (
            """
import sys
sys.path.insert(0, sys.argv[1])
"""
            + probe
            + """
for package in ("vntts.authoring", "vntts.pregeneration"):
    if package in sys.modules:
        raise AssertionError(f"Reading loaded {package}")
"""
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    "-c",
                    source,
                    str(Path(__file__).resolve().parents[2]),
                ],
                cwd=root,
                env={
                    **os.environ,
                    "QT_QPA_PLATFORM": "offscreen",
                    "HOME": str(root),
                    "USERPROFILE": str(root),
                    "APPDATA": str(root / "config"),
                    "LOCALAPPDATA": str(root / "data"),
                    "XDG_CONFIG_HOME": str(root / "config"),
                    "XDG_DATA_HOME": str(root / "data"),
                    "XDG_CACHE_HOME": str(root / "cache"),
                    "VNTTS_SETTINGS_FILE": str(root / "settings.json"),
                    "VNTTS_DIALOG_REGION_FILE": str(root / "region.json"),
                },
                capture_output=True,
                text=True,
                timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
