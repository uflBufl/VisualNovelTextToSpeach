import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from tests.bulk_generation_fixtures import SyntheticRenderer, queue_item, write_queue
from vntts import generation_database
from vntts.authoring.cli_generation import create_generation_parser, run_generation
from vntts.chapter_voice_preload import ChapterVoicePreloader
from vntts.current_voice import CurrentVoiceSnapshot
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.reading.content.recordings import DiscoveredAudioLibrary, PreparedAudioSource
from vntts.reading.dialogue import ChapterDialogue
from vntts.settings import AppSettings
from vntts.speech.synthesis import SynthesisCompletion


class StoredSpeakerAnnouncementsTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.ada = queue_item("first", character="Ada")
        self.other = queue_item("last", character="Guest")

    def generate(
        self,
        items,
        *,
        mode="all-speakers",
        output="story",
        narrator="marius",
        outcomes=None,
    ):
        manifest = self.root / "voices.json"
        manifest.write_text(
            json.dumps(
                {
                    "version": 2,
                    "voices": [
                        {"character": "Ada", "speaker": "alba"},
                        {"character": "Narrator", "speaker": narrator},
                    ],
                }
            )
        )
        queue = write_queue(self.root / f"{output}.jsonl", items)
        destination = self.root / output
        args = create_generation_parser().parse_args(
            [
                "generate",
                "--queue",
                str(queue),
                "--output",
                str(destination),
                "--voice-manifest",
                str(manifest),
                "--backend",
                "pocket-tts",
                *(["--narrator-fallback-role", "Guest"] if self.other in items else []),
                "--retries",
                "0",
                "--approve-validated-audio",
                "--speaker-announcements",
                mode,
            ]
        )
        renderer = SyntheticRenderer(outcomes, diagnostics_backend="pocket-tts")
        renderer.name = "pocket-tts"
        run_generation(args, backend_factory=Mock(return_value=renderer))
        path = generation_database.state_path(destination)
        return renderer.requests, GeneratedAudioLibrary(path)

    def test_names_are_separate_and_reused_across_lines_chapters_and_restarts(self):
        second = queue_item("second", character="Ada")
        requests, library = self.generate([self.ada, second])
        self.assertEqual(
            [(r.voice, r.text) for r in requests],
            [
                ("Ada", self.ada["text"]),
                ("Ada", second["text"]),
                ("Narrator", "Ada..."),
            ],
        )
        self.assertEqual(len(library.index.entries), 2)
        self.assertEqual(
            generation_database.read_progress(library.manifest_path).generated, 2
        )
        entry = library.index.entries[0]
        identity = entry.line_id, entry.text_sha256, "Ada"
        with patch(
            "vntts.generated_audio.read_regular_bytes", side_effect=AssertionError
        ):
            self.assertTrue(library.has_speaker_announcement(*identity))
        name = library.find_speaker_announcement(*identity)
        self.assertEqual(name.recorded_voice["speaker"], "marius")
        self.assertEqual(name.voice_character, "Narrator")
        self.assertEqual(name.provider, "pocket-tts")
        self.assertEqual(self.generate([self.ada, second])[0], [])
        requests, other = self.generate([second], output="another")
        self.assertEqual([r.text for r in requests], [second["text"]])
        self.assertTrue(
            other.speaker_announcements["Ada"].audio.samefile(name.audio_path)
        )
        requests, _ = self.generate([second], output="changed", narrator="alba")
        self.assertEqual(requests[-1].text, "Ada...")

    def test_fallback_only_and_disabled_modes_follow_reading_rules(self):
        unknown = queue_item("unknown", character="???")
        items = [
            self.ada,
            self.other,
            unknown,
            queue_item("book", character="Narrator"),
        ]
        _, library = self.generate(items, mode="narrator-fallback-roles")
        self.assertEqual(set(library.speaker_announcements), {"Guest", "Unknown"})
        requests, disabled = self.generate(items, mode="off", output="disabled")
        self.assertEqual(len(requests), len(items))
        self.assertFalse(disabled.speaker_announcements)

    def test_missing_failed_or_cancelled_name_leaves_dialogue_available(self):
        for i, error in enumerate(
            [RuntimeError("optional name"), SynthesisCompletion.CANCELLED]
        ):
            with self.subTest(error=error):
                _, library = self.generate(
                    [self.ada],
                    output=f"failure{i}",
                    outcomes=[SynthesisCompletion.COMPLETE, error],
                )
                self.assertFalse(library.speaker_announcements)
                self.assertIsNotNone(
                    library.find(self.ada["line_id"], self.ada["text_sha256"])
                )
        _, library = self.generate([self.ada])
        library.speaker_announcements["Ada"].audio.unlink()
        self.assertIsNone(
            library.find_speaker_announcement(
                self.ada["line_id"], self.ada["text_sha256"], "Ada"
            )
        )
        self.assertIsNotNone(library.find(self.ada["line_id"], self.ada["text_sha256"]))

    def test_discovery_matches_the_narrator_independently_of_the_character(self):
        _, library = self.generate([self.ada])
        entry = library.index.entries[0]
        line = ChapterDialogue(
            entry.line_id, "one", 1, "Ada", self.ada["text"], entry.text_sha256
        )
        source = PreparedAudioSource(
            "game",
            "content",
            self.root / "story",
            ChapterVoicePreloader([line]),
            library,
        )
        identity = entry.line_id, entry.text_sha256
        for current, expected in (("marius", True), ("alba", False)):
            with self.subTest(current=current):
                bindings = Mock()
                bindings.binding.side_effect = lambda role, **_: Mock(
                    route="voice",
                    source_sha256s=(),
                    source_id="preset:" + (current if role == "Narrator" else "alba"),
                )
                voices = CurrentVoiceSnapshot(
                    bindings, AppSettings(speech_backend="pocket-tts")
                )
                found = DiscoveredAudioLibrary((source,), voices)
                self.assertTrue(found.has_entry(*identity))
                self.assertEqual(
                    found.has_speaker_announcement(*identity, "Ada"), expected
                )
                self.assertEqual(
                    found.find_speaker_announcement(*identity, "Ada") is not None,
                    expected,
                )
