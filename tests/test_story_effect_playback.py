import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from r1999extractor.story_effects import StoryEffect
from vntts_artifacts.story_index import write_story_index_document
from vntts_artifacts.voice_manifest import write_voice_manifest

from vntts.authoring.queue_builder import plan_generation_queue
from vntts.reading.audio_routes import PreparedSourceAudioPassThrough
from vntts.reading.audio_timing import game_audio_timing
from vntts.reading.content.original_speech import SOURCE_AUDIO_COMPLETION_MARGIN_SECONDS
from vntts.reading.content.story_index import inspect_story_index, open_reading_catalog


def radio_story(root):
    rows = []
    for sequence, text in enumerate(
        (
            "... Bzz ... Bzzzt ...",
            "A crackle of static comes through at her ear.",
            "... Bzz ... Bzzzt ...",
        ),
        1,
    ):
        rows.append(
            {
                "record_type": "line",
                "line_id": f"reverse1999:101422:{sequence}",
                "chapter": "101422",
                "sequence": sequence,
                "speaker": "Narrator",
                "voice_character": "Narrator",
                "text": text,
                "kind": "narration",
                "speakable": True,
                "collection_id": "story",
                "collection_kind": "main_story",
                "source_audio_status": "absent",
                "display_seconds": 1.0,
                "story_audio_cues": [
                    {
                        "cue_index": 1,
                        "source_audio_id": "500724",
                        "source_audio_status": "unavailable",
                        "audio_status": "configured_unavailable",
                        "audio_reason": "bank_not_installed",
                        "audio_kind": "other_audio",
                        "source_bank": "prologuechap_5",
                        "source_event": "play_wind"
                        if sequence == 3
                        else "play_plotsfx_chap5_radio_electromagnetic_wave",
                        "source_media_ids": [],
                        "available_media_ids": [],
                        "localized_parameter_2": 0.0,
                        "localized_parameter_5": 0.6,
                        "parameter_code_1": 0,
                        "parameter_code_3": 1,
                        "parameter_code_6": 1,
                        "scalar_parameter_4": 1.0,
                    }
                ],
            }
        )
    return write_story_index_document(
        root / "story-index.jsonl",
        {
            "game": "Reverse: 1999",
            "language": "en",
            "collections": [
                {
                    "collection_id": "story",
                    "kind": "main_story",
                    "title": "Radio",
                    "order": 1,
                }
            ],
        },
        rows,
    )


class StoryEffectPlaybackTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.story = radio_story(self.root)
        self.manifest = self.root / "voices.json"
        write_voice_manifest(self.manifest, {"version": 2, "voices": []})
        (self.root / "en").mkdir()
        (self.root / "reverse1999-installation.json").write_text(
            json.dumps({"audio_directory": str(self.root / "en")}), encoding="utf-8"
        )
        self.enterContext(
            patch(
                "vntts.games.reverse1999.source_audio.get_config_directory",
                return_value=self.root,
            )
        )
        self.enterContext(
            patch(
                "vntts.reading.content.story_cache.get_local_data_directory",
                return_value=self.root,
            )
        )
        self.decoder = self.enterContext(
            patch(
                "vntts.game_audio_decoder.find_game_decoder",
                return_value=self.root / "decoder",
            )
        )
        self.effect = self.enterContext(
            patch(
                "r1999extractor.story_effects.story_effect",
                return_value=StoryEffect("500724", 2.8),
            )
        )

    def test_only_the_matched_line_uses_game_timing_and_skips_voice_generation(self):
        original = self.story.path.read_bytes()
        first, narration, wind = self.story.records
        for backend in ("fish-s2-pro", None):
            queue = plan_generation_queue(
                self.story, (), self.manifest, backend=backend
            )
            self.assertEqual(
                [item["line_id"] for item in queue.items],
                [narration.line_id, wind.line_id],
            )
        content = inspect_story_index(self.story.path)
        self.assertEqual(content.selections[0].generation_lines, 2)
        catalog = open_reading_catalog(self.story.path)
        line = catalog.store.line_for_id(first.line_id)
        self.assertEqual(line.text, first.text)
        self.assertFalse(catalog.store.line_for_id(wind.line_id).has_original_speech)
        timing = game_audio_timing(line, 10.0)
        self.assertIsInstance(timing, PreparedSourceAudioPassThrough)
        self.assertEqual(timing.source_audio_id, "500724")
        self.assertAlmostEqual(
            timing.completion_deadline,
            10.0 + 2.8 + SOURCE_AUDIO_COMPLETION_MARGIN_SECONDS,
        )
        self.assertEqual(self.story.path.read_bytes(), original)

    def test_catalog_cache_does_not_freeze_availability(self):
        self.enterContext(
            patch("vntts.reading.content.story_cache.story_catalog_minimum_bytes", 1)
        )
        bank = self.root / "prologuechap_5.bnk"
        for installed in (False, True, True, False):
            if installed:
                if not bank.exists():
                    bank.write_bytes(b"fixture")
                self.effect.return_value = StoryEffect("500724", 2.8)
            else:
                bank.unlink(missing_ok=True)
                self.effect.return_value = None
            catalog = open_reading_catalog(self.story.path)
            with catalog.store.catalog:
                line = catalog.store.line_for_id(self.story.records[0].line_id)
                self.assertEqual(line.has_full_source_audio, installed)
            self.assertEqual(
                inspect_story_index(self.story.path).selections[0].generation_lines,
                3 - int(installed),
            )

    def test_no_decoder_keeps_existing_speech_without_provisioning(self):
        self.decoder.return_value = None
        queue = plan_generation_queue(self.story, (), self.manifest)
        self.assertEqual(len(queue.items), 3)
        self.effect.assert_not_called()
