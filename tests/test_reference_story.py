import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts.games.reverse1999.reference_story import is_voiced_story_reference


class ReferenceStoryTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "story-index.jsonl"
        self.row = {
            "record_type": "line",
            "line_id": "story:7",
            "collection_kind": "main_story",
            "speaker": "Vertin",
            "text": "  Come closer. ",
            "source_bank": "plotvoc_sample.bnk",
            "source_media_ids": [15],
            "source_audio_status": "available",
        }

    def matches(self, ids=("story:7",), bank="plotvoc_sample.bnk", text="Come closer."):
        return is_voiced_story_reference(ids, bank, text, root=self.root)

    def test_exact_recording_and_index_revision(self):
        self.assertFalse(self.matches())
        self.path.write_text(json.dumps(self.row))
        self.assertTrue(self.matches())
        self.assertFalse(self.matches(ids=()))
        self.assertFalse(self.matches(bank=None))
        self.assertFalse(self.matches(ids=("story:7", "story:8")))
        self.assertFalse(self.matches(ids=("story:8",)))
        self.assertFalse(self.matches(bank="other.bnk"))
        self.assertFalse(self.matches(text="Come closer!"))
        for change in (
            {"collection_kind": "character_story", "source_audio_completeness": "full"},
            {"source_audio_status": "unavailable"},
            {"source_media_ids": [15, 16]},
            {"speaker": "Narrator"},
            {"speaker": "???", "voice_character": "Vertin"},
        ):
            with self.subTest(change=change):
                self.path.write_text(json.dumps({**self.row, **change}))
                self.assertFalse(self.matches())

    def test_unavailable_extractor_cannot_attest_a_matching_game_reference(self):
        self.path.write_text(json.dumps(self.row))
        with patch(
            "vntts.games.reverse1999.reference_story.extractor_available",
            return_value=False,
        ):
            self.assertFalse(self.matches())

    def test_event_dialogue_requires_a_verified_event_source_and_voice_cue(self):
        event = {
            **self.row,
            "collection_kind": None,
            "source_kind": "story",
            "source_event": "play_activityvoc_plot20_hero3008_2620",
            "source_bank": "activityvoc_hero3008_2_0_feichi.bnk",
            "source_audio_completeness": "unknown",
        }

        def matches(**fields):
            self.path.write_text(json.dumps({**event, **fields}))
            return self.matches(bank=event["source_bank"])

        for chapter in ("202001", "2038501"):
            self.assertTrue(
                matches(chapter=chapter, source=f"json_story_step_{chapter}")
            )
        self.assertFalse(matches())
        self.assertTrue(matches(collection_kind="event_story"))
        self.assertTrue(matches(collection_kind="event"))
        event.update(chapter="202001", source="json_story_step_202001")
        for change in (
            {"collection_kind": "anecdote", "source_audio_completeness": "full"},
            {"collection_kind": "character_story", "source_audio_completeness": "full"},
            {"source_kind": "activity_story"},
            {"source_kind": "structured_dialogue"},
            {"source": "json_story_step_202002"},
            {"chapter": "314009", "source": "json_story_step_314009"},
            {"source_audio_completeness": "partial"},
            {"source_audio_status": "unavailable"},
            {"source_event": "play_common_npc05_8"},
            {"source_event": "play_activityvoc_sfx_1"},
        ):
            with self.subTest(change=change):
                self.assertFalse(matches(**change))

    def test_installed_fallback_cue_uses_its_own_bank(self):
        cue = {**self.row, "source_event": "play_plotvoc_sample"}
        self.path.write_text(
            json.dumps(
                {
                    **self.row,
                    "source_audio_status": "absent",
                    "source_bank": "absent.bnk",
                    "story_audio_cues": [cue],
                }
            )
        )
        self.assertTrue(self.matches())
        self.assertFalse(self.matches(bank="absent.bnk"))

    def test_catalog_reads_only_the_requested_row_and_checks_its_digest(self):
        raw = json.dumps(self.row).encode() + b"\n"
        header = b'{"record_type": "metadata"}\n'
        self.path.write_bytes(header + raw)
        catalog = self.root / "story.sqlite3"
        catalog.touch()
        with (
            patch(
                "vntts.games.reverse1999.reference_story._story_catalog_path",
                return_value=catalog,
            ),
            patch(
                "vntts.games.reverse1999.reference_story.StoryCatalog.record_locations"
            ) as lookup,
            patch(
                "vntts.games.reverse1999.reference_story._unindexed_references"
            ) as fallback,
        ):
            lookup.return_value = (
                ("story:7", len(header), len(raw), hashlib.sha256(raw).hexdigest()),
            )
            self.assertTrue(self.matches())
            lookup.return_value = (("story:7", len(header), len(raw), "0" * 64),)
            self.assertFalse(self.matches())
            lookup.return_value = None
            self.assertFalse(self.matches(ids=("obsolete",)))
            fallback.assert_not_called()
