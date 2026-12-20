import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from vntts_artifacts.story_index import (
    load_story_index_document,
    write_story_index_document,
)

from vntts.authoring.queue_builder import plan_generation_queue
from vntts.games.reverse1999.importer import Reverse1999GameImporter
from vntts.reading.content.original_speech import VERIFIED_SOURCE_AUDIO_COMPLETION
from vntts.reading.matching.matcher import DialogueMatcher


def episode_line(chapter, **fields):
    return {
        "record_type": "line",
        "line_id": f"reverse1999:{chapter}:3",
        "chapter": chapter,
        "sequence": 3,
        "speaker": "Newsboy",
        "text": "The newspaper is here.",
        "collection_kind": "event",
        "event_episode_order": 0,
        "source_kind": "story",
        "source": f"json_story_step_{chapter}",
        "source_audio_status": "available",
        "source_audio_id": "30502003",
        "source_audio_completeness": "unknown",
        "source_bank": "activityvoc_npc5020.bnk",
        "source_event": "play_activityvoc_npc5020_3",
        "source_media_ids": [123],
        "available_media_ids": [123],
        **fields,
    }


TIMING = {
    "source_audio_duration_seconds": 2.0,
    "source_audio_duration_media_id": 123,
    "source_audio_duration_media_sha256": "a" * 64,
    "source_audio_duration_sample_rate": 24000,
    "source_audio_duration_sample_count": 48000,
    "source_audio_duration_decoder": "native-decoder",
}


def write_story(path, lines, *, timed=False, game="Reverse: 1999"):
    metadata = {"game": game, "language": "en"}
    if timed:
        metadata["source_audio_completion"] = VERIFIED_SOURCE_AUDIO_COMPLETION
    return write_story_index_document(path, metadata, lines)


class EventOriginalSpeechTests(unittest.TestCase):
    def test_event_original_skips_tts_and_other_cues_remain_eligible(self):
        rows = [
            episode_line("200101"),
            episode_line("200102", source_audio_completeness="partial"),
            episode_line("200103", event_episode_order=None),
            episode_line("200104", event_episode_order=True),
            episode_line("200105", source="json_dialog_step"),
            episode_line("200106", collection_kind="character_story"),
            episode_line("200107", source_kind="activity_story"),
            episode_line("200108", source_event="play_activityvoc_sfx_3"),
            episode_line("200109", available_media_ids=[]),
            episode_line("200110", source_kind="map_note"),
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "story-index.jsonl"
            story = write_story(path, rows)
            plan = plan_generation_queue(story, (), path)
            self.assertEqual(
                {row["line_id"] for row in plan.items},
                {row["line_id"] for row in rows[1:]},
            )
            original = DialogueMatcher.load_optional(path).line_for_id(
                rows[0]["line_id"]
            )
            self.assertTrue(original.has_original_speech)
            self.assertFalse(original.has_full_source_audio)
            self.assertFalse(original.source_audio_main_story)

            generic = write_story(path, rows[:1], game="Another game")
            plan = plan_generation_queue(generic, (), path)
            self.assertEqual(plan.summary.queue_items, 1)

    def test_timing_bypasses_asr_for_verified_event_only(self):
        event = episode_line("200101", **TIMING)
        side_story = episode_line("200102", collection_kind="character_story", **TIMING)
        invalid = episode_line(
            "200103", **(TIMING | {"source_audio_duration_seconds": 5})
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "story-index.jsonl"
            story = write_story(path, [event, side_story, invalid], timed=True)
            selected = {row.line_id for row in story.records}
            importer = Reverse1999GameImporter(output_root=Path(directory))
            self.assertEqual(
                importer._timed_story_asr_chapters(path, selected), ("200102", "200103")
            )
            self.assertTrue(
                importer._semantic_evidence_is_current(path, story, {event["line_id"]})
            )
            plan = plan_generation_queue(story, (), path)
            self.assertEqual(plan.summary.skipped_available, 1)

    def test_reading_admits_the_event_and_verifies_measured_voice(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_story(root / "source.jsonl", [episode_line("200101")])
            bank = root / "reverse1999" / "english-bank-index.json"
            bank.parent.mkdir()
            bank.write_text("{}", encoding="utf-8")
            revision = Mock(source_sha256="a" * 64)
            revision.read_chapter.return_value = source

            def measure(input_path, output_path, chapters, cancellation, **kwargs):
                self.assertEqual(chapters, ("200101",))
                line = load_story_index_document(input_path).records[0].to_record()
                write_story(output_path, [line | TIMING], timed=True)

            importer = Reverse1999GameImporter(output_root=root)
            with (
                patch.object(importer, "_bank_index_is_stale", return_value=False),
                patch.object(
                    importer, "_prepare_timed_source_audio", side_effect=measure
                ),
            ):
                timed = importer.prepare_reading_source_audio(revision, "200101", None)
            original = DialogueMatcher.load_optional(timed).line_for_id(
                source.records[0].line_id
            )
            self.assertTrue(original.has_full_source_audio)
            self.assertEqual(original.source_audio_duration_seconds, 2.0)
