import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from r1999extractor.source_audio_policy import apply_main_story_source_audio_policy
from vntts_artifacts.story_index import write_story_index_document
from vntts_artifacts.voice_manifest import write_voice_manifest

from vntts.authoring.queue_builder import plan_generation_queue
from vntts.chapter_voice_preload import ChapterVoicePreloader
from vntts.games.reverse1999.importer import Reverse1999GameImporter
from vntts.reading.content.dialogue_store import PreparedDialogueStore
from vntts.reading.content.story_index import inspect_story_index, open_reading_catalog
from vntts.source_audio_semantics import (
    reset_stale_source_audio_semantics,
    source_audio_semantics_need_migration,
)

QUOTE = '"What really scared me was not the threat to my life, but the possibility of dying ignorant."'


def plotvoc_story(root, *, timed=False, kind="main_story", wait=None):
    records = []
    for sequence, speaker, text in (
        (53, "Narrator", QUOTE),
        (58, "Marcus", "This was your plan, madam ...?"),
        (59, "Vertin", QUOTE),
        (60, "Marcus", "I know what to do now."),
    ):
        records.append(
            {
                "record_type": "line",
                "line_id": f"reverse1999:100631:{sequence}",
                "chapter": "100631",
                "sequence": sequence,
                "story_order": sequence,
                "speaker": speaker,
                "voice_character": speaker,
                "text": text,
                "kind": "narration" if speaker == "Narrator" else "dialogue",
                "speakable": True,
                "collection_id": "story",
                "collection_kind": kind,
                "source_audio_status": "absent",
                "source_audio_completeness": "unknown",
            }
        )
    records[2]["story_audio_cues"] = [
        {
            "cue_index": 1,
            "source_audio_id": "610018168",
            "source_audio_status": "available",
            "audio_status": "installed",
            "audio_reason": "resolved_local_media",
            "source_bank": "plotvoc_npc512101chapter6_part05.bnk",
            "source_event": "play_plotvoc_chap6_npc512101_11129",
            "source_media_ids": [927465334],
            "available_media_ids": [927465334],
            "localized_parameter_2": 0.0,
            "localized_parameter_5": 0.0,
            "parameter_code_1": 0,
            "parameter_code_3": 1,
            "parameter_code_6": 1,
            "scalar_parameter_4": 1.0,
        }
    ]
    metadata = {
        "game": "Reverse: 1999",
        "language": "en",
        "collections": [
            {"collection_id": "story", "kind": kind, "title": "Chapter 6", "order": 6}
        ],
    }
    if timed:
        apply_main_story_source_audio_policy(metadata, records)
        metadata["source_audio_completion"] = "verified-media-duration-seconds"
        records[2].update(
            source_audio_duration_seconds=7.253333,
            source_audio_duration_media_id=927465334,
            source_audio_duration_media_sha256="a" * 64,
            source_audio_duration_sample_rate=24000,
            source_audio_duration_sample_count=174080,
            source_audio_duration_decoder="native-decoder",
        )
        if wait is not None:
            records[2]["source_audio_wait_seconds"] = wait
    return write_story_index_document(root / "story-index.jsonl", metadata, records)


class PlotVocSourceAudioTests(unittest.TestCase):
    def test_unrelated_effect_without_an_id_does_not_hide_the_voice_cue(self):
        with TemporaryDirectory() as directory:
            story = plotvoc_story(Path(directory))
            rows = [record.to_record() for record in story.records]
            rows[2]["story_audio_cues"].append(
                {
                    "source_audio_status": "available",
                    "source_bank": "sfx.bnk",
                    "source_event": "other_effect",
                }
            )
            write_story_index_document(story.path, story.metadata, rows)
            preloader = ChapterVoicePreloader.load_optional(story.path)
            line = preloader.line_for_id(rows[2]["line_id"])
            self.assertTrue(line.has_original_speech)
            self.assertEqual(line.source_audio_id, "610018168")

    def test_bad_optional_cue_cannot_replace_or_hide_a_primary_original(self):
        with TemporaryDirectory() as directory:
            story = plotvoc_story(Path(directory))
            rows = [record.to_record() for record in story.records]
            cue = rows[2]["story_audio_cues"][0]
            del cue["source_audio_id"]
            for damaged in (None, [42], [cue]):
                with self.subTest(damaged=damaged):
                    rows[1].update(
                        source_audio_status="available", story_audio_cues=damaged
                    )
                    rows[2]["story_audio_cues"] = damaged
                    write_story_index_document(story.path, story.metadata, rows)
                    preloader = ChapterVoicePreloader.load_optional(story.path)
                    self.assertTrue(
                        preloader.line_for_id(rows[1]["line_id"]).has_original_speech
                    )
                    self.assertFalse(
                        preloader.line_for_id(rows[2]["line_id"]).has_original_speech
                    )

    def test_invalid_wait_preserves_untimed_main_story_in_memory_and_sqlite(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = plotvoc_story(root, timed=True, wait=10**400)
            for indexed in (True, False):
                with (
                    self.subTest(indexed=indexed),
                    patch(
                        "vntts.reading.content.story_cache.story_catalog_minimum_bytes",
                        0 if indexed else story.path.stat().st_size + 1,
                    ),
                    patch(
                        "vntts.reading.content.story_cache.get_local_data_directory",
                        return_value=root,
                    ),
                ):
                    catalog = open_reading_catalog(story.path)
                    with catalog.store.catalog if indexed else nullcontext():
                        line = catalog.store.line_for_id("reverse1999:100631:59")
                        self.assertTrue(line.has_original_speech)
                        self.assertFalse(line.has_full_source_audio)
                        self.assertIsNone(line.source_audio_duration_seconds)
                    summary = inspect_story_index(story.path)
                    self.assertEqual(
                        sum(row.original_audio_lines for row in summary.selections), 1
                    )

    def test_old_untimed_catalog_excludes_main_plotvoc_before_duration_is_ready(self):
        with TemporaryDirectory() as directory:
            story = plotvoc_story(Path(directory))
            original = story.path.read_bytes()
            preloader = ChapterVoicePreloader.load_optional(story.path)
            line = preloader.line_for_id("reverse1999:100631:59")
            self.assertTrue(line.has_original_speech)
            self.assertFalse(line.has_full_source_audio)
            self.assertEqual(line.source_audio_id, "610018168")
            self.assertFalse(
                preloader.line_for_id("reverse1999:100631:53").has_original_speech
            )
            self.assertEqual(story.path.read_bytes(), original)

    def test_preparation_skips_original_in_untimed_main_story(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = plotvoc_story(root)
            manifest = root / "voices.json"
            write_voice_manifest(manifest, {"version": 2, "voices": []})
            queue = plan_generation_queue(story, (), manifest)
            line_ids = {row["line_id"] for row in queue.items}
            self.assertNotIn("reverse1999:100631:59", line_ids)
            self.assertIn("reverse1999:100631:53", line_ids)

    def test_timed_main_plotvoc_ignores_old_generated_archive_authority(self):
        with TemporaryDirectory() as directory:
            story = plotvoc_story(Path(directory), timed=True)
            current = ChapterVoicePreloader.load_optional(story.path)
            original = current.line_for_id("reverse1999:100631:59")
            stale = replace(
                original,
                source_audio_status="absent",
                source_audio_id=None,
                source_audio_duration_seconds=None,
                source_audio_completeness="unknown",
                source_audio_authoritative=False,
                source_audio_main_story=False,
            )
            store = PreparedDialogueStore(
                (("reverse1999", ChapterVoicePreloader((stale,)).store),),
                (current.store,),
            )
            self.assertTrue(store.line_for_id(stale.line_id).has_full_source_audio)

    def test_stale_partial_recording_cannot_override_known_game_speech(self):
        with TemporaryDirectory() as directory:
            story = plotvoc_story(Path(directory))
            current = ChapterVoicePreloader.load_optional(story.path)
            original = current.line_for_id("reverse1999:100631:59")
            archived = replace(
                original,
                source_audio_main_story=False,
                source_audio_completeness="partial",
                source_audio_authoritative=True,
                source_audio_duration_seconds=1.0,
            )
            previous = ChapterVoicePreloader((archived,)).store
            for sources, catalogs in (
                ((("reverse1999", previous),), (current.store,)),
                ((("reverse1999", previous), ("reverse1999", current.store)), ()),
            ):
                with self.subTest(catalogs=catalogs):
                    merged = PreparedDialogueStore(sources, catalogs)
                    self.assertIs(merged.line_for_id(original.line_id), original)

    def test_source_projection_applies_to_sqlite_hydration_too(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = plotvoc_story(root)
            with (
                patch(
                    "vntts.reading.content.story_cache.story_catalog_minimum_bytes", 1
                ),
                patch(
                    "vntts.reading.content.story_cache.get_local_data_directory",
                    return_value=root,
                ),
            ):
                catalog = open_reading_catalog(story.path, game_id="reverse1999")
                with catalog.store.catalog:
                    line = catalog.store.line_for_id("reverse1999:100631:59")
                    self.assertTrue(line.has_original_speech)
                    self.assertEqual(line.source_audio_id, "610018168")

    def test_side_story_plotvoc_requires_asr_before_excluding_tts(self):
        with TemporaryDirectory() as directory:
            story = plotvoc_story(Path(directory), timed=True, kind="character_story")
            line = ChapterVoicePreloader.load_optional(story.path).line_for_id(
                "reverse1999:100631:59"
            )
            self.assertEqual(line.source_audio_status, "available")
            self.assertFalse(line.has_original_speech)
            self.assertEqual(line.source_audio_completeness, "unknown")
            self.assertTrue(
                Reverse1999GameImporter()._timed_story_requires_asr(
                    story.path, {line.line_id}
                )
            )

    def test_queue_excludes_main_plotvoc_but_keeps_side_story_until_asr(self):
        for kind in ("main_story", "character_story"):
            with self.subTest(kind=kind), TemporaryDirectory() as directory:
                root = Path(directory)
                story = plotvoc_story(root, timed=True, kind=kind)
                manifest = root / "voices.json"
                write_voice_manifest(manifest, {"version": 2, "voices": []})
                queue = plan_generation_queue(story, (), manifest)
                line_ids = {row["line_id"] for row in queue.items}
                self.assertEqual(
                    "reverse1999:100631:59" in line_ids, kind != "main_story"
                )
                self.assertIn("reverse1999:100631:53", line_ids)
                self.assertEqual(
                    Reverse1999GameImporter()._timed_story_requires_asr(
                        story.path, {"reverse1999:100631:59"}
                    ),
                    kind != "main_story",
                )

    def test_cue_wait_preserves_exact_wem_duration_and_waits_for_scheduled_end(self):
        with TemporaryDirectory() as directory:
            story = plotvoc_story(Path(directory), timed=True, wait=9.5)
            self.assertEqual(
                story.records[2].document["source_audio_duration_seconds"], 7.253333
            )
            line = ChapterVoicePreloader.load_optional(story.path).line_for_id(
                "reverse1999:100631:59"
            )
            self.assertTrue(line.has_full_source_audio)
            self.assertEqual(line.source_audio_duration_seconds, 9.5)

    def test_preparation_migrates_nested_cue_without_rewriting_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = plotvoc_story(root)
            original = story.path.read_bytes()
            self.assertTrue(source_audio_semantics_need_migration(story))
            successor = reset_stale_source_audio_semantics(
                story, root / "prepared" / "story-index.jsonl"
            )
            self.assertEqual(successor.records[2].source_audio_status, "available")
            self.assertEqual(
                successor.records[2].document["source_audio_completeness"], "full"
            )
            self.assertEqual(story.path.read_bytes(), original)
