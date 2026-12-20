import hashlib
import json
import os
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from vntts_artifacts.story_index import (
    load_story_index_document,
    write_story_index,
)

import vntts.chapter_voice_preload as preload_module
import vntts.path_safety as path_safety
from tests.authoring_fixtures import tree_hashes
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from tests.story_fixtures import write_verified_source_story
from vntts.chapter_voice_preload import ChapterVoicePreloader
from vntts.reading import dialogue_keys
from vntts.reading.dialogue import ChapterDialogue, ChapterMatch
from vntts.reading.tracking import IncrementalDialogTracker


def dialogue_document():
    return {
        "dialogue": [
            {
                "chapter": "24006",
                "sequence": 10,
                "speaker_name": "Kamuta",
                "text": "These old ones are enough to carry everyone.",
            },
            {
                "chapter": "24006",
                "sequence": 20,
                "speaker_name": "Fatutu",
                "text": "Besides, brother, you will dive in after him!",
            },
            {
                "chapter": "24006",
                "sequence": 30,
                "speaker_name": "Selone",
                "text": "The tide is changing.",
            },
            {
                "chapter": "99001",
                "sequence": 10,
                "speaker_name": "Fatutu",
                "text": "A completely different scene.",
            },
        ]
    }


def story_index_document():
    records = [
        {
            "record_type": "metadata",
            "schema": "vntts.story-index",
            "schema_version": 1,
            "line_count": len(dialogue_document()["dialogue"]),
            "source_audio_completion": "duration-seconds",
        }
    ]
    for position, dialogue in enumerate(dialogue_document()["dialogue"]):
        record = {
            "record_type": "line",
            "line_id": f"test:{position}",
            "chapter": dialogue["chapter"],
            "sequence": dialogue["sequence"],
            "speaker": dialogue["speaker_name"],
            "text": dialogue["text"],
            "kind": "dialogue",
        }
        if position == 0:
            record.update(
                source_audio_status="available",
                source_audio_id="voice-7",
                source_audio_duration_seconds=2.75,
            )
        records.append(record)
    return "\n".join(json.dumps(record) for record in records) + "\n"


class _EvidenceReadFailure:
    def __init__(self, test, evidence):
        self.test = test
        self.evidence = evidence
        self.payload = evidence.read_bytes()
        self.original_open = path_safety.open_regular_binary
        self.streams = []
        self.reads = []
        self.error = OSError("evidence read failed after valid bytes")

    @contextmanager
    def admitted(self, candidate):
        if Path(candidate) != self.evidence:
            with self.original_open(candidate) as source:
                yield source
            return
        with self.original_open(candidate) as original:
            self.streams.append(original)

            def read(size=-1):
                if self.reads:
                    raise self.error
                captured = original.read(size)
                self.test.assertEqual(captured, self.payload)
                self.reads.append(captured)
                if size < 0:
                    raise self.error
                return captured

            yield SimpleNamespace(read=read)


class ChapterVoicePreloaderTest(unittest.TestCase):
    def test_symbol_only_resolution_preserves_exact_identity_across_matchers(self):
        for canonical, observed in (
            ("!", "！"),
            ("?!", "？ \t ！"),
            ("…", ". . ."),
            ("_", "＿"),
            ("—", "—"),
            ("(", "（"),
            (")", "）"),
            ("“", "“"),
            ("”", "”"),
            ("+", "＋"),
            ("$", "＄"),
            ("^", "＾"),
            ("☀", "☀"),
            ("™", "™"),
        ):
            row = ChapterDialogue("symbol", "1", 1, "Ada", canonical, "a" * 64)
            for method in (
                "resolve_exact_with_result",
                "resolve_exact_among",
                "resolve_complete_among",
                "resolve_bounded_among",
            ):
                with self.subTest(
                    canonical=canonical, observed=observed, method=method
                ):
                    preloader = ChapterVoicePreloader((row,))
                    resolver = getattr(preloader, method)
                    arguments = (
                        ()
                        if method == "resolve_exact_with_result"
                        else ((row.line_id,),)
                    )
                    selected, result = resolver("Ada", observed, *arguments)
                    self.assertIs(selected, row)
                    self.assertEqual(
                        result, "exact" if not arguments else "expected-exact"
                    )
                    self.assertEqual(selected.text, canonical)
                    self.assertEqual(preloader.current_match, ChapterMatch("1", 1, 1.0))

    def test_symbol_only_resolution_never_uses_lexical_empty_or_fuzzy_equality(self):
        for canonical, observed in (
            ("!", "?"),
            ("?!", "!?"),
            ("…", ".."),
            ("_?", "_!"),
            ("_", "_?"),
            ("!", ""),
            ("!", " \t "),
            ("", ""),
            (" ", "\t"),
            ("™", "TM"),
            ("TM", "™"),
            ("№", "No"),
            ("No", "№"),
            ("℅", "c/o"),
            ("c/o", "℅"),
            ("!", "\ufffc"),
            ("!", "\ufffd"),
            ("_word", "_"),
            ("_", "_word"),
        ):
            row = ChapterDialogue("symbol", "1", 1, "Ada", canonical, "a" * 64)
            for method in (
                "resolve_exact_with_result",
                "resolve_exact_among",
                "resolve_complete_among",
                "resolve_bounded_among",
            ):
                with self.subTest(
                    canonical=canonical, observed=observed, method=method
                ):
                    preloader = ChapterVoicePreloader((row,))
                    previous = ChapterMatch("previous", 9, 1.0)
                    preloader.current_match = previous
                    arguments = (
                        ()
                        if method == "resolve_exact_with_result"
                        else ((row.line_id,),)
                    )
                    selected, _result = getattr(preloader, method)(
                        "Ada", observed, *arguments
                    )
                    self.assertIsNone(selected)
                    self.assertIs(preloader.current_match, previous)

    def test_symbol_only_expected_resolution_keeps_ambiguity_and_context(self):
        rows = tuple(
            ChapterDialogue(str(index), "1", index, "Ada", text, "a" * 64)
            for index, text in enumerate(("?!", "？ ！", "!"), 1)
        )
        for method in (
            "resolve_exact_among",
            "resolve_complete_among",
            "resolve_bounded_among",
        ):
            with self.subTest(method=method):
                preloader = ChapterVoicePreloader(rows)
                previous = ChapterMatch("previous", 9, 1.0)
                preloader.current_match = previous
                resolver = getattr(preloader, method)
                selected, result = resolver("Ada", "?!", [row.line_id for row in rows])
                self.assertIsNone(selected)
                if method != "resolve_bounded_among":
                    self.assertEqual(result, "expected-ambiguous")
                self.assertIs(preloader.current_match, previous)
                if method != "resolve_bounded_among":
                    self.assertEqual(
                        resolver(
                            "Unknown",
                            "！",
                            [row.line_id for row in rows],
                            update_context=False,
                        ),
                        (rows[-1], "expected-text-only"),
                    )
                    self.assertIs(preloader.current_match, previous)

    def test_symbols_and_short_text_keep_distinct_matching_rules(self):
        row = ChapterDialogue("word", "1", 1, "Ada", "_word", "a" * 64)
        preloader = ChapterVoicePreloader((row,))
        for observed in ("", "!", "_", "_" * 25):
            with self.subTest(observed=observed):
                self.assertIsNone(
                    preloader.resolve_unique_prefix(
                        "Ada", observed, minimum_characters=0
                    )
                )
                self.assertIsNone(
                    preloader.resolve_unique_prefix_by_text(
                        observed, minimum_characters=0
                    )
                )
                self.assertFalse(
                    preloader.is_unique_incomplete_prefix(
                        "Ada", observed, minimum_characters=0
                    )
                )
        for canonical, observed, accepted in (
            ("No.", "Go.", False),
            ("I", "J", False),
            ("100", "101", True),
            ("Not.", "Now.", True),
        ):
            with self.subTest(canonical=canonical, observed=observed):
                row = ChapterDialogue("word", "1", 1, "Ada", canonical, "a" * 64)
                preloader = ChapterVoicePreloader((row,))
                self.assertIs(
                    preloader.resolve_complete_among("Ada", observed, [row.line_id])[0],
                    row if accepted else None,
                )

    def test_declared_continuation_keeps_raw_chapter_in_document_and_admitted_index(
        self,
    ):
        entries = [
            {
                "line_id": "test:opening",
                "chapter": "opening",
                "sequence": 1,
                "speaker_name": "Ada",
                "text": "Before the game.",
            },
            {
                "line_id": "test:continuation",
                "chapter": "continuation",
                "sequence": 7,
                "speaker_name": "Ada",
                "text": "After the game.",
                "episode_start_chapter": "opening",
            },
        ]
        projected = ChapterVoicePreloader.from_document({"dialogue": entries})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "story-index.jsonl"
            write_story_index(
                path,
                {"game": "Test", "language": "en"},
                [
                    entry
                    | {
                        "record_type": "line",
                        "speaker": entry["speaker_name"],
                        "kind": "dialogue",
                    }
                    for entry in entries
                ],
            )
            indexed = ChapterVoicePreloader.load_optional(path)
            with (
                patch(
                    "vntts.reading.content.story_cache.story_catalog_minimum_bytes", 0
                ),
                patch(
                    "vntts.reading.content.story_cache.story_catalog_path",
                    return_value=Path(directory) / "cache.sqlite3",
                ),
            ):
                catalog = ChapterVoicePreloader.load_optional(path)
                with catalog.store.catalog:
                    self.assertEqual(tuple(catalog.dialogue), tuple(indexed.dialogue))
        for preloader in (projected, indexed):
            self.assertIsNone(
                preloader.line_for_id("test:opening").episode_start_chapter
            )
            continuation = preloader.line_for_id("test:continuation")
            self.assertEqual(continuation.chapter, "continuation")
            self.assertEqual(continuation.sequence, 7)
            self.assertEqual(continuation.episode_start_chapter, "opening")

    def test_story_order_preserves_nonmonotonic_ids_in_preflight_and_recommendation(
        self,
    ):
        entries = [
            {
                "line_id": f"test:{sequence}",
                "chapter": "1",
                "sequence": sequence,
                "story_order": position,
                "speaker_name": speaker,
                "text": text,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
            for position, sequence, speaker, text in (
                (24, 24, "Cora", "Previous dialogue."),
                (26, 111, "Ada", "The inserted dialogue."),
                (27, 26, "Bea", "Next dialogue."),
            )
        ]
        projected = ChapterVoicePreloader.from_document({"dialogue": entries})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "story-index.jsonl"
            write_story_index(
                path,
                {"game": "Test", "language": "en"},
                [
                    entry
                    | {
                        "record_type": "line",
                        "speaker": entry["speaker_name"],
                        "kind": "dialogue",
                    }
                    for entry in reversed(entries)
                ],
            )
            indexed = ChapterVoicePreloader.load_optional(path)
        for preloader in (projected, indexed):
            with self.subTest(loader=preloader):
                preloader.select_line_id("test:111")
                self.assertEqual(preloader.current_match.sequence, 111)
                self.assertEqual(
                    [row.line_id for row in preloader.live_voice_preflight_rows()],
                    ["test:111", "test:26"],
                )
                self.assertEqual(
                    preloader.recommend("Ada", "The inserted dialogue.", limit=1),
                    ("Bea",),
                )
                self.assertEqual(
                    [row.line_id for row in preloader.chapter_rows("1")],
                    ["test:24", "test:111", "test:26"],
                )
        self.assertEqual(projected.chapter_rows("1"), indexed.chapter_rows("1"))

    def test_duplicate_exact_dialogue_uses_story_distance(self):
        preloader = ChapterVoicePreloader(
            [
                ChapterDialogue(
                    "old", "1", 110, "Bea", "Repeated text.", "a" * 64, story_order=1
                ),
                ChapterDialogue(
                    "anchor", "1", 111, "Ada", "Current text.", "b" * 64, story_order=4
                ),
                ChapterDialogue(
                    "next", "1", 26, "Bea", "Repeated text.", "a" * 64, story_order=5
                ),
            ]
        )
        preloader.select_line_id("anchor")
        self.assertEqual(
            preloader.resolve_exact("Bea", "Repeated text.").line_id, "next"
        )

    def test_ranks_upcoming_unique_speakers_after_matching_partial_dialogue(self):
        preloader = ChapterVoicePreloader.from_document(dialogue_document())

        recommendations = preloader.recommend(
            "Kamuta",
            "These old ones are enough to carry",
        )

        self.assertEqual(recommendations, ("Fatutu", "Selone"))
        self.assertIsNone(preloader.current_match)

    def test_retains_chapter_during_short_following_ocr_observation(self):
        preloader = ChapterVoicePreloader.from_document(dialogue_document())
        preloader.current_match = ChapterMatch("24006", 10, 1.0)

        recommendations = preloader.recommend("Narrator", "A")

        self.assertEqual(recommendations, ("Kamuta", "Fatutu", "Selone"))

    def test_warmup_stays_in_known_chapter_when_partial_text_matches_another(self):
        preloader = ChapterVoicePreloader(
            (
                ChapterDialogue(
                    "foreign",
                    "other",
                    1,
                    "Narrator",
                    "Lore picks up her uniform and signs a thank-you.",
                    "a" * 64,
                ),
                ChapterDialogue(
                    "foreign-next", "other", 2, "Bkornblume", "Hello.", "b" * 64
                ),
                ChapterDialogue(
                    "current", "chapter", 42, "Cornerstone", "Who can say?", "c" * 64
                ),
                ChapterDialogue(
                    "next",
                    "chapter",
                    43,
                    "Duvalle",
                    "Thank you ever so much, madam.",
                    "d" * 64,
                ),
            )
        )
        preloader.select_line_id("current")
        context = preloader.current_match
        for text in ("Thank yo", "Thank you eve", "Thank you ever so much, madam."):
            with self.subTest(text=text):
                self.assertEqual(
                    preloader.recommend("Narrator", text), ("Cornerstone", "Duvalle")
                )
                self.assertIs(preloader.current_match, context)

    def test_does_not_guess_from_ambiguous_speaker_without_enough_text(self):
        preloader = ChapterVoicePreloader.from_document(dialogue_document())

        self.assertEqual(preloader.recommend("Fatutu", "Hi"), ())

    def test_matching_reuses_indexed_text_normalization(self):
        first = ChapterDialogue("first", "1", 1, "Ada", "It's time to go.", "a" * 64)
        second = ChapterDialogue("second", "1", 2, "Bea", "We should hurry.", "b" * 64)
        with patch(
            "vntts.reading.dialogue_keys.normalized", wraps=dialogue_keys.normalized
        ) as normalize:
            preloader = ChapterVoicePreloader((first, second))
            line, result = preloader.resolve_exact_among(
                "Ada", "It’s time to go", ("first", "second")
            )
            recommendations = preloader.recommend("Ada", "It's time to")

        self.assertEqual((line, result), (first, "expected-normalized-exact"))
        self.assertEqual(recommendations, ("Bea",))
        for row in preloader.dialogue:
            self.assertEqual(
                [call.args for call in normalize.call_args_list].count((row.text,)), 1
            )

    def test_optional_loader_tolerates_missing_and_invalid_index(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "dialogue.json"
            self.assertEqual(ChapterVoicePreloader.load_optional(path).dialogue, ())
            path.write_text("not json", encoding="utf-8")
            self.assertEqual(ChapterVoicePreloader.load_optional(path).dialogue, ())
            path.write_text(story_index_document(), encoding="utf-8")
            self.assertEqual(len(ChapterVoicePreloader.load_optional(path).dialogue), 4)
            records = [json.loads(row) for row in story_index_document().splitlines()]
            records[0]["collections"] = None
            path.write_text("\n".join(json.dumps(row) for row in records) + "\n")
            preloader = ChapterVoicePreloader.load_optional(path)
            self.assertEqual(len(preloader.dialogue), 4)
            self.assertIsNone(preloader.story_title_for("24006", "test:0"))

    def test_exact_resolution_returns_stable_line_identity_and_text_hash(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "story.jsonl"
            path.write_text(story_index_document(), encoding="utf-8")
            preloader = ChapterVoicePreloader.load_optional(path)

            line = preloader.resolve_exact(
                "KAMUTA",
                "These old ones are enough to carry everyone.",
            )

        self.assertEqual(line.line_id, "test:0")
        self.assertEqual(
            line.text_sha256,
            hashlib.sha256(line.text.encode("utf-8")).hexdigest(),
        )
        self.assertEqual(line.source_audio_status, "available")
        self.assertEqual(line.source_audio_id, "voice-7")
        self.assertIsNone(line.source_audio_duration_seconds)
        self.assertFalse(line.source_audio_authoritative)

    def test_story_title_follows_exact_collection_and_does_not_guess_silent_events(
        self,
    ):
        records = [json.loads(row) for row in story_index_document().splitlines()]
        records[0]["collections"] = [
            {
                "collection_id": " first ",
                "title": "First story",
                "kind": "story",
                "order": 1,
            },
            {
                "collection_id": "second",
                "title": "Second story",
                "kind": "story",
                "order": 2,
            },
        ]
        for row in records[1:]:
            row["collection_id"] = "first" if row["line_id"] == "test:0" else "second"
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "story.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in records) + "\n")
            preloader = ChapterVoicePreloader.load_optional(path)

        self.assertEqual(preloader.story_title_for("24006", "test:0"), "First story")
        self.assertEqual(preloader.story_title_for("24006", "test:1"), "Second story")
        self.assertIsNone(preloader.story_title_for("24006"))
        self.assertEqual(preloader.story_title_for("99001"), "Second story")
        self.assertIsNone(preloader.story_title_for("missing"))

    def test_normalized_exact_resolution_tolerates_punctuation_only_ocr_drift(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "story.jsonl"
            path.write_text(story_index_document(), encoding="utf-8")
            preloader = ChapterVoicePreloader.load_optional(path)

            line, result = preloader.resolve_exact_with_result(
                "Kamuta",
                "These old ones are enough to carry everyone",
            )

        self.assertEqual(line.line_id, "test:0")
        self.assertEqual(result, "normalized-exact")

    def test_explicit_line_selection_uses_identity_without_text_resolution(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "story.jsonl"
            path.write_text(story_index_document(), encoding="utf-8")
            preloader = ChapterVoicePreloader.load_optional(path)

            line = preloader.select_line_id("test:1")

        self.assertEqual(line.line_id, "test:1")
        self.assertEqual(preloader.current_match, ChapterMatch("24006", 20, 1.0))
        self.assertIsNone(preloader.select_line_id("missing"))

    def test_expected_resolution_allows_one_text_only_nameplate_recovery(self):
        text = "Only the explicit branch candidate may match."
        preloader = ChapterVoicePreloader.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": 1,
                        "line_id": "line-a",
                        "speaker_name": "Ada",
                        "text": text,
                        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    },
                    {
                        "chapter": "1",
                        "sequence": 2,
                        "line_id": "line-b",
                        "speaker_name": "Bea",
                        "text": "Another branch.",
                        "text_sha256": hashlib.sha256(b"Another branch.").hexdigest(),
                    },
                ]
            }
        )

        line, result = preloader.resolve_exact_among(
            "corrupted nameplate",
            text,
            ("line-a", "line-b"),
        )

        self.assertEqual(line.line_id, "line-a")
        self.assertEqual(result, "expected-text-only")
        self.assertEqual(preloader.current_match, ChapterMatch("1", 1, 1.0))

    def test_exact_evidence_requires_full_identity_and_preserves_context(self):
        text = "Only the explicit branch candidate may match."
        first = ChapterDialogue("first", "1", 1, "Ada", text, "a" * 64)
        duplicate = ChapterDialogue("duplicate", "1", 2, "Bea", text, "a" * 64)
        missing_checksum = ChapterDialogue(
            "missing-checksum", "1", 3, "Ada", text, None
        )
        missing_id = ChapterDialogue(None, "1", 4, "Ada", text, "a" * 64)
        preloader = ChapterVoicePreloader(
            (first, duplicate, missing_checksum, missing_id)
        )
        previous_match = ChapterMatch("other-chapter", 9, 1.0)
        preloader.current_match = previous_match

        for observed, candidates, expected in (
            (text, ("first",), (first, "expected-text-only")),
            (text, ("first", "duplicate"), (None, "expected-ambiguous")),
            ("Only the explicit branch", ("first",), (None, "expected-no-match")),
            (text, ("missing-checksum",), (None, "expected-no-match")),
            (text, ("missing-id",), (None, "expected-no-match")),
        ):
            with self.subTest(observed=observed, candidates=candidates):
                result = preloader.resolve_exact_among(
                    "", observed, candidates, update_context=False
                )

                self.assertEqual(result, expected)
                self.assertIs(preloader.current_match, previous_match)

    def test_expected_resolution_rejects_ambiguous_repeated_text(self):
        text = "The same repeated line."
        digest = hashlib.sha256(text.encode()).hexdigest()
        preloader = ChapterVoicePreloader.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": sequence,
                        "line_id": f"line-{sequence}",
                        "speaker_name": "Ada",
                        "text": text,
                        "text_sha256": digest,
                    }
                    for sequence in (1, 2)
                ]
            }
        )

        line, result = preloader.resolve_exact_among(
            "Ada",
            text,
            ("line-1", "line-2"),
        )

        self.assertIsNone(line)
        self.assertEqual(result, "expected-ambiguous")

    def test_bounded_resolution_accepts_unique_prefix_and_ocr_drift(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "story.jsonl"
            path.write_text(story_index_document(), encoding="utf-8")
            preloader = ChapterVoicePreloader.load_optional(path)

            prefix, prefix_result = preloader.resolve_bounded_among(
                "Narrator",
                "Kamuta These old ones are enough to carry",
                ("test:0", "test:1"),
            )
            drifted, drifted_result = preloader.resolve_bounded_among(
                "Fatutu",
                "Besides, brother, you will dive in after hem!",
                ("test:1", "test:2"),
            )

        self.assertEqual(prefix.line_id, "test:0")
        self.assertEqual(prefix_result, "expected-bounded-prefix")
        self.assertEqual(drifted.line_id, "test:1")
        self.assertEqual(drifted_result, "expected-bounded-similarity")

    def test_bounded_resolution_does_not_scan_the_story(self):
        class IndexedOnly(tuple):
            def __iter__(self):
                raise AssertionError("Bounded matching must use the line ID index")

        text = "The expected dialogue starts here and continues."
        line = ChapterDialogue("line-1", "1", 1, "Ada", text, "a" * 64)
        preloader = ChapterVoicePreloader((line,))
        preloader.dialogue = IndexedOnly(preloader.dialogue)

        selected, result = preloader.resolve_bounded_among(
            "Ada", "The expected dialogue starts", ("line-1",)
        )

        self.assertIs(selected, line)
        self.assertEqual(result, "expected-bounded-prefix")

    def test_bounded_resolution_normalizes_curly_apostrophe_and_leading_noise(self):
        rows = []
        for sequence, speaker, text in (
            (
                1,
                "Hotelier",
                "You know, pragmatism, it's all the rage with those big shots in London.",
            ),
            (2, "Narrator", "The old woman raises a finger to her lips."),
        ):
            rows.append(
                {
                    "chapter": "1",
                    "sequence": sequence,
                    "line_id": f"line-{sequence}",
                    "speaker_name": speaker,
                    "text": text,
                    "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                }
            )
        preloader = ChapterVoicePreloader.from_document({"dialogue": rows})

        apostrophe, apostrophe_result = preloader.resolve_bounded_among(
            "Hotelier",
            "You know, pragmatism, it’s all the r",
            ("line-1", "line-2"),
        )
        noisy, noisy_result = preloader.resolve_bounded_among(
            "Narrator",
            "r RPA The old woman raises a fin",
            ("line-1", "line-2"),
        )

        self.assertEqual(apostrophe.line_id, "line-1")
        self.assertEqual(apostrophe_result, "expected-bounded-prefix")
        self.assertEqual(noisy.line_id, "line-2")
        self.assertEqual(noisy_result, "expected-bounded-prefix")

    def test_bounded_resolution_recovers_unknown_nameplate_with_frame_noise(self):
        text = "Now now, what's all the fuss about?"
        following = "Mrs. Owen, this young witch is trying to check in."
        preloader = ChapterVoicePreloader.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "314601",
                        "sequence": 52,
                        "line_id": "reverse1999:314601:52",
                        "speaker_name": "???",
                        "text": text,
                        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    },
                    {
                        "chapter": "314601",
                        "sequence": 53,
                        "line_id": "reverse1999:314601:53",
                        "speaker_name": "Hotelier",
                        "text": following,
                        "text_sha256": hashlib.sha256(following.encode()).hexdigest(),
                    },
                ]
            }
        )

        line, result = preloader.resolve_bounded_among(
            "Narrator",
            "ae ? Now now, what's all the fuss about? bb ]",
            ("reverse1999:314601:52", "reverse1999:314601:53"),
        )

        self.assertEqual(line.line_id, "reverse1999:314601:52")
        self.assertEqual(result, "expected-bounded-ocr-suffix")

    def test_bounded_resolution_uses_nameplate_for_unique_short_line(self):
        rows = []
        for sequence, speaker, text in (
            (1, "Rhiannon", "I, erhm ..."),
            (2, "Narrator", "He pushes the coins back to her."),
            (3, "Hotelier", "Best you go home before dark."),
        ):
            rows.append(
                {
                    "chapter": "1",
                    "sequence": sequence,
                    "line_id": f"line-{sequence}",
                    "speaker_name": speaker,
                    "text": text,
                    "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                }
            )
        preloader = ChapterVoicePreloader.from_document({"dialogue": rows})

        line, result = preloader.resolve_bounded_among(
            "Narrator",
            "Rhiannon a on I, erhm ... i",
            ("line-1", "line-2", "line-3"),
        )

        self.assertEqual(line.line_id, "line-1")
        self.assertEqual(result, "expected-bounded-speaker-text")

    def test_bounded_resolution_accepts_unique_long_narrator_ocr_drift(self):
        rows = []
        for sequence, text in (
            (1, "Mrs. Owen catches herself a moment too late."),
            (2, "The hotelier turns away without another word."),
        ):
            rows.append(
                {
                    "chapter": "1",
                    "sequence": sequence,
                    "line_id": f"line-{sequence}",
                    "speaker_name": "Narrator",
                    "text": text,
                    "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                }
            )
        preloader = ChapterVoicePreloader.from_document({"dialogue": rows})

        line, result = preloader.resolve_bounded_among(
            "Narrator",
            "Mrs. Owen catches herself a momei",
            ("line-1", "line-2"),
        )

        self.assertEqual(line.line_id, "line-1")
        self.assertEqual(result, "expected-bounded-speaker-prefix")

    def test_bounded_resolution_rejects_short_or_ambiguous_prefix(self):
        text = "The same repeated dialogue continues for a while."
        digest = hashlib.sha256(text.encode()).hexdigest()
        preloader = ChapterVoicePreloader.from_document(
            {
                "dialogue": [
                    {
                        "chapter": "1",
                        "sequence": sequence,
                        "line_id": f"line-{sequence}",
                        "speaker_name": "Ada",
                        "text": text,
                        "text_sha256": digest,
                    }
                    for sequence in (1, 2)
                ]
            }
        )

        ambiguous, ambiguous_result = preloader.resolve_bounded_among(
            "Ada", "The same repeated dialogue", ("line-1", "line-2")
        )
        short, short_result = preloader.resolve_bounded_among("Ada", "The", ("line-1",))

        self.assertIsNone(ambiguous)
        self.assertEqual(ambiguous_result, "expected-ambiguous")
        self.assertIsNone(short)
        self.assertEqual(short_result, "expected-no-match")
        diagnostics = preloader.last_resolution_diagnostics
        self.assertEqual(
            diagnostics["normalized_text_sha256"],
            hashlib.sha256(b"the").hexdigest(),
        )
        self.assertEqual(diagnostics["speaker_candidate_count"], 1)
        self.assertEqual(
            diagnostics["candidate_rejection_reason"],
            "bounded-threshold-not-met",
        )

    def test_bounded_resolution_does_not_select_short_line_before_longer_prefix(self):
        rows = []
        for sequence, text in (
            (1, "You know."),
            (2, "You know, this is a substantially longer story."),
        ):
            rows.append(
                {
                    "chapter": "1",
                    "sequence": sequence,
                    "line_id": f"line-{sequence}",
                    "speaker_name": "Ada",
                    "text": text,
                    "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                }
            )
        preloader = ChapterVoicePreloader.from_document({"dialogue": rows})

        line, result = preloader.resolve_bounded_among(
            "Narrator", "notelier You know", ("line-1", "line-2")
        )

        self.assertIsNone(line)
        self.assertEqual(result, "expected-no-match")

    def test_bounded_short_reply_cannot_override_current_dialogue_evidence(self):
        for previous, observed in (
            (
                "I'm afraid I won't be handling your make-up assignment. You'll have to ask those old gentlemen in the office when applications open.",
                "I'm afraid I won't be handling your make-up assignment. You'll have to ask those old gentlernen in the office when applications open.",
            ),
            (
                "You can ask me about the buildings after the lecture.",
                "You can ask me about the buildings after the lecturc.",
            ),
            (
                "You can ask me about the buildings after the lecture.",
                "You can ask me about the buildings",
            ),
        ):
            with self.subTest(observed=observed):
                lines = tuple(
                    ChapterDialogue(
                        f"line-{i}",
                        "1",
                        i,
                        speaker,
                        text,
                        hashlib.sha256(text.encode()).hexdigest(),
                    )
                    for i, (speaker, text) in enumerate(
                        (
                            ("Cornerstone", previous),
                            (
                                "Duvalle",
                                "No, Professor. I was just curious about the future.",
                            ),
                            ("Cornerstone", "Me?"),
                        ),
                        1,
                    )
                )
                preloader = ChapterVoicePreloader(lines)
                line, _result = preloader.resolve_bounded_among(
                    "Cornerstone", observed, (row.line_id for row in lines)
                )
                self.assertIs(line, lines[0])

    def test_bounded_short_reply_requires_unambiguous_complete_words(self):
        for observation, competitor, expected in (
            ("Me?", "A completely different next reply.", "reply"),
            ("Cornerstone Me?", "A completely different next reply.", "reply"),
            ("Me?", "Me? Are you asking about the monument?", None),
            ("Cornerstone Me?", "Me? Are you asking about the monument?", None),
            ("The assignment is ready.", "An unrelated next reply.", None),
            ("The gentlemen are here.", "An unrelated next reply.", None),
        ):
            with self.subTest(observation=observation, competitor=competitor):
                lines = tuple(
                    ChapterDialogue(
                        key,
                        "1",
                        i,
                        "Cornerstone",
                        text,
                        hashlib.sha256(text.encode()).hexdigest(),
                    )
                    for i, (key, text) in enumerate(
                        (("reply", "Me?"), ("competitor", competitor)), 1
                    )
                )
                preloader = ChapterVoicePreloader(lines)
                line, _result = preloader.resolve_bounded_among(
                    "Cornerstone", observation, (row.line_id for row in lines)
                )
                self.assertEqual(None if line is None else line.line_id, expected)

    def test_unique_prefix_resolves_full_indexed_dialogue(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "story.jsonl"
            path.write_text(story_index_document(), encoding="utf-8")
            preloader = ChapterVoicePreloader.load_optional(path)

            line = preloader.resolve_unique_prefix(
                "Kamuta",
                "These old ones are enough",
            )

        self.assertEqual(line.line_id, "test:0")
        self.assertEqual(line.text, "These old ones are enough to carry everyone.")
        self.assertIsNone(preloader.current_match)

    def test_unique_prefix_checks_current_chapter_before_global_corpus(self):
        first = ChapterDialogue(
            "chapter-1:1",
            "chapter-1",
            1,
            "Narrator",
            "The shared opening phrase continues here.",
            "a" * 64,
        )
        second = ChapterDialogue(
            "chapter-2:1",
            "chapter-2",
            1,
            "Narrator",
            "The shared opening phrase ends differently.",
            "b" * 64,
        )
        preloader = ChapterVoicePreloader((first, second))
        preloader.current_match = ChapterMatch("chapter-2", 0, 1.0)
        line = preloader.resolve_unique_prefix(
            "Narrator",
            "The shared opening phrase",
        )

        self.assertEqual(line, second)
        self.assertEqual(preloader.current_match.sequence, 0)

    def test_unique_prefix_keeps_global_fallback_outside_current_chapter(self):
        current = ChapterDialogue(
            "chapter-1:1",
            "chapter-1",
            1,
            "Narrator",
            "An unrelated current line.",
            "a" * 64,
        )
        fallback = ChapterDialogue(
            "chapter-2:1",
            "chapter-2",
            1,
            "Narrator",
            "The globally unique fallback line.",
            "b" * 64,
        )
        preloader = ChapterVoicePreloader((current, fallback))
        preloader.current_match = ChapterMatch("chapter-1", 0, 1.0)

        line = preloader.resolve_unique_prefix(
            "Narrator",
            "The globally unique fallback",
        )

        self.assertEqual(line, fallback)

    def test_unique_text_prefix_recovers_speaker_lost_by_ocr(self):
        hotelier = ChapterDialogue(
            "chapter-1:20",
            "chapter-1",
            20,
            "Hotelier",
            "You know, we once had a guest who brought a water horse inside.",
            "b" * 64,
        )
        narrator = ChapterDialogue(
            "chapter-1:19",
            "chapter-1",
            19,
            "Narrator",
            "An unrelated line establishes the current chapter.",
            "a" * 64,
        )
        preloader = ChapterVoicePreloader((narrator, hotelier))
        preloader.current_match = ChapterMatch("chapter-1", 19, 1.0)

        line = preloader.resolve_unique_prefix_by_text(
            "You know, we once had a guest who brought"
        )

        self.assertEqual(line, hotelier)
        self.assertEqual(preloader.current_match.sequence, 19)

    def test_unique_text_prefix_rejects_ambiguous_current_chapter(self):
        first = ChapterDialogue(
            "chapter-1:1",
            "chapter-1",
            1,
            "Hotelier",
            "The shared long opening ends one way.",
            "a" * 64,
        )
        second = ChapterDialogue(
            "chapter-1:2",
            "chapter-1",
            2,
            "Rhiannon",
            "The shared long opening ends another way.",
            "b" * 64,
        )
        preloader = ChapterVoicePreloader((first, second))
        preloader.current_match = ChapterMatch("chapter-1", 0, 1.0)

        line = preloader.resolve_unique_prefix_by_text("The shared long opening")

        self.assertIsNone(line)
        self.assertEqual(preloader.current_match.sequence, 0)

    def test_unique_text_prefix_does_not_escape_established_chapter(self):
        current = ChapterDialogue(
            "chapter-1:1",
            "chapter-1",
            1,
            "Narrator",
            "The current chapter line.",
            "a" * 64,
        )
        elsewhere = ChapterDialogue(
            "chapter-2:1",
            "chapter-2",
            1,
            "Hotelier",
            "The globally unique dialogue belongs elsewhere.",
            "b" * 64,
        )
        preloader = ChapterVoicePreloader((current, elsewhere))
        preloader.current_match = ChapterMatch("chapter-1", 1, 1.0)

        line = preloader.resolve_unique_prefix_by_text(
            "The globally unique dialogue belongs"
        )

        self.assertIsNone(line)

    def test_short_or_ambiguous_prefix_does_not_guess_dialogue(self):
        document = story_index_document()
        extra = {
            "record_type": "line",
            "line_id": "test:extra",
            "chapter": "24006",
            "sequence": 11,
            "speaker": "Kamuta",
            "text": "These old ones are enough to carry two people.",
            "kind": "dialogue",
        }
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "story.jsonl"
            path.write_text(document + json.dumps(extra) + "\n", encoding="utf-8")
            preloader = ChapterVoicePreloader.load_optional(path)

            short = preloader.resolve_unique_prefix("Kamuta", "These old")
            ambiguous = preloader.resolve_unique_prefix(
                "Kamuta",
                "These old ones are enough to carry",
            )

        self.assertIsNone(short)
        self.assertIsNone(ambiguous)

    def test_unique_incomplete_prefix_waits_for_known_full_line(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "story.jsonl"
            path.write_text(story_index_document(), encoding="utf-8")
            preloader = ChapterVoicePreloader.load_optional(path)

            partial = preloader.is_unique_incomplete_prefix(
                "Kamuta",
                "These old ones are enough",
            )
            complete = preloader.is_unique_incomplete_prefix(
                "Kamuta",
                "These old ones are enough to carry everyone.",
            )

        self.assertTrue(partial)
        self.assertFalse(complete)

    def test_complete_short_prefix_emits_once_despite_longer_known_line(self):
        short = ChapterDialogue(
            "reverse1999:314002:15",
            "314002",
            15,
            "Rossella",
            "Ms. Cornerstone ...",
            "a" * 64,
        )
        for longer_chapter in ("314002", "314004"):
            with self.subTest(longer_chapter=longer_chapter):
                longer = ChapterDialogue(
                    f"reverse1999:{longer_chapter}:6",
                    longer_chapter,
                    6,
                    "Rossella",
                    "Ms. Cornerstone and I have entered the main building.",
                    "b" * 64,
                )
                preloader = ChapterVoicePreloader((short, longer))
                preloader.current_match = ChapterMatch("314002", 14, 1.0)
                self.assertFalse(
                    preloader.is_unique_incomplete_prefix(
                        short.speaker,
                        short.text,
                    )
                )
                self.assertIsNone(
                    preloader.resolve_unique_prefix(short.speaker, short.text)
                )
                self.assertEqual(
                    preloader.resolve_exact(short.speaker, short.text), short
                )

                now = [0.0]
                tracker = IncrementalDialogTracker(
                    stability_frames=2,
                    idle_flush_seconds=0.4,
                    complete_dialogue_only=True,
                    incomplete_dialogue_probe=preloader.is_unique_incomplete_prefix,
                    early_dialogue_resolver=preloader.resolve_unique_prefix,
                    clock=lambda: now[0],
                )
                emitted = []
                for frame in range(20):
                    now[0] = frame * 0.2
                    chunks = tracker.observe(short.speaker, short.text)
                    if now[0] < 0.4:
                        self.assertEqual(chunks, [])
                    emitted.extend(chunks)
                self.assertEqual([chunk.text for chunk in emitted], [short.text])

    def test_incomplete_prefix_preserves_scope_and_ambiguity(self):
        first = ChapterDialogue(
            "first",
            "current",
            1,
            "Rossella",
            "Ms. Cornerstone and I have entered the main building.",
            "a" * 64,
        )
        second = ChapterDialogue(
            "second",
            "elsewhere",
            2,
            "Rossella",
            "Ms. Cornerstone and I stayed outside.",
            "b" * 64,
        )
        for rows, chapter, expected in (
            ((first,), "current", True),
            ((first,), "elsewhere", True),
            ((first, second), "current", True),
            ((first, second), "unknown", False),
        ):
            with self.subTest(rows=len(rows), chapter=chapter):
                preloader = ChapterVoicePreloader(rows)
                preloader.current_match = ChapterMatch(chapter, 0, 1.0)
                self.assertEqual(
                    preloader.is_unique_incomplete_prefix(
                        "Rossella", "Ms. Cornerstone"
                    ),
                    expected,
                )

    def test_canonical_speaker_corrects_unique_high_confidence_ocr_drift(self):
        document = dialogue_document()
        document["dialogue"].append(
            {
                "chapter": "24006",
                "sequence": 40,
                "speaker_name": "Hotelier",
                "text": "Welcome.",
            }
        )
        preloader = ChapterVoicePreloader.from_document(document)

        self.assertEqual(preloader.canonical_speaker("Hoteller"), "Hotelier")
        self.assertEqual(preloader.canonical_speaker("Ada"), "Ada")

    def test_canonical_speaker_rejects_ambiguous_nearby_names(self):
        document = {
            "dialogue": [
                {
                    "chapter": "1",
                    "sequence": 1,
                    "speaker_name": "Annabel",
                    "text": "One.",
                },
                {
                    "chapter": "1",
                    "sequence": 2,
                    "speaker_name": "Annabelle",
                    "text": "Two.",
                },
            ]
        }
        preloader = ChapterVoicePreloader.from_document(document)

        self.assertEqual(preloader.canonical_speaker("Annabell"), "Annabell")

    def test_legacy_document_maps_installed_source_audio(self):
        document = dialogue_document()
        document["dialogue"][0].update(
            line_id="test:0",
            text_sha256=hashlib.sha256(
                document["dialogue"][0]["text"].encode("utf-8")
            ).hexdigest(),
            audio_status="installed",
            source_voice_id="legacy-7",
            display_seconds=1.0,
        )
        preloader = ChapterVoicePreloader.from_document(document)

        line = preloader.resolve_exact(
            "Kamuta",
            "These old ones are enough to carry everyone.",
        )

        self.assertEqual(line.source_audio_status, "available")
        self.assertEqual(line.source_audio_id, "legacy-7")
        self.assertIsNone(line.source_audio_duration_seconds)

    def test_loader_bridges_older_shared_contract_reader(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "story.jsonl"
            path.write_text(story_index_document(), encoding="utf-8")
            legacy_line = SimpleNamespace(
                line_id="test:0",
                chapter="24006",
                sequence=10,
                speaker="Kamuta",
                text="These old ones are enough to carry everyone.",
                text_sha256=hashlib.sha256(
                    b"These old ones are enough to carry everyone."
                ).hexdigest(),
            )
            with (
                patch(
                    "vntts.reading.content.dialogue_projection.load_story_index_document",
                    side_effect=ValueError("legacy contract"),
                ),
                patch(
                    "vntts.reading.content.dialogue_projection.load_story_index",
                    return_value=({}, (legacy_line,)),
                ),
            ):
                preloader = ChapterVoicePreloader.load_optional(path)

        self.assertEqual(preloader.dialogue[0].source_audio_status, "available")
        self.assertEqual(preloader.dialogue[0].source_audio_id, "voice-7")
        self.assertIsNone(preloader.dialogue[0].source_audio_duration_seconds)
        self.assertFalse(preloader.dialogue[0].source_audio_authoritative)

    def test_lossless_loader_reuses_records_for_source_audio_extensions(self):
        records = [json.loads(row) for row in story_index_document().splitlines()]
        records[0]["collections"] = [
            {
                "collection_id": "test-story",
                "title": "Test story",
                "kind": "story",
                "order": 1,
            }
        ]
        for row in records[1:]:
            row["collection_id"] = "test-story"
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "story.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in records) + "\n")
            with (
                patch(
                    "vntts.reading.content.dialogue_projection.load_story_index_document",
                    wraps=load_story_index_document,
                ) as load_document,
                patch(
                    "vntts.reading.content.dialogue_projection.load_story_index"
                ) as load_legacy,
                patch(
                    "vntts.reading.content.original_speech.load_legacy_source_audio"
                ) as reparse_extensions,
            ):
                preloader = ChapterVoicePreloader.load_optional(path)

        load_document.assert_called_once_with(path)
        load_legacy.assert_not_called()
        reparse_extensions.assert_not_called()
        line = preloader.dialogue[0]
        self.assertEqual(line.line_id, "test:0")
        self.assertIsNone(line.source_audio_duration_seconds)
        self.assertEqual(line.source_audio_completeness, "unknown")
        self.assertFalse(line.source_audio_authoritative)
        self.assertEqual(line.story_title, "Test story")

    def test_loader_accepts_checksum_bound_semantic_source_audio(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "story-index.jsonl"
            write_verified_source_story(path)

            line = ChapterVoicePreloader.load_optional(path).dialogue[0]

        self.assertEqual(line.source_audio_duration_seconds, 1.25)
        self.assertEqual(line.source_audio_completeness, "full")
        self.assertTrue(line.source_audio_authoritative)

    def test_document_and_index_project_complete_source_audio_without_evidence(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "story-index.jsonl"
            write_verified_source_story(path)
            path.with_name("source-audio-semantic-evidence.json").unlink()
            story = load_story_index_document(path)
            document = story.metadata | {
                "dialogue": [
                    record.document | {"speaker_name": record.speaker}
                    for record in story.records
                ]
            }
            indexed = ChapterVoicePreloader.load_optional(path)
            projected = ChapterVoicePreloader.from_document(document)

        self.assertEqual(projected.dialogue, indexed.dialogue)
        self.assertEqual(
            projected.dialogue,
            (
                ChapterDialogue(
                    "test:0",
                    "24006",
                    10,
                    "Kamuta",
                    "These old ones are enough to carry everyone.",
                    hashlib.sha256(
                        b"These old ones are enough to carry everyone."
                    ).hexdigest(),
                    "available",
                    "voice-7",
                    1.25,
                    "unknown",
                ),
            ),
        )

    def test_invalid_source_audio_timing_is_ignored_without_rejecting_huge_ratios(
        self,
    ):
        for label, fields, expected_duration in (
            ("duration overflow", {"source_audio_duration_seconds": 10**400}, None),
            ("wait overflow", {"source_audio_wait_seconds": 10**400}, None),
            ("unusable timeout", {"source_audio_wait_seconds": 1e100}, None),
            (
                "wrong decoder type",
                {"source_audio_duration_decoder": {"name": "WEM"}},
                None,
            ),
            ("floating point media ID", {"available_media_ids": [70.0]}, None),
            (
                "boolean media ID",
                {
                    "source_audio_duration_media_id": 1,
                    "source_media_ids": [True],
                    "available_media_ids": [1],
                },
                None,
            ),
            (
                "sample ratio underflow",
                {
                    "source_audio_duration_seconds": 1e-7,
                    "source_audio_duration_sample_count": 1,
                    "source_audio_duration_sample_rate": 10**400,
                },
                None,
            ),
            (
                "sample count overflow",
                {"source_audio_duration_sample_count": 10**400},
                None,
            ),
            (
                "finite huge ratio",
                {
                    "source_audio_duration_sample_count": 30000 * 10**400,
                    "source_audio_duration_sample_rate": 24000 * 10**400,
                },
                1.25,
            ),
        ):
            with self.subTest(label=label), TemporaryDirectory() as directory:
                path = Path(directory) / "story-index.jsonl"
                write_verified_source_story(path)
                records = [json.loads(row) for row in path.read_text().splitlines()]
                records[1].update(fields)
                path.write_text("\n".join(json.dumps(row) for row in records) + "\n")
                document = records[0] | {
                    "dialogue": [records[1] | {"speaker_name": records[1]["speaker"]}]
                }
                indexed = ChapterVoicePreloader.load_optional(path).dialogue[0]
                projected = ChapterVoicePreloader.from_document(document).dialogue[0]

                self.assertEqual(
                    indexed.source_audio_duration_seconds, expected_duration
                )
                self.assertEqual(
                    projected.source_audio_duration_seconds, expected_duration
                )
                self.assertEqual(projected.source_audio_completeness, "unknown")
                self.assertFalse(projected.source_audio_authoritative)
                self.assertEqual(
                    indexed.source_audio_completeness,
                    "unknown" if expected_duration is None else "full",
                )
                self.assertEqual(
                    indexed.source_audio_authoritative, expected_duration is not None
                )

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_snapshot_evidence_refuses_fifo_falls_back_cleans_up_and_recovers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "story-index.jsonl"
            write_verified_source_story(path)
            payload = path.read_bytes()
            evidence = path.with_name("source-audio-semantic-evidence.json")
            path.write_bytes(b"unbound replacement")
            before = tree_hashes(root)
            expected = ChapterVoicePreloader.load_snapshot(path, payload).dialogue
            original_copy = preload_module.copy_regular_file
            original_temporary = preload_module.temporary_directory
            original_load = ChapterVoicePreloader.load_optional
            directories, refused = [], []

            @contextmanager
            def temporary(**kwargs):
                with original_temporary(dir=root, **kwargs) as name:
                    directories.append(Path(name))
                    yield name

            def copy(original, target):
                self.assertEqual(Path(original), evidence)
                self.assertFalse(Path(target).with_name(evidence.name).exists())
                gate: RegularFileGate = {"path": evidence, "armed": True}
                with (
                    swap_at_acquisition(self, gate),
                    self.assertRaisesRegex(OSError, "regular file") as caught,
                ):
                    original_copy(original, target)
                self.assertEqual(Path(target).read_bytes(), b"")
                refused.append(Path(target))
                raise caught.exception

            def load(snapshot, **kwargs):
                self.assertEqual(
                    {member.name for member in Path(snapshot).parent.iterdir()},
                    {"story-index.jsonl"},
                )
                return original_load(snapshot, **kwargs)

            with patch.object(preload_module, "temporary_directory", temporary):
                with (
                    patch.object(preload_module, "copy_regular_file", copy),
                    patch.object(
                        ChapterVoicePreloader, "load_optional", side_effect=load
                    ),
                ):
                    fallback = ChapterVoicePreloader.load_snapshot(
                        path, payload
                    ).dialogue
                self.assertEqual(len(refused), 1)
                self.assertFalse(fallback[0].source_audio_authoritative)
                self.assertEqual(fallback[0].source_audio_completeness, "unknown")
                self.assertEqual(fallback[0].text, expected[0].text)
                self.assertFalse(refused[0].exists())
                self.assertFalse(directories[-1].exists())
                self.assertEqual(tree_hashes(root), before)
                recovered = ChapterVoicePreloader.load_snapshot(path, payload).dialogue
            self.assertEqual(recovered, expected)
            self.assertEqual(len(directories), 2)
            self.assertTrue(all(not temporary.exists() for temporary in directories))
            self.assertEqual(tree_hashes(root), before)

    def test_snapshot_late_evidence_read_failure_cannot_authorize_valid_prefix(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "story-index.jsonl"
            write_verified_source_story(path)
            payload = path.read_bytes()
            evidence = path.with_name("source-audio-semantic-evidence.json")
            evidence_payload = evidence.read_bytes()
            expected = ChapterVoicePreloader.load_snapshot(path, payload).dialogue
            before = tree_hashes(root)
            original_copy = preload_module.copy_regular_file
            original_temporary = preload_module.temporary_directory
            original_load = ChapterVoicePreloader.load_optional
            directories = []

            @contextmanager
            def temporary(**kwargs):
                with original_temporary(dir=root, **kwargs) as name:
                    directories.append(Path(name))
                    yield name

            with patch.object(preload_module, "temporary_directory", temporary):
                failure = _EvidenceReadFailure(self, evidence)
                staged = []

                def copy(original, target):
                    staged.append(Path(target))
                    try:
                        original_copy(original, target)
                    finally:
                        self.assertEqual(Path(target).read_bytes(), evidence_payload)

                def load(snapshot, **kwargs):
                    self.assertFalse(Path(snapshot).with_name(evidence.name).exists())
                    self.assertTrue(all(not temporary.exists() for temporary in staged))
                    return original_load(snapshot, **kwargs)

                with (
                    patch.object(path_safety, "open_regular_binary", failure.admitted),
                    patch.object(preload_module, "copy_regular_file", copy),
                    patch.object(
                        ChapterVoicePreloader, "load_optional", side_effect=load
                    ),
                ):
                    fallback = ChapterVoicePreloader.load_snapshot(
                        path, payload
                    ).dialogue
                self.assertEqual(len(failure.streams), 1)
                self.assertEqual(failure.reads, [evidence_payload])
                self.assertTrue(failure.streams[0].closed)
                self.assertFalse(fallback[0].source_audio_authoritative)
                self.assertEqual(fallback[0].source_audio_completeness, "unknown")
                self.assertFalse(directories[-1].exists())
                self.assertEqual(tree_hashes(root), before)
                recovered = ChapterVoicePreloader.load_snapshot(path, payload).dialogue
            self.assertEqual(recovered, expected)
            self.assertTrue(all(not temporary.exists() for temporary in directories))
            self.assertEqual(tree_hashes(root), before)

    def test_snapshot_preserves_verified_audio_and_rejects_changed_evidence(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "story-index.jsonl"
            write_verified_source_story(path)
            payload = path.read_bytes()
            path.write_bytes(b"unbound replacement")
            line = ChapterVoicePreloader.load_snapshot(path, payload).dialogue[0]
            self.assertEqual(line.source_audio_duration_seconds, 1.25)
            self.assertEqual(line.source_audio_completeness, "full")
            self.assertTrue(line.source_audio_authoritative)

            evidence = path.with_name("source-audio-semantic-evidence.json")
            evidence.write_bytes(b"{}")
            line = ChapterVoicePreloader.load_snapshot(path, payload).dialogue[0]
            self.assertFalse(line.source_audio_authoritative)
            self.assertEqual(line.source_audio_completeness, "unknown")
            evidence.unlink()
            line = ChapterVoicePreloader.load_snapshot(path, payload).dialogue[0]
            self.assertFalse(line.source_audio_authoritative)

    def test_invalid_source_audio_completion_duration_is_ignored(self):
        document = dialogue_document()
        document["dialogue"][0].update(
            line_id="test:0",
            text_sha256=hashlib.sha256(
                document["dialogue"][0]["text"].encode("utf-8")
            ).hexdigest(),
            source_audio_status="available",
            source_audio_duration_seconds=-1,
        )

        line = ChapterVoicePreloader.from_document(document).resolve_exact(
            "Kamuta",
            "These old ones are enough to carry everyone.",
        )

        self.assertIsNone(line.source_audio_duration_seconds)

    def test_verified_source_audio_completion_requires_exact_media_provenance(self):
        document = dialogue_document()
        document["source_audio_completion"] = "verified-media-duration-seconds"
        document["dialogue"][0].update(
            line_id="test:0",
            text_sha256=hashlib.sha256(
                document["dialogue"][0]["text"].encode("utf-8")
            ).hexdigest(),
            source_audio_status="available",
            source_audio_duration_seconds=1.25,
            source_audio_duration_media_id=70,
            source_audio_duration_media_sha256="a" * 64,
            source_audio_duration_sample_rate=24000,
            source_audio_duration_sample_count=30000,
            source_audio_duration_decoder="r-test",
            source_audio_completeness="partial",
            source_media_ids=[70],
            available_media_ids=[70],
        )

        line = ChapterVoicePreloader.from_document(document).resolve_exact(
            "Kamuta",
            "These old ones are enough to carry everyone.",
        )
        self.assertEqual(line.source_audio_duration_seconds, 1.25)
        self.assertEqual(line.source_audio_completeness, "unknown")
        self.assertFalse(line.source_audio_authoritative)

        row = document["dialogue"][0]
        row["source_audio_completeness_reason"] = (
            "duration-too-short-for-displayed-text"
        )
        row["source_audio_wait_seconds"] = 3.0
        partial = ChapterVoicePreloader.from_document(document).dialogue[0]
        self.assertEqual(partial.source_audio_completeness, "partial")
        self.assertEqual(partial.source_audio_duration_seconds, 3.0)

        row["text"] = "Yes."
        row["text_sha256"] = hashlib.sha256(row["text"].encode()).hexdigest()
        plausible = ChapterVoicePreloader.from_document(document).dialogue[0]
        self.assertEqual(plausible.source_audio_completeness, "unknown")
        self.assertFalse(plausible.source_audio_authoritative)

        row["text"] = line.text
        row["text_sha256"] = line.text_sha256
        row["source_audio_duration_media_sha256"] = "bad"
        invalid = ChapterVoicePreloader.from_document(document).resolve_exact(
            "Kamuta",
            "These old ones are enough to carry everyone.",
        )
        self.assertIsNone(invalid.source_audio_duration_seconds)
        self.assertFalse(invalid.source_audio_authoritative)

    def test_exact_resolution_rejects_partial_or_ambiguous_text(self):
        document = dialogue_document()
        duplicate = dict(document["dialogue"][0])
        duplicate["chapter"] = "other"
        document["dialogue"].append(duplicate)
        for index, entry in enumerate(document["dialogue"]):
            entry["line_id"] = f"test:{index}"
            entry["text_sha256"] = hashlib.sha256(
                entry["text"].encode("utf-8")
            ).hexdigest()
        preloader = ChapterVoicePreloader.from_document(document)

        self.assertIsNone(
            preloader.resolve_exact("Kamuta", "These old ones are enough")
        )
        line, result = preloader.resolve_exact_with_result(
            "Kamuta",
            "These old ones are enough to carry everyone.",
        )
        self.assertIsNone(line)
        self.assertEqual(result, "ambiguous")

        line, result = preloader.resolve_exact_with_result(
            "Kamuta",
            "This line is not indexed.",
        )
        self.assertIsNone(line)
        self.assertEqual(result, "no-match")


class SynthesisPreferenceTest(unittest.TestCase):
    @staticmethod
    def row(line_id, text, *, speaker="Ada", chapter="1", full=False):
        return ChapterDialogue(
            line_id,
            chapter,
            1,
            speaker,
            text,
            hashlib.sha256(text.encode()).hexdigest(),
            source_audio_status="available" if full else "absent",
            source_audio_duration_seconds=1.0 if full else None,
            source_audio_completeness="full" if full else "unknown",
            source_audio_authoritative=full,
        )

    def test_equivalent_duplicates_have_speech_without_chapter_ownership(self):
        rows = (
            self.row("first", "Huh?"),
            self.row("second", "Huh?", chapter="2"),
            self.row("original", "Huh?", chapter="3", full=True),
            self.row("other-speaker", "Huh?", speaker="Bob"),
        )
        preloader = ChapterVoicePreloader(rows)
        self.assertEqual(
            preloader.equivalent_speech_candidates("Ada", "Huh?"), rows[:2]
        )
        self.assertIsNone(preloader.current_match)
        self.assertEqual(
            preloader.equivalent_speech_candidates("Bob", "Huh?"), rows[3:]
        )
        self.assertEqual(preloader.equivalent_speech_candidates("Unknown", "Huh?"), ())

    def test_equivalent_speech_never_groups_nearby_or_changed_protected_text(self):
        rows = (
            self.row("exact", "We are here."),
            self.row("near", "We are there.", chapter="2"),
            self.row("dose", "Take 20 mg."),
        )
        preloader = ChapterVoicePreloader(rows)
        self.assertEqual(
            preloader.equivalent_speech_candidates("Ada", rows[0].text), rows[:1]
        )
        for observed in ("We are her.", "We are here!", "Take 2 mg."):
            with self.subTest(observed=observed):
                self.assertEqual(
                    preloader.equivalent_speech_candidates("Ada", observed), ()
                )

    def test_equivalent_duplicate_prefixes_still_wait_for_full_text(self):
        rows = (
            self.row("first", "The gate is open."),
            self.row("second", "The gate is open.", chapter="2"),
            self.row("longer", "The gate is open. Follow me.", chapter="3"),
        )
        preloader = ChapterVoicePreloader(rows)
        self.assertEqual(
            preloader.equivalent_speech_candidates("Ada", rows[0].text), ()
        )
        self.assertIsNone(preloader.current_match)

    def test_complete_equivalent_speech_keeps_sentence_punctuation(self):
        rows = (
            self.row("first", "She closes her eyes.", speaker="Narrator"),
            self.row("second", "She closes her eyes.", speaker="Narrator", chapter="2"),
            self.row("and", "She closes her eyes and breathes.", speaker="Narrator"),
            self.row(
                "comma",
                "She closes her eyes, striving to remember.",
                speaker="Narrator",
            ),
        )
        preloader = ChapterVoicePreloader(rows)
        preloader.resolve_observation_among("", rows[0].text, update_context=False)
        diagnostics = preloader.last_resolution_diagnostics.copy()
        self.assertEqual(diagnostics["match_result"], "expected-ambiguous")
        self.assertEqual(
            preloader.equivalent_speech_candidates("Narrator", rows[0].text), rows[:2]
        )
        self.assertEqual(preloader.last_resolution_diagnostics, diagnostics)
        self.assertIsNone(preloader.current_match)
        for incomplete_or_changed in ("She closes her eyes", "She closes her eyes!"):
            with self.subTest(text=incomplete_or_changed):
                self.assertEqual(
                    preloader.equivalent_speech_candidates(
                        "Narrator", incomplete_or_changed
                    ),
                    (),
                )

    def test_equivalent_known_identity_can_reuse_other_chapters_without_rebinding(self):
        rows = (
            self.row("first", "The gate is open."),
            self.row("second", "The gate is open.", chapter="2"),
            self.row("longer", "The gate is open. Follow me.", chapter="3"),
            self.row("original", "The gate is open.", full=True),
        )
        preloader = ChapterVoicePreloader(rows)
        previous = ChapterMatch("previous", 7, 1.0)
        preloader.current_match = previous
        self.assertEqual(
            preloader.equivalent_speech_candidates(
                "Ada", rows[0].text, line_id="first"
            ),
            rows[:2],
        )
        for line_id in ("longer", "original", "missing"):
            with self.subTest(line_id=line_id):
                self.assertEqual(
                    preloader.equivalent_speech_candidates(
                        "Ada", rows[0].text, line_id=line_id
                    ),
                    (),
                )
        self.assertEqual(
            preloader.equivalent_speech_candidates(
                "Bob", rows[0].text, line_id="first"
            ),
            (),
        )
        self.assertIs(preloader.current_match, previous)

    def test_equivalent_completeness_preserves_current_chapter_scope(self):
        rows = (
            self.row("first", "The gate is open."),
            self.row("second", "The gate is open.", chapter="2"),
            self.row("longer", "The gate is open. Follow me.", chapter="3"),
        )
        preloader = ChapterVoicePreloader(rows)
        preloader.resolve_observation_among(
            "Ada", rows[0].text, (row.line_id for row in rows), update_context=False
        )
        diagnostics = preloader.last_resolution_diagnostics.copy()
        self.assertEqual(diagnostics["match_result"], "expected-ambiguous")
        previous = ChapterMatch("1", 5, 1.0)
        preloader.current_match = previous
        self.assertEqual(
            preloader.equivalent_speech_candidates("Ada", rows[0].text), rows[:2]
        )
        self.assertIs(preloader.current_match, previous)
        self.assertEqual(preloader.last_resolution_diagnostics, diagnostics)
        preloader.current_match = ChapterMatch("3", 1, 1.0)
        self.assertEqual(
            preloader.equivalent_speech_candidates("Ada", rows[0].text), ()
        )
        self.assertEqual(preloader.last_resolution_diagnostics, diagnostics)

    def test_equivalent_original_continuations_do_not_block_synthesis(self):
        rows = (
            self.row("first", "The gate is open."),
            self.row("second", "The gate is open.", chapter="2"),
            self.row("original", "The gate is open. Follow me.", full=True),
        )
        preloader = ChapterVoicePreloader(rows)
        self.assertEqual(
            preloader.equivalent_speech_candidates("Ada", rows[0].text), rows[:2]
        )

    def test_equivalent_symbol_text_keeps_exact_symbol_identity(self):
        rows = (
            self.row("first", "?!"),
            self.row("second", "？ ！", chapter="2"),
            self.row("different", "!?", chapter="3"),
        )
        preloader = ChapterVoicePreloader(rows)
        self.assertEqual(
            preloader.equivalent_speech_candidates("Ada", "？！"), rows[:2]
        )
        self.assertEqual(preloader.equivalent_speech_candidates("Ada", "?"), ())
        self.assertIsNone(preloader.current_match)

    def test_full_original_duplicates_do_not_compete_with_synthesis(self):
        originals = (
            self.row("original-1", "Huh?", full=True),
            self.row("original-2", "Huh?", chapter="3", full=True),
        )
        eligible = self.row("eligible", "Huh?", chapter="2")
        preloader = ChapterVoicePreloader((*originals, eligible))
        ids = [row.line_id for row in preloader.dialogue]
        self.assertEqual(
            preloader.resolve_complete_among("Ada", "Huh?", ids),
            (None, "expected-ambiguous"),
        )
        self.assertEqual(
            preloader.resolve_complete_among("Ada", "Huh?", ids, prefer_synthesis=True),
            (eligible, "expected-exact"),
        )
        self.assertEqual(preloader.current_match.chapter, "2")

    def test_known_original_remains_trackable_without_updating_context(self):
        original = self.row("original", "This is already voiced.", full=True)
        eligible = self.row("eligible", "Other dialogue.")
        preloader = ChapterVoicePreloader((original, eligible))
        previous = ChapterMatch("previous", 4, 1.0)
        preloader.current_match = previous
        match = preloader.resolve_observation_among(
            "Ada",
            original.text,
            (row.line_id for row in preloader.dialogue),
            prefer_synthesis=True,
            update_context=False,
        )
        self.assertIs(match.line, original)
        self.assertTrue(match.complete)
        self.assertEqual(match.method, "expected-exact")
        self.assertIs(preloader.current_match, previous)

    def test_original_free_no_match_preserves_eligible_diagnostics(self):
        row = self.row("eligible", "The gate is open.")
        preloader = ChapterVoicePreloader((row,))
        baseline = preloader.resolve_observation_among(
            "Ada", "Nothing like this source.", (row.line_id,)
        )
        diagnostics = preloader.last_resolution_diagnostics.copy()
        preferred = preloader.resolve_observation_among(
            "Ada",
            "Nothing like this source.",
            (row.line_id,),
            prefer_synthesis=True,
        )
        self.assertEqual(baseline.method, "expected-no-match")
        self.assertEqual(preferred, baseline)
        self.assertEqual(preloader.last_resolution_diagnostics, diagnostics)

    def test_full_original_continuation_does_not_delay_complete_synthesis(self):
        eligible = self.row("eligible", "The gate is open.")
        original = self.row("original", "The gate is open. Follow me.", full=True)
        preloader = ChapterVoicePreloader((eligible, original))
        self.assertEqual(
            preloader.resolve_complete_among(
                "Ada", eligible.text, ("eligible", "original")
            ),
            (None, "expected-incomplete"),
        )
        self.assertEqual(
            preloader.resolve_complete_among(
                "Ada",
                eligible.text,
                ("eligible", "original"),
                prefer_synthesis=True,
            ),
            (eligible, "expected-exact"),
        )

    def test_incomplete_synthesis_does_not_fall_back_to_full_original(self):
        original = self.row("original", "The gate is open.", full=True)
        eligible = self.row("eligible", "The gate is open. Follow me.")
        preloader = ChapterVoicePreloader((original, eligible))
        self.assertEqual(
            preloader.resolve_complete_among(
                "Ada",
                original.text,
                ("original", "eligible"),
                prefer_synthesis=True,
            ),
            (None, "expected-incomplete"),
        )
        self.assertIsNone(preloader.current_match)

    def test_eligible_and_original_only_ambiguity_remain_ambiguous(self):
        for eligible_count in (0, 2):
            with self.subTest(eligible_count=eligible_count):
                rows = tuple(
                    self.row(str(index), "Huh?", full=index >= eligible_count)
                    for index in range(eligible_count + 2)
                )
                preloader = ChapterVoicePreloader(rows)
                self.assertEqual(
                    preloader.resolve_complete_among(
                        "Ada",
                        "Huh?",
                        (row.line_id for row in rows),
                        prefer_synthesis=True,
                    ),
                    (None, "expected-ambiguous"),
                )
                self.assertIsNone(preloader.current_match)

    def test_named_original_prevents_different_speaker_text_only_rebinding(self):
        original = self.row("original", "Huh?", full=True)
        other = self.row("other", "Huh?", speaker="Bob")
        preloader = ChapterVoicePreloader((original, other))
        self.assertEqual(
            preloader.resolve_complete_among(
                "Ada", "Huh?", ("original", "other"), prefer_synthesis=True
            ),
            (original, "expected-exact"),
        )
        unnamed = preloader.resolve_observation_among(
            "Ada",
            "Huh?",
            ("original", "other"),
            prefer_synthesis=True,
            allow_speaker_evidence=False,
        )
        self.assertIs(unnamed.line, other)

    def test_named_original_conflict_retains_ambiguity_without_fuzzy_priority(self):
        for original_text, count, expected in (
            ("We are here.", 2, "expected-ambiguous"),
            ("We are there.", 1, "expected-text-only"),
        ):
            with self.subTest(original_text=original_text):
                originals = tuple(
                    self.row(str(index), original_text, full=True)
                    for index in range(count)
                )
                other = self.row("other", "We are here.", speaker="Bob")
                preloader = ChapterVoicePreloader((*originals, other))
                line, method = preloader.resolve_complete_among(
                    "Ada",
                    other.text,
                    (row.line_id for row in preloader.dialogue),
                    prefer_synthesis=True,
                )
                self.assertEqual(method, expected)
                self.assertIs(line, other if count == 1 else None)

    def test_local_original_prefix_does_not_jump_chapters_or_change_owner(self):
        text = "The gate is open. Follow me."
        original = self.row("original", text, full=True)
        elsewhere = self.row("elsewhere", text, chapter="2")
        preloader = ChapterVoicePreloader((original, elsewhere))
        previous = ChapterMatch("1", 1, 1.0)
        preloader.current_match = previous
        self.assertIs(
            preloader.resolve_unique_prefix(
                "Ada",
                "The gate is open. Follow",
            ),
            original,
        )
        self.assertIs(preloader.current_match, previous)


if __name__ == "__main__":
    unittest.main()
