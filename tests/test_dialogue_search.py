"""Indexed retrieval must preserve the exhaustive semantic matcher result."""

import hashlib
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts_artifacts.story_index import write_story_index_document

from vntts.dialogue_search import (
    IndexedDialogueStore,
    MemoryDialogueStore,
)
from vntts.reading import dialogue_keys
from vntts.reading.content.dialogue_store import PreparedDialogueStore
from vntts.reading.content.snapshot import PreparedAudioSnapshot
from vntts.reading.content.story_index import open_reading_catalog
from vntts.reading.content.story_source import cached_story_index_document
from vntts.reading.matching.candidates import indexed_candidates
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.matching.query import Observation
from vntts.story_catalog import StoryCatalogError
from vntts.story_text_matching import compare_text, edit_budget, prepare_text


def record(line_id, text, *, speaker="Ada", chapter="chapter", original=False):
    return {
        "record_type": "line",
        "line_id": line_id,
        "chapter": chapter,
        "speaker": speaker,
        "voice_character": speaker,
        "text": text,
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "kind": "dialogue",
        "collection_id": "story",
        "collection_kind": "main_story",
        "source_audio_status": "available" if original else "absent",
        "speakable": True,
    }


class IndexedDialogueSearchTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.addCleanup(cached_story_index_document.cache_clear)

    def matcher(self, rows):
        return DialogueMatcher(self.catalog(rows).store)

    def catalog(self, rows):
        path = self.root / "story-index.jsonl"
        write_story_index_document(
            path,
            {
                "game": "Synthetic Story",
                # The original lane uses the game's main-story speech rule.
                "game_id": "reverse1999",
                "language": "en",
                "collections": [
                    {
                        "collection_id": "story",
                        "title": "Synthetic Story",
                        "kind": "main-story",
                        "order": 1,
                    }
                ],
            },
            [{**row, "sequence": index} for index, row in enumerate(rows, 1)],
        )
        with (
            patch("vntts.reading.content.story_cache.story_catalog_minimum_bytes", 0),
            patch(
                "vntts.reading.content.story_cache.get_local_data_directory",
                return_value=self.root / "cache",
            ),
        ):
            catalog = open_reading_catalog(path)
        self.assertIsInstance(catalog.store, IndexedDialogueStore)
        self.addCleanup(catalog.store.catalog.close)
        return catalog

    def test_timing_candidates_do_not_hydrate_unrelated_dialogue(self):
        catalog = self.catalog(
            [
                record("visible", "The street is deserted."),
                record("neighbour", "There is someone behind us.", original=True),
                record(
                    "different", "We went home.", chapter="elsewhere", original=True
                ),
                record("silent", "A different street.", chapter="unvoiced"),
            ]
        )
        snapshot = PreparedAudioSnapshot(catalogs=(catalog,))
        store = catalog.store
        visible = store.line_for_id("visible")
        unvoiced = store.line_for_id("silent")
        with patch.object(
            store.catalog, "dialogues", wraps=store.catalog.dialogues
        ) as fetch:
            self.assertEqual(list(store.untimed_original_ids("chapter")), ["neighbour"])
            self.assertIsNone(
                snapshot.original_timing_catalog(
                    unvoiced, snapshot.store, cancelled=lambda: False
                )
            )
            fetch.assert_not_called()
            self.assertIs(
                snapshot.original_timing_catalog(
                    visible, snapshot.store, cancelled=lambda: False
                ),
                catalog,
            )
            self.assertEqual(
                [key for call in fetch.call_args_list for key in call.args[0]],
                ["neighbour"],
            )
        store.catalog.close()
        with self.assertRaises(StoryCatalogError):
            list(store.untimed_original_ids("chapter"))

    def test_recording_keys_match_in_batches_without_hydrating_dialogue(self):
        rows = [record(f"line-{index}", f"Dialogue {index}") for index in range(405)]
        keys = [(row["line_id"], row["text_sha256"]) for row in rows]
        indexed = self.catalog(rows).store
        memory = MemoryDialogueStore(indexed.lines_for_ids([key for key, _ in keys]))
        with patch.object(indexed.catalog, "dialogues", side_effect=AssertionError):
            indexed._rows.clear()
            for store in (indexed, memory):
                with self.subTest(store=type(store).__name__):
                    self.assertTrue(store.contains_texts(iter(keys)))
                    self.assertTrue(store.contains_texts([]))
                    self.assertFalse(
                        store.contains_texts([*keys, ("missing", keys[0][1])])
                    )
                    self.assertFalse(
                        store.contains_texts([*keys, (keys[0][0], keys[1][1])])
                    )

    def assert_same_resolution(self, matcher, speaker, text, **options):
        indexed = matcher.matching_snapshot()
        exhaustive = matcher.matching_snapshot()
        expected = exhaustive.resolve_observation_among(
            speaker, text, matcher.store.catalog.line_ids(), **options
        )
        actual = indexed.resolve_observation_among(speaker, text, None, **options)
        self.assertEqual(actual, expected)
        self.assertEqual(indexed.current_match, exhaustive.current_match)
        return actual

    def test_warm_match_uses_admitted_catalog_without_source_polling(self):
        matcher = self.matcher(
            [
                record(f"line:{i}", f"This is a distinct complete sentence number {i}.")
                for i in range(28)
            ]
        )
        rows = matcher.chapter_rows("chapter")
        matcher.select_line_id(rows[0].line_id)
        ids = [row.line_id for row in rows]
        snapshot = matcher.matching_snapshot()
        expected = snapshot.resolve_complete_among(
            rows[0].speaker, rows[0].text, ids, update_context=False
        )
        self.assertIsNotNone(expected)
        with (
            patch(
                "vntts.content_revision.source_signature",
                side_effect=AssertionError("source polled"),
            ),
            patch(
                "vntts.story_catalog._file_signature",
                side_effect=AssertionError("evidence polled"),
            ),
            patch.object(
                matcher.store.catalog,
                "dialogues",
                side_effect=AssertionError("cached rows rehydrated"),
            ),
        ):
            actual = snapshot.resolve_complete_among(
                rows[0].speaker, rows[0].text, ids, update_context=False
            )
        self.assertEqual(actual, expected)
        matcher.store.catalog.close()
        with self.assertRaisesRegex(StoryCatalogError, "closed"):
            matcher.line_for_id(rows[0].line_id)

    def test_silent_story_title_uses_cached_sql_without_loading_dialogue(self):
        matcher = self.matcher(
            [
                record("first", "Hello."),
                record("second", "Goodbye."),
                record("titled", "Greetings.", chapter="mixed"),
                {
                    **record("untitled", "Farewell.", chapter="mixed"),
                    "collection_id": None,
                },
            ]
        )
        catalog = matcher.store.catalog
        with (
            patch.object(
                catalog, "dialogues", side_effect=AssertionError("dialogue loaded")
            ),
            patch.object(
                catalog, "chapter_story_title", wraps=catalog.chapter_story_title
            ) as read,
        ):
            for chapter, title in (
                ("chapter", "Synthetic Story"),
                ("mixed", None),
                ("missing", None),
            ):
                with self.subTest(chapter=chapter):
                    read.reset_mock()
                    self.assertEqual(matcher.story_title_for(chapter), title)
                    self.assertEqual(matcher.story_title_for(chapter), title)
                    read.assert_called_once_with(chapter)

        self.assertEqual(
            matcher.story_title_for("chapter", "unknown"), "Synthetic Story"
        )
        self.assertIsNone(matcher.story_title_for("chapter", "untitled"))
        catalog.close()
        with self.assertRaisesRegex(StoryCatalogError, "closed"):
            matcher.story_title_for("chapter")

    def test_merged_story_title_keeps_current_catalog_precedence(self):
        indexed = self.matcher([record("first", "Hello.")]).store
        row = indexed.line_for_id("first")
        archive = MemoryDialogueStore((replace(row, story_title="Archived Story"),))
        store = PreparedDialogueStore((("game", archive),), (indexed,))
        matcher = DialogueMatcher(store)
        with patch.object(store, "chapter_rows", wraps=store.chapter_rows) as read:
            self.assertEqual(matcher.story_title_for("chapter"), "Synthetic Story")
            self.assertEqual(matcher.story_title_for("chapter"), "Synthetic Story")
            read.assert_called_once_with("chapter")

    def test_merged_chapter_reuses_rows_until_catalog_closes(self):
        indexed = self.matcher([record("a", "Hello."), record("b", "Goodbye.")]).store
        rows = indexed.chapter_rows("chapter")
        archive = MemoryDialogueStore(rows)
        store = PreparedDialogueStore((("game", archive),), (indexed,))
        self.assertEqual(store.chapter_rows("chapter"), rows)
        self.assertEqual(store.chapter_ids(), ("chapter",))
        with (
            patch.object(
                archive, "chapter_rows", side_effect=AssertionError("merged twice")
            ),
            patch.object(
                indexed, "query", side_effect=AssertionError("reopened per line")
            ),
        ):
            self.assertEqual(store.chapter_rows("chapter"), rows)
            self.assertEqual(store.line_for_id("b"), rows[1])
        indexed.catalog.close()
        for read in (
            store.chapter_ids,
            lambda: store.chapter_rows("chapter"),
            lambda: store.line_for_id("a"),
        ):
            with self.assertRaisesRegex(StoryCatalogError, "closed"):
                read()

    def test_mixed_lane_raw_prefix_does_not_hide_original_crop_recovery(self):
        matcher = self.matcher(
            (
                record(
                    "synth", "Regulus Welcome home. Stay awhile.", speaker="Someone"
                ),
                record("original", "Welcome home.", speaker="Regulus", original=True),
            )
        )
        self.assertTrue(matcher.line_for_id("original").has_original_speech)
        for allow_prefix in (False, True):
            with self.subTest(allow_prefix=allow_prefix):
                match = self.assert_same_resolution(
                    matcher,
                    "Regulus",
                    "Regulus Welcome home.",
                    allow_prefix=allow_prefix,
                    recover_crop_noise=True,
                    prefer_synthesis=True,
                )
                if allow_prefix:
                    self.assertEqual(match.line.line_id, "original")
                    self.assertTrue(match.complete)

    def test_recovered_crop_prefix_is_incomplete_until_full_coverage(self):
        matcher = self.matcher(
            (record("line", "The lantern illuminated the forgotten passage."),)
        )
        for allow_prefix in (False, True):
            with self.subTest(allow_prefix=allow_prefix):
                match = self.assert_same_resolution(
                    matcher,
                    "Ada",
                    "Ada The lantern illuminated",
                    allow_prefix=allow_prefix,
                    recover_crop_noise=True,
                )
                self.assertFalse(match.complete)
                self.assertEqual(
                    match.method,
                    "expected-bounded-prefix"
                    if allow_prefix
                    else "expected-incomplete",
                )

    def test_full_and_crop_typos_preserve_semantic_resolution(self):
        text = "The lantern illuminated the forgotten passage."
        matcher = self.matcher((record("line", text),))
        typo = text.replace("illuminated", "illumlnated")
        for observed in (text, typo, f"Ada {text}", f"Ada {typo}", f"{text} EXTRA"):
            for allow_prefix in (False, True):
                with self.subTest(observed=observed, allow_prefix=allow_prefix):
                    match = self.assert_same_resolution(
                        matcher,
                        "Ada",
                        observed,
                        allow_prefix=allow_prefix,
                        recover_crop_noise=True,
                    )
                    self.assertEqual(match.line.line_id, "line")
                    self.assertTrue(match.complete)

    def test_short_common_and_symbol_text_keep_all_competitors(self):
        matcher = self.matcher(
            (
                record("ada", "Go."),
                record("bea", "Go.", speaker="Bea", chapter="other"),
                record("longer", "Go. Stay here.", speaker="Bea"),
                record("symbols", "..."),
            )
        )
        for speaker, text in (
            ("Ada", "Go."),
            ("", "Go."),
            ("Ada", "G"),
            ("Ada", "..."),
            ("Ada", "?!"),
        ):
            for allow_prefix in (False, True):
                with self.subTest(
                    speaker=speaker, text=text, allow_prefix=allow_prefix
                ):
                    self.assert_same_resolution(
                        matcher,
                        speaker,
                        text,
                        allow_prefix=allow_prefix,
                        recover_crop_noise=True,
                    )

    def test_short_and_unicode_full_prefix_and_crop_resolution(self):
        matcher = self.matcher(
            (
                record("short", "Go."),
                record("latin", "Read the café notice beside the gate."),
                record("chinese", "你好世界。"),
                record("cyrillic", "Старинный фонарь освещает забытый проход."),
            )
        )
        observations = (
            "Go.",
            "G",
            "Ada Go.",
            "Read the cafe notice beside the gate.",
            "Read the cafe notlce beside the gate.",
            "Read the cafe notlce",
            "Ada Read the café notlce",
            "Read the café notice beside the gate. EXTRA",
            "你好世界。",
            "你好",
            "Ada 你好世界。",
            "Старинный фонарь освещает забытый проход.",
            "Старинный фонарь освещает",
            "Ada Старинный фонарь освещает",
        )
        for observed in observations:
            for allow_prefix in (False, True):
                for prefer_synthesis in (False, True):
                    with self.subTest(
                        observed=observed,
                        allow_prefix=allow_prefix,
                        prefer_synthesis=prefer_synthesis,
                    ):
                        self.assert_same_resolution(
                            matcher,
                            "Ada",
                            observed,
                            allow_prefix=allow_prefix,
                            recover_crop_noise=True,
                            prefer_synthesis=prefer_synthesis,
                        )

    def test_memory_candidate_queries_reuse_source_projections(self):
        matcher = self.matcher(
            (
                record("latin", "Read the café notice beside the gate."),
                record("cyrillic", "Старинный фонарь освещает забытый проход."),
                record("original", "A different answer awaits us.", original=True),
            )
        )
        memory = MemoryDialogueStore(matcher.store.iter_rows())
        observations = (
            ("Read the cafe notice", {}),
            ("Старинный фонарь освещает", {"chapter": "chapter"}),
            ("A different answer awaits us", {"original": True, "prefix": False}),
        )
        expected = tuple(
            matcher.store.candidates(observed, **options)
            for observed, options in observations
        )
        with patch("vntts.dialogue_search.prepare_text", wraps=prepare_text) as prepare:
            actual = tuple(
                memory.candidates(observed, **options)
                for observed, options in observations
            )
        self.assertEqual(actual, expected)
        self.assertEqual(
            [call.args[0] for call in prepare.call_args_list],
            [observed for observed, _options in observations],
        )

    def test_exact_synthesis_keeps_full_original_outside_observed_edit_budget(self):
        matcher = self.matcher(
            (
                record("synth", "Go", speaker="Bea"),
                record("original", "Gao", original=True),
            )
        )
        observed = prepare_text("Go")
        source = prepare_text("Gao")
        evidence = compare_text(observed, source)
        self.assertTrue(evidence.complete)
        self.assertGreater(evidence.distance, edit_budget(observed))
        self.assertLessEqual(evidence.distance, edit_budget(source))
        candidates = indexed_candidates(
            Observation(source=matcher, text="Go", prefer_synthesis=True)
        )
        self.assertIn("original", {row.line_id for row in candidates})
        match = self.assert_same_resolution(matcher, "Ada", "Go", prefer_synthesis=True)
        self.assertEqual(match.line.line_id, "synth")
        self.assertTrue(match.complete)

    def test_numeric_and_negation_edits_use_the_common_metric(self):
        matcher = self.matcher(
            (
                record("number", "The lantern needs -12 coins."),
                record("decimal", "The lantern needs 1.2 coins."),
                record("negation", "The lantern is not ready."),
            )
        )
        for line_id, text in (
            ("number", "The lantern needs 12 coins."),
            ("decimal", "The lantern needs 1,2 coins."),
            ("negation", "The lantern is now ready."),
        ):
            for observed in (text, f"Ada {text}"):
                with self.subTest(observed=observed):
                    match = self.assert_same_resolution(
                        matcher,
                        "Ada",
                        observed,
                        allow_prefix=True,
                        recover_crop_noise=True,
                    )
                    self.assertEqual(match.line.line_id, line_id)
                    self.assertTrue(match.complete)

    def test_real_marcus_ocr_recovers_the_same_indexed_line(self):
        matcher = self.matcher(
            (
                record(
                    "reverse1999:100631:57",
                    '"Even if I die, I\'ll still turn Kakania completely against Isolde."',
                    speaker="Marcus",
                ),
                record("other", "A different answer awaits us.", speaker="Marcus"),
            )
        )
        match = self.assert_same_resolution(
            matcher,
            "Marcus",
            "Even if I die, [1l still turn Kakania completely against Isolde.",
            allow_prefix=True,
        )
        self.assertEqual(match.line.line_id, "reverse1999:100631:57")
        self.assertTrue(match.complete)

    def test_long_full_and_prefix_edits_keep_default_candidate_recall(self):
        text = (
            "The librarian catalogued every forgotten volume beside the western "
            "window while distant thunder echoed through the deserted courtyard. "
            "An ancient map described the winding passage beneath the tower and "
            "the hidden chamber beyond its heavy iron gate."
        )
        matcher = self.matcher(
            (
                record("synth", text),
                record("original", text, speaker="Bea", chapter="other", original=True),
                record("unrelated", "A different answer awaits us."),
            )
        )
        rows = tuple(matcher.store.iter_rows())
        memory = MemoryDialogueStore(rows)
        for prefix in (False, True):
            base = text[:210] if prefix else text
            for operation in ("insert", "delete", "replace"):
                observed = base
                for position in reversed(range(15, 150, 20)):
                    observed = (
                        observed[:position]
                        + ("x" if operation != "delete" else "")
                        + observed[position + (operation != "insert") :]
                    )
                shape = prepare_text(observed)
                evidence = compare_text(shape, prepare_text(text))
                if prefix:
                    self.assertIsNotNone(evidence.prefix_distance)
                    self.assertGreater(evidence.prefix_distance, 4)
                    self.assertLessEqual(evidence.prefix_distance, edit_budget(shape))
                else:
                    self.assertTrue(evidence.complete)
                    self.assertGreater(evidence.distance, 4)
                    self.assertLessEqual(
                        evidence.distance, edit_budget(prepare_text(text))
                    )
                self.assertEqual(
                    matcher.store.candidates(observed, prefix=prefix, distance=4), ()
                )
                self.assertEqual(
                    matcher.store.candidates(observed, prefix=prefix, distance=8),
                    matcher.store.candidates(observed, prefix=prefix),
                )
                for chapter in (None, "chapter", "other"):
                    for original in (None, False, True):
                        options = dict(
                            prefix=prefix, chapter=chapter, original=original
                        )
                        with self.subTest(operation=operation, **options):
                            expected = memory.candidates(observed, **options)
                            actual = matcher.store.candidates(observed, **options)
                            self.assertEqual(actual, expected)
                            witnesses = {
                                row.line_id
                                for row in rows
                                if row.text == text
                                and (chapter is None or row.chapter == chapter)
                                and (
                                    original is None
                                    or row.has_original_speech == original
                                )
                            }
                            self.assertEqual({row.line_id for row in actual}, witnesses)
                match = self.assert_same_resolution(
                    matcher, "Ada", observed, allow_prefix=prefix
                )
                self.assertEqual(match.line.line_id, "synth")
                self.assertEqual(match.complete, not prefix)

    def test_projection_preserves_shared_word_boundaries(self):
        self.assertEqual(
            dialogue_keys.projection("Read the café-notice."), "read the cafe notice"
        )

    def test_full_coverage_outside_budget_keeps_the_valid_prefix(self):
        source = "z" + "a" * 36 + "bcd"
        observed = "z" + "a" * 35 + "d"
        matcher = self.matcher((record("line", source),))
        evidence = compare_text(prepare_text(observed), prepare_text(source))
        self.assertTrue(evidence.complete)
        self.assertGreater(evidence.distance, edit_budget(prepare_text(source)))
        self.assertEqual(evidence.prefix_distance, 1)
        match = self.assert_same_resolution(matcher, "Ada", observed, allow_prefix=True)
        self.assertEqual(match.line.line_id, "line")
        self.assertTrue(match.prefix)
        self.assertFalse(match.complete)

    def test_original_and_synthesis_lanes_preserve_named_ownership(self):
        text = "The bridge will hold until morning."
        matcher = self.matcher(
            (
                record("synth", text),
                record("original", text, speaker="Bea", original=True),
            )
        )
        for speaker, expected in (("Ada", "synth"), ("Bea", "original")):
            for allow_prefix in (False, True):
                for prefer_synthesis in (False, True):
                    with self.subTest(
                        speaker=speaker,
                        allow_prefix=allow_prefix,
                        prefer_synthesis=prefer_synthesis,
                    ):
                        match = self.assert_same_resolution(
                            matcher,
                            speaker,
                            text,
                            allow_prefix=allow_prefix,
                            recover_crop_noise=True,
                            prefer_synthesis=prefer_synthesis,
                        )
                        self.assertEqual(match.line.line_id, expected)
                        self.assertTrue(match.complete)

    def test_current_owner_and_full_observation_keep_context_guards(self):
        text = "Welcome home."
        matcher = self.matcher(
            (
                record("current", text),
                record("successor", "A separate message follows."),
                record("foreign", f"{text} Stay awhile.", chapter="foreign"),
            )
        )
        matcher.select_line_id("current")
        match = self.assert_same_resolution(
            matcher, "Ada", text, fully_observed_line_id="current"
        )
        self.assertEqual(match.line.line_id, "current")
        for observed in ("Welcome hom", "elcome home."):
            with self.subTest(observed=observed):
                self.assert_same_resolution(
                    matcher,
                    "Ada",
                    observed,
                    allow_prefix=True,
                    recover_crop_noise=True,
                    fully_observed_line_id="current",
                )

    def test_projected_full_and_prefix_candidates_keep_semantic_witnesses(self):
        texts = (
            "A.",
            "Go.",
            "Read the café notice beside the gate.",
            "你好，世界。",
            "Старинный фонарь освещает забытый проход.",
            "The lantern is not ready.",
            "The ticket needs -12 coins.",
        )
        matcher = self.matcher(
            tuple(record(f"line-{index}", text) for index, text in enumerate(texts))
        )
        rows = tuple(matcher.store.iter_rows())
        observations = {"cafe", "你好", "Read the cafe notice beside the gate."}
        for text in texts:
            for base in (text, text[: max(1, len(text) // 2)]):
                observations.add(base)
                for edits in range(1, 5):
                    for operation in ("insert", "delete", "replace"):
                        value = list(base)
                        for index in range(edits):
                            position = min(
                                len(value) - 1, (index + 1) * len(value) // (edits + 1)
                            )
                            if operation == "insert":
                                value.insert(max(0, position), "x")
                            elif value and operation == "delete":
                                del value[position]
                            elif value:
                                value[position] = "x"
                        observations.add("".join(value))
        for observed in sorted(observations):
            shape = prepare_text(observed)
            if not shape.alphanumeric_length:
                continue
            for prefix in (False, True):
                for distance in (0, 4):
                    expected = set()
                    for row in rows:
                        evidence = compare_text(
                            shape, prepare_text(row.text), limit=distance
                        )
                        if (evidence.complete and evidence.distance <= distance) or (
                            prefix
                            and evidence.prefix_distance is not None
                            and evidence.prefix_distance <= distance
                        ):
                            expected.add(row.line_id)
                    with self.subTest(
                        observed=observed, prefix=prefix, distance=distance
                    ):
                        found = {
                            row.line_id
                            for row in matcher.store.candidates(
                                observed, prefix=prefix, distance=distance
                            )
                        }
                        self.assertLessEqual(expected, found)


if __name__ == "__main__":
    unittest.main()
