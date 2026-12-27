import unittest
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

from vntts.dialogue_search import MemoryDialogueStore
from vntts.reading.content.dialogue_store import PreparedDialogueStore
from vntts.reading.dialogue import ChapterDialogue, StoryMatchingCancelled
from vntts.story_catalog import StoryCatalogError


class ObservedStore(MemoryDialogueStore):
    def __init__(self, rows):
        super().__init__(rows)
        self.queries = 0
        self.closed = False

    def ensure_open(self):
        if self.closed:
            raise StoryCatalogError("Closed fixture")

    @contextmanager
    def query(self, cancelled=None):
        self.queries += 1
        self.ensure_open()
        with super().query(cancelled):
            yield


class PreparedDialogueStoreTests(unittest.TestCase):
    def line(self, line_id="line", chapter="chapter", sequence=1):
        return ChapterDialogue(line_id, chapter, sequence, "Ada", "Hello.", "a" * 64)

    def test_overlapping_candidates_resolve_each_id_once_in_one_query(self):
        first, second = self.line("first"), self.line("second", sequence=2)
        sources = [ObservedStore((second, first)) for _ in range(4)]
        merged = PreparedDialogueStore(tuple(("game", store) for store in sources), ())
        with patch.object(merged, "_cached_line", wraps=merged._cached_line) as resolve:
            self.assertEqual(merged.exact_rows("Hello."), (second, first))
        self.assertEqual(resolve.call_count, 2)
        self.assertTrue(all(store.queries == 1 for store in sources))

    def test_resolution_retains_all_candidate_identities_and_original_order(self):
        first, second = self.line("first"), self.line("second")
        stale = replace(first, text="Old text.")
        old = MemoryDialogueStore((stale, second))
        current = MemoryDialogueStore((first, second))
        merged = PreparedDialogueStore((("game", old),), (current,))
        self.assertEqual(
            merged._resolved(lambda store: store.chapter_rows("chapter")),
            (first, second),
        )
        self.assertEqual(merged.exact_rows("Old text."), ())

    def test_archived_audio_uses_current_story_order_metadata_and_policy(self):
        first = replace(
            self.line("first", sequence=2),
            story_order=30,
            story_title="Current title",
            source_audio_status="available",
            source_audio_id="native-voice",
        )
        second = replace(
            self.line("second", sequence=3),
            text="Farewell.",
            story_order=20,
            story_title="Current title",
        )
        for completeness, is_main_story in (("full", True), ("partial", False)):
            with self.subTest(completeness=completeness):
                current = replace(first, source_audio_main_story=is_main_story)
                expected = replace(
                    current,
                    source_audio_duration_seconds=1.5,
                    source_audio_completeness=completeness,
                    source_audio_authoritative=True,
                )
                archived = replace(
                    expected,
                    sequence=1,
                    story_order=10,
                    story_title="Archived title",
                    episode_start_chapter="archived-opening",
                    source_audio_main_story=not is_main_story,
                )
                merged = PreparedDialogueStore(
                    (("game", MemoryDialogueStore((archived, second))),),
                    (MemoryDialogueStore((second, current)),),
                )

                self.assertEqual(merged.line_for_id("first"), expected)
                self.assertEqual(merged.chapter_rows("chapter"), (second, expected))
                self.assertEqual(merged.chapter_story_title("chapter"), "Current title")
                self.assertEqual(merged.exact_rows(first.text), (expected,))
                self.assertEqual(
                    merged.candidates(first.text, prefix=False, original=is_main_story),
                    (expected,),
                )
                self.assertEqual(
                    merged.candidates(
                        first.text, prefix=False, original=not is_main_story
                    ),
                    (),
                )

    def test_current_verified_timing_needs_no_archive_lookup(self):
        source = MemoryDialogueStore((self.line(),))
        with patch.object(
            source, "line_for_id", side_effect=AssertionError("archive lookup")
        ):
            for coverage in ("partial", "full"):
                current = replace(
                    self.line(),
                    source_audio_status="available",
                    source_audio_id="native-voice",
                    source_audio_duration_seconds=1.5,
                    source_audio_completeness=coverage,
                    source_audio_authoritative=True,
                )
                merged = PreparedDialogueStore(
                    (("game", source),), (MemoryDialogueStore((current,)),)
                )
                self.assertIs(merged.line_for_id("line"), current)

    def test_conflicting_games_remain_ambiguous(self):
        line = self.line()
        merged = PreparedDialogueStore(
            (
                ("one", MemoryDialogueStore((line,))),
                ("two", MemoryDialogueStore((line,))),
            ),
            (),
        )
        self.assertEqual(merged.chapter_rows("chapter"), ())

    def test_chapter_cache_is_bounded_and_still_checks_closed_owners(self):
        source = ObservedStore(
            tuple(self.line(line_id=name, chapter=name) for name in ("a", "b", "c"))
        )
        merged = PreparedDialogueStore((("game", source),), ())
        with patch.object(source, "chapter_rows", wraps=source.chapter_rows) as read:
            first = merged.chapter_rows("a")
            self.assertIs(merged.chapter_rows("a"), first)
            merged.chapter_rows("b")
            merged.chapter_rows("c")
            merged.chapter_rows("a")
            self.assertEqual(read.call_count, 4)
        source.closed = True
        with self.assertRaises(StoryCatalogError):
            merged.chapter_rows("a")

    def test_merged_chapter_keeps_origin_after_individual_lines_are_evicted(self):
        rows = tuple(self.line(str(i), sequence=i) for i in range(600))
        source = ObservedStore(rows)
        merged = PreparedDialogueStore((("novel", source),), ())
        chapter = merged.chapter_rows("chapter")
        with patch.object(
            source, "line_for_id", side_effect=AssertionError("second pass")
        ):
            self.assertEqual(
                {merged.origin_for(row).game_id for row in chapter}, {"novel"}
            )
        source.closed = True
        with self.assertRaises(StoryCatalogError):
            merged.origin_for(chapter[0])

    def test_cached_chapter_does_not_hide_matching_cancellation(self):
        source = ObservedStore((self.line(),))
        merged = PreparedDialogueStore((("game", source),), ())
        merged.chapter_rows("chapter")
        cancelled = False
        with merged.query(lambda: cancelled):
            cancelled = True
            with self.assertRaises(StoryMatchingCancelled):
                merged.chapter_rows("chapter")


if __name__ == "__main__":
    unittest.main()
