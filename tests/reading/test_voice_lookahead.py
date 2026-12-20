import unittest

from vntts.dialogue_search import MemoryDialogueStore
from vntts.reading.dialogue import ChapterDialogue, ChapterMatch
from vntts.reading.voice_lookahead import VoiceLookahead


def dialogue(
    sequence: int,
    speaker: str,
    text: str = "Dialogue.",
    *,
    story_order: int | None = None,
) -> ChapterDialogue:
    return ChapterDialogue(
        str(sequence), "chapter", sequence, speaker, text, None, story_order=story_order
    )


class VoiceLookaheadTests(unittest.TestCase):
    def test_ranks_nearby_voices_before_chapter_frequency(self):
        rows = (
            dialogue(1, "Dan"),
            dialogue(2, "Cora"),
            dialogue(3, "Cora"),
            dialogue(10, "ADA"),
            dialogue(11, "Narrator"),
            dialogue(12, "Bea"),
            dialogue(13, "BEA"),
            dialogue(14, ""),
            dialogue(15, "Eve"),
            dialogue(16, "Cora"),
            dialogue(17, "Dan"),
            dialogue(18, "Eve"),
        )
        lookahead = VoiceLookahead(
            MemoryDialogueStore(rows),
            ChapterMatch("chapter", 10, 1.0),
            lookahead_rows=5,
        )

        self.assertEqual(lookahead.preflight_rows(), rows[3:8])
        self.assertEqual(
            lookahead.recommend("Ada", "Dialogue."), ("Bea", "Cora", "Dan")
        )
        self.assertEqual(lookahead.recommend("Ada", "Dialogue.", limit=1), ("Bea",))
        self.assertEqual(lookahead.recommend("Ada", "Dialogue.", limit=0), ())

    def test_preflight_starts_at_story_order_and_clamps_the_window(self):
        previous = dialogue(24, "Cora", story_order=24)
        current = dialogue(111, "Ada", story_order=26)
        following = dialogue(26, "Bea", story_order=27)
        store = MemoryDialogueStore((following, previous, current))
        match = ChapterMatch("chapter", 111, 1.0, story_order=26)

        self.assertEqual(
            VoiceLookahead(store, match).preflight_rows(), (current, following)
        )
        self.assertEqual(
            VoiceLookahead(store, match, lookahead_rows=0).preflight_rows(), (current,)
        )

    def test_inferred_chapter_is_local_to_recommendation(self):
        store = MemoryDialogueStore(
            (
                dialogue(1, "Ada", "It's time to go."),
                dialogue(2, "Bea", "We should hurry."),
                dialogue(3, "Ada", "Hi!"),
                ChapterDialogue("other", "other", 1, "Ada", "Hi!", None),
            )
        )
        lookahead = VoiceLookahead(store, None)

        self.assertIsNone(lookahead.preflight_rows())
        self.assertEqual(lookahead.recommend("Ada", "It's time to"), ("Bea",))
        self.assertIsNone(lookahead.preflight_rows())
        self.assertEqual(lookahead.recommend("Ada", "Hi"), ())

    def test_known_missing_chapter_does_not_fall_back_to_another_chapter(self):
        store = MemoryDialogueStore(
            (dialogue(1, "Ada", "It's time to go."), dialogue(2, "Bea"))
        )
        lookahead = VoiceLookahead(store, ChapterMatch("missing", 1, 1.0))

        self.assertEqual(lookahead.preflight_rows(), ())
        self.assertEqual(lookahead.recommend("Ada", "It's time to go."), ())

    def test_empty_store_has_no_preflight_rows_or_recommendations(self):
        lookahead = VoiceLookahead(MemoryDialogueStore(), None)

        self.assertEqual(lookahead.preflight_rows(), ())
        self.assertEqual(lookahead.recommend("Ada", "It's time to go."), ())


if __name__ == "__main__":
    unittest.main()
