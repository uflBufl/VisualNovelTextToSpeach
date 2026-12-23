import unittest

from vntts.games.reverse1999.story_episodes import _paragraphs


class NarrationParagraphTest(unittest.TestCase):
    def test_title_number_and_hesitation_stay_with_their_sentence(self):
        lead = ("The team returned the documents before dawn. " * 6).strip()
        for start in (
            "Mr. Walsh",
            "Dr. Green",
            "No. 00-1-2 confirmed that everyone",
            "But ... just like before, everyone",
        ):
            with self.subTest(start=start):
                sentence = f"{start} saw the envelope beneath the door."
                self.assertEqual(
                    list(_paragraphs(f"{lead} {sentence}")), [lead, sentence]
                )

    def test_closing_quote_stays_with_the_sentence(self):
        lead = "The team returned the documents before dawn. " * 4
        following = (
            "The second team reached the observatory just as the first of the "
            "morning lights came on across the courtyard."
        )
        for opening, closing in (('"', '"'), ("“", "”"), ("‘", "’")):
            with self.subTest(closing=closing):
                before = f"{lead}{opening}The lights went out again!{closing}"
                self.assertEqual(
                    list(_paragraphs(f"{before} {following}")), [before, following]
                )

    def test_long_sentence_splits_at_a_clause_instead_of_a_short_tail(self):
        first = (
            "The correspondence from the observatory will remain in the central "
            "archive until the investigators have finished reading the witness "
            "statements and completed their account of the evening;"
        )
        second = (
            "the original recording will then be returned to Lieutenant Lilya "
            "for safekeeping until the travelers can collect their belongings "
            "at the end of the expedition, next spring."
        )
        self.assertEqual(list(_paragraphs(f"{first} {second}")), [first, second])

    def test_long_unbroken_sentence_keeps_its_phrases_intact(self):
        words = (
            "yellow and blue and red and green and violet and indigo and orange and "
        ) * 4
        sentence = f"The painter mixed {words}a little white at the stone wall."
        self.assertEqual(list(_paragraphs(sentence)), [sentence])

    def test_long_verse_splits_between_whole_lines(self):
        first = (
            "The leaves gather behind the quiet gate\n"
            "The walls remember every passing year\n"
            "The garden keeps the colors of the rain\n"
            "The footsteps fade beneath a silver sky"
        )
        second = (
            "The shadows cross the empty cobbled lane\n"
            "The river carries lanterns out of sight\n"
            "The clouds release the last of winter's snow\n"
            "The evening settles by the stone wall."
        )
        self.assertEqual(
            list(_paragraphs(f"{first}\n{second}")),
            [first.replace("\n", " "), second.replace("\n", " ")],
        )

    def test_layout_wraps_join_but_blank_lines_stay_separate(self):
        self.assertEqual(
            list(_paragraphs("I waited by a stone\nwall.\n \nThen I went home.")),
            ["I waited by a stone wall.", "Then I went home."],
        )
