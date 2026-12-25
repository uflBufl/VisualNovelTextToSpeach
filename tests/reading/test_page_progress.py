import unittest

from vntts.reading.documents import PageLine
from vntts.reading.page_progress import PageProgress, visible_page_text


def _line(text, row, *, start=False, clipped=False, end=False):
    return PageLine(text, row * 0.06, 0.045, start, clipped, end)


class PageProgressTest(unittest.TestCase):
    def setUp(self):
        self.progress = PageProgress()

    def begin(self, lines):
        self.assertEqual(self.progress.observe(lines), ())
        return self.progress.observe(lines)

    def test_scroll_reads_identical_paragraphs_at_distinct_positions(self):
        first = (
            _line("The morning passed slowly.", 2, start=True),
            _line("Nothing changed.", 3, start=True),
            _line("The clock made no sound.", 4, start=True),
        )
        forward = (
            _line("Nothing changed.", 1, start=True),
            _line("The clock made no sound.", 2, start=True),
            _line("Nothing changed.", 3, start=True),
            _line("The sky went dark.", 4, start=True),
        )
        self.assertEqual(self.begin(first), tuple(line.text for line in first))
        self.assertEqual(
            self.progress.observe(forward), tuple(line.text for line in forward[2:])
        )
        self.assertEqual(self.progress.observe(forward), ())

    def test_shared_label_cannot_outvote_the_distinct_entries_on_scroll(self):
        def ledger(start):
            return tuple(
                _line(
                    f"Cargo transferred to warehouse number {start + offset}.", offset
                )
                for offset in range(8)
            )

        start = ledger(0)
        midway = ledger(4)
        later = ledger(11)
        self.assertEqual(self.begin(start), tuple(row.text for row in start))
        self.assertEqual(
            self.progress.observe(midway), tuple(row.text for row in midway[4:])
        )
        self.assertFalse(self.progress.observe(start))
        self.assertFalse(self.progress.observe(midway))
        self.assertEqual(
            self.progress.observe(later), tuple(row.text for row in later[1:])
        )

    def test_scroll_back_preserves_forward_position_and_skips_unseen_text_behind(self):
        first = (
            _line("The first door was open.", 1, start=True),
            _line("The second door was shut.", 2, start=True),
        )
        backward = (
            _line("We had left the river behind.", 1, start=True),
            _line("The first door was open.", 2, start=True),
        )
        forward = (
            _line("The first door was open.", 1, start=True),
            _line("The second door was shut.", 2, start=True),
            _line("The third door was locked.", 3, start=True),
        )
        self.assertEqual(self.begin(first), tuple(line.text for line in first))
        self.assertEqual(self.progress.observe(backward), ())
        self.assertEqual(self.progress.observe(forward), (forward[-1].text,))

    def test_transient_blank_and_nonoverlapping_jump_do_not_reset_progress(self):
        first = (_line("Only the lantern flickered.", 2, start=True),)
        jump = (_line("A stranger handed me a letter.", 2, start=True),)
        forward = (
            _line("Only the lantern flickered.", 1, start=True),
            _line("The oil had run low.", 2, start=True),
        )
        self.assertEqual(self.begin(first), (first[0].text,))
        self.assertEqual(self.progress.observe(()), ())
        self.assertEqual(self.progress.observe(jump), ())
        self.assertEqual(self.progress.observe(jump), ())
        self.assertEqual(self.progress.observe(forward), (forward[-1].text,))

    def test_completes_an_unfinished_sentence_after_reflow_and_ocr_correction(self):
        first = (
            _line("“Yes!” The cat jumped", 2, start=True),
            _line("straigbt out through the", 3),
            _line("wind", 4, clipped=True),
        )
        forward = (
            _line("The cat jumped straight out", 1),
            _line("through the window. It landed safely.", 2),
        )
        self.assertEqual(self.begin(first), ("“Yes!”",))
        self.assertEqual(
            self.progress.observe(forward),
            ("The cat jumped straight out through the window.", "It landed safely."),
        )
        self.assertEqual(self.progress.observe(first), ())

    def test_visible_end_and_new_paragraph_complete_unpunctuated_text(self):
        first = (
            _line("On the far side of the lake", 1, start=True),
            _line("A familiar figure", 2, start=True, end=True),
        )
        self.assertEqual(self.begin(first), tuple(line.text for line in first))
        self.assertEqual(self.progress.observe(first), ())

    def test_recovered_punctuation_makes_a_pending_tail_speakable(self):
        pending = (_line("She left before the rain", 3, start=True),)
        full = (_line("She left before the rain.", 3, start=True),)
        self.assertEqual(self.begin(pending), ())
        self.assertEqual(self.progress.observe(full), (full[0].text,))
        self.assertEqual(self.progress.observe(full), ())

    def test_scrolling_a_continuation_to_the_top_preserves_the_paragraph(self):
        first = (
            _line("She took a deep breath", 3, start=True),
            _line("before answering the", 4),
        )
        forward = (
            _line("before answering the", 1, start=True),
            _line("young man's question.", 2),
        )
        self.assertEqual(self.begin(first), ())
        self.assertEqual(
            self.progress.observe(forward),
            ("She took a deep breath before answering the young man's question.",),
        )

    def test_ocr_insertion_or_omission_in_the_overlap_preserves_the_frontier(self):
        cases = (
            ("past the guard", "past the the guard"),
            ("past the armed guard", "past the guard"),
        )
        for before, overlap in cases:
            with self.subTest(overlap=overlap):
                self.progress = PageProgress()
                first = (
                    _line("She walked carefully", 3, start=True),
                    _line(f"{before} and then she waited", 4),
                )
                forward = (_line(f"{overlap} and then she waited nearby.", 1),)
                self.assertEqual(self.begin(first), ())
                self.assertEqual(
                    self.progress.observe(forward),
                    (f"She walked carefully {before} and then she waited nearby.",),
                )

    def test_partially_visible_first_paragraph_is_skipped(self):
        lines = (
            _line("arrived from", 0, clipped=True),
            _line("the country last night.", 1),
            _line("I went out to meet her.", 2, start=True),
            _line("And when I came", 3, start=True),
        )
        self.assertEqual(visible_page_text(lines), (lines[2].text,))
        self.assertEqual(self.begin(lines), (lines[2].text,))

    def test_does_not_finalize_an_unconfirmed_bottom_line(self):
        lines = (
            _line("Listen! We have been", 3, start=True),
            _line("waiting for hours.", 4, clipped=True, end=True),
        )
        forward = (
            _line("waiting for hours.", 1),
            _line("Dr. Gill was supposed to arrive.", 2, start=True),
        )
        self.assertEqual(visible_page_text(lines), ("Listen!",))
        self.assertEqual(self.begin(lines), ("Listen!",))
        self.assertEqual(
            self.progress.observe(forward),
            ("We have been waiting for hours.", forward[-1].text),
        )

    def test_short_typewriter_prefix_can_grow_without_a_complete_anchor_word(self):
        heading = _line("A letter", 1, end=True)
        for prefix in ((), (heading,)):
            with self.subTest(prefix=prefix):
                self.progress = PageProgress()
                first = (*prefix, _line('"Hel', 2, start=True))
                self.assertEqual(self.begin(first), tuple(line.text for line in prefix))
                second = (*prefix, _line('"Hello there."', 2, start=True))
                self.assertEqual(self.progress.observe(second), ('"Hello there."',))
                self.assertFalse(self.progress.observe(second))

    def test_single_short_reply_is_read_after_confirmation(self):
        lines = (_line("No.", 3, start=True),)
        self.assertEqual(visible_page_text(lines), ("No.",))
        self.assertEqual(self.begin(lines), ("No.",))
        self.assertEqual(self.progress.observe(lines), ())

    def test_reads_through_the_closing_bracket_of_a_multiframe_aside(self):
        first = (
            _line("[The envelope was empty. To fit the letter", 3, start=True),
            _line("inside, they had folded it into", 4),
        )
        forward = (
            _line("inside, they had folded it into", 1),
            _line("a small square]", 2),
        )
        self.assertEqual(self.begin(first), ("The envelope was empty.",))
        self.assertEqual(
            self.progress.observe(forward),
            ("To fit the letter inside, they had folded it into a small square",),
        )
        self.assertEqual(
            visible_page_text(first + forward[1:]),
            (
                "The envelope was empty.",
                "To fit the letter inside, they had folded it into a small square",
            ),
        )

    def test_initial_scroll_keeps_the_first_view_in_reading_order(self):
        first = (
            _line("The lamps went out.", 2, start=True),
            _line("Nobody saw him leave.", 3, start=True),
        )
        forward = (
            _line("Nobody saw him leave.", 1, start=True),
            _line("Only ashes remained in the grate.", 2, start=True),
        )
        self.assertEqual(self.progress.observe(first), ())
        self.assertEqual(
            self.progress.observe(forward),
            (first[0].text, forward[0].text, forward[1].text),
        )
