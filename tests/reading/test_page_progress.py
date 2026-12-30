import unittest
from dataclasses import replace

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

    def test_repeated_fragments_do_not_claim_the_start_of_a_page(self):
        isolated = (_line("ft", 5),)
        for first, second in (
            (isolated, isolated),
            (isolated, (_line("ftl", 5),)),
            ((_line("V", 2, end=True), _line("ft", 5, start=True)),) * 2,
        ):
            with self.subTest(first=first, second=second):
                progress = PageProgress()
                for frame in (first, second, second):
                    self.assertFalse(progress.observe(frame))
                self.assertFalse(progress.observe((_line("The cl", 1),)))
                opening = (_line("The clock struck twelve.", 1),)
                self.assertEqual(progress.observe(opening), (opening[0].text,))
                self.assertFalse(progress.observe(opening))

    def test_short_opening_can_be_confirmed_by_its_ending(self):
        for prefix, complete, expected in (
            ("No", _line("No.", 1), "No."),
            ("[Rain", _line("[Rain]", 1), "Rain"),
            ("Dawn", _line("Dawn", 1, end=True), "Dawn"),
        ):
            with self.subTest(prefix=prefix):
                progress = PageProgress()
                self.assertFalse(progress.observe((_line(prefix, 1),)))
                self.assertEqual(progress.observe((complete,)), (expected,))
                self.assertFalse(progress.observe((complete,)))

    def test_short_prompted_opening_survives_an_unrelated_view(self):
        opening = _line("If", 1)
        marked = replace(opening, continuation_marker=True)
        for first, second in ((marked, opening), (opening, marked)):
            with self.subTest(first=first):
                self.progress = PageProgress()
                self.assertFalse(self.progress.observe((first,)))
                self.assertFalse(self.progress.observe((second,)))
                self.assertFalse(self.begin((_line("Other text.", 4),)))
                complete = replace(marked, text="If you insist.")
                self.assertEqual(self.progress.observe((complete,)), (complete.text,))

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

    def test_corrects_a_pending_opening_when_the_ocr_marker_disappears(self):
        pending = (_line("Captain,D", 2, start=True),)
        scrolled = (_line("Captain, mind the rocks.", 4, start=True),)
        corrected = (_line("Captain,", 2, start=True),)
        sentence = "Captain, ...we have arrived."
        complete = (_line(sentence, 2, start=True),)
        for shows_intermediate_frame in (False, True):
            with self.subTest(shows_intermediate_frame=shows_intermediate_frame):
                self.progress = PageProgress()
                self.assertFalse(self.begin(pending))
                self.assertFalse(self.progress.observe(scrolled))
                if shows_intermediate_frame:
                    self.assertFalse(self.progress.observe(corrected))
                self.assertEqual(self.progress.observe(complete), (sentence,))
                self.assertFalse(self.progress.observe(complete))

    def test_single_short_reply_is_read_after_confirmation(self):
        lines = (_line("No.", 3, start=True),)
        self.assertEqual(visible_page_text(lines), ("No.",))
        self.assertEqual(self.begin(lines), ("No.",))
        self.assertEqual(self.progress.observe(lines), ())

    def test_short_sentence_stays_put_as_more_text_appears(self):
        first = (_line("Wait.", 1),)
        self.assertEqual(self.begin(first), ("Wait.",))
        for unrelated in ("Waiting for a friend.", "Wait for the boat."):
            self.assertFalse(self.progress.observe((_line(unrelated, 1),)))
        self.assertFalse(self.progress.observe((_line("Wait. Wrong row.", 3),)))
        longer = (_line("Wait. Did you see", 1.05), _line("the moon?", 2))
        self.assertEqual(self.progress.observe(longer), ("Did you see the moon?",))
        self.assertFalse(self.progress.observe(longer))

    def test_spacing_changes_in_spoken_text_preserve_the_reading_position(self):
        heading = _line("The galley", 1, end=True)
        joined, spaced = "Captain,oneglass.", "Captain, one glass."
        for original, updated in ((joined, spaced), (spaced, joined)):
            with self.subTest(original=original):
                self.progress = PageProgress()
                first = (heading, _line(original, 2, start=True))
                extended = _line(f"{updated} Add water.", 2, start=True)
                self.assertEqual(self.begin(first), (heading.text, original))
                shifted = replace(extended, top=extended.top + extended.height)
                self.assertFalse(self.progress.observe((heading, shifted)))
                different = replace(extended, text=f"{updated[:-1]}! Add water.")
                self.assertFalse(self.progress.observe((heading, different)))
                self.assertEqual(
                    self.progress.observe((heading, extended)), ("Add water.",)
                )
                self.assertFalse(self.progress.observe(first))
                self.assertFalse(self.progress.observe((heading, extended)))

    def test_spacing_changes_in_spoken_text_preserve_the_pending_tail(self):
        heading = _line("The galley", 1, end=True)
        first = (heading, _line("Captain,oneglass. Set the", 2, start=True))
        complete = (heading, _line("Captain, one glass. Set the kettle down.", 2))
        self.assertEqual(self.begin(first), (heading.text, "Captain,oneglass."))
        self.assertEqual(self.progress.observe(complete), ("Set the kettle down.",))
        self.assertFalse(self.progress.observe(complete))

    def test_marked_page_turn_needs_consecutive_stable_frames_at_the_top(self):
        first = (_line("The lamps flickered.", 1),)
        marked = (replace(first[0], page_turn_marker=True),)
        next_page = (_line("Someone knocked.", 1),)
        self.assertEqual(self.begin(first), (first[0].text,))
        self.assertFalse(self.progress.observe(marked))
        self.assertFalse(self.progress.observe(first))
        for interruption in (
            (),
            first,
            (_line("A transient shadow.", 1),),
            (_line("Someone knocked.", 3),),
            (_line("Someone knocked.", 1), _line("Cut", 2, clipped=True)),
        ):
            self.assertFalse(self.progress.observe(next_page))
            self.assertFalse(self.progress.observe(interruption))
        self.assertFalse(self.progress.observe(next_page))
        self.assertEqual(self.progress.observe(next_page), (next_page[0].text,))
        self.assertFalse(self.progress.observe(next_page))
        self.assertFalse(self.progress.observe(marked))
        self.assertFalse(self.progress.observe(marked))

    def test_prompt_confirms_a_growing_opening_on_a_marked_page(self):
        first = (replace(_line("The lamps flickered.", 1), page_turn_marker=True),)
        opening = (_line('"The tide is ris', 1),)
        for marker in ("continuation_marker", "page_turn_marker"):
            with self.subTest(marker=marker):
                self.progress = PageProgress()
                self.assertEqual(self.begin(first), (first[0].text,))
                self.assertFalse(self.progress.observe(opening))
                line = replace(_line('"The tide is rising."', 1), **{marker: True})
                self.assertEqual(self.progress.observe((line,)), (line.text,))
                self.assertFalse(self.progress.observe((line,)))

    def test_growing_turn_needs_a_prompt_and_a_strong_prefix_in_place(self):
        first = (replace(_line("The lamps flickered.", 1), page_turn_marker=True),)
        for prefix, prompted, shift in (
            ("The ti", True, 0),
            ("The tide is ro", True, 0),
            ("The tide is ris", False, 0),
            ("The tide is ris", True, 0.25),
        ):
            with self.subTest(prefix=prefix, prompted=prompted, shift=shift):
                self.progress = PageProgress()
                self.assertEqual(self.begin(first), (first[0].text,))
                self.assertFalse(self.progress.observe((_line(prefix, 1 - shift),)))
                line = _line("The tide is rising.", 1 + shift)
                complete = (replace(line, continuation_marker=prompted),)
                self.assertEqual(self.begin(complete), (line.text,))
                self.assertFalse(self.progress.observe(complete))

    def test_prefix_from_a_previous_page_cannot_confirm_a_turn_by_itself(self):
        start = _line("The harbour master closed the gate and walked home.", 1)
        second = _line("Lamps flickered.", 1)
        for line in (start, second):
            marked = (replace(line, page_turn_marker=True),)
            self.assertEqual(self.begin(marked), (line.text,))
        self.assertFalse(self.progress.observe((_line("The harbour master", 1),)))
        other = _line("The harbour master took off his cap.", 1)
        complete = (replace(other, continuation_marker=True),)
        self.assertEqual(self.begin(complete), (other.text,))
        self.assertFalse(self.progress.observe(complete))

    def test_turn_waits_for_the_end_of_a_newly_typed_full_stop(self):
        first = (replace(_line("The lamps flickered.", 1), page_turn_marker=True),)
        for prefix, final in (
            ('"The bell rang', '"The bell rang."'),
            ("The bell rang", "The bell rang."),
            ("The bell rang", "The bell rang..."),
            ("The toll is 3", "The toll is 3.14 now."),
        ):
            with self.subTest(final=final):
                self.progress = PageProgress()
                self.assertEqual(self.begin(first), (first[0].text,))
                self.assertFalse(self.progress.observe((_line(prefix, 1),)))
                self.assertFalse(self.progress.observe((_line(prefix + ".", 1),)))
                line = _line(final, 1)
                if final != prefix + ".":
                    line = replace(line, continuation_marker=True)
                self.assertEqual(self.progress.observe((line,)), (final,))
                self.assertFalse(self.progress.observe((line,)))

    def test_repeated_fragments_cannot_confirm_a_marked_page_turn(self):
        first = (replace(_line("The lamps flickered.", 1), page_turn_marker=True),)
        self.assertEqual(self.begin(first), (first[0].text,))
        self.assertFalse(self.begin((_line("ft", 1),)))
        fragments = (_line("V", 1, end=True), _line("ft", 5, start=True))
        self.assertFalse(self.begin(fragments))
        self.assertFalse(self.progress.observe((_line("No", 1),)))
        reply = (_line("No!", 1),)
        self.assertEqual(self.progress.observe(reply), ("No!",))
        self.assertFalse(self.progress.observe(reply))
        self.assertFalse(self.begin(first))

    def test_partial_opening_inside_a_finished_page_is_not_a_scroll_anchor(self):
        first = (
            _line("We stood outside while", 1),
            _line("the harbour master checked the cargo", 2),
            replace(_line("and waved us aboard.", 3), page_turn_marker=True),
        )
        self.assertEqual(self.begin(first), (" ".join(row.text for row in first),))
        for opening in ("The harbour", "The harbour master", "The harbour master"):
            self.assertFalse(self.progress.observe((_line(opening, 1),)))
        next_page = (_line("The harbour master took off his cap.", 1),)
        self.assertEqual(self.begin(next_page), (next_page[0].text,))
        self.assertFalse(self.begin(first))
        self.assertFalse(self.progress.observe(next_page))

    def test_typing_prompt_confirms_final_punctuation_but_cannot_turn_a_page(self):
        def prompted(text):
            return (replace(_line(text, 1), continuation_marker=True),)

        opening = '"We are here.'
        self.assertEqual(self.begin(prompted(opening)), (opening,))
        self.assertFalse(self.progress.observe((_line(opening + " Come in.", 1),)))
        complete = prompted(opening + ' Come in."')
        self.assertEqual(self.progress.observe(complete), ('Come in."',))
        self.assertFalse(self.progress.observe(complete))
        self.assertFalse(self.begin(prompted("Someone else replied.")))

    def test_hidden_prompt_only_holds_the_unconfirmed_tail(self):
        opening = replace(_line("The bell rang.", 1), continuation_marker=True)
        self.assertEqual(self.begin((opening,)), (opening.text,))
        longer = (_line("The bell rang. A door opened. We waited.", 1),)
        self.assertEqual(self.progress.observe(longer), ("A door opened.",))
        self.assertEqual(self.progress.observe(longer), ("We waited.",))
        self.assertFalse(self.progress.observe(longer))

    def test_partial_decimal_after_a_blinking_prompt_can_grow_in_place(self):
        opening = _line("Go.", 1)
        prompt = replace(opening, continuation_marker=True)
        self.assertFalse(self.progress.observe((prompt,)))
        self.assertEqual(self.progress.observe((opening,)), ("Go.",))
        self.assertFalse(self.progress.observe((_line("Go. Pay 3.", 1),)))
        full = replace(prompt, text="Go. Pay 3.14 now.")
        self.assertEqual(self.progress.observe((full,)), ("Pay 3.14 now.",))
        self.assertFalse(self.progress.observe((full,)))

    def test_marked_pages_do_not_replay_the_previous_page_or_block_later_turns(self):
        def marked(text):
            return (replace(_line(text, 1, end=True), page_turn_marker=True),)

        first = marked("We could hear a bell.")
        second = marked("Rain fell outside.")
        third = marked("A figure approached.")
        self.assertEqual(self.begin(first), (first[0].text,))
        self.assertEqual(self.begin(second), (second[0].text,))
        self.assertFalse(self.begin(first))
        self.assertFalse(self.progress.observe(second))
        self.assertEqual(self.begin(third), (third[0].text,))

    def test_pinned_title_does_not_confirm_a_turn_of_the_body(self):
        title = _line("The voyage", 1, end=True)
        first = (title, replace(_line("Harbor.", 3), page_turn_marker=True))
        different = (title, _line("Ocean.", 3))
        self.assertEqual(self.begin(first), ("The voyage", "Harbor."))
        self.assertFalse(self.begin(different))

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
