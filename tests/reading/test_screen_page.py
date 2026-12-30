import unittest
from dataclasses import replace
from threading import Event
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from tests.reading.test_live import QueuedExecutor
from vntts.controller import AppController
from vntts.dialog_capture import CapturedDialogFrame
from vntts.ocr.regions import DialogRegion
from vntts.ocr.screen_text import ScreenTextDetection, TextLine
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.areas import CaptureCalibration
from vntts.reading.live import LiveDialogReader
from vntts.reading.ocr_runtime import detect_page_lines
from vntts.reading.one_shot import DialogReadScheduler
from vntts.reading.page_progress import PageProgress
from vntts.reading.screen_page import select_page
from vntts.reading.snapshot import SnapshotSource
from vntts.settings import AppSettings
from vntts.voices import CharacterVoiceRegistry


def row(text, y, x=0.36, w=0.48, h=0.025, confidence=98):
    return TextLine(DialogRegion(x, y, w, h), text, confidence)


class ScreenPageTests(unittest.TestCase):
    def setUp(self):
        self.window = Image.new("RGB", (800, 480))
        self.region = DialogRegion(0, 0, 1, 1)
        self.dialogue = DialogRegion(0, 0.7, 1, 0.3)
        self.frame = CapturedDialogFrame(
            self.dialogue.crop(self.window),
            0,
            canonical_image=self.window,
            capture_region=self.dialogue,
        )

    def page(self, *rows):
        return select_page(self.frame, ScreenTextDetection(rows), self.region, 60)

    def test_page_icon_inside_or_beside_ocr_box(self):
        draw = ImageDraw.Draw(self.window)
        draw.rectangle((360, 56, 391, 87), outline="gray", width=2)
        for y in (64, 72, 80):
            draw.line((364, y, 387, y), fill="gray", width=2)
        for width, detected, expected in (
            (0.4, 'Is it late?"□', 'Is it late?"'),
            (0.4, 'Is it late?"田', 'Is it late?"'),
            (0.4, 'Is it late?"', 'Is it late?"'),
            (0.4, "By the river", "By the river"),
            (0.4, "Level 2.5", "Level 2.5"),
            (0.4, "Unit A.B", "Unit A.B"),
            (0.34, "Dr. A", "Dr. A"),
            (0.32, "A narrow crop.", "A narrow crop."),
        ):
            with self.subTest(detected=detected):
                page = self.page(row(detected, 0.1, x=0.1, w=width, h=0.1))
                self.assertTrue(page.page_lines[-1].page_turn_marker)
                self.assertEqual(page.page_lines[-1].text, expected)
                self.assertEqual(page.recognized_result.text, expected)
                self.assertFalse(page.navigation_allowed)

    def test_folded_page_stays_visible_when_the_ocr_box_gains_padding(self):
        draw = ImageDraw.Draw(self.window)
        draw.line(
            ((360, 56), (382, 56), (392, 66), (392, 88), (360, 88), (360, 56)),
            fill="gray",
        )
        for y in (66, 73, 80):
            draw.line((364, y, 386, y), fill="gray")
        for height in (48, 64):
            with self.subTest(height=height):
                line = row(
                    "The gate closed.", (72 - height / 2) / 480, 0.1, 0.4, height / 480
                )
                last = self.page(line).page_lines[-1]
                self.assertTrue(last.page_turn_marker)
                self.assertFalse(last.continuation_marker)

    def test_continuation_triangle_and_empty_box_do_not_finish_a_page(self):
        draw = ImageDraw.Draw(self.window)
        for shape in ("triangle", "box", "sheet outside region"):
            with self.subTest(shape=shape):
                draw.rectangle((355, 50, 395, 91), fill="black")
                if shape == "triangle":
                    draw.polygon(((360, 56), (391, 72), (360, 87)), outline="white")
                else:
                    draw.rectangle((360, 56, 391, 87), outline="white")
                    if shape == "sheet outside region":
                        for y in (64, 72, 80):
                            draw.line((364, y, 387, y), fill="white")
                        self.region = DialogRegion(0, 0, 0.45, 1)
                page = self.page(row("A final", 0.1, x=0.1, w=0.34, h=0.1))
                self.assertFalse(page.page_lines[-1].page_turn_marker)
                self.assertEqual(
                    page.page_lines[-1].continuation_marker, shape == "triangle"
                )
                self.assertFalse(page.recognized_result.text)

    def test_triangle_misread_as_a_letter_does_not_authorize_a_turn(self):
        draw = ImageDraw.Draw(self.window)
        draw.polygon(((360, 56), (392, 72), (360, 88)), outline="white", width=2)
        for text, expected in (
            ("Wait.D", "Wait."),
            ("Wait. D", "Wait."),
            ("Dr. A", "Dr. A"),
            ("Captain,D", "Captain,"),
            ("Level 1,5", "Level 1,5"),
            ("Unit A.B", "Unit A.B"),
        ):
            page = self.page(row(text, 0.1, x=0.1, w=0.4, h=0.1))
            self.assertEqual(page.page_lines[-1].text, expected)
            self.assertFalse(page.page_lines[-1].page_turn_marker)
            self.assertTrue(page.page_lines[-1].continuation_marker)
            self.assertFalse(page.page_lines[-1].ends_paragraph)
        self.assertEqual(self.page(row("Wait.D", 0.5)).page_lines[-1].text, "Wait.D")
        draw.rectangle((358, 64, 363, 68), fill="black")
        broken = self.page(row("Wait.D", 0.1, x=0.1, w=0.4, h=0.1))
        self.assertEqual(broken.page_lines[-1].text, "Wait.D")

    def test_wrapped_line_returns_to_margin_without_including_background_text(self):
        opening = row(
            "When the bell finally rang, we hurried back to", 0.077, 0.18, 0.72, 0.062
        )
        continuation = row("the lantern by the door.", 0.148, 0.05, 0.31, 0.049)
        page = self.page(
            row("A mark on the wall", 0.43, 0.584, 0.227, 0.09),
            continuation,
            row("Menu", 0.145, 0.01, 0.13, 0.048),
            opening,
        )
        self.assertEqual(
            tuple(line.text for line in page.page_lines),
            (opening.text, continuation.text),
        )
        self.assertFalse(page.page_lines[0].ends_paragraph)
        self.assertFalse(page.page_lines[1].starts_paragraph)
        self.assertEqual(
            page.recognized_result.text, f"{opening.text} {continuation.text}"
        )

    def test_close_line_indented_from_margin_starts_a_paragraph(self):
        opening = row("The rain carried on long past midnight", 0.12, 0.05, 0.72, 0.05)
        paragraph = row("We left before sunrise.", 0.19, 0.18, 0.5, 0.05)
        page = self.page(opening, paragraph)
        self.assertTrue(page.page_lines[0].ends_paragraph)
        self.assertTrue(page.page_lines[1].starts_paragraph)
        self.assertEqual(
            page.recognized_result.text, f"{opening.text}\n{paragraph.text}"
        )

    def test_incomplete_long_row_recovers_just_the_missing_continuation(self):
        lead = row("The match was nearly over when we", 0.077, 0.12, 0.718, 0.052)
        wrap = row("heard a bell.", 0.142, 0.047, 0.66, 0.065)
        other = row("Menu", 0.142, 0.84, 0.08, 0.05)
        faint = row("Faint", 0.14, 0.05, 0.4, 0.05, confidence=47)
        worker = Mock()
        worker.detect.side_effect = [
            ScreenTextDetection((lead,)),
            ScreenTextDetection((other, wrap, faint)),
        ]
        stop = Event()
        result = detect_page_lines(worker, self.window, self.region, 60, stop)
        self.assertEqual(result.lines, (lead, wrap))
        primary, retry = worker.detect.call_args_list
        self.assertTrue(primary.kwargs["detailed"])
        self.assertFalse(retry.kwargs["detailed"])
        self.assertIs(retry.kwargs["cancel_event"], stop)
        strip = retry.kwargs["allowed_region"]
        self.assertTrue(strip.contains(wrap.box))
        self.assertFalse(strip.contains(lead.box))
        self.assertTrue(self.region.contains(strip))
        page = self.page(*result.lines)
        self.assertEqual(page.recognized_result.text, f"{lead.text} {wrap.text}")

    def test_complete_short_or_small_pages_do_not_pay_for_second_detection(self):
        for width, text, span in (
            (800, "A long sentence ends here.", 0.85),
            (800, "An address", 0.23),
            (640, "This uncompleted row fills the screen", 0.88),
        ):
            with self.subTest(width=width, text=text):
                worker = Mock()
                lines = ScreenTextDetection((row(text, 0.1, x=0.05, w=span),))
                worker.detect.return_value = lines
                result = detect_page_lines(
                    worker, Image.new("RGB", (width, 480)), self.region, 60
                )
                self.assertIs(result, lines)
                worker.detect.assert_called_once()

    def test_split_row_recovers_the_margin_and_keeps_page_progress(self):
        baseline = (0.0698, 0.0597), (0.0769, 0.0486)
        for left_box, right_box in (baseline, baseline[::-1]):
            with self.subTest(left_box=left_box):
                opening = row(
                    "The room had grown cold.", left_box[0], 0.0453, 0.3516, left_box[1]
                )
                right = row(
                    "..... We moved the bench and opened the",
                    right_box[0],
                    0.4242,
                    0.4922,
                    right_box[1],
                    94,
                )
                wrap = row("small door behind it.", 0.1518, 0.0484, 0.4711, 0.0496)
                reply = row('"Bring the lamp."', 0.2206, 0.0547, 0.2023, 0.0526)
                combined = f"{opening.text} {right.text}"
                sentence = "We moved the bench and opened the small door behind it."
                progress = PageProgress()

                typing = self.page(right, opening)
                self.assertEqual(typing.recognized_result.text, opening.text)
                self.assertEqual(progress.observe(typing.page_lines), ())
                self.assertEqual(progress.observe(typing.page_lines), (opening.text,))

                page = self.page(wrap, right, opening)
                self.assertEqual(
                    tuple(line.text for line in page.page_lines), (combined, wrap.text)
                )
                self.assertEqual(page.recognized_result.confidence, right.confidence)
                self.assertFalse(page.page_lines[0].ends_paragraph)
                self.assertFalse(page.page_lines[1].starts_paragraph)
                self.assertEqual(
                    page.recognized_result.text, f"{opening.text}\n{sentence}"
                )
                self.assertEqual(progress.observe(page.page_lines), (sentence,))

                full = self.page(reply, opening, wrap, right)
                self.assertEqual(progress.observe(full.page_lines), (reply.text,))
                self.assertEqual(progress.observe(page.page_lines), ())
                self.assertEqual(progress.observe(full.page_lines), ())

    def test_split_quotation_keeps_separate_speaker_label(self):
        speaker = row("Mira", 0.075, 0.05, 0.1, 0.05)
        opening = row('"The map was marked in', 0.145, 0.05, 0.32, 0.051)
        right = row("red pencil next to the", 0.142, 0.393, 0.42, 0.051)
        wrap = row('courtyard."', 0.214, 0.05, 0.45, 0.05)
        page = self.page(right, wrap, speaker, opening)
        self.assertTrue(page.page_lines[0].speaker_label)
        self.assertTrue(page.page_lines[1].starts_paragraph)
        self.assertFalse(page.page_lines[1].ends_paragraph)
        self.assertEqual(
            page.recognized_result.text,
            f"{speaker.text}\n{opening.text} {right.text} {wrap.text}",
        )

    def test_close_aligned_side_label_and_parallel_columns_stay_separate(self):
        prose = row(
            "..... The west gate will open in the morning.", 0.12, 0.43, 0.52, 0.05
        )
        following = row("The staff are still getting ready.", 0.19, 0.43, 0.4, 0.05)
        for other in (
            (row("Map", 0.119, 0.3, 0.105, 0.05),),
            (
                row("The east trail is open.", 0.119, 0.05, 0.355, 0.05),
                row("Wear sturdy shoes.", 0.19, 0.05, 0.32, 0.05),
            ),
        ):
            with self.subTest(other=other):
                page = self.page(*other, following, prose)
                self.assertEqual(
                    tuple(line.text for line in page.page_lines),
                    (prose.text, following.text),
                )

    def test_fragment_gap_uses_pixels_on_both_narrow_and_wide_windows(self):
        for width in (600, 1500):
            page = replace(self.frame, canonical_image=Image.new("RGB", (width, 480)))
            for gap in (18, 36):
                with self.subTest(width=width, gap=gap):
                    left = row("The wind fell.", 0.1, 50 / width, 170 / width, 0.05)
                    right = row(
                        "...We were alone.", 0.1, (220 + gap) / width, 240 / width, 0.05
                    )
                    result = select_page(
                        page, ScreenTextDetection((left, right)), self.region, 60
                    )
                    expected = f"{left.text} {right.text}" if gap == 18 else right.text
                    self.assertEqual(
                        tuple(line.text for line in result.page_lines), (expected,)
                    )

    def test_clipped_fragment_keeps_its_own_geometry(self):
        clipped = row("A clipped fragment", 0.106, 0.05, 0.23, 0.024)
        opening = row("The lantern cast a shadow across", 0.095, 0.29, 0.57, 0.055)
        wrap = row("the empty courtyard.", 0.17, 0.05, 0.49, 0.05)
        page = self.page(clipped, wrap, opening)
        self.assertEqual(
            tuple(line.text for line in page.page_lines),
            (opening.text, clipped.text, wrap.text),
        )
        self.assertTrue(page.page_lines[1].clipped)

    def test_short_box_does_not_turn_a_normal_wrap_into_a_paragraph(self):
        top = row("A familiar figure appeared", 0.1, 0.1, 0.8, 0.1)
        middle = row("by the side of the", 0.25, 0.1, 0.8, 0.08)
        tail = row("road.", 0.39, 0.1, 0.24, 0.1)
        page = self.page(top, middle, tail)
        self.assertEqual(
            page.recognized_result.text, " ".join(r.text for r in (top, middle, tail))
        )
        self.assertFalse(page.page_lines[1].ends_paragraph)
        self.assertFalse(page.page_lines[2].starts_paragraph)
        separated = self.page(top, middle, row("Another day.", 0.46, 0.1, 0.4, 0.1))
        self.assertTrue(separated.page_lines[1].ends_paragraph)

    def test_missing_spaces_need_matching_printed_glyphs_and_a_word_boundary(self):
        draw = ImageDraw.Draw(self.window)
        for i, (printed, detected, expected) in enumerate(
            (
                ("Sir, more tea.", "Sir,moretea.", "Sir, more tea."),
                ("Sir, more tea.", "Sir, moretea.", "Sir, more tea."),
                ("A sailboat.", "A sailboat.", "A sailboat."),
                ("A sail boat.", "Asailboat.", "Asailboat."),
                ("Sir, more tea.", "Sir, moreteas.", "Sir, moreteas."),
            )
        ):
            with self.subTest(detected=detected):
                top = 48 + i * 72
                x = 86
                for char in printed:
                    if char == " ":
                        x += 10
                    else:
                        draw.rectangle((x, top + 8, x + 12, top + 38), fill="white")
                        x += 17
                page = self.page(
                    row(detected, top / 480, x=0.1, w=(x - 80) / 800, h=0.1)
                )
                self.assertEqual(page.recognized_result.text, expected)

    def test_sentence_gap_requires_independent_spacing_evidence(self):
        draw = ImageDraw.Draw(self.window)

        def printed(top, text, detected):
            x = 86
            for char in text:
                if char == " ":
                    x += 10
                else:
                    draw.rectangle((x, top + 8, x + 12, top + 38), fill="white")
                    x += 17
            return row(detected, top / 480, x=0.1, w=(x - 80) / 800, h=0.1)

        first = printed(48, "Keep to the left.", "Keep to the left.")
        next_line = printed(108, "Go. Run", "Go.Run")
        self.assertEqual(self.page(next_line).page_lines[0].text, "Go.Run")
        page = self.page(first, next_line)
        self.assertEqual(page.page_lines[-1].text, "Go. Run")
        for i, (text, detected, expected) in enumerate(
            (
                ("It ends. Go", "It ends.Go", "It ends. Go"),
                ("An A. B", "An A.B", "An A.B"),
                ("We wait... Now", "We wait...Now", "We wait...Now"),
                ("Visit example.com", "Visit example.com", "Visit example.com"),
            )
        ):
            with self.subTest(detected):
                line = printed(174 + 60 * i, text, detected)
                self.assertEqual(self.page(line).page_lines[0].text, expected)

    def test_trailing_ellipsis_needs_the_printed_dots_across_the_box_edge(self):
        draw = ImageDraw.Draw(self.window)
        line = row("Wait..", 0.25, 0.2, 0.1, 0.1)
        for x in (164, 178, 192, 206):
            draw.rectangle((x, 129, x + 8, 157), "white")
        for x in (220, 232):
            draw.rectangle((x, 153, x + 4, 157), "white")
        self.assertEqual(self.page(line).page_lines[0].text, "Wait..")
        draw.rectangle((244, 153, 248, 157), "white")
        self.assertEqual(self.page(line).page_lines[0].text, "Wait...")
        self.region = DialogRegion(0, 0, 0.30, 1)
        self.assertEqual(self.page(line).page_lines[0].text, "Wait..")

    def test_omitted_pause_stays_inside_the_calibrated_row(self):
        draw = ImageDraw.Draw(self.window)
        line = row("Wait.", 0.25, 0.2, 0.2, 0.1)
        for x in (164, 182, 200, 218):
            draw.rectangle((x, 129, x + 12, 157), "white")
        draw.rectangle((236, 153, 240, 157), "white")
        for x in (124, 134, 144, 154):
            draw.rectangle((x, 153, x + 4, 157), "white")
        self.assertEqual(self.page(line).page_lines[0].text, "....Wait.")
        draw.rectangle((106, 126, 108, 136), "white")
        self.assertEqual(self.page(line).page_lines[0].text, "Wait.")
        draw.rectangle((114, 126, 116, 136), "white")
        self.assertEqual(self.page(line).page_lines[0].text, '"....Wait.')
        self.region = DialogRegion(0.20, 0.1, 0.8, 0.9)
        self.assertEqual(self.page(line).page_lines[0].text, "Wait.")

    def test_inline_ellipsis_needs_the_printed_prefix_and_adjacent_letters(self):
        draw = ImageDraw.Draw(self.window)
        draw.rectangle((160, 128, 166, 157), "white")
        for x in (180, 214, 224, 234):
            draw.rectangle((x, 153, x + 4, 157), "white")
        line = row("I. ..Fly.", 0.25, 0.19, 0.22, 0.1)
        self.assertEqual(self.page(line).page_lines[0].text, line.text)
        # Two letters touch after the pause. The preceding glyphs still
        # establish where the extra printed period belongs.
        draw.rectangle((244, 127, 270, 157), "white")
        draw.rectangle((276, 132, 287, 157), "white")
        self.assertEqual(self.page(line).page_lines[0].text, "I. ...Fly.")
        other = replace(line, text="It. ..Fly.")
        self.assertEqual(self.page(other).page_lines[0].text, other.text)

    def test_only_a_cut_pair_of_upper_strokes_restores_a_double_quote(self):
        draw = ImageDraw.Draw(self.window)
        line = row("'Wait.'", 0.25, 0.2, 0.11, 0.1)
        for x in (172, 186, 200, 214):
            draw.rectangle((x, 129, x + 8, 157), "white")
        draw.rectangle((230, 153, 234, 157), "white")
        for x in (154, 240):
            draw.rectangle((x, 126, x + 2, 136), "white")
        self.assertEqual(self.page(line).page_lines[0].text, line.text)
        for x in (162, 248):
            draw.rectangle((x, 126, x + 2, 136), "white")
        self.assertEqual(self.page(line).page_lines[0].text, '"Wait."')
        speech = self.page(row("Alice", 0.14, 0.2, 0.10, 0.1), line)
        self.assertTrue(speech.page_lines[0].speaker_label)
        self.assertTrue(speech.page_lines[1].starts_paragraph)
        missing = replace(line, text="'Wait.")
        self.assertEqual(self.page(missing).page_lines[0].text, '"Wait."')
        draw.rectangle((248, 136, 250, 157), "white")
        self.assertEqual(self.page(missing).page_lines[0].text, '"Wait.')

    def test_decorative_dots_do_not_add_a_pause_to_unrelated_text(self):
        draw = ImageDraw.Draw(self.window)
        line = row("Words", 0.25, 0.05, 0.70, 32 / 480)
        for x in (16, 22, 28, 34):
            draw.rectangle((x, 148, x + 2, 150), "white")
        draw.rectangle((40, 132, 43, 150), "white")
        self.assertEqual(self.page(line).page_lines[0].text, line.text)
        for x in (4, 10, 16):
            draw.rectangle((x, 128, x + 2, 130), "white")
        draw.rectangle((22, 125, 24, 130), "white")
        self.assertEqual(self.page(line).page_lines[0].text, line.text)

    def test_wrapped_ending_with_only_one_gap_uses_same_paragraph_spacing(self):
        draw = ImageDraw.Draw(self.window)
        for top, text in ((48, "Here we stay until"), (108, "first light.")):
            x = 86
            for char in text:
                if char == " ":
                    x += 10
                else:
                    draw.rectangle((x, top + 8, x + 12, top + 38), fill="white")
                    x += 17
        # A clipped quote leaves a narrow upper stroke after the full stop.
        draw.rectangle((x, 116, x + 2, 124), fill="white")
        previous = row("Here we stay until", 0.1, x=0.1, w=0.44, h=0.1)
        last = row("firstlight.", 108 / 480, x=0.1, w=0.31, h=0.1)
        self.assertEqual(self.page(last).page_lines[0].text, last.text)
        self.assertEqual(self.page(previous, last).page_lines[-1].text, "first light.")
        different = replace(previous, box=DialogRegion(0.1, 0.01, 0.44, 0.1))
        self.assertEqual(self.page(different, last).page_lines[-1].text, last.text)

    def test_short_indented_reply_after_long_line_stays_in_the_column(self):
        opening = row(
            "The train will leave very soon, my dear friend.", 0.075, 0.05, 0.88, 0.05
        )
        name = row("Captain,", 0.15, 0.14, 0.11, 0.06)
        reply = row("Captain, make haste.", 0.15, 0.14, 0.33, 0.05)
        label = row("Menu", 0.15, 0.8, 0.13, 0.05)
        p = PageProgress()
        first = self.page(opening)
        p.observe(first.page_lines)
        self.assertEqual(p.observe(first.page_lines), (opening.text,))
        partial = self.page(opening, name, label)
        self.assertEqual(
            tuple(line.text for line in partial.page_lines), (opening.text, name.text)
        )
        self.assertFalse(p.observe(partial.page_lines))
        full = self.page(opening, reply, label)
        self.assertEqual(p.observe(full.page_lines), (reply.text,))
        self.assertFalse(p.observe(full.page_lines))

    def test_centered_location_then_typing_prose_ignores_duplicate_sidebar(self):
        labels = (
            row("Port", 0.16, 0.04, 0.1),
            row("North Pier", 0.2, 0.04, 0.14),
            row("Evening", 0.24, 0.04, 0.09),
            row("Next", 0.08, 0.88, 0.06),
        )
        heading = row("North Pier (Evening)", 0.2, 0.46, 0.32)
        first = self.page(*labels, heading)
        p = PageProgress()
        self.assertEqual(p.observe(first.page_lines), ())
        self.assertEqual(p.observe(first.page_lines), (heading.text,))
        appearing = self.page(row("The wind was s", 0.62, w=0.27), *labels, heading)
        self.assertEqual(p.observe(appearing.page_lines), ())
        full = self.page(
            row("across the bay.", 0.53, w=0.23),
            *labels,
            row("The wind was sweeping", 0.5),
            heading,
        )
        self.assertEqual(
            p.observe(full.page_lines), ("The wind was sweeping across the bay.",)
        )
        self.assertEqual(p.observe(first.page_lines), ())
        self.assertEqual(p.observe(full.page_lines), ())

    def test_pinned_title_and_clipped_fragment_do_not_end_a_sentence(self):
        title = row("A message", 0.12, w=0.2, h=0.032)
        a = row("This was only the beginning.", 0.21)
        b = row("We crossed the empty field and", 0.24)
        first = self.page(title, a, b, row("nersh", 0.269, x=0.57, w=0.05, h=0.012))
        second = self.page(
            title, row(b.text, 0.18), row("reached the door.", 0.21, w=0.25)
        )
        p = PageProgress()
        p.observe(first.page_lines)
        self.assertEqual(p.observe(first.page_lines), (title.text, a.text))
        self.assertEqual(
            p.observe(second.page_lines),
            ("We crossed the empty field and reached the door.",),
        )
        self.assertEqual(p.observe(first.page_lines), ())
        self.assertEqual(p.observe(second.page_lines), ())
        self.assertFalse(second.as_pending().page_lines)

    def test_speaker_changes_are_announced_but_repeated_quotes_are_read(self):
        rows = []
        for i, speaker in enumerate(("Mira", "Mira", "Kai", "Mira")):
            top = 0.1 + 0.15 * i
            rows.extend([row(speaker, top, w=0.1), row('"Is that you?"', top + 0.036)])
        page = self.page(*rows)
        expected = (
            "Mira",
            '"Is that you?"',
            '"Is that you?"',
            "Kai",
            '"Is that you?"',
            "Mira",
            '"Is that you?"',
        )
        self.assertEqual(page.recognized_result.text, "\n".join(expected))
        p = PageProgress()
        first = self.page(*rows[:4])
        p.observe(first.page_lines)
        self.assertEqual(p.observe(first.page_lines), expected[:3])
        self.assertEqual(p.observe(page.page_lines), expected[3:])
        self.assertEqual(p.observe(first.page_lines), ())

    def test_unrelated_body_under_same_title_cannot_establish_position(self):
        title = row("The log of a very long journey", 0.12)
        a = self.page(title, row("Sailed all morning.", 0.2))
        b = self.page(title, row("A blizzard struck at night.", 0.2))
        p = PageProgress()
        p.observe(a.page_lines)
        self.assertEqual(p.observe(a.page_lines), (title.text, "Sailed all morning."))
        self.assertFalse(p.observe(b.page_lines))
        self.assertFalse(p.observe(b.page_lines))

    def setup_controller(self):
        app = AppController(
            AppSettings(
                read_screen_pages=True,
                discover_text_layouts=True,
                auto_advance_enabled=True,
                capture_mode="window",
                game_window_title="Example",
                live_sequence_mode="audio-auto",
                live_speaker_corpus="missing",
                live_sequence_plan="missing",
            )
        )
        self.app = app
        app.live_reader = LiveDialogReader(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=QueuedExecutor(),
            playback_executor=QueuedExecutor(),
            capture_frame=Mock(),
            recognize_frame=Mock(),
            prepare_chunk=Mock(),
            play_prepared=Mock(),
            report_error=Mock(),
        )
        self.calibration = CaptureCalibration(
            ("window", "Example"), self.dialogue, None, self.region
        )
        self.enterContext(
            patch.object(app.capture, "calibration", return_value=self.calibration)
        )
        self.detector = Mock()
        self.enterContext(patch.object(app.ocr, "_worker", return_value=self.detector))
        self.detector.detect.return_value = ScreenTextDetection(
            (
                row("A sentence in the dialogue area.", 0.75),
                row("A tail still being", 0.78),
            ),
            dialogue_text_present=True,
        )
        self.enterContext(
            patch.object(app.recognition, "resolve_text", side_effect=AssertionError)
        )
        self.enterContext(
            patch.object(
                app.scene.anecdotes, "pending_documents", side_effect=AssertionError
            )
        )
        self.enterContext(
            patch.object(app.scene.anecdotes, "observe", side_effect=AssertionError)
        )

    def test_page_precedes_game_routes_and_cannot_advance(self):
        self.setup_controller()
        app = self.app
        self.assertTrue(app.can_start_live_from_ocr())
        self.assertIsNone(app.navigation.advance.callback())
        self.assertIsNone(app.navigation.cursor)
        self.assertFalse(app.live_speaker_corpus_error)
        self.assertTrue(app.live_session._voice_preflight_allows_start())
        selected = app.scene.live(self.frame, self.calibration, app.scene.begin())
        self.assertEqual(selected.layout_id, "screen-page")
        self.assertTrue(selected.layout.page)
        self.assertIsNone(selected.ocr_purpose(Mock()))
        self.assertIsNone(selected.document)
        self.assertFalse(selected.navigation_allowed)
        self.assertFalse(selected.recognized_result.source_text_confirmed)
        self.assertEqual(
            selected.recognized_result.text, "A sentence in the dialogue area."
        )
        options = self.detector.detect.call_args.kwargs
        self.assertIsNone(options["covered_region"])
        self.assertFalse(options["detect_anecdotes"])
        self.assertTrue(options["detailed"])

    def test_live_page_capture_skips_dialogue_split(self):
        self.setup_controller()

        def capture(_directory, *, canonical_handler, **_kwargs):
            canonical_handler(self.window)
            return self.frame.image, None

        with (
            patch("vntts.dialog_capture.capture_dialog", side_effect=capture),
            patch(
                "vntts.dialog_capture.resolve_ocr_regions", side_effect=AssertionError
            ),
        ):
            selected = self.app.capture.live_frame()
        self.assertIs(selected.canonical_image, self.window)
        self.assertIsNone(selected.ocr_regions)
        self.assertFalse(selected.navigation_allowed)
        self.assertEqual(selected.layout_id, "screen-page")
        self.assertEqual(
            selected.recognized_result.text, "A sentence in the dialogue area."
        )

    def test_page_startup_preserves_story_preferences_but_loads_the_live_model(self):
        saved = AppSettings(
            story_index="saved.jsonl",
            live_sequence_plan="saved.json",
            live_sequence_mode="audio-auto",
            audio_source_policy="prefer-game-audio",
        )
        settings = saved.updated(read_screen_pages=True)
        factory = Mock(supports_deferred_startup=True)
        app = AppController(
            settings.updated(speech_backend="chatterbox-nano"),
            chatterbox_backend_factory=factory,
            model_asset_manager_factory=Mock(),
        )
        app.voice_registry_initializer = Mock(return_value=CharacterVoiceRegistry())
        self.assertTrue(app.speech_startup.initialize())
        self.assertNotIn("defer_startup", factory.call_args.kwargs)
        self.assertFalse(settings.show_sequence_controls)
        self.assertIsNone(settings.reading_story_index)
        self.assertTrue(saved.show_sequence_controls)
        self.assertEqual(settings.updated(read_screen_pages=False), saved)

    def test_stale_capture_cannot_publish_page_after_stop(self):
        self.setup_controller()
        stop = Event()
        self.detector.detect.side_effect = lambda *a, **kw: stop.set()
        with self.assertRaises(OCRPreviewCancelled):
            self.app.scene.live(
                self.frame, self.calibration, self.app.scene.begin(stop)
            )

    def test_no_scene_does_not_fall_back_to_dialogue(self):
        self.setup_controller()
        selected = self.app.scene.live(
            self.frame, replace(self.calibration, scene=None), self.app.scene.begin()
        )
        self.assertEqual(selected.layout_id, "screen-page")
        self.assertFalse(selected.page_lines)
        self.assertFalse(selected.navigation_allowed)
        self.detector.detect.assert_not_called()

    def test_preview_and_one_shot_read_visible_sentences_without_story_or_clicks(self):
        self.setup_controller()
        app = self.app
        reader = app.live_reader
        app.settings = app.settings.updated(read_screen_pages=False)
        with (
            patch.object(app.capture, "calibration", side_effect=AssertionError),
            patch(
                "vntts.dialog_capture.resolve_ocr_regions", side_effect=AssertionError
            ),
        ):
            preview = app.preview_story_area(
                self.window, self.region, self.dialogue, Event(), read_screen_pages=True
            )
        self.assertEqual(preview.text, "A sentence in the dialogue area.")
        self.assertEqual(
            self.detector.detect.call_args.kwargs["allowed_region"], self.region
        )
        self.assertFalse(reader.speech.accepted)
        app.settings = app.settings.updated(read_screen_pages=True)
        executor = Mock()
        diagnostic = Mock()
        schedule = DialogReadScheduler(
            executor,
            lambda stop: SnapshotSource.current(app).prepare(
                "one-shot", stop=stop, diagnostic_handler=diagnostic
            ),
            live_reader=reader,
        )
        self.assertTrue(schedule())
        read, *args = executor.submit.call_args.args

        def capture(_directory, *, canonical_handler, provenance_handler, **_kwargs):
            provenance_handler(Mock(capture_id="snapshot-1", completed_monotonic=2.0))
            canonical_handler(self.window)
            return self.frame.image, None

        with (
            patch("vntts.dialog_capture.capture_dialog", side_effect=capture),
            patch(
                "vntts.dialog_capture.resolve_ocr_regions", side_effect=AssertionError
            ),
            patch(
                "vntts.dialog_capture.recognize_screenshot_result",
                side_effect=AssertionError,
            ),
        ):
            read(*args, **executor.submit.call_args.kwargs)
        (chunk,) = reader.speech.accepted.values()
        self.assertTrue(chunk.one_shot and chunk.screen_page)
        self.assertEqual(chunk.text, preview.text)
        self.assertEqual(chunk.capture_id, "snapshot-1")
        self.assertEqual(chunk.character, "Narrator")
        self.assertIsNone(chunk.line_id)
        self.assertEqual(reader.active_generation, reader.advance.blocked_generation)
