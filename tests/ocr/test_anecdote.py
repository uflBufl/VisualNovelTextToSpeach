import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import ImageDraw

from tests.ocr.anecdote_fixtures import dialogue, sheet
from vntts.dialog_capture import (
    CapturedDialogFrame,
    dialog_completion_cue_visible,
    fingerprint_dialog_frame,
    recognize_live_frame,
)
from vntts.games.captions import select_caption
from vntts.games.reverse1999.anecdote_ocr import anecdote_paragraph
from vntts.live_replay import _load_frame, _recognize_replay_frame
from vntts.ocr.detection import ScreenTextDetector
from vntts.ocr.regions import DialogRegion
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.matching.matcher import DialogueMatcher


class AnecdoteTest(unittest.TestCase):
    whole = DialogRegion(0, 0, 1, 1)
    lower = DialogRegion(0, 0.68, 1, 0.32)

    def setUp(self):
        self.detector = ScreenTextDetector()
        self.detector._detector = Mock(side_effect=AssertionError("ordinary detector"))
        self.detector._crop_line = Mock()
        self.detector._recognizer = Mock()

    def detect(self, image, *texts, area=None):
        self.detector._recognizer.return_value = SimpleNamespace(
            txts=texts, scores=[0.99] * len(texts)
        )
        return self.detector.detect(
            image,
            allowed_region=area or self.whole,
            dialogue_region=self.lower,
            covered_region=self.lower,
        )

    def frame(self, image):
        return CapturedDialogFrame(
            self.lower.crop(image), 0, canonical_image=image, capture_region=self.lower
        )

    def test_disabled_or_unscoped_detection_leaves_the_sheet_to_ordinary_ocr(self):
        image = dialogue("#d78b64")
        self.assertIsNotNone(anecdote_paragraph(image, self.whole))
        for area, enabled in ((self.whole, False), (None, True)):
            with self.subTest(area=area, enabled=enabled):
                self.detector._detector = Mock(return_value=SimpleNamespace(boxes=[]))
                result = self.detector.detect(
                    image, allowed_region=area, detect_anecdotes=enabled
                )
                self.detector._detector.assert_called_once()
                self.detector._recognizer.assert_not_called()
                self.assertIsNone(result.anecdote)
                self.assertEqual(result.lines, ())

    def test_an_entry_never_relabels_body_text_when_any_ocr_row_is_blank(self):
        image = dialogue("#d78b64")
        for missing in range(3):
            with self.subTest(missing=missing):
                rows = ["Ada", "A new line that wraps", "onto the next row."]
                rows[missing] = " "
                detected = self.detect(image, *rows)
                self.assertEqual(detected.anecdote, "dialogue")
                self.assertFalse(detected.lines)
                selected = select_caption(self.frame(image), detected, 60)
                self.assertEqual(selected.layout_kind, "pending")
                self.assertFalse(selected.navigation_allowed)
                self.assertIsNone(selected.recognized_result)

    def test_scrolled_dialogue_keeps_speaker_and_wraps_across_lower_region(self):
        for color in ("#d78b64", "#a3a09b"):
            for size in ((1000, 750), (2000, 1500)):
                with self.subTest(color=color, size=size):
                    image = dialogue(color).resize(size)
                    detected = self.detect(
                        image, "Ada", "A new line that wraps", "onto the next row."
                    )
                    selected = select_caption(self.frame(image), detected, 60)
                    self.assertEqual(selected.layout_kind, "anecdote")
                    self.assertTrue(selected.navigation_allowed)
                    self.assertEqual(
                        recognize_live_frame(selected),
                        ("Ada", "A new line that wraps onto the next row."),
                    )
                    self.assertIsNotNone(selected.recognized_result.speaker_image)
                    self.assertLess(selected.image.height, image.height * 0.1)
                    self.assertTrue(all(line.box.top > 0.66 for line in detected.lines))

    def test_wrapped_ellipsis_and_high_quote_share_one_ocr_crop(self):
        image = dialogue("#a3a09b")
        draw = ImageDraw.Draw(image)
        draw.rectangle((352, 553, 530, 573), fill="#ebe9e6")
        draw.rectangle((367, 556, 370, 558), fill="black")
        for x in (352, 357, 362):
            draw.rectangle((x, 565, x + 1, 566), fill="black")
        for scale in (1, 2):
            scaled = image.resize((1000 * scale, 750 * scale))
            detected = self.detect(scaled, "Ada", '"The letter', '..."')
            row = detected.lines[-1].box
            self.assertLessEqual(row.top * scaled.height, 556 * scale)
            self.assertGreaterEqual((row.top + row.height) * scaled.height, 567 * scale)
            selected = select_caption(self.frame(scaled), detected, 60)
            self.assertEqual(
                recognize_live_frame(selected), ("Ada", '"The letter ..."')
            )
            self.assertTrue(selected.navigation_allowed)

    def test_navigation_targets_the_last_body_row_even_with_no_indicator(self):
        image = dialogue("#d78b64")
        ImageDraw.Draw(image).rectangle((910, 582, 926, 597), fill="#ebe9e6")
        for size in ((1000, 750), (2000, 1500)):
            scaled = image.resize(size)
            detected = self.detect(
                scaled, "Ada", "This line", "wraps.", area=DialogRegion(0, 0, 0.9, 1)
            )
            selected = select_caption(self.frame(scaled), detected, 60)
            self.assertTrue(dialog_completion_cue_visible(selected))
            x, y = selected.continue_point
            row = detected.lines[-1].box
            self.assertAlmostEqual(x, row.left + row.width / 2)
            self.assertAlmostEqual(y, row.top + row.height / 2)
            self.assertLess(x, 0.9)

    def test_light_left_page_with_date_plaque_over_gutter(self):
        image = dialogue("#d78b64")
        draw = ImageDraw.Draw(image)
        draw.rectangle((20, 165, 303, 610), fill=(212, 207, 190))
        draw.rectangle((90, 320, 321, 443), fill=(185, 152, 119))
        detected = self.detect(
            image, "Ada", "A new line that wraps", "onto the next row."
        )
        selected = select_caption(self.frame(image), detected, 60)
        self.assertEqual(selected.layout_kind, "anecdote")
        self.assertTrue(selected.navigation_allowed)
        self.assertEqual(
            recognize_live_frame(selected),
            ("Ada", "A new line that wraps onto the next row."),
        )

    def test_speck_below_illustration_does_not_hide_the_next_entry(self):
        image = sheet()
        draw = ImageDraw.Draw(image)
        draw.rectangle((521, 369, 730, 526), fill="#555555")
        draw.line((560, 530, 561, 530), fill="black")
        draw.text((352, 546), "April 7.", fill="black", font_size=15)
        detected = self.detect(image, "April 7.")
        selected = select_caption(self.frame(image), detected, 60)
        self.assertEqual(recognize_live_frame(selected), ("Narrator", "April 7."))
        self.assertTrue(selected.navigation_allowed)
        self.assertGreater(selected.continue_point[1] * image.height, 546)

    def test_narration_uses_its_own_text_for_navigation(self):
        image = sheet()
        ImageDraw.Draw(image).text(
            (352, 240), "A short reply.", fill="black", font_size=15
        )
        detected = self.detect(image, "A short reply.")
        selected = select_caption(self.frame(image), detected, 60)
        self.assertTrue(selected.navigation_allowed)
        x, y = selected.continue_point
        self.assertTrue(0.35 < x < 0.5 and 0.31 < y < 0.35)

    def test_replay_preserves_the_observation_without_authorizing_input(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sheet.png"
            sheet().save(path)
            spec = {
                "path": path.name,
                "sha256": sha256(path.read_bytes()).hexdigest(),
                "layout_kind": "anecdote",
                "observed_character": "Ada",
                "observed_text": "At the station.",
            }
            frame, *_ = _load_frame(path.parent, spec, None)
        self.assertEqual(frame.layout_kind, "anecdote")
        self.assertFalse(frame.navigation_allowed)
        self.assertEqual(_recognize_replay_frame(frame), ("Ada", "At the station."))

    def test_detached_descender_is_part_of_the_last_line(self):
        image = sheet().resize((1280, 960))
        draw = ImageDraw.Draw(image)
        for x in range(451, 745, 12):
            draw.rectangle((x, 638, x + 5, 652), fill="black")
        draw.rectangle((583, 655, 585, 655), fill="black")
        entry = anecdote_paragraph(image, self.whole)
        self.assertEqual(len(entry.lines), 1)
        self.assertGreater(
            (entry.lines[0].top + entry.lines[0].height) * image.height, 655
        )

    def test_latest_narration_is_separate_from_previous_narration_and_header(self):
        image = sheet()
        draw = ImageDraw.Draw(image)
        draw.rectangle((355, 190, 918, 210), fill="black")
        draw.text((460, 192), "At the station", fill="white", font_size=15)
        for y, text in (
            (190, "At the station"),
            (246, "Old line."),
            (274, "New line."),
        ):
            if y != 190:
                draw.text((352, y), text, fill="black", font_size=15)
            detected = self.detect(image, text)
            self.assertAlmostEqual(detected.lines[0].box.top * image.height, y, delta=5)
            selected = select_caption(self.frame(image), detected, 60)
            self.assertEqual(recognize_live_frame(selected), ("Narrator", text))

    def test_empty_illustrated_or_clipped_sheet_never_reads_old_text(self):
        image = sheet()
        draw = ImageDraw.Draw(image)
        for area in (self.whole, DialogRegion(0, 0, 0.48, 1), self.lower):
            if area != self.whole:
                image = dialogue("#d78b64")
            else:
                draw.text((352, 212), "Old line.", fill="black", font_size=15)
                draw.ellipse((450, 262, 810, 470), fill="black")
            detected = self.detect(image, area=area)
            selected = select_caption(self.frame(image), detected, 60)
            self.assertEqual(selected.layout_kind, "pending")
            self.assertFalse(selected.navigation_allowed)
            self.assertIsNone(selected.continue_point)
        self.detector._recognizer.assert_not_called()

    def test_filmstrip_perforations_survive_dark_photos_and_reflections(self):
        image = sheet()
        image.paste("#34302c", (30, 180, 318, 600))
        image.paste("#e9e5e2", (318, 180, 330, 600))
        draw = ImageDraw.Draw(image)
        draw.rectangle((355, 190, 918, 210), fill="black")
        draw.text((460, 192), "At the station", fill="white", font_size=15)
        self.assertIsNone(anecdote_paragraph(image, self.whole))
        for shade in ("#34302c", "#87817c"):
            image.paste(shade, (30, 180, 318, 600))
            for y in range(215, 566, 27):
                draw.rectangle((40, y, 52, y + 8), fill="#c6c1bc")
            for size in ((1000, 750), (2102, 1576)):
                detected = self.detect(image.resize(size), "At the station")
                self.assertEqual(detected.anecdote, "narration")
                self.assertEqual(len(detected.lines), 1)

    def test_location_ocr_excludes_empty_strip_without_loosening_calibration(self):
        image = sheet()
        draw = ImageDraw.Draw(image)
        draw.rectangle((355, 190, 918, 210), fill="black")
        draw.text((550, 192), "A mountain path", fill="white", font_size=15)
        for size in ((1000, 750), (2102, 1576)):
            scaled = image.resize(size)
            (row,) = anecdote_paragraph(scaled, self.whole).lines
            self.assertGreater(row.left, 0.5)
            self.assertLess(row.left, 0.55)
            self.assertGreater(row.left + row.width, 0.66)
            self.assertLess(row.left + row.width, 0.72)
            self.assertFalse(anecdote_paragraph(scaled, row).lines)

    def test_moving_highlight_on_date_card_keeps_the_same_entry(self):
        image = dialogue("#d78b64")
        image.paste("#303030", (352, 217, 922, 240))
        ImageDraw.Draw(image).text(
            (485, 219), "Old location", fill="white", font_size=16
        )
        # A dark brown book surrounds the bright card in later chapters.
        image.paste("#77573a", (30, 200, 300, 560))
        image.paste("#ede3d9", (80, 326, 270, 450))
        entry = anecdote_paragraph(image, self.whole)
        self.assertIsNotNone(entry)
        for top in (290, 330, 380):
            lit = image.copy()
            lit.paste("#dcf0ff", (95, top, 270, top + 42))
            self.assertEqual(anecdote_paragraph(lit, self.whole), entry)
            detected = self.detect(lit, "Ada", "A new line", "that wraps.")
            selected = select_caption(self.frame(lit), detected, 60)
            self.assertEqual(selected.layout_kind, "anecdote")
            self.assertEqual(
                recognize_live_frame(selected), ("Ada", "A new line that wraps.")
            )

    def test_latest_result_strip_is_isolated_but_requires_script_approval(self):
        image = sheet()
        draw = ImageDraw.Draw(image)
        draw.text((352, 420), "Earlier text.", fill="black", font_size=15)
        draw.rectangle((352, 500, 924, 519), fill="#cfbfac")
        label = "Choice Completed: New Seeds"
        draw.text((638, 510), label, anchor="mm", fill="#413526", font_size=15)
        for scale in (1, 2):
            scaled = image.resize((1000 * scale, 750 * scale))
            detection = self.detect(scaled, label)
            self.assertEqual(detection.anecdote, "confirmation")
            self.assertEqual(len(detection.lines), 1)
            self.assertGreater(detection.lines[0].box.left, 0.48)
            frame = select_caption(self.frame(scaled), detection, 60)
            self.assertEqual(frame.layout_kind, "pending")
            self.assertFalse(frame.navigation_allowed)
            clipped = self.detect(scaled, area=DialogRegion(0, 0, 0.65, 1))
            self.assertFalse(clipped.lines)
        draw.text((352, 553), "Next entry.", fill="black", font_size=15)
        self.assertEqual(self.detect(image, "Next entry.").anecdote, "narration")

    def test_end_overlay_keeps_old_text_out_of_ordinary_caption_detection(self):
        image = dialogue("#d78b64")
        image.paste("#cc6a45", (810, 568, 999, 624))
        detected = self.detect(image, "Ada", "The last train", "has left.")
        self.assertTrue(detected.anecdote_covered)
        selected = select_caption(self.frame(image), detected, 60)
        self.assertEqual(selected.layout_kind, "pending")
        self.assertFalse(selected.navigation_allowed)
        source = DialogueMatcher(
            (
                ChapterDialogue(
                    "id", "chapter", 1, "Ada", "The last train has left.", "digest"
                ),
            )
        )
        selected = select_caption(
            self.frame(image),
            detected,
            60,
            prepare_matcher=lambda: source.resolve_observation_among,
        )
        self.assertEqual(selected.layout_kind, "anecdote")
        self.assertEqual(
            recognize_live_frame(selected), ("Ada", "The last train has left.")
        )
        self.assertIsNone(selected.continue_point)
        self.assertFalse(selected.navigation_allowed)

    def test_isolated_dark_dots_require_a_script_even_when_geometry_is_clear(self):
        image = sheet()
        draw = ImageDraw.Draw(image)
        draw.text((352, 410), "Previous entry.", fill="black", font_size=15)
        for x in (352, 357, 362):
            draw.rectangle((x, 507, x + 1, 508), fill="black")
        for scale in (1, 2):
            scaled = image.resize((1000 * scale, 750 * scale))
            detected = self.detect(scaled)
            self.assertEqual(detected.anecdote, "ellipsis")
            selected = select_caption(self.frame(scaled), detected, 60)
            self.assertEqual(selected.layout_kind, "pending")
            self.assertFalse(selected.navigation_allowed)
        self.detector._recognizer.assert_not_called()
        draw.rectangle((367, 507, 368, 508), fill="black")
        self.assertEqual(self.detect(image, "....").anecdote, "narration")

    def test_scrolled_pause_retains_only_adjacent_isolated_dot_rows(self):
        image = sheet()
        draw = ImageDraw.Draw(image)
        for y in (425, 480, 507):
            for x in (352, 357, 362):
                draw.rectangle((x, y, x + 1, y + 1), fill="black")
        for scale in (1, 2):
            scaled = image.resize((1000 * scale, 750 * scale))
            detected = self.detect(scaled)
            self.assertEqual(detected.anecdote, "ellipsis")
            first, last = detected.lines
            self.assertLess(first.box.top, last.box.top)
            frame = self.frame(scaled)
            self.assertFalse(select_caption(frame, detected, 60).navigation_allowed)
            selected = select_caption(
                frame, detected, 60, silent_reply=lambda _: "second"
            )
            self.assertEqual(
                selected.continue_point[1], last.box.top + last.box.height / 2
            )
            area = DialogRegion(0, 0.65, 1, 0.35)
            self.assertEqual(self.detect(scaled, area=area).lines, (last,))
        draw.rectangle((425, 480, 440, 481), fill="black")
        self.assertEqual(len(self.detect(image).lines), 1)

    def test_ordinary_bright_scene_does_not_override_lower_dialogue(self):
        image = dialogue("#d78b64")
        image.paste("white", (0, 180, 325, 600))
        self.assertIsNone(anecdote_paragraph(image, self.whole))

    def test_missing_ocr_row_or_unfinished_source_does_not_fall_back_to_dialogue(self):
        image = dialogue("#a3a09b")
        source = DialogueMatcher(
            (
                ChapterDialogue(
                    "id", "chapter", 1, "Ada", "The last train has left.", "digest"
                ),
            )
        )
        for first, last in (
            ("The last", ""),
            ("The last", "train"),
            ("Other", "text."),
        ):
            detection = self.detect(image, "Ada", first, last)
            selected = select_caption(
                self.frame(image),
                detection,
                60,
                prepare_matcher=lambda: source.resolve_observation_among,
            )
            self.assertEqual(selected.layout_kind, "pending")
            self.assertIsNone(selected.recognized_result)
            self.assertFalse(selected.navigation_allowed)
            self.assertIsNone(selected.continue_point)

    def test_speaker_confidence_and_identity_are_part_of_the_observation(self):
        image = dialogue("#a3a09b")
        detected = self.detect(image, "Ada", "Same", "words.")
        speaker, *body = detected.lines

        def select(**changes):
            return select_caption(
                self.frame(image),
                replace(detected, lines=(replace(speaker, **changes), *body)),
                60,
            )

        self.assertEqual(select(confidence=20).layout_kind, "pending")
        self.assertNotEqual(
            fingerprint_dialog_frame(select()),
            fingerprint_dialog_frame(select(text="Bea")),
        )
