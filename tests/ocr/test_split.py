import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from tests.ocr.native_fixtures import requires_native_tesseract
from vntts.dialog_capture import (
    CapturedDialogFrame,
    dialog_glyphs_visible,
    fingerprint_dialog_frame,
    recognize_live_frame,
)
from vntts.ocr.corrections import OCRCorrectionDictionary
from vntts.ocr.foreground import extract_period_runs
from vntts.ocr.layout import speaker_glyphs_visible
from vntts.ocr.pipeline import recognize_dialog_image_result
from vntts.ocr.regions import (
    DialogRegion,
    OCRRegions,
    combine_ocr_regions,
    default_dialog_region,
    get_ocr_regions,
    load_dialog_region,
    load_ocr_regions,
    save_dialog_region,
)
from vntts.ocr.result import OCRResult
from vntts.ocr.tesseract_config import tesseract_config
from vntts.ocr.worker import PersistentOCR
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class SplitOCRTest(unittest.TestCase):
    def setUp(self):
        self.regions = OCRRegions(
            DialogRegion(0.1, 0.1, 0.3, 0.2),
            DialogRegion(0.1, 0.4, 0.7, 0.4),
        )

    @staticmethod
    def _image_with_name(name="Marcus", fill="white"):
        image = Image.new("RGB", (1000, 300))
        ImageDraw.Draw(image).text((120, 35), name, fill=fill)
        return image

    def test_light_gray_name_background_does_not_gain_a_dark_frame(self):
        fixture = (
            Path(__file__).parents[1]
            / "fixtures/ocr-sparse-dialogue/one-letter-ellipsis.png"
        )
        with Image.open(fixture) as source:
            image = source.convert("RGB")
        for inverted in (False, True):
            with self.subTest(inverted=inverted):
                data = Mock(
                    side_effect=[
                        {"text": ["Isolde"], "conf": [96]},
                        {"text": ["I ..."], "conf": [95]},
                    ]
                )
                recognize_dialog_image_result(
                    ImageOps.invert(image) if inverted else image,
                    recognize_text=Mock(return_value="I ..."),
                    recognize_data=data,
                )
                padded = data.call_args_list[0].args[0]
                interior = padded.crop((10, 10, padded.width - 10, padded.height - 10))
                histogram = interior.histogram()
                self.assertGreater(sum(histogram[128:]), sum(histogram[:128]))
                self.assertGreater(histogram[0], histogram[255])
                self.assertEqual(padded.getpixel((0, 0)), 255)
                self.assertEqual(
                    padded.getpixel((padded.width - 1, padded.height - 1)), 255
                )

    @requires_native_tesseract
    def test_native_ocr_keeps_isolde_on_light_gray_name_background(self):
        fixture = (
            Path(__file__).parents[1]
            / "fixtures/ocr-sparse-dialogue/one-letter-ellipsis.png"
        )
        with Image.open(fixture) as source:
            image = source.convert("RGB")
        worker = PersistentOCR()
        self.addCleanup(worker.close)
        for inverted in (False, True):
            with self.subTest(inverted=inverted):
                result = worker.recognize(ImageOps.invert(image) if inverted else image)
                self.assertEqual(result.character, "Isolde")
                self.assertGreaterEqual(result.speaker_confidence, 60)

    def test_regions_validate_bounds_types_and_nonoverlap(self):
        self.assertEqual(OCRRegions.from_mapping(self.regions.to_json()), self.regions)
        with self.assertRaisesRegex(ValueError, "overlap"):
            OCRRegions(self.regions.speaker, self.regions.speaker)
        for invalid in ({}, {"speaker": False}, {"speaker": {"left": True}}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                OCRRegions.from_mapping(invalid)

    def test_combine_retains_full_capture_for_completion_indicator(self):
        capture = DialogRegion(0, 0.6, 1, 0.4)
        speaker = DialogRegion(0.1, 0.65, 0.2, 0.08)
        dialogue = DialogRegion(0.1, 0.75, 0.7, 0.12)
        actual, regions = combine_ocr_regions(speaker, dialogue, capture)
        self.assertEqual(actual, capture)
        image = Image.new("RGB", (1000, 1000))
        self.assertEqual(regions.speaker.crop(capture.crop(image)).size, (200, 80))
        self.assertEqual(regions.dialogue.crop(capture.crop(image)).size, (700, 120))

    def test_global_configuration_roundtrips_and_legacy_save_clears_layout(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "dialog-region.json"
            save_dialog_region(
                DialogRegion(0, 0.6, 1, 0.4), path, ocr_regions=self.regions
            )
            self.assertEqual(load_ocr_regions(path), self.regions)
            self.assertEqual(load_dialog_region(path), DialogRegion(0, 0.6, 1, 0.4))
            save_dialog_region(DialogRegion(0, 0.5, 1, 0.5), path)
            self.assertIsNone(load_ocr_regions(path))

    def test_layout_resolution_uses_only_the_matching_profile_or_global_capture(self):
        region = DialogRegion(0, 0.6, 1, 0.4)
        override = DialogRegion(0, 0.5, 1, 0.5)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "dialog-region.json"
            with patch.dict("os.environ", {"VNTTS_DIALOG_REGION_FILE": str(path)}):
                self.assertIsNone(get_ocr_regions(region))
                save_dialog_region(region, path, ocr_regions=self.regions)
                self.assertEqual(get_ocr_regions(region), self.regions)
                self.assertIsNone(get_ocr_regions(override))
                self.assertIsNone(get_ocr_regions(region, region))
                self.assertEqual(
                    get_ocr_regions(region, region, self.regions), self.regions
                )
                self.assertIsNone(get_ocr_regions(override, region, self.regions))
                path.write_text('{"ocr_regions": false}', encoding="utf-8")
                self.assertIsNone(get_ocr_regions(region))

    def test_ui_ellipsis_outside_dialogue_cannot_override_split_ocr(self):
        image = Image.new("RGB", (200, 100), "black")
        draw = ImageDraw.Draw(image)
        for left in (8, 14, 20):
            draw.rectangle((left, 60, left + 1, 61), fill="white")
        regions = OCRRegions(
            DialogRegion(0.4, 0.1, 0.3, 0.2),
            DialogRegion(0.4, 0.4, 0.5, 0.4),
        )
        result = OCRResult("Marcus", "Hello there", 95, "sauvola", 1)
        with patch(
            "vntts.dialog_capture.recognize_screenshot_result", return_value=result
        ):
            self.assertEqual(
                recognize_live_frame(CapturedDialogFrame(image, 0, regions)),
                ("Marcus", "Hello there"),
            )

    def test_short_dialogue_never_parses_name_or_needs_nameplate_geometry(self):
        registry = CharacterVoiceRegistry([CharacterVoice("Marcus", "marcus")])
        for text in ("I", "No.", "Hey!", "?", "...", "2"):
            with self.subTest(text=text):
                data = Mock(
                    side_effect=[
                        {"text": ["Mareus"], "conf": [96]},
                        {"text": [text], "conf": [94]},
                    ]
                )
                read = Mock(return_value=text)
                result = recognize_dialog_image_result(
                    self._image_with_name(),
                    registry,
                    recognize_text=read,
                    recognize_data=data,
                    ocr_regions=self.regions,
                )
                self.assertEqual((result.character, result.text), ("Marcus", text))
                self.assertEqual(result.speaker_confidence, 96)
                self.assertEqual(result.dialogue_confidence, 94)
                self.assertIs(result.speaker_image, data.call_args_list[0].args[0])
                self.assertIs(result.processed_image, read.call_args.args[0])
                self.assertEqual(result.speaker_image.size, (620, 140))
                self.assertEqual(result.processed_image.size, (1400, 240))
                self.assertEqual(
                    data.call_args_list[0].kwargs["config"], tesseract_config(7)
                )
                self.assertEqual(read.call_args.kwargs["config"], tesseract_config(6))
                corrected = OCRCorrectionDictionary(
                    {text: "Corrected line."}
                ).correct_result(result)
                self.assertEqual(corrected.text, "Corrected line.")
                self.assertIs(corrected.speaker_image, result.speaker_image)
                self.assertIs(corrected.processed_image, result.processed_image)

    def test_parts_are_read_once_and_uncertain_name_blocks_dialogue(self):
        data = Mock(
            side_effect=[
                {"text": ["Marcus"], "conf": [45]},
                {"text": ["Hey!"], "conf": [96]},
            ]
        )
        read = Mock(return_value="Hey!")
        result = recognize_dialog_image_result(
            self._image_with_name(),
            recognize_text=read,
            recognize_data=data,
            ocr_regions=self.regions,
        )
        self.assertFalse(result.is_confident())
        self.assertEqual(result.confidence, 45)
        self.assertEqual(result.speaker_confidence, 45)
        self.assertEqual(result.dialogue_confidence, 96)
        self.assertIs(result.speaker_image, data.call_args_list[0].args[0])
        self.assertIs(result.processed_image, read.call_args.args[0])
        self.assertEqual((result.profile, result.attempts), ("sauvola", 1))
        self.assertEqual(data.call_count, 2)
        read.assert_called_once()

    def test_dialogue_continuation_keeps_text_and_low_confidence(self):
        for continuation in ("Eurus", "Leave"):
            with self.subTest(continuation=continuation):
                text = f"Eurus ... {continuation} ..."
                image = self._image_with_name("Elma")
                result = recognize_dialog_image_result(
                    image,
                    recognize_text=Mock(return_value=text),
                    recognize_data=Mock(
                        side_effect=[
                            {"text": ["Elma"], "conf": [95]},
                            {
                                "text": ["Eurus", "...", continuation, "..."],
                                "conf": [82, 82, 23, 23],
                            },
                        ]
                    ),
                    ocr_regions=self.regions,
                )
                self.assertEqual((result.character, result.text), ("Elma", text))
                self.assertEqual(result.speaker_confidence, 95)
                self.assertEqual(result.dialogue_confidence, 52.5)
                self.assertEqual(result.confidence, 52.5)
                self.assertFalse(result.is_confident())

                uncertain = Mock()
                snapshots = []
                with patch(
                    "vntts.dialog_capture.recognize_screenshot_result",
                    return_value=result,
                ):
                    self.assertEqual(
                        recognize_live_frame(
                            CapturedDialogFrame(image, 0, self.regions),
                            uncertain_handler=uncertain,
                            diagnostic_handler=snapshots.append,
                        ),
                        (None, ""),
                    )
                uncertain.assert_called_once_with(result, 60)
                self.assertEqual(snapshots[0].text, text)
                self.assertEqual(snapshots[0].dialogue_confidence, 52.5)

    def test_dialogue_still_removes_structural_glyph_suffix(self):
        result = recognize_dialog_image_result(
            self._image_with_name(),
            recognize_text=Mock(return_value="Hey! - ™ \\ |"),
            recognize_data=Mock(
                side_effect=[
                    {"text": ["Marcus"], "conf": [95]},
                    {
                        "text": ["Hey!", "-", "™", "\\", "|"],
                        "conf": [90, 73, 0, 0, 57],
                    },
                ]
            ),
            ocr_regions=self.regions,
        )
        self.assertEqual((result.character, result.text), ("Marcus", "Hey!"))
        self.assertEqual(result.dialogue_confidence, 90)
        self.assertTrue(result.is_confident())

    def test_background_in_empty_nameplate_does_not_block_narration(self):
        image = Image.new("RGB", (1000, 300))
        ImageDraw.Draw(image).polygon(
            ((100, 30), (400, 30), (350, 48), (260, 40), (100, 34)),
            fill="#555555",
        )
        text = "She scans the instructions quickly, then signs her name."
        data = Mock(
            side_effect=[
                {"text": ["To", "a"], "conf": [27, 27]},
                {"text": [text], "conf": [95.3]},
            ]
        )
        result = recognize_dialog_image_result(
            image,
            recognize_text=Mock(return_value=text),
            recognize_data=data,
            ocr_regions=self.regions,
        )
        self.assertEqual((result.character, result.text), ("Narrator", text))
        self.assertIsNone(result.speaker_confidence)
        self.assertEqual(result.confidence, 95.3)
        self.assertTrue(result.is_confident())
        self.assertIs(result.speaker_image, data.call_args_list[0].args[0])
        uncertain = Mock()
        snapshots = []
        with patch(
            "vntts.dialog_capture.recognize_screenshot_result", return_value=result
        ):
            self.assertEqual(
                recognize_live_frame(
                    CapturedDialogFrame(image, 0, self.regions),
                    uncertain_handler=uncertain,
                    diagnostic_handler=snapshots.append,
                ),
                ("Narrator", text),
            )
        uncertain.assert_not_called()
        self.assertEqual(snapshots[0].confidence, 95.3)

    @requires_native_tesseract
    def test_text_over_artwork_keeps_its_pause_and_visible_speaker(self):
        worker = PersistentOCR()
        self.addCleanup(worker.close)
        regions = OCRRegions(
            DialogRegion(0.04, 0, 0.4, 0.29), DialogRegion(0.04, 0.4, 0.96, 0.6)
        )
        text = '"............Listen.'
        for speaker, colors in (
            ("Narrator", None),
            ("Avery", (42, 240)),
            ("X", (250, 42)),
        ):
            image = Image.new("L", (1100, 220), 42)
            draw = ImageDraw.Draw(image)
            # A bright shape and its seams cross the empty name rectangle.
            draw.polygon(((35, 0), (200, 0), (170, 63), (20, 63)), fill=222)
            draw.line(((110, 0), (85, 55), (55, 44)), fill=50, width=12)
            draw.line((43, 76, 1080, 76), fill=100)
            draw.polygon(((350, 80), (400, 80), (700, 219), (300, 219)), fill=63)
            draw.text((900, 100), "art", font_size=44, fill=105)
            draw.text((62, 102), text, font_size=41, fill=250)
            if colors is not None:
                ink, nameplate = colors
                draw.rectangle((43, 0, 410, 62), fill=nameplate)
                draw.text((60, 1), speaker, font_size=43, fill=ink)
            for inverted in (False, True):
                with self.subTest(speaker=speaker, inverted=inverted):
                    source = ImageOps.invert(image) if inverted else image
                    result = worker.recognize(source, ocr_regions=regions)
                    self.assertEqual((result.character, result.text), (speaker, text))
                    self.assertTrue(result.is_confident())

    def test_three_dots_are_separated_only_before_a_close_letter(self):
        dots = np.zeros((22, 56), dtype=bool)
        for x in (10, 16, 22):
            dots[14:17, x : x + 3] = True
        for stem in (None, 4, 28, 43):
            with self.subTest(stem=stem):
                letters = np.zeros_like(dots)
                if stem is not None:
                    letters[3:17, stem : stem + 2] = True
                ink = letters | dots
                runs = extract_period_runs(ink)
                if stem == 28:
                    self.assertEqual([run.count for run in runs], [3])
                    np.testing.assert_array_equal(ink, letters)
                else:
                    self.assertFalse(runs)
                    np.testing.assert_array_equal(ink, letters | dots)

    @requires_native_tesseract
    def test_artwork_does_not_replace_a_visible_pause_or_join_repeated_letters(self):
        worker = PersistentOCR()
        self.addCleanup(worker.close)
        regions = OCRRegions(
            DialogRegion(0.04, 0, 0.4, 0.29), DialogRegion(0.04, 0.4, 0.96, 0.6)
        )
        for text in (
            "...",
            "............",
            "...Try again.",
            "...Try again. Tomorrow will be brighter.",
            "Please...Try again.",
            "Wait... Now!",
            "Wait........ Then look.",
            "Repeated iii letters.",
        ):
            image = Image.new("L", (1100, 220), 42)
            draw = ImageDraw.Draw(image)
            draw.polygon(((350, 80), (400, 80), (700, 219), (300, 219)), fill=63)
            draw.text((900, 100), "art", font_size=44, fill=105)
            draw.text((62, 102), text, font_size=41, fill=250)
            for inverted in (False, True):
                with self.subTest(text=text, inverted=inverted):
                    source = ImageOps.invert(image) if inverted else image
                    result = worker.recognize(source, ocr_regions=regions)
                    self.assertEqual(result.text, text)

    def test_visible_unknown_low_confidence_name_is_not_treated_as_narration(self):
        for name in ("Unlisted NPC", "lowercase", "X", "I", "???", "6", "37"):
            with self.subTest(name=name):
                result = recognize_dialog_image_result(
                    self._image_with_name(name, fill="#555555"),
                    recognize_text=Mock(return_value="Hey!"),
                    recognize_data=Mock(
                        side_effect=[
                            {"text": [name], "conf": [27]},
                            {"text": ["Hey!"], "conf": [95]},
                        ]
                    ),
                    ocr_regions=self.regions,
                )
                self.assertEqual(result.character, name)
                self.assertEqual(result.confidence, 27)
                self.assertFalse(result.is_confident())

    def test_speaker_presence_accepts_both_text_polarities(self):
        for background, fill in (("#101010", "#555555"), ("#eeeeee", "#888888")):
            image = Image.new("RGB", (150, 40), background)
            ImageDraw.Draw(image).text((20, 10), "X", fill=fill)
            self.assertTrue(speaker_glyphs_visible(image))
            self.assertFalse(
                speaker_glyphs_visible(Image.new("RGB", (150, 40), background))
            )

    def test_dim_name_survives_bright_scenery_and_a_tall_capture(self):
        for name in ("X", "I", "Unknown", "Sharpodonties", "???", "6", "37"):
            with self.subTest(name=name):
                image = Image.new("RGB", (300, 300), "black")
                draw = ImageDraw.Draw(image)
                draw.text((20, 50), name, fill="#555555")
                draw.rectangle((0, 0, 299, 7), fill="white")
                self.assertTrue(speaker_glyphs_visible(image))

    def test_presence_retains_small_large_and_bold_name_strokes(self):
        for size in (10, 18, 32, 64):
            for stroke in (0, 1, 3):
                for name in ("I", "X", "???", "Unknown"):
                    for fill in (24, 255):
                        image = Image.new("L", (size * 10, size * 3))
                        ImageDraw.Draw(image).text(
                            (10, 10),
                            name,
                            fill=fill,
                            font_size=size,
                            stroke_width=stroke,
                            stroke_fill=fill,
                        )
                        for inverted in (False, True):
                            with self.subTest(
                                size=size,
                                stroke=stroke,
                                name=name,
                                fill=fill,
                                inverted=inverted,
                            ):
                                self.assertTrue(
                                    speaker_glyphs_visible(
                                        ImageOps.invert(image) if inverted else image
                                    )
                                )

    def test_adjacent_antialiased_question_marks_remain_visible(self):
        tile = [
            [31, 108, 168, 171, 124, 35],
            [80, 175, 64, 45, 161, 104],
            [30, 30, 30, 43, 161, 110],
            [30, 30, 53, 165, 129, 35],
            [30, 30, 108, 145, 30, 30],
            [30, 30, 30, 30, 30, 30],
            [30, 30, 117, 150, 30, 30],
        ]
        image = Image.new("L", (500, 110), 30)
        mark = Image.frombytes(
            "L", (6, 7), bytes(value for row in tile for value in row)
        )
        for x in (20, 26, 32):
            image.paste(mark, (x, 13))
        self.assertTrue(speaker_glyphs_visible(image))
        self.assertTrue(speaker_glyphs_visible(ImageOps.invert(image)))

    def test_blank_name_is_narration_without_stealing_first_dialogue_word(self):
        data = Mock(
            side_effect=[{"text": [], "conf": []}, {"text": ["Hey!"], "conf": [96]}]
        )
        result = recognize_dialog_image_result(
            Image.new("RGB", (1000, 300)),
            recognize_text=Mock(return_value="Hey!"),
            recognize_data=data,
            ocr_regions=self.regions,
        )
        self.assertEqual((result.character, result.text), ("Narrator", "Hey!"))
        self.assertTrue(result.is_confident())

    def test_stability_ignores_ui_outside_configured_ocr_regions(self):
        image = Image.new("RGB", (1000, 300))
        draw = ImageDraw.Draw(image)
        draw.text((120, 35), "Marcus", fill="white")
        draw.text((120, 145), "Hey!", fill="white")
        changed_ui = image.copy()
        ImageDraw.Draw(changed_ui).rectangle((850, 40, 990, 290), fill="white")
        first = CapturedDialogFrame(image, 0, self.regions)
        second = CapturedDialogFrame(changed_ui, 0, self.regions)
        self.assertTrue(dialog_glyphs_visible(first))
        self.assertEqual(
            fingerprint_dialog_frame(first), fingerprint_dialog_frame(second)
        )
        changed_dialogue = image.copy()
        ImageDraw.Draw(changed_dialogue).text((155, 145), "Wait!", fill="white")
        third = CapturedDialogFrame(changed_dialogue, 0, self.regions)
        self.assertNotEqual(
            fingerprint_dialog_frame(first), fingerprint_dialog_frame(third)
        )

    def test_live_capture_uses_frozen_layout_and_reports_both_inputs(self):
        image = Image.new("RGB", (1000, 300))
        result = OCRResult(
            "Marcus",
            "Hey!",
            95,
            "sauvola",
            1,
            processed_image=Image.new("L", (100, 40)),
            speaker_image=Image.new("L", (40, 20)),
            speaker_confidence=95,
            dialogue_confidence=96,
        )
        snapshots = []
        with patch(
            "vntts.dialog_capture.recognize_dialog_image_result", return_value=result
        ) as recognizer:
            recognized = recognize_live_frame(
                CapturedDialogFrame(image, 0, self.regions),
                diagnostic_handler=snapshots.append,
            )
        self.assertEqual(recognized, ("Marcus", "Hey!"))
        self.assertEqual(recognizer.call_args.kwargs["ocr_regions"], self.regions)
        self.assertIs(snapshots[0].speaker_image, result.speaker_image)
        self.assertIs(snapshots[0].processed_image, result.processed_image)
        self.assertEqual(snapshots[0].speaker_confidence, 95)
        self.assertEqual(snapshots[0].dialogue_confidence, 96)

    @requires_native_tesseract
    def test_native_worker_reads_labelled_game_dialogue(self):
        worker = PersistentOCR()
        self.addCleanup(worker.close)
        version = worker.probe("eng", cancelled=None)
        self.assertRegex(version, r"^\d+\.")
        ready_pid = worker.pid
        samples = Path(__file__).resolve().parents[2] / "samples"
        labels = json.loads((samples / "ocr-expected.json").read_text(encoding="utf-8"))
        tight_x_nameplate = OCRRegions(
            DialogRegion(
                737 / 3332 - 0.005, 190 / 600 - 0.02, 49 / 3332 + 0.01, 54 / 600 + 0.04
            ),
            DialogRegion(0.19, 0.45, 0.71, 0.35),
        )
        for filename, regions in (("01.jpeg", None), ("02.png", tight_x_nameplate)):
            with (
                self.subTest(filename=filename),
                Image.open(samples / filename) as frame,
            ):
                result = worker.recognize(
                    default_dialog_region.crop(frame), ocr_regions=regions
                )
                self.assertEqual(result.character, labels[filename]["speaker"])
                self.assertEqual(result.text, labels[filename]["text"])
                self.assertTrue(result.is_confident())
                self.assertEqual(worker.pid, ready_pid)


if __name__ == "__main__":
    unittest.main()
