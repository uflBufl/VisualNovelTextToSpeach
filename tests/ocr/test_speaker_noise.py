import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image, ImageDraw, ImageOps

from vntts.ocr.backend import RapidOCRBackend
from vntts.ocr.foreground import InkThreshold
from vntts.ocr.layout import visible_speaker_span
from vntts.ocr.parsing import is_speaker_ocr_noise
from vntts.ocr.pipeline import recognize_dialog_image_result
from vntts.ocr.regions import DialogRegion, OCRRegions


class SpeakerOCRNoiseTest(unittest.TestCase):
    def test_detached_scenery_word_spanning_the_name_line_is_trimmed(self):
        image = Image.new("L", (278, 64), 24)
        draw = ImageDraw.Draw(image)
        draw.text((8, 12), "Ada Linn", fill=248, font_size=32)
        draw.line(((190, 16), (222, 43), (238, 20), (262, 44)), fill=143, width=5)
        draw.ellipse((227, 10, 261, 40), outline=160, width=3)
        boxes = [(8, 19, 65, 44), (73, 21, 134, 44), (185, 3, 277, 64)]
        for inverted, source in ((False, image), (True, ImageOps.invert(image))):
            for expected_ink in (None, InkThreshold(not inverted, 131)):
                with self.subTest(inverted=inverted, expected_ink=expected_ink):
                    self.assertEqual(
                        visible_speaker_span(source, boxes, expected_ink), slice(0, 2)
                    )

    def test_name_words_can_be_far_apart_and_drawn_over_different_backgrounds(self):
        for first_x in (8, 96):
            with self.subTest(first_x=first_x):
                image = Image.new("L", (278, 64), 24)
                draw = ImageDraw.Draw(image)
                draw.rectangle((169, 0, 277, 63), fill=132)
                draw.text((first_x, 12), "Ada", fill=248, font_size=32)
                draw.text((182, 12), "Linn", fill=175, font_size=32)
                boxes = [(first_x, 19, first_x + 57, 44), (182, 21, 243, 44)]
                self.assertEqual(
                    visible_speaker_span(image, boxes, InkThreshold(True, 131)),
                    slice(0, 2),
                )

    def test_plausible_names_and_unknown_aliases_keep_their_confidence_guard(self):
        for name in (
            "X",
            "I",
            "6",
            "37",
            "222",
            "???",
            "22",
            "22?",
            "2???",
            "Unlisted NPC",
            "lowercase",
            "Mrs. Owen",
            "An-an Lee",
            "D’Arcy",
            "Li Po",
            "李白",
            "A B",
            "Jose\u0301",
            "",
        ):
            with self.subTest(name=name):
                self.assertFalse(is_speaker_ocr_noise(name, 27))

    def test_nonempty_noise_needs_lexical_evidence_and_name_confidence(self):
        for name in ("f ; > | |", "al . :", "= SC”", "— ~- es . | ."):
            with self.subTest(name=name):
                self.assertTrue(is_speaker_ocr_noise(name, 59.99))
                self.assertFalse(is_speaker_ocr_noise(name, 60))
                self.assertFalse(is_speaker_ocr_noise(name, 45, 40))
                self.assertTrue(is_speaker_ocr_noise(name, 35, 40))
        self.assertTrue(is_speaker_ocr_noise("\\", 93))

    @staticmethod
    def recognize(backend, name, confidence, dialogue_confidence):
        image = Image.new("RGB", (400, 200), "black")
        ImageDraw.Draw(image).text((45, 25), "X", fill="white")
        regions = OCRRegions(
            DialogRegion(0.1, 0.1, 0.3, 0.2), DialogRegion(0.1, 0.4, 0.7, 0.4)
        )
        if backend == "tesseract":
            return recognize_dialog_image_result(
                image,
                ocr_regions=regions,
                recognize_text=Mock(return_value="Hey!"),
                recognize_data=Mock(
                    side_effect=[
                        {"text": [name], "conf": [confidence]},
                        {"text": ["Hey!"], "conf": [dialogue_confidence]},
                    ]
                ),
            )
        output = iter(
            SimpleNamespace(
                boxes=[[[0, 0], [20, 0], [20, 20], [0, 20]]],
                txts=[text],
                scores=[score / 100],
            )
            for text, score in ((name, confidence), ("Hey!", dialogue_confidence))
        )
        return RapidOCRBackend(lambda *_a, **_kw: next(output)).recognize(
            image, ocr_regions=regions
        )

    def test_both_backends_recover_narration_and_retain_raw_noise_diagnostics(self):
        for backend in ("tesseract", "rapidocr"):
            for name, confidence in (("al . :", 36), ("\\", 93)):
                for dialogue_confidence in (95, 25):
                    with self.subTest(
                        backend=backend, name=name, dialogue=dialogue_confidence
                    ):
                        result = self.recognize(
                            backend, name, confidence, dialogue_confidence
                        )
                        self.assertEqual(
                            (result.character, result.text), ("Narrator", "Hey!")
                        )
                        self.assertEqual(result.confidence, dialogue_confidence)
                        self.assertEqual(
                            result.is_confident(), dialogue_confidence >= 60
                        )
                        self.assertAlmostEqual(result.speaker_confidence, confidence)
                        self.assertEqual(
                            result.dialogue_confidence, dialogue_confidence
                        )
                        self.assertIn(name, result.speaker_note)
                        self.assertIsNotNone(result.speaker_image)

    def test_plausible_uncertain_names_remain_uncertain_in_both_backends(self):
        for backend in ("tesseract", "rapidocr"):
            for name in ("X", "37", "???", "Unlisted NPC", "Mrs. Owen"):
                with self.subTest(backend=backend, name=name):
                    result = self.recognize(backend, name, 27, 95)
                    self.assertEqual(result.character, name)
                    self.assertEqual(result.confidence, 27)
                    self.assertFalse(result.is_confident())
                    self.assertEqual(result.speaker_note, "")

    def test_empty_name_uses_narrator_and_dialogue_confidence_in_both_backends(self):
        for backend in ("tesseract", "rapidocr"):
            for dialogue_confidence in (25, 95):
                with self.subTest(backend=backend, dialogue=dialogue_confidence):
                    result = self.recognize(backend, "", 0, dialogue_confidence)
                    self.assertEqual(
                        (result.character, result.text), ("Narrator", "Hey!")
                    )
                    self.assertEqual(result.confidence, dialogue_confidence)
                    self.assertIsNone(result.speaker_confidence)
                    self.assertEqual(result.is_confident(), dialogue_confidence >= 60)
                    self.assertEqual(result.speaker_note, "")
