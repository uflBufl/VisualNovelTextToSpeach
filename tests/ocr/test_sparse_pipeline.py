import unittest
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from vntts.ocr.pipeline import (
    _recognize_preprocessed_dialog,
    recognize_dialog_image_result,
)
from vntts.ocr.regions import DialogRegion, OCRRegions
from vntts.ocr.result import OCRLine
from vntts.ocr.timeout import OCRPreviewCancelled


class SparseOCRPipelineTest(unittest.TestCase):
    def image(self):
        image = Image.new("L", (400, 100), "white")
        ImageDraw.Draw(image).rectangle((70, 60, 74, 85), fill="black")
        return image

    def recognize(
        self,
        sparse,
        *,
        text="",
        confidence=95,
        minimum_confidence=60,
        language="eng",
        cancelled=None,
        diagnose_missing_sparse_model=False,
    ):
        return recognize_dialog_image_result(
            self.image(),
            recognize_text=Mock(return_value=text),
            recognize_data=Mock(
                side_effect=[
                    {"text": [], "conf": []},
                    {"text": [text], "conf": [confidence]},
                ]
            ),
            minimum_confidence=minimum_confidence,
            recognize_sparse=sparse,
            ocr_regions=OCRRegions(
                DialogRegion(0, 0, 1, 0.3),
                DialogRegion(0, 0.4, 1, 0.6),
            ),
            language=language,
            cancelled=cancelled,
            diagnose_missing_sparse_model=diagnose_missing_sparse_model,
        )

    def test_missing_model_diagnostic_uses_real_sparse_crops_without_inference(self):
        fixtures = Path(__file__).parents[1] / "fixtures" / "ocr-sparse-dialogue"
        for path in sorted(fixtures.glob("*.png")):
            with self.subTest(fixture=path.name), Image.open(path) as image:
                result = recognize_dialog_image_result(
                    image,
                    recognize_text=Mock(return_value=""),
                    recognize_data=Mock(return_value={"text": [], "conf": []}),
                    diagnose_missing_sparse_model=True,
                )
                self.assertTrue(result.sparse_model_needed)
                self.assertEqual(result.text, "")
                self.assertEqual(result.profile, "sauvola")
                self.assertEqual(result.attempts, 1)
                self.assertFalse(result.is_readable())
                self.assertFalse(result.source_text_confirmed)

    def test_missing_model_diagnostic_is_opt_in_and_skips_recognized_or_other_languages(
        self,
    ):
        with patch("vntts.ocr.sparse.isolate_sparse_line") as isolate:
            self.assertFalse(self.recognize(None).sparse_model_needed)
            for text, language in (("Hello", "eng"), ("", "rus"), ("", "eng+rus")):
                with self.subTest(text=text, language=language):
                    result = self.recognize(
                        None,
                        text=text,
                        language=language,
                        diagnose_missing_sparse_model=True,
                    )
                    self.assertFalse(result.sparse_model_needed)
            isolate.assert_not_called()

    def test_blank_frame_does_not_request_missing_sparse_model(self):
        with patch.object(
            self, "image", return_value=Image.new("L", (400, 100), "white")
        ):
            result = self.recognize(None, diagnose_missing_sparse_model=True)
        self.assertFalse(result.sparse_model_needed)

    def test_existing_model_recovery_ignores_missing_model_diagnostic(self):
        sparse = Mock(return_value=("I ...", 98))
        result = self.recognize(sparse, diagnose_missing_sparse_model=True)
        self.assertEqual(result.text, "I ...")
        self.assertEqual(result.profile, "ppocrv5-sparse")
        self.assertFalse(result.sparse_model_needed)
        sparse.assert_called_once()

    def test_real_sparse_frames_reach_shared_recovery_with_measured_confidence(self):
        fixtures = Path(__file__).parents[1] / "fixtures" / "ocr-sparse-dialogue"
        for name, text in (
            ("dash-exclamation", "—!"),
            ("ellipsis-exclamation", "...!"),
            ("one-letter-ellipsis", "I ..."),
        ):
            with (
                self.subTest(name=name),
                Image.open(fixtures / (name + ".png")) as image,
            ):
                sparse = Mock(return_value=(text, 73.5))
                result = recognize_dialog_image_result(
                    image,
                    recognize_text=Mock(return_value=""),
                    recognize_data=Mock(return_value={"text": [], "conf": []}),
                    recognize_sparse=sparse,
                )
                self.assertEqual(result.text, text)
                self.assertEqual(result.dialogue_confidence, 73.5)
                self.assertTrue(result.is_readable())
                self.assertFalse(result.source_text_confirmed)
                self.assertEqual(result.profile, "ppocrv5-sparse")
                self.assertEqual(result.attempts, 2)
                sparse.assert_called_once()
                crop, remaining = sparse.call_args.args
                self.assertLess(crop.width, image.width / 4)
                self.assertEqual(crop.mode, "RGB")
                remaining()

    def test_successful_text_and_other_languages_do_not_invoke_english_rescue(self):
        for text, language in (("Hello world", "eng"), ("", "rus"), ("", "eng+rus")):
            with self.subTest(text=text, language=language):
                sparse = Mock(return_value=("wrong replacement", 99))
                result = self.recognize(sparse, text=text, language=language)
                self.assertEqual(result.text, text)
                sparse.assert_not_called()

    def test_weak_compact_line_uses_readable_sparse_result(self):
        result = self.recognize(
            Mock(return_value=("zzzZZZZ ...", 88.128)),
            text="ZZZLLLZ ...",
            confidence=57.125,
        )
        self.assertEqual(result.text, "zzzZZZZ ...")
        self.assertEqual(result.dialogue_confidence, 88.128)
        self.assertEqual(result.profile, "ppocrv5-sparse")
        self.assertFalse(result.source_text_confirmed)

    def test_rescue_keeps_weak_text_when_second_read_is_not_usable(self):
        for alternate in (("", 99), ("...", 99), ("Other", 23), ("Other", 72)):
            with self.subTest(alternate=alternate):
                result = self.recognize(
                    Mock(return_value=alternate),
                    text="Hmm...",
                    confidence=64,
                    minimum_confidence=75,
                )
                self.assertEqual(
                    (result.text, result.dialogue_confidence), ("Hmm...", 64)
                )
                self.assertEqual(result.attempts, 2)

    def test_rescue_skips_readable_words_and_weak_sentences_or_symbols(self):
        for text, confidence in (("Hmm", 55), ("Hello there", 12), ("...", 12)):
            with self.subTest(text=text):
                sparse = Mock()
                result = self.recognize(
                    sparse, text=text, confidence=confidence, minimum_confidence=55
                )
                self.assertEqual(result.text, text)
                sparse.assert_not_called()

    def test_derived_dialogue_recovers_weak_word_without_losing_speaker(self):
        with patch(
            "vntts.ocr.pipeline.recognize_speaker_from_data",
            return_value=("Marcus", OCRLine("Marcus", 10, 5, 100, 25)),
        ):
            result = _recognize_preprocessed_dialog(
                self.image(),
                None,
                Mock(),
                Mock(),
                "eng",
                Mock(return_value=("Hmrn", {"text": ["Hmrn"], "conf": [65]})),
                lambda: None,
                Mock(return_value=("Hmm", 89)),
                minimum_confidence=75,
            )
        self.assertEqual((result.character, result.text), ("Marcus", "Hmm"))
        self.assertEqual(result.dialogue_confidence, 89)

    def test_empty_and_uncertain_rescue_never_gain_source_authority(self):
        for text in ("", "?"):
            with self.subTest(text=text):
                result = self.recognize(Mock(return_value=(text, 42)))
                self.assertEqual(result.text, text)
                self.assertEqual(result.confidence, 42)
                self.assertFalse(result.is_readable())
                self.assertFalse(result.source_text_confirmed)
                self.assertEqual(result.attempts, 2)

    def test_cancellation_is_checked_after_sparse_inference(self):
        cancelled = Event()

        def recover(*_args):
            cancelled.set()
            return "I ...", 98

        with self.assertRaises(OCRPreviewCancelled):
            self.recognize(recover, cancelled=cancelled.is_set)

    def test_derived_dialogue_preserves_successful_whole_frame_ocr_before_rescue(self):
        sparse = Mock(return_value=("?", 42))
        with patch(
            "vntts.ocr.pipeline.recognize_speaker_from_data",
            return_value=(
                "Marcus",
                OCRLine("Marcus", 10, 5, 100, 25),
            ),
        ):
            result = _recognize_preprocessed_dialog(
                self.image(),
                None,
                Mock(),
                Mock(),
                "eng",
                Mock(
                    side_effect=[
                        ("Marcus\nHello there.", {"text": ["Hello"], "conf": [95]}),
                        ("", {"text": [], "conf": []}),
                    ]
                ),
                lambda: None,
                sparse,
            )
        self.assertEqual(result.text, "Hello there.")
        self.assertEqual(result.confidence, 95)
        sparse.assert_not_called()

    def test_derived_dialogue_uses_same_recovery_after_all_primary_results_are_empty(
        self,
    ):
        for text, confidence in (("I ...", 91), ("", 0)):
            with (
                self.subTest(text=text),
                patch(
                    "vntts.ocr.pipeline.recognize_speaker_from_data",
                    return_value=("Marcus", OCRLine("Marcus", 10, 5, 100, 25)),
                ),
            ):
                sparse = Mock(return_value=(text, confidence))
                result = _recognize_preprocessed_dialog(
                    self.image(),
                    None,
                    Mock(),
                    Mock(),
                    "eng",
                    Mock(return_value=("", {"text": [], "conf": []})),
                    lambda: None,
                    sparse,
                )
                self.assertEqual((result.character, result.text), ("Marcus", text))
                self.assertEqual(result.dialogue_confidence, confidence)
                self.assertEqual(result.attempts, 2)
                sparse.assert_called_once()

    def test_derived_dialogue_retains_missing_model_diagnostic(self):
        with patch(
            "vntts.ocr.pipeline.recognize_speaker_from_data",
            return_value=("Marcus", OCRLine("Marcus", 10, 5, 100, 25)),
        ):
            result = _recognize_preprocessed_dialog(
                self.image(),
                None,
                Mock(),
                Mock(),
                "eng",
                Mock(return_value=("", {"text": [], "conf": []})),
                lambda: None,
                diagnose_missing_sparse_model=True,
            )
        self.assertTrue(result.sparse_model_needed)
        self.assertEqual(result.character, "Marcus")
        self.assertEqual(result.text, "")
        self.assertEqual(result.attempts, 1)

    def unsplit_frame(self, *, name=True, body_left=28, body_stroke=True):
        image = Image.new("RGB", (500, 100), (12, 20, 30))
        draw = ImageDraw.Draw(image)
        ink = (225, 230, 235)
        if name:
            for left in (24, 35, 46, 57):
                draw.rectangle((left, 10, left + 7, 24), fill=ink)
        if body_left is not None:
            if body_stroke:
                draw.rectangle((body_left, 42, body_left + 6, 69), fill=ink)
            for offset in (25, 35, 45):
                draw.rectangle(
                    (body_left + offset, 65, body_left + offset + 4, 69), fill=ink
                )
        return image

    def name_data(self, body_text=None, confidence=87):
        data = {
            "text": ["Mara"],
            "conf": [94],
            "left": [48],
            "top": [20],
            "width": [82],
            "height": [30],
            "block_num": [1],
            "par_num": [1],
            "line_num": [1],
        }
        if body_text:
            for field, value in {
                "text": body_text,
                "conf": confidence,
                "left": 56,
                "top": 84,
                "width": 100,
                "height": 56,
                "block_num": 1,
                "par_num": 1,
                "line_num": 2,
            }.items():
                data[field].append(value)
        return data

    def test_unsplit_short_line_reaches_sparse_ocr_with_or_without_a_name(self):
        for name in (True, False):
            with self.subTest(name=name):
                image = self.unsplit_frame(name=name)
                data = self.name_data() if name else {"text": [], "conf": []}
                primary = Mock(return_value=("Mara" if name else "", data))
                sparse = Mock(return_value=("I ...", 92))
                result = recognize_dialog_image_result(
                    image,
                    recognize_data=Mock(return_value=data),
                    recognize_combined=primary,
                    recognize_sparse=sparse,
                )
                self.assertEqual(
                    (result.character, result.text),
                    ("Mara" if name else "Narrator", "I ..."),
                )
                self.assertEqual(result.dialogue_confidence, 92)
                self.assertEqual(result.speaker_confidence, 94 if name else None)
                primary.assert_called_once()
                sparse.assert_called_once()
                crop, _remaining = sparse.call_args.args
                self.assertEqual(crop.mode, "RGB")
                np.testing.assert_array_equal(
                    np.asarray(crop)[3:-3, 3:-3], np.asarray(image)[42:70, 28:78]
                )

    def test_unsplit_short_body_is_not_replaced_by_its_name_when_model_is_missing(self):
        data = self.name_data()
        result = recognize_dialog_image_result(
            self.unsplit_frame(),
            recognize_data=Mock(return_value=data),
            recognize_combined=Mock(return_value=("Mara", data)),
            diagnose_missing_sparse_model=True,
        )
        self.assertEqual((result.character, result.text), ("Mara", ""))
        self.assertTrue(result.sparse_model_needed)
        self.assertFalse(result.is_readable())

    def test_sparse_layout_name_does_not_replace_a_body_missed_by_the_primary_ocr(
        self,
    ):
        data = self.name_data()
        sparse = Mock(return_value=("I ...", 92))
        image = self.unsplit_frame()
        result = recognize_dialog_image_result(
            image,
            recognize_data=Mock(return_value=self.name_data("I!!")),
            recognize_combined=Mock(
                side_effect=[("Mara", data), ("", {"text": [], "conf": []})]
            ),
            recognize_sparse=sparse,
        )
        self.assertEqual((result.character, result.text), ("Mara", "I ..."))
        crop, _remaining = sparse.call_args.args
        np.testing.assert_array_equal(
            np.asarray(crop)[3:-3, 3:-3], np.asarray(image)[42:70, 28:78]
        )

    def test_unsplit_name_needs_independent_aligned_ink_below(self):
        for left in (None, 200):
            with self.subTest(left=left):
                data = self.name_data()
                sparse = Mock()
                result = recognize_dialog_image_result(
                    self.unsplit_frame(body_left=left),
                    recognize_data=Mock(return_value=data),
                    recognize_combined=Mock(return_value=("Mara", data)),
                    recognize_sparse=sparse,
                )
                self.assertEqual((result.character, result.text), ("Narrator", "Mara"))
                sparse.assert_not_called()

    def test_unsplit_ordinary_narration_skips_short_dialogue_geometry(self):
        data = self.name_data("now")
        data["text"][0] = "Ready"
        data["line_num"][1] = 1
        sparse = Mock()
        with patch("vntts.ocr.sparse.isolate_unrecognized_dialogue") as isolate:
            result = recognize_dialog_image_result(
                self.unsplit_frame(name=False),
                recognize_data=Mock(return_value=data),
                recognize_combined=Mock(return_value=("Ready now", data)),
                recognize_sparse=sparse,
            )
        self.assertEqual((result.character, result.text), ("Narrator", "Ready now"))
        isolate.assert_not_called()
        sparse.assert_not_called()

    def test_unsplit_recognized_short_body_keeps_its_text_and_confidence(self):
        data = self.name_data("I!")
        sparse = Mock()
        result = recognize_dialog_image_result(
            self.unsplit_frame(),
            recognize_data=Mock(return_value=data),
            recognize_combined=Mock(return_value=("Mara\nI!", data)),
            recognize_sparse=sparse,
        )
        self.assertEqual((result.character, result.text), ("Mara", "I!"))
        self.assertEqual(result.dialogue_confidence, 87)
        sparse.assert_not_called()

    def test_unsplit_short_body_with_a_missed_stroke_can_recover_from_weak_punctuation(
        self,
    ):
        data = self.name_data("!", confidence=50)
        sparse = Mock(return_value=("I!", 94))
        result = recognize_dialog_image_result(
            self.unsplit_frame(),
            recognize_data=Mock(return_value=data),
            recognize_combined=Mock(return_value=("Mara\n!", data)),
            recognize_sparse=sparse,
        )
        self.assertEqual((result.character, result.text), ("Mara", "I!"))
        self.assertEqual(result.dialogue_confidence, 94)
        sparse.assert_called_once()

    def test_unsplit_visual_ellipsis_below_a_name_keeps_its_protected_reading(self):
        data = self.name_data()
        sparse = Mock()
        result = recognize_dialog_image_result(
            self.unsplit_frame(body_left=3, body_stroke=False),
            recognize_data=Mock(return_value=data),
            recognize_combined=Mock(return_value=("Mara", data)),
            recognize_sparse=sparse,
        )
        self.assertEqual((result.character, result.text), ("Mara", "..."))
        self.assertEqual(result.dialogue_confidence, 0)
        self.assertFalse(result.source_text_confirmed)
        sparse.assert_not_called()


if __name__ == "__main__":
    unittest.main()
