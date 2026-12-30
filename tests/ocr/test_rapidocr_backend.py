import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from vntts.ocr.backend import RapidOCRBackend
from vntts.ocr.regions import DialogRegion, OCRRegions
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class RapidOCRBackendTest(unittest.TestCase):
    def test_default_engine_materializes_eager_and_lazy_detector_settings(self):
        from rapidocr.utils.parse_parameters import ParseParams

        values = {"mean": [0.2, 0.3, 0.4], "std": [0.6, 0.7, 0.8]}
        for eager in (False, True):
            config = ParseParams.create({"Det": values})
            engine = SimpleNamespace(
                cfg=config, text_det=SimpleNamespace(**config.Det) if eager else None
            )
            with (
                self.subTest(eager=eager),
                patch("rapidocr.RapidOCR", return_value=engine),
            ):
                backend = RapidOCRBackend()
                self.assertIs(backend.engine, engine)
                target = engine.text_det if eager else engine.cfg.Det
                for key, expected in values.items():
                    actual = getattr(target, key)
                    self.assertIsInstance(actual, np.ndarray)
                    np.testing.assert_array_equal(actual, expected)

    def test_numpy_engine_receives_bgr_while_diagnostics_keep_rgb(self):
        image = Image.new("RGB", (2, 1))
        image.putdata([(255, 0, 0), (0, 0, 255)])

        def engine(pixels, **_options):
            self.assertEqual(pixels.tolist(), [[[0, 0, 255], [255, 0, 0]]])
            self.assertTrue(pixels.flags.c_contiguous)
            pixels.fill(0)
            return SimpleNamespace(boxes=None, txts=None, scores=None)

        result = RapidOCRBackend(engine).recognize(image)
        self.assertEqual(result.processed_image.tobytes(), image.tobytes())

    def test_configured_regions_read_name_and_short_dialogue_independently(self):
        inputs = []
        outputs = iter(
            (
                SimpleNamespace(
                    boxes=[
                        [[0, 0], [20, 0], [20, 20], [0, 20]],
                        [[50, 0], [70, 0], [70, 20], [50, 20]],
                    ],
                    txts=["X", "noise"],
                    scores=[0.96, 0.25],
                ),
                SimpleNamespace(
                    boxes=[[[0, 0], [20, 0], [20, 20], [0, 20]]],
                    txts=["Hey!"],
                    scores=[0.95],
                ),
            )
        )

        def engine(image, **options):
            self.assertEqual(options, {"use_cls": False})
            inputs.append(image)
            return next(outputs)

        image = Image.new("RGB", (400, 200), (10, 20, 30))
        ImageDraw.Draw(image).text((45, 25), "X", fill="white")
        result = RapidOCRBackend(engine).recognize(
            image,
            ocr_regions=OCRRegions(
                DialogRegion(0.1, 0.1, 0.3, 0.2), DialogRegion(0.1, 0.4, 0.7, 0.4)
            ),
        )
        self.assertEqual((result.character, result.text), ("X", "Hey!"))
        self.assertEqual(inputs[0].shape, (40, 120, 3))
        self.assertEqual(inputs[1].shape, (80, 280, 3))
        self.assertTrue(
            np.array_equal(np.asarray(result.speaker_image)[:, :, ::-1], inputs[0])
        )
        self.assertTrue(
            np.array_equal(np.asarray(result.processed_image)[:, :, ::-1], inputs[1])
        )
        self.assertEqual(result.speaker_confidence, 96)
        self.assertEqual(result.dialogue_confidence, 95)

    def test_split_background_is_narration_but_uncertain_visible_name_is_rejected(self):
        regions = OCRRegions(
            DialogRegion(0.1, 0.1, 0.3, 0.2), DialogRegion(0.1, 0.4, 0.7, 0.4)
        )
        for visible in (False, True):
            with self.subTest(visible=visible):
                image = Image.new("RGB", (400, 200), "black")
                if visible:
                    ImageDraw.Draw(image).text((45, 25), "Unknown", fill="#555555")
                else:
                    ImageDraw.Draw(image).rectangle((40, 20, 159, 23), fill="#555555")
                outputs = iter(
                    SimpleNamespace(
                        boxes=[[[0, 0], [20, 0], [20, 20], [0, 20]]],
                        txts=[text],
                        scores=[score],
                    )
                    for text, score in (("Unknown", 0.27), ("Hey!", 0.95))
                )
                result = RapidOCRBackend(
                    lambda *_args, **_kwargs: next(outputs)
                ).recognize(image, ocr_regions=regions)
                self.assertEqual(result.character, "Unknown" if visible else "Narrator")
                self.assertEqual(result.confidence, 27 if visible else 95)
                self.assertEqual(result.is_confident(), not visible)

    def test_orders_lines_and_returns_shared_ocr_result(self):
        output = SimpleNamespace(
            boxes=np.array(
                [
                    [[20, 80], [300, 80], [300, 110], [20, 110]],
                    [[20, 20], [180, 20], [180, 50], [20, 50]],
                ],
                dtype=np.float32,
            ),
            txts=("These old ones can carry everyone.", "Kamuta"),
            scores=(0.92, 0.98),
        )

        def engine(image, **options):
            self.assertEqual(options, {"use_cls": False})
            self.assertEqual(image.shape, (160, 640, 3))
            self.assertTrue(np.all(image == [30, 20, 10]))
            return output

        registry = CharacterVoiceRegistry([CharacterVoice("Kamuta", "kamuta")])

        result = RapidOCRBackend(engine).recognize(
            Image.new("RGB", (640, 160), (10, 20, 30)),
            registry,
        )

        self.assertEqual(result.character, "Kamuta")
        self.assertEqual(result.text, "These old ones can carry everyone.")
        self.assertGreater(result.confidence, 92.0)
        self.assertEqual(result.profile, "rapidocr-onnx")
        self.assertEqual(result.processed_image.mode, "RGB")
        self.assertEqual(result.processed_image.getpixel((0, 0)), (10, 20, 30))

    def test_empty_output_returns_empty_narrator_result(self):
        output = SimpleNamespace(boxes=None, txts=None, scores=None)

        result = RapidOCRBackend(lambda image, **options: output).recognize(
            Image.new("RGB", (10, 10))
        )

        self.assertEqual(result.character, "Narrator")
        self.assertEqual(result.text, "")
        self.assertEqual(result.confidence, 0.0)

    def test_rejects_inconsistent_output_vectors(self):
        output = SimpleNamespace(boxes=([0],), txts=(), scores=(0.98,))

        with self.assertRaises(ValueError):
            RapidOCRBackend(lambda image, **options: output).recognize(
                Image.new("RGB", (10, 10))
            )

    def test_rejects_malformed_scores_at_rapidocr_boundary(self):
        for score in (
            True,
            np.bool_(True),
            np.nan,
            np.inf,
            -np.inf,
            10**400,
            "0.9",
        ):
            with self.subTest(score=repr(score)):
                output = SimpleNamespace(
                    boxes=([[0, 0], [10, 0], [10, 10], [0, 10]],),
                    txts=("Hello",),
                    scores=(score,),
                )

                with self.assertRaisesRegex(ValueError, "score"):
                    RapidOCRBackend(lambda image, **options: output).recognize(
                        Image.new("RGB", (10, 10))
                    )

    def test_rejects_nonfinite_rapidocr_confidence_aggregate(self):
        output = SimpleNamespace(
            boxes=([[0, 0], [10, 0], [10, 10], [0, 10]],),
            txts=("Hello",),
            scores=(1e308,),
        )

        with self.assertRaisesRegex(ValueError, "confidence aggregate"):
            RapidOCRBackend(lambda image, **options: output).recognize(
                Image.new("RGB", (10, 10))
            )

    def test_normalizes_valid_numpy_scores_to_float(self):
        output = SimpleNamespace(
            boxes=([[0, 0], [10, 0], [10, 10], [0, 10]],),
            txts=("Hello",),
            scores=(np.float32(0.92),),
        )

        result = RapidOCRBackend(lambda image, **options: output).recognize(
            Image.new("RGB", (10, 10))
        )

        self.assertIs(type(result.confidence), float)
        self.assertAlmostEqual(result.confidence, 92.0, places=5)

    def test_rejects_language_without_a_configured_model(self):
        backend = RapidOCRBackend(lambda image, **options: None)

        with self.assertRaisesRegex(ValueError, "English only"):
            backend.recognize(Image.new("RGB", (10, 10)), language="jpn")


if __name__ == "__main__":
    unittest.main()
