import unittest
import weakref

import numpy as np

from vntts.ocr.recognition_cache import CachedRecognition


def predictions(batch):
    values = batch[:, 0, 0, :].copy()
    return values.astype(np.int64), values / 10


class CachedRecognitionTest(unittest.TestCase):
    def setUp(self):
        self.batches = []

        def infer(batch):
            self.batches.append(batch.copy())
            return predictions(batch)

        self.session = CachedRecognition(infer)

    def assert_predictions(self, batch):
        result = self.session.infer_argmax(batch)
        for actual, expected in zip(result, predictions(batch), strict=True):
            np.testing.assert_array_equal(actual, expected, strict=True)
        return result

    def test_partial_and_full_hits_keep_order_scores_and_batch_padding(self):
        initial = np.arange(12, dtype=np.float32).reshape(3, 1, 1, 4)
        self.assert_predictions(initial)
        mixed = initial[[2, 1, 0]]
        mixed[1, 0, 0, -1] += 1
        self.assert_predictions(mixed)
        self.assert_predictions(mixed[[1, 2, 0, 1]])
        self.assertEqual(len(self.batches), 2)
        np.testing.assert_array_equal(self.batches[0], initial)
        np.testing.assert_array_equal(self.batches[1], mixed[1:2])

    def test_padding_and_shape_are_part_of_the_key(self):
        line = np.zeros((1, 3, 2, 4), dtype=np.float32)
        self.assert_predictions(line)
        self.assert_predictions(np.zeros((1, 3, 2, 6), dtype=np.float32))
        self.assert_predictions(line.reshape(1, 3, 4, 2))
        self.assertEqual(len(self.batches), 3)

    def test_cache_owns_only_independent_predictions(self):
        session = CachedRecognition(predictions)
        batch = np.ones((2, 3, 2, 4), dtype=np.float32)
        batch[1] *= 2
        original = batch.copy()
        indices, scores = session.infer_argmax(batch)
        references = [weakref.ref(item) for item in (batch, indices, scores)]
        indices.fill(0)
        scores.fill(0)
        del batch, indices, scores
        self.assertTrue(all(ref() is None for ref in references))
        for result, expected in zip(
            session.infer_argmax(original), predictions(original), strict=True
        ):
            np.testing.assert_array_equal(result, expected)

    def test_reuse_is_bounded_and_local_to_the_model(self):
        line = np.zeros((1, 1, 1, 1), dtype=np.float32)
        self.assert_predictions(line)
        for value in range(1, 100):
            self.assert_predictions(line + value)
        self.assert_predictions(line)
        self.assertEqual(len(self.batches), 101)
        other = CachedRecognition(lambda batch: predictions(batch + 1))
        self.assertEqual(other.infer_argmax(line)[0].item(), 1)
