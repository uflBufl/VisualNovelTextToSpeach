"""Reuse compact CTC predictions within one screen text recognizer."""

from collections.abc import Callable
from hashlib import sha256

import numpy as np

from vntts.bounded_cache import BoundedCache

type _Prediction = tuple[np.ndarray, np.ndarray]


class CachedRecognition:
    def __init__(self, infer_argmax: Callable[[np.ndarray], _Prediction]) -> None:
        self._infer = infer_argmax
        self._cache = BoundedCache[tuple[tuple[int, ...], bytes], _Prediction](64)

    def infer_argmax(self, batch: np.ndarray) -> _Prediction:
        # RapidOCR pads every line to the widest crop in its batch. Match the
        # actual float32 model input, not the crop before resizing and padding.
        keys = [(row.shape, sha256(memoryview(row)).digest()) for row in batch]
        rows: dict[int, _Prediction] = {}
        missing = []
        for i, key in enumerate(keys):
            cached = self._cache.get(key)
            if cached is None:
                missing.append(i)
            else:
                rows[i] = cached

        if missing:
            all_missing = not rows
            indices, scores = self._infer(batch if all_missing else batch[missing])
            for i, index, score in zip(missing, indices, scores, strict=True):
                # Do not keep the backing arrays of a whole batch for one line.
                rows[i] = index.copy(), score.copy()
                self._cache.put(keys[i], rows[i])
            if all_missing:
                return indices, scores

        # RapidOCR still decodes and maps each result to the current boxes.
        ordered = [rows[i] for i in range(len(batch))]
        ordered_indices, ordered_scores = zip(*ordered, strict=True)
        return np.stack(ordered_indices), np.stack(ordered_scores)
