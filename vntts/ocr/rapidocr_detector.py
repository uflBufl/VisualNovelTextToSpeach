"""Planar input for the local screen detector. Import only when loading OCR."""

import cv2
import numpy as np
from rapidocr.ch_ppocr_det import TextDetector
from rapidocr.ch_ppocr_det.utils import DetPreProcess


class DetectorInput(DetPreProcess):
    """Write normalized BGR pixels directly into a contiguous ONNX batch."""

    def __call__(self, img: np.ndarray) -> np.ndarray | None:
        resized = self.resize(img)
        if resized is None:
            return None

        # Use the model's arithmetic for every possible 8-bit channel value.
        # Older RapidOCR versions normalize in double precision and only
        # convert to float32 at the end. Match that conversion before lookup.
        levels = np.arange(256, dtype=np.uint8)[None, :, None]
        normalized = self.normalize(np.broadcast_to(levels, (1, 256, 3)))
        tables = np.ascontiguousarray(normalized[0].T, dtype=np.float32)
        batch = np.empty((1, 3, *resized.shape[:2]), dtype=np.float32)
        for channel, table, plane in zip(
            cv2.split(resized), tables, batch[0], strict=True
        ):
            cv2.LUT(channel, table, plane)
        return batch


class ScreenDetector(TextDetector):
    def get_preprocess(self, *args: int) -> DetectorInput:
        # Some RapidOCR versions choose a size limit for each input image.
        op = super().get_preprocess(*args)
        return DetectorInput(op.limit_side_len, op.limit_type, op.mean, op.std)
