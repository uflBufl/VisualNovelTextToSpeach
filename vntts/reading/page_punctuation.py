"""Read clipped quotation marks and partly detected ellipses from page pixels."""

import re

import numpy as np
from PIL import Image

from vntts.ocr.foreground import is_filled_dot
from vntts.ocr.regions import DialogRegion
from vntts.reading.page_spacing import bright_glyph_columns


def _double_quote(ink: np.ndarray, left: np.ndarray, right: np.ndarray) -> bool:
    """Require two adjacent, aligned strokes entirely above the midline."""
    height = ink.shape[0]
    if left[1] - right[0] > height / 5:
        return False
    spans = []
    for start, end in zip(left, right, strict=True):
        ys = np.flatnonzero(ink[:, start:end].any(axis=1))
        size = ys[-1] + 1 - ys[0]
        if (
            ys[-1] >= height / 2
            or not height / 8 <= size <= height / 3
            or end - start > size / 2
        ):
            return False
        spans.append((ys[0], ys[-1]))
    return all(abs(a - b) <= height / 20 for a, b in zip(*spans, strict=True))


def _span_count(text: str) -> int:
    return len("".join(text.split())) + text.count('"')


def _period_count(
    ink: np.ndarray, left: np.ndarray, right: np.ndarray, start: int
) -> int:
    """Check a uniform run of dots next to a taller glyph on the same baseline."""
    height = ink.shape[0]
    bottoms = []
    for i in range(start, len(left)):
        patch = ink[:, left[i] : right[i]]
        ys = np.flatnonzero(patch.any(axis=1))
        size = ys[-1] - ys[0] + 1
        if (
            ys[0] < height / 2
            or size > height / 5
            or not is_filled_dot(patch.shape[1], size, int(patch.sum()))
        ):
            break
        bottoms.append(ys[-1])
    else:
        return 0
    if len(bottoms) < 3:
        return 0
    pitches = np.diff(left[start:i])
    width = right[start] - left[start]
    if (
        max(bottoms) - min(bottoms) > max(1, width / 3)
        or pitches.max() > 1.35 * pitches.min()
        or not 1.35 * width <= pitches.min() <= 4.5 * width
        or left[i] - right[i - 1] > pitches.max()
        or ys[0] >= height / 2
        or ys[-1] < bottoms[-1] - width
    ):
        return 0
    return len(bottoms)


def recover_punctuation(
    text: str, image: Image.Image, box: DialogRegion, region: DialogRegion
) -> str:
    """Use only the calibrated row, including punctuation just outside the OCR box."""
    if (
        not text.isascii()
        or not any(char.isalpha() for char in text)
        or not region.contains(box)
    ):
        return text
    x, top, end, bottom = box._pixel_box(*image.size)
    margin, _, limit, _ = region._pixel_box(*image.size)
    height = bottom - top
    if not 12 <= height <= 256:
        return text
    start = max(margin, x - (4 * height if text[0].isalpha() else height // 2))
    check_periods = ".." in text or (text[0].isalpha() and x - start >= height / 2)
    check_tail = text.removesuffix("'").endswith((".", "!", "?"))
    if not (check_periods or check_tail or text.startswith("'")):
        return text
    crop = image.crop((start, top, min(limit, end + height // 2), bottom))
    ink, left, right = bright_glyph_columns(crop)
    if len(left) < 3:
        return text
    # The boundary must cut through the pair, not through an unrelated
    # glyph or a gap before a neighbouring label.
    if (
        text.startswith("'")
        and left[0] <= x - start <= right[1]
        and left[2] - right[1] < height / 3
        and _double_quote(ink, left[:2], right[:2])
    ):
        text = '"' + text[1:]
    if (
        check_tail
        and left[-2] <= end - start <= right[-1]
        and left[-2] - right[-3] < height / 3
        and _double_quote(ink, left[-2:], right[-2:])
    ):
        text = text.removesuffix("'") + '"'
    if not check_periods:
        return text
    # At the other margin OCR can stop partway through an ellipsis.
    # Read the same pattern backwards, anchored to the last printed letter.
    if text.endswith(".."):
        dots = len(text) - len(text.rstrip("."))
        count = _period_count(
            ink[:, ::-1],
            ink.shape[1] - right[::-1],
            ink.shape[1] - left[::-1],
            0,
        )
        if count == dots + 1 and left[-2] <= end - start <= right[-1]:
            text += "."
    original = text
    if text[0].isalpha() and x - start >= height / 2:
        quoted = left[2] - right[1] < height / 3 and _double_quote(
            ink, left[:2], right[:2]
        )
        first = 2 if quoted else 0
        count = _period_count(ink, left, right, first)
        if count >= 4 and abs(right[first + count - 1] - (x - start)) <= height / 4:
            text = ('"' if quoted else "") + "." * count + text

    # An existing pause anchors the missing period. Match only the
    # prefix, since a ligature after the pause can join two letters.
    for match in reversed(list(re.finditer(r"\.{2,}(?=[A-Za-z])", text))):
        index = _span_count(text[: match.start()])
        if _period_count(ink, left, right, index) == len(match.group()) + 1:
            text = text[: match.start()] + "." + text[match.start() :]
    # For a completely missing prefix require support for the whole row.
    if (
        original[0].isalpha()
        and not text[0].isalpha()
        and _span_count(text) != len(left)
    ):
        return original
    return text
