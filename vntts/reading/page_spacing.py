"""Recover spaces lost by line OCR in high-contrast, light-on-dark prose."""

import re
from itertools import pairwise

import numpy as np
from PIL import Image

from vntts.ocr.regions import DialogRegion
from vntts.ocr.screen_text import TextLine


def bright_glyph_columns(
    crop: Image.Image,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return light ink and its nonempty column spans in reading order."""
    bright = np.asarray(crop.convert("L")) >= 225
    ink = bright.sum(axis=0) >= max(1, crop.height // 40)
    edges = np.diff(ink.astype(np.int8), prepend=0, append=0)
    return bright, np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def _glyph_gaps(
    text: str, image: Image.Image, box: DialogRegion
) -> tuple[list[int], np.ndarray] | None:
    crop = box.crop(image)
    bright, left, right = bright_glyph_columns(crop)
    indices = [i for i, char in enumerate(text) if not char.isspace()]
    # A cropped leading dot can precede the first recognized letter.
    if (
        len(left) > len(indices)
        and text[0].isalpha()
        and left[0] == 0
        and right[0] < crop.height / 10
    ):
        left, right = left[1:], right[1:]
    if '"' in text and len(left) == len(indices) + text.count('"'):
        indices = [i for i in indices for _ in range(2 if text[i] == '"' else 1)]
    # A partial closing quote can leave one upper stroke after the last
    # recognized punctuation mark. It must not shift letter positions.
    if (
        len(left) == len(indices) + 1
        and text.endswith((".", "!", "?"))
        and right[-1] - left[-1] < crop.height / 10
        and not bright[crop.height // 2 :, left[-1] : right[-1]].any()
    ):
        left, right = left[:-1], right[:-1]
    if len(left) != len(indices):
        return None
    return indices, left[1:] - right[:-1]


def _boundaries(text: str, indices: list[int], gaps: np.ndarray) -> list[int]:
    return [
        gap
        for gap, (i, j) in zip(gaps, pairwise(indices), strict=True)
        if (j > i + 1 or text[i] in ",;!?") and text[j].isalpha()
    ]


def recover_word_spaces(
    text: str, image: Image.Image, box: DialogRegion, previous: TextLine | None = None
) -> str:
    """Split joined letters only when the printed paragraph confirms the spacing."""
    if not re.search(r"[A-Za-z]{6}|[.,;!?][A-Za-z]", text):
        return text
    measured = _glyph_gaps(text, image, box)
    if measured is None:
        return text
    indices, gaps = measured
    boundaries = _boundaries(text, indices, gaps)
    # A short wrapped ending can lose its only space. Calibrate from the
    # previous row of the same paragraph when it has multiple known spaces.
    if not boundaries and previous is not None:
        earlier = _glyph_gaps(previous.text, image, previous.box)
        if earlier is not None:
            spaces = _boundaries(previous.text, *earlier)
            if len(spaces) >= 2:
                boundaries = [int(np.median(spaces))]
    if not boundaries:
        return text
    minimum = max(0.2 * box.height * image.height, 1.75 * np.median(gaps))
    word_gap = min(boundaries)
    if word_gap < minimum:
        return text
    minimum = max(minimum, 0.7 * word_gap)
    cuts = [
        j
        for gap, (i, j) in zip(gaps, pairwise(indices), strict=True)
        if gap >= minimum
        and j == i + 1
        # A period may precede a new sentence, but cannot calibrate its
        # own gap. Leave initials and dots in a pause together.
        and (
            text[i].isalpha()
            or text[i] in ",;!?"
            or (text[i] == "." and i >= 2 and text[i - 2 : i].isalpha())
        )
        and text[j].isalpha()
    ]
    for index in reversed(cuts):
        text = text[:index] + " " + text[index:]
    return text
