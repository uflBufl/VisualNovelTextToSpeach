"""Separate high-contrast dialogue ink from the panel underneath it."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label

from vntts.ocr.parsing import has_ocr_geometry, words_by_line
from vntts.ocr.result import OcrData

_CONNECTIVITY = np.ones((3, 3))


def otsu_threshold(pixels: np.ndarray) -> int:
    histogram = np.bincount(pixels.ravel(), minlength=256).astype(float)
    weight = np.cumsum(histogram)
    total = np.cumsum(histogram * np.arange(256))
    variance = np.zeros(256)
    valid = (weight > 0) & (weight < weight[-1])
    variance[valid] = (total[-1] * weight[valid] - total[valid] * weight[-1]) ** 2 / (
        weight[valid] * (weight[-1] - weight[valid])
    )
    return int(np.argmax(variance))


@dataclass(frozen=True)
class InkThreshold:
    light: bool
    luminance: int

    def mask(self, image: Image.Image) -> np.ndarray:
        pixels = np.asarray(image.convert("L"))
        return (pixels if self.light else 255 - pixels) > self.luminance


def dialogue_ink_threshold(image: Image.Image) -> InkThreshold | None:
    """Use a global split when predominantly background pixels and ink separate."""
    pixels = np.asarray(image.convert("L"))
    median = float(np.median(pixels))
    light = median < 128
    luminance = pixels if light else 255 - pixels
    background = median if light else 255 - median
    # A few punctuation marks can be too sparse to influence Otsu's cut. Its
    # brighter fallback still has to show a separate high-contrast ink class.
    for threshold in (
        otsu_threshold(luminance),
        int((background + luminance.max()) / 2),
    ):
        ink = luminance > threshold
        if (
            3 <= np.count_nonzero(ink) <= ink.size / 4
            and np.median(luminance[ink]) - np.median(luminance[~ink]) >= 128
        ):
            return InkThreshold(light, threshold)
    return None


def is_filled_dot(width: int, height: int, area: int) -> bool:
    return (
        area >= 2
        and area >= width * height * 0.75 - 2
        and max(width, height) <= 2 * min(width, height)
    )


@dataclass(frozen=True)
class _Mark:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def size(self) -> int:
        return max(self.right - self.left, self.bottom - self.top)

    def follows(self, earlier: "_Mark") -> bool:
        gap = self.left - earlier.left
        return (
            1.35 * earlier.size <= gap <= 4.5 * earlier.size
            and abs(self.bottom - earlier.bottom) <= earlier.size / 3
            and 0.75 * earlier.size <= self.size <= 1.35 * earlier.size
        )


@dataclass(frozen=True)
class PeriodRun:
    bounds: _Mark
    count: int
    pitch: float


def extract_period_runs(ink: np.ndarray) -> tuple[PeriodRun, ...]:
    """Isolate aligned periods that OCR can merge with adjacent letters."""
    components, _ = label(ink, structure=_CONNECTIVITY)
    marks, dots = [], []
    for index, box in enumerate(find_objects(components), 1):
        y, x = box
        mark = _Mark(x.start, y.start, x.stop, y.stop)
        marks.append(mark)
        width, height = x.stop - x.start, y.stop - y.start
        area = int(np.count_nonzero(components[box] == index))
        if is_filled_dot(width, height, area):
            dots.append(mark)
    dots.sort(key=lambda mark: mark.left)
    runs = []
    used = set()
    for index, first in enumerate(dots):
        if first in used:
            continue
        group = [first]
        for following in range(index + 1, len(dots)):
            dot = dots[following]
            last = group[-1]
            if dot.left - last.left > 4.5 * last.size:
                break
            if dot.follows(last) and abs(dot.bottom - first.bottom) <= first.size / 3:
                group.append(dot)
        if len(group) < 3:
            continue
        gaps = [b.left - a.left for a, b in pairwise(group)]
        if max(gaps) > min(gaps) * 1.35:
            continue
        left, right = first.left, group[-1].right
        top, bottom = min(d.top for d in group), max(d.bottom for d in group)
        # A detached mark on an i, a colon or another glyph has ink vertically
        # adjacent to it. Do not mask an entire rectangle containing such ink.
        height = bottom - top
        if (
            ink[max(0, top - 2 * height) : top, left:right].any()
            or ink[bottom : bottom + 2 * height, left:right].any()
        ):
            continue
        pitch = sum(gaps) / len(gaps)
        # Filled letters in a small font can resemble dots. Look for taller
        # glyphs on the same baseline before treating the group as a pause.
        glyphs = (
            mark
            for mark in marks
            if mark.height >= 2 * height and abs(mark.bottom - bottom) <= height
        )
        if len(group) == 3:
            # In "...Try", OCR can consume the T as part of the ellipsis.
            # Keep standalone and trailing ellipses for sparse-line recognition.
            if not any(0 <= mark.left - right <= pitch for mark in glyphs):
                continue
        elif len(marks) != len(group) and not any(
            max(left - mark.right, mark.left - right) <= 6 * height for mark in glyphs
        ):
            continue
        ink[top:bottom, left:right] = False
        used.update(group)
        runs.append(PeriodRun(_Mark(left, top, right, bottom), len(group), pitch))
    return tuple(runs)


def restore_period_runs(text: str, data: OcrData, runs: tuple[PeriodRun, ...]) -> str:
    """Place measured periods back on the OCR line containing their baseline."""
    if not runs:
        return text
    tokens = text.split()
    if not tokens:
        return " ".join("." * run.count for run in runs)
    if not has_ocr_geometry(data):
        return text
    lines = []
    offset = 0
    for line in words_by_line(data):
        remaining = line[: len(tokens) - offset]
        lines.append(
            [
                (index, _Mark(x, y, x + width, y + height))
                for index, (_word, x, y, width, height) in enumerate(remaining, offset)
            ]
        )
        offset += len(remaining)
        if offset == len(tokens):
            break
    if offset != len(tokens):
        return text
    chunks = [piece for token in tokens for piece in (token, " ")]
    for run in reversed(runs):
        mark = run.bounds
        words = min(
            lines,
            key=lambda words: min(
                abs(word.bottom - mark.bottom) for _index, word in words
            ),
        )
        split = next(
            (i for i, (_index, word) in enumerate(words) if word.left >= mark.left),
            len(words),
        )
        previous = words[split - 1] if split else None
        following = words[split] if split < len(words) else None
        if previous is not None and mark.left < previous[1].right:
            continue
        if following is not None and following[1].left < mark.right:
            continue
        attach_left = (
            previous is not None and mark.left - previous[1].right <= run.pitch
        )
        attach_right = (
            following is not None and following[1].left - mark.right <= run.pitch
        )
        if previous is None:
            assert following is not None
            chunks[2 * following[0]] = (
                "." * run.count
                + ("" if attach_right else " ")
                + chunks[2 * following[0]]
            )
        elif following is None:
            chunks[2 * previous[0]] += ("" if attach_left else " ") + "." * run.count
        else:
            chunks[2 * previous[0] + 1] = (
                ("" if attach_left else " ")
                + "." * run.count
                + ("" if attach_right else " ")
            )
    return "".join(chunks).strip()
