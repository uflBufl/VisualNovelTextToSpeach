"""Find a ruled sheet or a continuation triangle beside the last line."""

from dataclasses import dataclass

import numpy as np
from PIL import Image

from vntts.ocr.regions import DialogRegion

_EDGE_CONTRAST = 40


@dataclass(frozen=True, slots=True)
class LineMarker:
    turns_page: bool
    inside_text: bool


def _triangle(vertical: np.ndarray, horizontal: np.ndarray, start: int) -> bool:
    # From the ends of a solid vertical side, both sloping edges must
    # converge towards the same tip. Larger icons have thicker outlines.
    ys = np.flatnonzero(vertical[:, start])
    side = int(ys[-1] - ys[0])
    # Allow one missing pixel, but not a stem detached from its dot.
    if side < max(10, vertical.shape[0] * 0.45) or len(ys) < side:
        return False
    tolerance = 2 if side >= 30 else 1
    dx = np.arange(max(2 * (tolerance + 1), side // 5), 4 * side // 5)
    x = start + dx
    if x[-1] >= horizontal.shape[1]:
        return False
    offsets = np.arange(-tolerance, tolerance + 1)[:, None]
    for y in (ys[0] + dx // 2, ys[-1] - dx // 2):
        hits = horizontal[y + offsets, x].any(axis=0)
        if hits.mean() < 0.8:
            return False
    return True


def line_marker(
    image: Image.Image, line: DialogRegion, region: DialogRegion
) -> LineMarker | None:
    """Only a sheet signals a page turn. OCR can include either icon in prose."""
    width, height = image.size
    right = round((line.left + line.width) * width)
    top = round(line.top * height)
    bottom = round((line.top + line.height) * height)
    size = bottom - top
    left = max(round(region.left * width), right - size)
    # A tight crop may end before a closing quote. Leave room for the
    # punctuation and the entire icon, still within the calibrated region.
    end = min(round((region.left + region.width) * width), right + 3 * size // 2)
    if end <= left or not size:
        return None

    # Look for two tall sides of a roughly square sheet. A folded corner
    # can shorten one side. A triangle or a solid box has no printed lines.
    crop = image.crop((left, top, end, bottom)).convert("L")
    # Bound the search even if the detector boxed a large textured region.
    crop.thumbnail((160, 64))
    size = crop.height
    text_end = (right - left) * crop.width / (end - left)
    pixels = np.asarray(crop, dtype=np.int16)
    vertical = np.abs(np.diff(pixels, axis=1)) >= _EDGE_CONTRAST
    # Measure a folded side against the sheet's width. OCR may include
    # extra space above and below it as the icon moves. At the smallest
    # candidate width (half the box height), two thirds is size / 3.
    lengths = vertical.sum(axis=0)
    sides = np.flatnonzero(lengths >= size / 3)
    horizontal = np.diff(pixels, axis=0)
    for start in sides:
        for stop in sides[(sides - start >= size / 2) & (sides - start <= size)]:
            span = stop - start
            if min(lengths[start], lengths[stop]) < 2 * span / 3:
                continue
            strip = horizontal[:, start + 1 : stop + 1]
            rising = (strip >= _EDGE_CONTRAST).sum(axis=1) >= 0.55 * span
            falling = (strip <= -_EDGE_CONTRAST).sum(axis=1) >= 0.55 * span
            edges = np.flatnonzero(rising | falling)
            # Each horizontal rule contributes two opposite edges.
            if (
                edges.size >= 8
                and 0.8 * span <= edges[-1] - edges[0] <= 1.25 * span
                and np.count_nonzero(np.diff(rising[edges])) >= 7
            ):
                return LineMarker(True, bool(start + span / 2 < text_end))
    # A triangle just beyond the text also confirms that typing has paused.
    edges_y = np.abs(horizontal) >= _EDGE_CONTRAST
    for start in sides:
        if _triangle(vertical, edges_y, int(start)):
            return LineMarker(False, bool(start + size / 4 < text_end))
    return None
