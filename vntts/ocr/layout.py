"""Locate speaker strokes, dialogue boundaries and punctuation in an image."""

import math
from collections.abc import Iterator, Sequence
from itertools import pairwise

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label, maximum_filter, minimum_filter

from vntts.ocr.foreground import InkThreshold, is_filled_dot
from vntts.ocr.regions import DialogRegion, OCRRegions


def has_dialogue_pixels(grayscale: Image.Image) -> bool:
    """Allow a tiny anti-aliased ellipsis, but exclude mostly bright popups."""
    bright_pixels = sum(grayscale.histogram()[160:])
    return 3 <= bright_pixels <= round(grayscale.width * grayscale.height * 0.25)


def resolve_ocr_regions(
    image: Image.Image, configured: OCRRegions | None = None
) -> OCRRegions | None:
    """Follow an unambiguous thin divider; retain calibration on other layouts."""
    if configured is not None and configured._resolved:
        return configured
    width, height = image.size
    if width < 64 or height < 24:
        return configured
    left, right = 0, width
    if configured is not None:
        left = min(
            configured.speaker._pixel_box(width, height)[0],
            configured.dialogue._pixel_box(width, height)[0],
        )
        right = max(
            configured.speaker._pixel_box(width, height)[2],
            configured.dialogue._pixel_box(width, height)[2],
        )
    pixels = np.asarray(image.convert("L"), dtype=np.float32)
    divider = _dialogue_divider(pixels, left, right)
    if divider is None:
        return configured
    content_bottom = height
    if divider[:2] == (0, width) and divider[2] > height // 2:
        # A letterbox border can be stronger than the inset speaker rule.
        # Only prefer the inner rule when the text is above the border and
        # the same column below it has little contrast.
        border = divider[2]
        inner = _dialogue_divider(pixels[:border], left, right)
        if inner and inner[0] > left and inner[1] < right:
            column = pixels[:, inner[0] : inner[1]]
            if np.ptp(column[divider[3] :]) < np.ptp(column[inner[3] : border]) / 2:
                content_bottom = border
                divider = inner
    line_left, line_right, band_top, band_bottom = divider
    padding = max(4, round(width * 0.015))
    name_left, name_right = (
        max(0, line_left - padding),
        min(width, line_right + padding),
    )
    text_left, text_right = name_left, name_right
    text_bottom = content_bottom
    if configured is not None:
        text_left, _, text_right, text_bottom = configured.dialogue._pixel_box(
            width, height
        )
        text_bottom = min(text_bottom, content_bottom)
    name_top = max(0, band_top - max(8, round(content_bottom * 0.35)))
    name_bottom = band_top
    if name_bottom <= name_top or band_bottom >= text_bottom:
        return configured
    if configured is not None:
        x, _, end_x, _ = configured.speaker._pixel_box(width, height)
        name_left, name_right = x, end_x
    name_box = _nameplate_bounds(image, (name_left, name_top, name_right, name_bottom))

    def region(box: tuple[int, int, int, int]) -> DialogRegion:
        x, y, end_x, end_y = box
        return DialogRegion(
            x / width,
            y / height,
            min(1 - x / width, (end_x - x) / width),
            min(1 - y / height, (end_y - y) / height),
        )

    return OCRRegions(
        region(name_box),
        region((text_left, band_bottom, text_right, text_bottom)),
        _resolved=True,
    )


def _dialogue_divider(
    pixels: np.ndarray, left: int, right: int
) -> tuple[int, int, int, int] | None:
    """Locate one thin rule that can safely separate the speaker and dialogue."""
    height, _ = pixels.shape
    ridge = (
        pixels[1:-1, left:right]
        - (pixels[:-2, left:right] + pixels[2:, left:right]) / 2
    )
    support = np.abs(ridge) > 2
    counts = support.sum(axis=1)
    counts[:2] = 0
    counts[round(height * 0.75) :] = 0
    candidates = np.flatnonzero(counts >= (right - left) * 0.4)
    if not candidates.size:
        return None
    row = int(candidates[np.argmax(counts[candidates])])
    divider = row + 1
    # Group one rule's contiguous rows before looking for competing rules.
    band_top = divider
    band_bottom = divider + 1
    while band_top > 1 and counts[band_top - 2] >= counts[row] * 0.8:
        band_top -= 1
    while band_bottom < height - 1 and counts[band_bottom - 1] >= counts[row] * 0.8:
        band_bottom += 1
    # Resampling can leave a gap in one ridge. Measure from the band's
    # center, since the strongest row can be either edge of the same rule.
    center = (band_top + band_bottom - 1) / 2
    if any(
        abs(int(other) + 1 - center) > 3
        and not band_top <= int(other) + 1 < band_bottom
        and counts[other] >= counts[row] * 0.9
        for other in candidates
    ):
        return None
    runs, _ = label(support[row])
    spans = [bounds[0] for bounds in find_objects(runs) if bounds is not None]
    longest = max(spans, key=lambda span: span.stop - span.start)
    length = longest.stop - longest.start
    if length < (right - left) * 0.35:
        return None
    thickness = band_bottom - band_top
    if thickness > max(5, round(height * 0.02)):
        # A tighter vertical crop can still contain one long, thin rule.
        if thickness > round(length * 0.005):
            return None
        profile = np.median(
            pixels[
                band_top - 1 : band_bottom + 1,
                left + longest.start : left + longest.stop,
            ],
            axis=1,
        )
        profile = profile - np.linspace(profile[0], profile[-1], len(profile))
        if -profile.min() > profile.max():
            profile = -profile
        slopes = np.diff(np.maximum(profile, 0))
        slopes = slopes[np.abs(slopes) > 2]
        # A second rise after the peak indicates competing rules.
        if np.any((slopes[:-1] < 0) & (slopes[1:] > 0)):
            return None
    # Keep short end decorations across small gaps, but do not extend the
    # nameplate to a detached portrait stroke on the same scanline.
    gap = (right - left) * 0.02
    spans = [
        span
        for span in spans
        if span.stop - span.start >= gap
        and span.stop >= longest.start - gap
        and span.start <= longest.stop + gap
    ]
    line_left = left + min(span.start for span in spans)
    line_right = left + max(span.stop for span in spans)
    return line_left, line_right, band_top, band_bottom


def _nameplate_bounds(
    image: Image.Image, box: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    """Tighten the name around strokes aligned with the divider's left edge."""
    left, top, right, bottom = box
    pixels = np.asarray(image.crop(box).convert("L"), dtype=np.int16)
    light = float(np.median(pixels)) < 128
    contrast = (
        pixels - minimum_filter(pixels, size=3)
        if light
        else maximum_filter(pixels, size=3) - pixels
    )
    foreground = (contrast >= 16) & (
        pixels >= np.median(pixels) + 32 if light else pixels <= np.median(pixels) - 32
    )
    components, _ = label(foreground, structure=np.ones((3, 3)))
    glyphs = [
        bounds
        for bounds in find_objects(components)
        if bounds is not None
        and bounds[0].stop - bounds[0].start >= 4
        and 1 <= bounds[1].stop - bounds[1].start <= (bottom - top) * 2
        and bounds[0].stop - bounds[0].start < (bottom - top) * 0.9
    ]
    anchors = [g for g in glyphs if g[1].start <= max(12, (right - left) * 0.06)]
    if not anchors:
        if (
            not any(
                g[1].stop - g[1].start <= (g[0].stop - g[0].start) * 3 for g in glyphs
            )
            and int(pixels.max()) - int(pixels.min()) >= 32
            and next(_isolated_speaker_strokes(pixels), None) is None
        ):
            # A wide empty band can contain scenery edges far from the name's
            # anchor. Preserve unanchored glyphs and uniformly faint labels.
            right = min(right, left + max(12, round((right - left) * 0.06)))
            return left, top, right, bottom
        return box
    anchor = max(anchors, key=lambda g: g[0].stop)
    baseline = anchor[0].stop
    tolerance = max(3.0, (bottom - top) * 0.15)
    # A detached lower mark can establish the baseline (for example in "?!").
    # Include the body directly above it and its neighbors on the same line.
    ay, ax = anchor
    mark_height = ay.stop - ay.start
    for gy, gx in anchors:
        if (
            gy.stop - gy.start > mark_height
            and 0 <= ay.start - gy.stop <= mark_height
            and max(ax.start, gx.start) < min(ax.stop, gx.stop)
        ):
            tolerance = max(tolerance, baseline - gy.stop)
    aligned = [g for g in glyphs if abs(g[0].stop - baseline) <= tolerance]
    aligned.sort(key=lambda g: g[1].start)
    gap = max(12, anchor[0].stop - anchor[0].start)
    group = [aligned[0]]
    group_right = aligned[0][1].stop
    for glyph in aligned[1:]:
        if glyph[1].start > group_right + gap:
            if anchor in group:
                break
            group.clear()
        group.append(glyph)
        group_right = max(group_right, glyph[1].stop)
    # Include detached dots/accents by padding the aligned glyph line vertically.
    padding = max(3, round((bottom - top) * 0.1))
    return (
        max(left, left + min(g[1].start for g in group) - padding),
        max(top, top + min(g[0].start for g in group) - padding),
        min(right, left + group_right + padding),
        min(bottom, top + max(g[0].stop for g in group) + padding),
    )


def _speaker_stroke_background(patch: np.ndarray, y: slice, x: slice) -> np.ndarray:
    rows = np.concatenate((patch[: y.start], patch[y.stop :]), axis=0)
    columns = np.concatenate((patch[:, : x.start], patch[:, x.stop :]), axis=1)
    if not rows.size or not columns.size:
        rows = columns = corners = patch
    else:
        corners = np.concatenate((rows[:, : x.start], rows[:, x.stop :]), axis=1)
    # A clipped stroke must not supply its own estimated background.
    background: np.ndarray = (
        np.median(columns, axis=1)[:, None]
        + np.median(rows, axis=0)[None, :]
        - np.median(corners)
    )
    return background


# Bounds in the original crop, component pixels, and minimum supported ink height.
_SpeakerStroke = tuple[slice, slice, np.ndarray, int]


def _isolated_speaker_strokes(pixels: np.ndarray) -> Iterator[_SpeakerStroke]:
    """Retain faint ink over smooth local background despite distant scenery."""
    height, width = pixels.shape
    for dark, contrast in enumerate(
        (
            pixels - minimum_filter(pixels, size=3),
            maximum_filter(pixels, size=3) - pixels,
        )
    ):
        components, _ = label(contrast >= 16, structure=np.ones((3, 3)))
        for index, bounds in enumerate(find_objects(components), start=1):
            if bounds is None:
                continue
            y, x = bounds
            h, w = y.stop - y.start, x.stop - x.start
            if h < 4 or not 1 <= w <= h * 3:
                continue
            top, left = max(0, y.start - 2 * h), max(0, x.start - 2 * h)
            patch = pixels[
                top : min(height, y.stop + 2 * h), left : min(width, x.stop + 2 * h)
            ]
            # Row/column medians tolerate ramps and stripes without treating
            # faint letters as part of the surrounding scene's brightness.
            background = _speaker_stroke_background(
                patch,
                slice(y.start - top, y.stop - top),
                slice(x.start - left, x.stop - left),
            )
            if np.mean(np.abs(patch - background) <= 2) < 0.8:
                continue
            residual = (
                pixels[bounds]
                - background[
                    y.start - top : y.stop - top, x.start - left : x.stop - left
                ]
            )
            ink = (
                np.abs(residual)
                if y.start == 0 or y.stop == height
                else (-residual if dark else residual)[components[bounds] == index]
            )
            if ink.max() >= 16:
                yield y, x, components[bounds] == index, 4


def detect_standalone_ellipsis_frame(
    image: object, *, dialogue_only: bool = False, layout_resolved: bool = False
) -> bool:
    """Detect three isolated dialogue-band dots without relying on OCR text."""
    if not isinstance(image, Image.Image):
        return False
    rgb = image.convert("RGB")
    if (
        not dialogue_only
        and not layout_resolved
        and (regions := resolve_ocr_regions(rgb)) is not None
    ):
        rgb = regions.dialogue.crop(rgb)
        dialogue_only = True
    width, height = rgb.size
    top = 0 if dialogue_only else min(height - 1, round(height * 0.38))
    bottom = (
        height if dialogue_only else min(height, max(top + 1, round(height * 0.88)))
    )
    pixels = np.asarray(rgb.crop((0, top, width, bottom)))
    brightness = pixels.min(axis=2)
    bright = (brightness >= 150) & (pixels.max(axis=2) - brightness <= 45)
    components, count = label(bright, structure=np.ones((3, 3)))
    if count != 3:
        return False
    dots = []
    for index in range(1, count + 1):
        ys, xs = np.nonzero(components == index)
        dot_width, dot_height = int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1
        area = len(xs)
        if (
            # Filled dots may lose a couple of edge pixels to rasterization.
            not is_filled_dot(dot_width, dot_height, area)
            or max(dot_width, dot_height) > max(4, pixels.shape[0] * 0.12)
        ):
            return False
        dots.append((float(xs.mean()), float(ys.mean()), dot_width, dot_height, area))
    dots.sort()
    scale = sum(max(dot[2], dot[3]) for dot in dots) / 3
    gaps = [dots[index + 1][0] - dots[index][0] for index in range(2)]
    return bool(
        max(dot[4] for dot in dots) <= 2 * min(dot[4] for dot in dots)
        and max(dot[1] for dot in dots) - min(dot[1] for dot in dots) <= scale * 0.5
        and all(1.5 * scale <= gap <= 4.5 * scale for gap in gaps)
        and max(gaps) <= 1.5 * min(gaps)
    )


def visible_speaker_span(
    image: Image.Image,
    boxes: Sequence[tuple[float, float, float, float]],
    expected_ink: InkThreshold | None = None,
) -> slice:
    """Trim unsupported outer tokens, keeping punctuation within a real name."""
    if not boxes:
        return slice(0, 0)
    first, last = len(boxes), -1
    bounds = [
        (math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom))
        for left, top, right, bottom in boxes
    ]
    candidates = list(enumerate(bounds))
    if any(
        right_left - left_right > min(left_bottom - left_top, right_bottom - right_top)
        for (_, left_top, left_right, left_bottom), (
            right_left,
            right_top,
            _,
            right_bottom,
        ) in pairwise(sorted(bounds))
    ):
        name_left, name_top, name_right, name_bottom = _nameplate_bounds(
            image, (0, 0, *image.size)
        )
        # A detached scenery box can surround the height of the name line.
        # Words within that line can have wide spacing or differently lit ink.
        candidates = [
            (i, (left, top, right, bottom))
            for i, (left, top, right, bottom) in candidates
            if not (
                (right <= name_left or left >= name_right)
                and top < name_top
                and bottom > name_bottom
            )
        ]
    strokes = (
        _speaker_strokes(image)
        if expected_ink is None
        else _speaker_foreground_strokes(image, expected_ink)
    )
    for y, x, ink, minimum_height in strokes:
        for i, (left, top, right, bottom) in candidates:
            if first <= i <= last:
                continue
            x0, x1 = max(left, x.start), min(right, x.stop)
            y0, y1 = max(top, y.start), min(bottom, y.stop)
            if x0 >= x1 or y1 - y0 < minimum_height:
                continue
            overlap = ink[y0 - y.start : y1 - y.start, x0 - x.start : x1 - x.start]
            if np.count_nonzero(overlap.any(axis=1)) >= minimum_height:
                first, last = min(first, i), max(last, i)
        if first == 0 and last == len(boxes) - 1:
            break
    return slice(first, last + 1)


def _speaker_foreground_strokes(
    image: Image.Image, expected_ink: InkThreshold
) -> Iterator[_SpeakerStroke]:
    # A name drawn like the body has the body's ink polarity. Wide surfaces
    # and components spanning the full strip belong to the scenery.
    components, _ = label(expected_ink.mask(image), structure=np.ones((3, 3)))
    for index, (y, x) in enumerate(find_objects(components), 1):
        height, width = y.stop - y.start, x.stop - x.start
        if 4 <= height <= image.height * 0.85 and width <= height * 3:
            yield y, x, components[y, x] == index, 4
    # Differently styled and faint nameplates can still supply local contrast.
    pixels = np.asarray(image.convert("L"), dtype=np.int16)
    for y, x, ink, minimum_height in _isolated_speaker_strokes(pixels):
        if y.start > 0 and y.stop < image.height:
            yield y, x, ink, minimum_height


def speaker_glyphs_visible(image: Image.Image) -> bool:
    return next(_speaker_strokes(image), None) is not None


def _speaker_strokes(image: Image.Image) -> Iterator[_SpeakerStroke]:
    pixels = np.asarray(image.convert("L"), dtype=np.int16)
    if np.ptp(pixels) < 16:
        return
    # Ink has background on both sides; a broad surface supplies only one edge.
    # shortcut: qualify fonts below 4px or 16 levels of contrast before widening this gate.
    stroke_width = 2
    while stroke_width <= max(2, pixels.shape[0] // 2):
        size = stroke_width + 1
        for contrast in (
            pixels - maximum_filter(minimum_filter(pixels, size=size), size=size),
            minimum_filter(maximum_filter(pixels, size=size), size=size) - pixels,
        ):
            components, _count = label(contrast >= 16, structure=np.ones((3, 3)))
            for index, bounds in enumerate(find_objects(components), start=1):
                if bounds is None:
                    continue
                height = bounds[0].stop - bounds[0].start
                width = bounds[1].stop - bounds[1].start
                clipped = bounds[0].start == 0 or bounds[0].stop == pixels.shape[0]
                minimum_height = max(4, stroke_width) - int(clipped)
                if (
                    height < minimum_height
                    or (
                        height < 2 * stroke_width - int(clipped)
                        and width > stroke_width
                    )
                    or width > height * 3
                ):
                    continue
                if width > 2 * height:
                    ys, xs = np.nonzero(components[bounds] == index)
                    slope = np.cov(xs, ys, bias=True)[0, 1] / np.var(xs)
                    # Shallow straight ridges can come from shelves and book edges.
                    if np.std(ys - slope * xs) < 1:
                        continue
                yield bounds[0], bounds[1], components[bounds] == index, minimum_height
        stroke_width *= 2
    yield from _isolated_speaker_strokes(pixels)
