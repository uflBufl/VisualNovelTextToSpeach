"""Find and recognize the newest entry on a scrolling Reverse: 1999 sheet."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

from vntts.ocr.layout import detect_standalone_ellipsis_frame
from vntts.ocr.regions import DialogRegion
from vntts.ocr.screen_text import AnecdoteKind, ScreenTextDetection, TextLine


@dataclass(frozen=True)
class AnecdoteParagraph:
    lines: tuple[DialogRegion, ...] = ()
    kind: AnecdoteKind = "narration"
    covered: bool = False

    def recognize(
        self,
        read_lines: Callable[[tuple[DialogRegion, ...]], tuple[TextLine, ...]],
    ) -> ScreenTextDetection:
        if self.kind == "ellipsis":
            lines = tuple(TextLine(box, "...", 100) for box in self.lines)
        else:
            lines = read_lines(self.lines) if self.lines else ()
            # Dropping an unreadable row could turn the first words into a name
            # or let an incomplete reply advance the page.
            if len(lines) != len(self.lines):
                lines = ()
        return ScreenTextDetection(
            lines, anecdote=self.kind, anecdote_covered=self.covered
        )


def _confirmation_box(
    green: np.ndarray,
    start: int,
    end: int,
    width: int,
    x: int,
    y: int,
    image: Image.Image,
) -> DialogRegion | None:
    # The result is a single line centered on a tinted strip. A choice
    # button can also be centered, so the script must verify the OCR text.
    row = green[start:end]
    ink = np.flatnonzero((row < 132).any(axis=0))
    margin = round(width * 0.025)
    if (
        not ink.size
        or ink[0] < margin
        or abs(int(ink[0] + ink[-1]) - row.shape[1]) > margin
    ):
        return None
    for edge in (row[:, :margin], row[:, -margin:]):
        if not 155 < np.median(edge) < 210:
            return None
    pad = round(width * 0.003)
    return DialogRegion(
        (x + int(ink[0]) - pad) / image.width,
        (y + start - pad) / image.height,
        (int(ink[-1] - ink[0]) + 1 + 2 * pad) / image.width,
        (end - start + 2 * pad) / image.height,
    )


def _filmstrip_edge(strip: Image.Image, width: int) -> bool:
    # Reflections move across the photograph and its spine. The sprocket
    # holes stay evenly spaced and lighter than the gaps on either side.
    light = np.asarray(strip.convert("L")).mean(axis=1)
    pitch = 0.027 * width
    half = round(pitch / 2)
    gaps = np.maximum(light[: -2 * half], light[2 * half :])
    peaks = np.flatnonzero(light[half:-half] > gaps + 20)
    centers = [
        band.mean()
        for band in np.split(peaks, np.flatnonzero(np.diff(peaks) > 2) + 1)
        if 0.004 * width <= len(band) <= 0.013 * width
    ]
    return bool(np.count_nonzero(abs(np.diff(centers) - pitch) < 0.004 * width) >= 4)


def _sheet_visibility(
    image: Image.Image, left: int, width: int
) -> tuple[int, bool] | None:
    # The paper has two unobstructed white margins. Locate their common
    # vertical extent instead of assuming a particular title bar or letterbox.
    def strip(x: float) -> Image.Image:
        start = left + round(width * x)
        return image.crop((start, 0, start + round(width * 0.006), image.height))

    margins = [np.asarray(strip(x).convert("L")).mean(axis=1) for x in (0.338, 0.934)]
    paper = np.flatnonzero(np.minimum(*margins) > 190)
    if not paper.size:
        return None
    sheet = max(
        np.split(paper, np.flatnonzero(np.diff(paper) > 0.01 * width) + 1), key=len
    )
    top, bottom = int(sheet[0]), int(sheet[-1]) + 1
    if not 0.37 * width <= bottom - top <= 0.43 * width:
        return None
    covered = bottom - top < 0.41 * width
    if covered:
        # The end overlay covers the lower right corner while old text
        # stays on the page. Require the full opposing paper margin.
        if not (margins[0][bottom : top + round(width * 0.41)] > 190).all() or (
            top + round(width * 0.41) > image.height
        ):
            return None
        bottom = top + round(width * 0.41)
    # The date card can sit on a pale letter and cover part of the binding.
    # Sample the card's interior and the exposed majority of the binding.
    middle = slice(top + width // 10, bottom - width // 10)
    edge = strip(0.043)
    if _filmstrip_edge(edge.crop((0, middle.start, edge.width, middle.stop)), width):
        return top, not covered
    # Moving highlights can wash out part of the date card. Look for its
    # warm paper across a substantial portion of the strip, not its mean tint.
    card = np.asarray(strip(0.20))[middle].astype(np.int16)
    warm = card[:, :, 0] > card[:, :, 2] + 25
    binding = np.asarray(strip(0.32).convert("L"))[middle]
    if (
        warm.mean() < 0.25
        or card[:, :, 1].mean() <= 125
        or (binding < 100).mean() < 0.25
    ):
        return None
    return top, not covered and np.median(binding) < 100


def anecdote_paragraph(
    image: Image.Image, allowed: DialogRegion
) -> AnecdoteParagraph | None:
    """Return None outside the layout, an empty entry while it is unreadable."""
    width = min(image.width, round(image.height * 16 / 9))
    if width < 480:
        return None
    left = (image.width - width) // 2
    sheet = _sheet_visibility(image, left, width)
    if sheet is None:
        return None
    top, visible = sheet

    # Work in units of the game's 16:9 canvas width. The moving scroll bar,
    # continue indicator, date card and window controls are outside this column.
    x = left + round(0.348 * width)
    y = top + round(0.006 * width)
    right = left + round(0.925 * width)
    bottom = top + round(0.397 * width)
    column = image.crop((x, y, right, bottom))
    green = np.asarray(column.getchannel("G"))
    if not visible:
        # A copper flourish from the end overlay can merge with the last
        # line's descenders. Its red channel stays bright over the paper.
        corner = np.s_[-round(width * 0.05) :, -round(width * 0.18) :]
        green = green.copy()
        green[corner] = np.maximum(
            green[corner], np.asarray(column.getchannel("R"))[corner]
        )
    # Both grey and coloured speaker labels have a filled background, unlike
    # the body glyphs. The location banner is a wide inverted line.
    label = green[:, round(width * 0.009) : round(width * 0.028)]
    filled = (label < 185).mean(axis=1) > 0.85
    ink = green < 132
    rows = np.flatnonzero((ink.sum(axis=1) >= max(2, width // 800)) | filled)
    if not rows.size:
        return AnecdoteParagraph()
    # Rounding at fractional scales can leave a gap above a descender.
    bands = np.split(
        rows, np.flatnonzero(np.diff(rows) > max(2, round(0.002 * width))) + 1
    )
    # A wrap can leave just punctuation on a row. High quotes and baseline
    # dots have no ink between them, but fit inside one glyph height.
    spans: list[tuple[int, int]] = []
    for band in bands:
        start, end = int(band[0]), int(band[-1]) + 1
        if spans and end - spans[-1][0] <= round(0.013 * width):
            start, _ = spans.pop()
        spans.append((start, end))
    lines: list[DialogRegion] = []
    previous = None
    speaker = False
    for start, end in reversed(spans):
        height = end - start
        if height > 0.026 * width:
            break  # Illustration
        if not lines:
            confirmation = _confirmation_box(green, start, end, width, x, y, image)
            if confirmation is not None:
                if not visible or not allowed.contains(confirmation):
                    return AnecdoteParagraph()
                return AnecdoteParagraph((confirmation,), "confirmation")
        banner = ink[start:end].mean() > 0.6
        badge = not banner and filled[start:end].mean() > 0.6
        if badge:
            if not lines:
                return AnecdoteParagraph()
            if previous is not None and previous - end > 0.02 * width:
                break
            speaker = True
        elif previous is not None and (banner or previous - start > 0.022 * width):
            break  # Wrapped lines are closer together than consecutive entries.
        elif previous is not None and previous - end > 0.012 * width:
            # A stray edge of the preceding illustration can be within a
            # line's pitch, but is separated by much more than a line gap.
            break
        pixels = green[start:end] < (85 if badge else 132)
        columns = np.flatnonzero(pixels.any(axis=0))
        if not columns.size or columns[0] > 0.025 * width:
            return AnecdoteParagraph()
        pad = 0 if badge or banner else round(width * 0.002)
        first, last = y + start - pad, y + end + pad
        extent = min(green.shape[1], int(columns[-1]) + 1 + round(width * 0.004))
        box = DialogRegion(
            x / image.width,
            first / image.height,
            extent / image.width,
            (last - first) / image.height,
        )
        # A clipped name or continuation must not turn into a different line.
        if not allowed.contains(box):
            return AnecdoteParagraph()
        if banner:
            # The location is light text centered on a wide dark strip.
            # Recognizing all the empty space can merge words as the strip
            # moves by a pixel. Exclude the paper and the antialiased edges.
            inset = max(1, height // 10)
            lo, hi = int(columns[0]) + inset, int(columns[-1]) + 1 - inset
            core = green[start + inset : end - inset, lo:hi]
            glyphs = np.flatnonzero((core > 155).any(axis=0))
            if not glyphs.size:
                return AnecdoteParagraph()
            left = max(lo, lo + int(glyphs[0]) - height // 2)
            right = min(hi, lo + int(glyphs[-1]) + 1 + height // 2)
            box = DialogRegion(
                (x + left) / image.width,
                box.top,
                (right - left) / image.width,
                box.height,
            )
        lines.append(box)
        if badge or banner:
            break
        previous = start
    if visible and not speaker and len(lines) == 1 and lines[0].width < 0.04:
        # The newest pause can occupy exactly the same pixels after a scroll.
        # Keep adjacent standalone dot rows as evidence of distinct entries.
        def dots(box: DialogRegion) -> bool:
            return detect_standalone_ellipsis_frame(
                ImageOps.invert(box.crop(image).convert("L")), dialogue_only=True
            )

        if dots(lines[0]):
            last_start = spans[-1][0]
            pad = round(width * 0.002)
            for start, end in reversed(spans[:-1]):
                if not 0.024 * width <= last_start - start <= 0.032 * width:
                    break
                if ink[start:end, round(lines[0].width * image.width) :].any():
                    break
                row = DialogRegion(
                    lines[0].left,
                    (y + start - pad) / image.height,
                    lines[0].width,
                    (end - start + 2 * pad) / image.height,
                )
                if not allowed.contains(row) or not dots(row):
                    break
                lines.append(row)
                last_start = start
            return AnecdoteParagraph(tuple(reversed(lines)), "ellipsis")
    return AnecdoteParagraph(
        tuple(reversed(lines)),
        "dialogue" if speaker else "narration",
        covered=not visible,
    )
