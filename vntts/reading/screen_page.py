"""Recover a single text column inside the user's scene area."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import pairwise
from statistics import median

from PIL import Image

from vntts.dialog_capture import CapturedDialogFrame
from vntts.ocr.regions import DialogRegion
from vntts.ocr.result import OCRResult
from vntts.ocr.screen_text import ScreenTextDetection, TextLine
from vntts.reading.documents import PageLine
from vntts.reading.page_marker import line_marker
from vntts.reading.page_progress import visible_page_text, without_marker_glyph
from vntts.reading.page_punctuation import recover_punctuation
from vntts.reading.page_spacing import recover_word_spaces

_MIN_LINE_HEIGHT_RATIO = 0.78
_PARAGRAPH_GAP = 0.55


@dataclass(frozen=True)
class _PageLayout:
    image: Image.Image | None
    region: DialogRegion

    def horizontal(self, height: float) -> float:
        """Express a normalized line height in horizontal coordinates."""
        if self.image is None:
            return height
        return height * self.image.height / self.image.width

    def speaker_label(self, row: TextLine, following: TextLine) -> bool:
        # Only a separate, name-like line introducing quoted speech. Repeated
        # sentences and unlabelled quotations are independent occurrences.
        label = row.text.strip().removesuffix(":")
        if not (
            0 < len(label.split()) <= 4
            and any(c.isalpha() for c in label)
            and all(c.isalnum() or c in " -'’" for c in label)
        ):
            return False
        text = following.text.strip()
        if text.startswith(('"', "“", "«", "„", "「")):
            return True
        # A clipped opening quote also matters before merging adjacent boxes
        # or choosing the paragraph boundary for a possible speaker label.
        return self.image is not None and recover_punctuation(
            text, self.image, following.box, self.region
        ).startswith('"')


def _line_gap(before: DialogRegion, after: DialogRegion) -> float:
    return after.top - (before.top + before.height)


def _adjacent_prose(before: DialogRegion, after: DialogRegion) -> bool:
    height = min(before.height, after.height)
    overlap = min(before.left + before.width, after.left + after.width) - max(
        before.left, after.left
    )
    # A wrap can return to the margin, or start a little farther right
    # when OCR omits a leading ellipsis. Reject labels beside the column.
    return (
        after.left <= before.left + before.width / 4
        and height >= _MIN_LINE_HEIGHT_RATIO * (before.height + after.height) / 2
        and -0.25 * height <= _line_gap(before, after) <= _PARAGRAPH_GAP * height
        and overlap >= min(before.width, after.width) / 2
    )


def _column(rows: tuple[TextLine, ...], layout: _PageLayout) -> list[TextLine]:
    # A sidebar can have more rows than the page when only a heading is
    # visible. Use the longest line of prose, not the number of labels.
    anchor = max(rows, key=lambda row: len(row.text)).box
    inset = layout.horizontal(anchor.height) * 1.5
    center = anchor.left + anchor.width / 2
    # A centered heading may be the longest line while a new paragraph
    # is still appearing. Include the column it spans and its short labels.
    columns = {
        row.box.left
        for row in rows
        if row.box.width >= anchor.width * 0.5
        and row.box.left <= center <= row.box.left + row.box.width + inset
    }
    column: list[TextLine] = []
    for row in sorted(rows, key=lambda row: (row.box.top, row.box.left)):
        box = row.box
        aligned = any(abs(box.left - left) < inset for left in columns) or (
            box.width >= anchor.width * 0.4
            and abs(box.left + box.width / 2 - center) < inset
        )
        if aligned or (column and _adjacent_prose(column[-1].box, box)):
            column.append(row)
    return column


def _same_row(left: DialogRegion, right: DialogRegion, layout: _PageLayout) -> bool:
    height = min(left.height, right.height)
    overlap = min(left.top + left.height, right.top + right.height) - max(
        left.top, right.top
    )
    return (
        0 <= right.left - (left.left + left.width) <= layout.horizontal(height)
        and height >= _MIN_LINE_HEIGHT_RATIO * max(left.height, right.height)
        and overlap >= 0.8 * height
    )


def _adjacent_to(box: DialogRegion, other: DialogRegion) -> bool:
    before, after = (box, other) if box.top <= other.top else (other, box)
    return _adjacent_prose(before, after)


def _is_split_prose(
    left: TextLine,
    right: TextLine,
    box: DialogRegion,
    rows: tuple[TextLine, ...],
    layout: _PageLayout,
) -> bool:
    height = layout.horizontal(min(left.box.height, right.box.height))
    margin = min(height, (right.box.left - left.box.left) / 2)
    # An adjacent prose line can confirm that the gap is inside the column.
    # Rows on either side of a gutter do not cross it.
    if any(
        abs(other.box.left - box.left) < margin
        and other.box.left + other.box.width >= right.box.left + height / 2
        and _adjacent_to(box, other.box)
        for other in rows
    ):
        return True

    # A leading ellipsis after a complete sentence can confirm a split while
    # the wrap is still being typed. Another right-aligned row signals a gutter.
    return (
        left.text.rstrip()
        .rstrip("”’»\"')]」』")
        .endswith((".", "!", "?", "…", "。", "！", "？"))
        and right.text.lstrip().startswith(("…", "..."))
        and any(char.isalnum() for char in right.text)
        and not any(
            abs(other.box.left - right.box.left) <= height / 2
            and _adjacent_to(right.box, other.box)
            for other in rows
        )
    )


def _restore_rows(
    rows: tuple[TextLine, ...], layout: _PageLayout
) -> tuple[TextLine, ...]:
    restored: list[TextLine] = []
    for right in sorted(rows, key=lambda row: row.box.left):
        for i, left in enumerate(restored):
            if not _same_row(left.box, right.box, layout) or layout.speaker_label(
                left, right
            ):
                continue
            box = left.box.enclosing(right.box)
            if _is_split_prose(left, right, box, rows, layout):
                restored[i] = TextLine(
                    box,
                    f"{left.text.rstrip()} {right.text.lstrip()}",
                    min(left.confidence, right.confidence),
                )
                break
        else:
            restored.append(right)
    return tuple(restored)


def _page_column(
    detection: ScreenTextDetection,
    minimum: float,
    layout: _PageLayout,
) -> list[TextLine]:
    rows = tuple(
        row for row in detection.lines if row.text.strip() and row.confidence >= minimum
    )
    return _column(_restore_rows(rows, layout), layout) if rows else []


def recover_wrap(
    detection: ScreenTextDetection,
    image: Image.Image,
    region: DialogRegion,
    minimum: float,
    detect: Callable[[DialogRegion], ScreenTextDetection],
) -> ScreenTextDetection:
    """Look for a missed wrap at a different scale, keeping the original rows."""
    column = _page_column(detection, minimum, _PageLayout(image, region))
    if not column:
        return detection
    last = column[-1]
    box = last.box
    if box.width < region.width / 2 or not last.text.rstrip()[-1].isalnum():
        return detection

    # Allow the same overlap and spacing as the column selector. Restrict
    # recognition to the next line, so a loose box cannot replace earlier text.
    top = box.top + 0.75 * box.height
    bottom = min(region.top + region.height, box.top + 3 * box.height)
    if bottom - top < _MIN_LINE_HEIGHT_RATIO * box.height:
        return detection
    nearby = detect(DialogRegion(region.left, top, region.width, bottom - top))
    extra = tuple(
        row
        for row in nearby.lines
        if row.confidence >= minimum and _adjacent_prose(box, row.box)
    )
    return replace(detection, lines=detection.lines + extra) if extra else detection


def _paragraph_break(
    before: TextLine, after: TextLine, height: float, label: bool, layout: _PageLayout
) -> bool:
    if after.box.height < _MIN_LINE_HEIGHT_RATIO * height:
        return False
    # Short glyphs can shrink a box without adding a blank line. Require
    # the row centres to be farther apart than a normal wrap as well.
    gap = _line_gap(before.box, after.box)
    row_spacing = gap + (before.box.height + after.box.height) / 2
    return (
        label
        or (
            gap > height * _PARAGRAPH_GAP
            and row_spacing > height * (1 + _PARAGRAPH_GAP)
        )
        or (
            abs(after.box.left - before.box.left) > layout.horizontal(height) * 1.5
            and (
                after.box.left > before.box.left
                or not _adjacent_prose(before.box, after.box)
            )
        )
    )


def _page_frame(
    frame: CapturedDialogFrame, lines: tuple[PageLine, ...] = (), confidence: float = 0
) -> CapturedDialogFrame:
    # A blank viewport still belongs to the same page. It must neither
    # reset its progress nor allow OCR of a dialogue box underneath.
    result = OCRResult(
        "Narrator", "\n".join(visible_page_text(lines)), confidence, "screen-page", 1
    )
    return replace(
        frame,
        layout_id="screen-page",
        layout_kind="page",
        navigation_allowed=False,
        continue_point=None,
        silent_event_id=None,
        document=None,
        page_lines=lines,
        recognized_result=result,
    )


def select_page(
    frame: CapturedDialogFrame,
    detection: ScreenTextDetection | None,
    region: DialogRegion | None,
    minimum: float,
) -> CapturedDialogFrame:
    if detection is None or region is None:
        return _page_frame(frame)
    image = frame.canonical_image
    layout = _PageLayout(image, region)
    column = _page_column(detection, minimum, layout)
    if not column:
        return _page_frame(frame)
    height = median(row.box.height for row in column)
    labels = [layout.speaker_label(before, after) for before, after in pairwise(column)]
    breaks = [
        _paragraph_break(before, after, height, labels[i], layout)
        for i, (before, after) in enumerate(pairwise(column))
    ]
    lines: list[PageLine] = []
    for i, row in enumerate(column):
        clipped = (
            row.box.height < _MIN_LINE_HEIGHT_RATIO * height
            or row.box.top <= region.top
            or row.box.top + row.box.height >= region.top + region.height
        )
        text = row.text.strip()
        marker = None
        if image is not None and not clipped:
            if i == len(column) - 1:
                marker = line_marker(image, row.box, region)
                if marker is not None and marker.inside_text:
                    text = without_marker_glyph(text)
            previous = (
                column[i - 1]
                if i and not breaks[i - 1] and not lines[-1].clipped
                else None
            )
            text = recover_word_spaces(text, image, row.box, previous)
            text = recover_punctuation(text, image, row.box, region)
        turns_page = marker is not None and marker.turns_page
        lines.append(
            PageLine(
                text,
                row.box.top,
                row.box.height,
                clipped=clipped,
                page_turn_marker=turns_page,
                continuation_marker=marker is not None and not turns_page,
                starts_paragraph=i > 0 and breaks[i - 1],
                speaker_label=i < len(labels) and labels[i] and breaks[i],
                ends_paragraph=turns_page
                or (i < len(breaks) and breaks[i])
                or (
                    # With no following paragraph, a short line isolated at
                    # the top of an otherwise empty page can itself be a heading.
                    len(column) == 1
                    and row.box.top < region.top + region.height / 3
                    and row.box.width < region.width * 0.75
                    and row.text.rstrip().endswith((")", ":", "】", "）"))
                ),
            )
        )
    return _page_frame(frame, tuple(lines), min(row.confidence for row in column))
