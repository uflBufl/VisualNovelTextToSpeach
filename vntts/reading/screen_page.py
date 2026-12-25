"""Recover a single text column inside the user's scene area."""

from dataclasses import replace
from itertools import pairwise
from statistics import median

from vntts.dialog_capture import CapturedDialogFrame
from vntts.ocr.regions import DialogRegion
from vntts.ocr.result import OCRResult
from vntts.ocr.screen_text import ScreenTextDetection, TextLine
from vntts.reading.documents import PageLine
from vntts.reading.page_progress import visible_page_text


def _column(rows: tuple[TextLine, ...]) -> list[TextLine]:
    # A sidebar can have more rows than the page when only a heading is
    # visible. Use the longest line of prose, not the number of labels.
    anchor = max(rows, key=lambda row: len(row.text)).box
    inset = anchor.height * 1.5
    center = anchor.left + anchor.width / 2
    # A centered heading may be the longest line while a new paragraph
    # is still appearing. Include the column it spans and its short labels.
    columns = {
        row.box.left
        for row in rows
        if row.box.width >= anchor.width * 0.5
        and row.box.left <= center <= row.box.left + row.box.width + inset
    }
    return sorted(
        (
            row
            for row in rows
            if any(abs(row.box.left - left) < inset for left in columns)
            or (
                row.box.width >= anchor.width * 0.4
                and abs(row.box.left + row.box.width / 2 - center) < inset
            )
        ),
        key=lambda row: (row.box.top, row.box.left),
    )


def _speaker_label(row: TextLine, following: TextLine) -> bool:
    # Only a separate, name-like line introducing quoted speech. Repeated
    # sentences and unlabelled quotations are independent occurrences.
    label = row.text.strip().removesuffix(":")
    return (
        following.text.lstrip().startswith(('"', "“", "«", "„", "「"))
        and 0 < len(label.split()) <= 4
        and any(c.isalpha() for c in label)
        and all(c.isalnum() or c in " -'’" for c in label)
    )


def _paragraph_break(
    before: TextLine, after: TextLine, height: float, label: bool
) -> bool:
    if after.box.height < 0.78 * height:
        return False
    gap = after.box.top - before.box.top - before.box.height
    return (
        gap > height * 0.55
        or abs(after.box.left - before.box.left) > height * 1.5
        or label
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
    rows = tuple(
        row for row in detection.lines if row.text.strip() and row.confidence >= minimum
    )
    if not rows:
        return _page_frame(frame)
    column = _column(rows)
    height = median(row.box.height for row in column)
    labels = [_speaker_label(before, after) for before, after in pairwise(column)]
    breaks = [
        _paragraph_break(before, after, height, labels[i])
        for i, (before, after) in enumerate(pairwise(column))
    ]
    lines = tuple(
        PageLine(
            row.text.strip(),
            row.box.top,
            row.box.height,
            starts_paragraph=i > 0 and breaks[i - 1],
            speaker_label=i < len(labels) and labels[i] and breaks[i],
            ends_paragraph=(i < len(breaks) and breaks[i])
            or (
                # With no following paragraph, a short line isolated at
                # the top of an otherwise empty page can itself be a heading.
                len(column) == 1
                and row.box.top < region.top + region.height / 3
                and row.box.width < region.width * 0.75
                and row.text.rstrip().endswith((")", ":", "】", "）"))
            ),
            clipped=(
                row.box.height < 0.78 * height
                or row.box.top <= region.top
                or row.box.top + row.box.height >= region.top + region.height
            ),
        )
        for i, row in enumerate(column)
    )
    return _page_frame(frame, lines, min(row.confidence for row in column))
