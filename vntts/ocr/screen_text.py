"""Text from a single frame, shared by OCR, game layouts and readers."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real
from typing import Literal

from vntts.ocr.regions import DialogRegion


@dataclass(frozen=True)
class TextLine:
    """Frame-relative normalized geometry and recognition confidence in 0..100."""

    box: DialogRegion
    text: str
    confidence: float

    def __post_init__(self) -> None:
        if not isinstance(self.box, DialogRegion) or not isinstance(self.text, str):
            raise ValueError("Text lines require a normalized box and text")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, Real)
            or not math.isfinite(self.confidence)
            or not 0 <= self.confidence <= 100
        ):
            raise ValueError(
                "Text line confidence must be finite and between 0 and 100"
            )


type AnecdoteKind = Literal["dialogue", "narration", "confirmation", "ellipsis"]


@dataclass(frozen=True)
class ScreenTextDetection:
    lines: tuple[TextLine, ...]
    dialogue_text_present: bool = False
    # One ordered entry. In dialogue the first line is the speaker label.
    anecdote: AnecdoteKind | None = None

    # The chapter end may overlap a readable line but is never a click target.
    anecdote_covered: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.lines, tuple) or not all(
            isinstance(line, TextLine) for line in self.lines
        ):
            raise ValueError(
                "Screen text detection requires an immutable tuple of lines"
            )
        if type(self.dialogue_text_present) is not bool:
            raise ValueError("Dialogue text presence must be a boolean")
        if self.anecdote not in (
            None,
            "narration",
            "dialogue",
            "confirmation",
            "ellipsis",
        ):
            raise ValueError("Invalid anecdote entry type")


@dataclass(frozen=True)
class TextBlock:
    lines: tuple[TextLine, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.lines, tuple)
            or not self.lines
            or not all(isinstance(line, TextLine) for line in self.lines)
        ):
            raise ValueError("Text blocks require a nonempty tuple of lines")

    @property
    def box(self) -> DialogRegion:
        left = min(line.box.left for line in self.lines)
        top = min(line.box.top for line in self.lines)
        right = max(line.box.left + line.box.width for line in self.lines)
        bottom = max(line.box.top + line.box.height for line in self.lines)
        return DialogRegion(left, top, right - left, bottom - top)

    @property
    def text(self) -> str:
        return " ".join(line.text for line in self.lines)


def center_in_region(box: DialogRegion, region: DialogRegion) -> bool:
    x, y = box.left + box.width / 2, box.top + box.height / 2
    return (
        region.left <= x <= region.left + region.width
        and region.top <= y <= region.top + region.height
    )


def group_text_lines(lines: Iterable[TextLine]) -> tuple[TextBlock, ...]:
    """Group neighboring, similarly sized lines without screen-position rules."""

    def position(line: TextLine) -> tuple[float, float]:
        return line.box.top, line.box.left

    groups: list[list[TextLine]] = []
    for line in sorted(lines, key=position):
        neighbors = [
            group
            for group in groups
            if any(_neighbor(item.box, line.box) for item in group)
        ]
        if not neighbors:
            groups.append([line])
            continue
        neighbors[0].append(line)
        for group in neighbors[1:]:
            neighbors[0].extend(group)
            groups.remove(group)
    return tuple(TextBlock(tuple(sorted(group, key=position))) for group in groups)


def _neighbor(a: DialogRegion, b: DialogRegion) -> bool:
    height = min(a.height, b.height)
    if max(a.height, b.height) > 1.7 * height:
        return False
    if a.top > b.top:
        a, b = b, a
    gap = b.top - (a.top + a.height)
    overlap = min(a.left + a.width, b.left + b.width) - max(a.left, b.left)
    return -0.25 * height <= gap <= 1.8 * height and (
        overlap >= 0.35 * min(a.width, b.width) or abs(a.left - b.left) <= 0.75 * height
    )
