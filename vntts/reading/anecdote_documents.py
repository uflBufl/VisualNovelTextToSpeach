"""Confirm an opened anecdote document against the visible part of its text."""

from collections.abc import Iterable
from difflib import SequenceMatcher

from vntts.ocr.detection import TextLine
from vntts.reading.anecdote_actions import AnecdoteDocument


def _letters(text: str) -> str:
    return "".join(char for char in text.casefold() if char.isalnum())


def _matches_body(excerpt: str, document: AnecdoteDocument) -> bool:
    return (
        SequenceMatcher(None, excerpt, _letters(document.text), autojunk=False)
        .find_longest_match()
        .size
        >= 24
    )


def visible_document(
    documents: tuple[AnecdoteDocument, ...],
    lines: Iterable[TextLine],
    minimum_confidence: float,
    *,
    current: AnecdoteDocument | None = None,
) -> AnecdoteDocument | None:
    """A title or an illustration alone cannot authorize reading hidden text."""
    visible = [
        _letters(line.text)
        for line in sorted(lines, key=lambda line: (line.box.top, line.box.left))
        if line.confidence >= minimum_confidence
    ]
    matches = []
    for document in documents:
        title = _letters(document.title)
        if not title or title not in visible:
            continue
        # A letter is scrollable. Require a distinctive run of body text below
        # the heading, allowing OCR errors elsewhere and different line breaks.
        excerpt = "".join(visible[visible.index(title) + 1 :])
        if _matches_body(excerpt, document):
            matches.append(document)
    if len(matches) == 1:
        return matches[0]
    if (
        current is not None
        and current in documents
        and _matches_body("".join(visible), current)
    ):
        return current
    return None
