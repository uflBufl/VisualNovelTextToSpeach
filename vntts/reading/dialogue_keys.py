"""Shared lookup keys for stored dialogue and OCR observations."""

import re
import unicodedata

from vntts.dialog import is_symbol_only_text, symbol_text_key
from vntts.story_text_matching import is_letter_ellipsis, prepare_text

_WORDS = re.compile(r"\w+")


def normalized(value: object) -> str:
    if is_symbol_only_text(value):
        return ""
    # OCR engines disagree on whether an apostrophe is straight, curly, or a
    # word boundary. Treat every form as a boundary so captured ``it's`` and
    # ``it’s`` compare identically.
    return " ".join(_WORDS.findall(str(value).casefold()))


def after_prefix(text: str, prefix: str) -> str | None:
    """Skip the normalized words of a retained box, preserving new punctuation."""
    folded = text.casefold()
    words = _WORDS.finditer(folded)
    for expected in prefix.split():
        word = next(words, None)
        if word is None or word[0] != expected:
            return None
    first = next(words, None)
    return folded[first.start() :] if first is not None else ""


def exact(value: object) -> str:
    if is_symbol_only_text(value):
        return symbol_text_key(str(value))
    return " ".join(unicodedata.normalize("NFKC", str(value)).split()).casefold()


def visible(value: object) -> str:
    """OCR may join a single letter to its ellipsis as the text settles."""
    key = exact(value)
    if len(key) == 5 and is_letter_ellipsis(key):
        return key[0] + "..."
    return key


def projection(text: object) -> str:
    """Fold Latin diacritics for candidate retrieval."""
    return prepare_text(text).key
