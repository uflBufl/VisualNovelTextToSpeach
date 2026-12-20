"""Shared lookup keys for stored dialogue and OCR observations."""

import re
import unicodedata

from vntts.dialog import is_symbol_only_text, symbol_text_key
from vntts.story_text_matching import prepare_text


def normalized(value: object) -> str:
    if is_symbol_only_text(value):
        return ""
    # OCR engines disagree on whether an apostrophe is straight, curly, or a
    # word boundary. Treat every form as a boundary so captured ``it's`` and
    # ``it’s`` compare identically.
    return " ".join(re.findall(r"\w+", str(value).casefold()))


def exact(value: object) -> str:
    if is_symbol_only_text(value):
        return symbol_text_key(str(value))
    return " ".join(unicodedata.normalize("NFKC", str(value)).split()).casefold()


def projection(text: object) -> str:
    """Fold Latin diacritics for candidate retrieval."""
    return prepare_text(text).key
