"""OCR similarity and source coverage; neither grants story-position authority."""

import re
import unicodedata
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

_ASCII_WORDS = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class MatchingText:
    key: str
    alphanumeric_length: int
    letter_ellipsis: bool = False


@dataclass(frozen=True)
class TextEvidence:
    distance: int
    complete: bool
    prefix_distance: int | None
    covered_characters: int
    prefix_ends_at_boundary: bool = False


def fold_latin_diacritics(value: str) -> str:
    result = []
    latin = False
    for character in unicodedata.normalize("NFD", value):
        if unicodedata.category(character).startswith("M"):
            if not latin:
                result.append(character)
        else:
            latin = "LATIN" in unicodedata.name(character, "")
            result.append(character)
    return unicodedata.normalize("NFC", "".join(result))


def is_letter_ellipsis(text: str) -> bool:
    """Recognize a single letter and a full ellipsis after NFKC normalization."""
    return len(text) >= 4 and text[0].isalpha() and text[1:].lstrip() == "..."


def prepare_text(value: object) -> MatchingText:
    normalized = unicodedata.normalize("NFKC", str(value)).casefold()
    if normalized.isascii():
        key = " ".join(_ASCII_WORDS.findall(normalized))
        length = len(key) - key.count(" ")
    else:
        folded = fold_latin_diacritics(normalized)
        key = " ".join(
            "".join(
                character
                if character.isalnum()
                or unicodedata.category(character).startswith("M")
                else " "
                for character in folded
            ).split()
        )
        length = sum(character.isalnum() for character in key)
    return MatchingText(
        key,
        length,
        letter_ellipsis=length == 1 and is_letter_ellipsis(normalized.strip()),
    )


def edit_budget(text: MatchingText) -> int:
    return max(int(text.alphanumeric_length >= 3), len(text.key) // 20)


def retrieval_distance(observed: MatchingText) -> int:
    # n-m <= floor(n/20) bounds accepted source edits by floor(m/19).
    # Include short-text tolerance and the competing-candidate margin.
    return max(4, (len(observed.key) + 1) // 19 + 2)


def _covers_source(actual: str, source: str, distance: int) -> bool:
    if not distance:
        return True
    # Reject if ANY optimal alignment can omit a source endpoint.
    return all(
        Levenshtein.distance(actual, end_removed, score_cutoff=distance - 1) >= distance
        for end_removed in (source[1:], source[:-1])
    )


def compare_text(
    observed: MatchingText, canonical: MatchingText, limit: int | None = None
) -> TextEvidence:
    if limit is None:
        limit = max(4, edit_budget(canonical) + 1)
    if limit < 0:
        raise ValueError("The edit limit must be nonnegative")
    actual, source = observed.key, canonical.key
    distance = Levenshtein.distance(actual, source, score_cutoff=limit)
    if not actual or not source:
        return TextEvidence(distance, False, None, 0)
    if distance == 0:
        # A lone letter and a complete hesitation share a search key. The
        # letter alone cannot authorize either playback or a prefix reservation.
        if observed.letter_ellipsis != canonical.letter_ellipsis:
            return TextEvidence(0, False, None, 0)
        return TextEvidence(0, True, None, canonical.alphanumeric_length)

    complete = distance <= limit and _covers_source(actual, source, distance)
    prefix_limit = min(limit, edit_budget(observed))
    prefixes = []
    for end in range(
        max(1, len(actual) - prefix_limit),
        min(len(source) - 1, len(actual) + prefix_limit) + 1,
    ):
        if source[end - 1].isspace():
            continue
        prefix = source[:end]
        cost = Levenshtein.distance(actual, prefix, score_cutoff=prefix_limit)
        if cost > prefix_limit or not _covers_source(actual, prefix, cost):
            continue
        # An extra observed tail is noise, not evidence of a growing source tail.
        if (
            cost
            and Levenshtein.distance(actual[:-1], prefix, score_cutoff=cost - 1) < cost
        ):
            continue
        prefixes.append((cost, -end))
    if not prefixes:
        return TextEvidence(
            distance, complete, None, canonical.alphanumeric_length if complete else 0
        )
    prefix_distance, negative_end = min(prefixes)
    end = -negative_end
    return TextEvidence(
        distance,
        complete,
        prefix_distance,
        canonical.alphanumeric_length
        if complete
        else sum(character.isalnum() for character in source[:end]),
        source[end].isspace(),
    )
