"""Interpret recognized words, dialogue lines and speaker names."""

import re
from collections.abc import Iterator, Sequence
from itertools import pairwise
from typing import Protocol

import numpy as np
from PIL import Image

from vntts.dialog import (
    MAX_CHARACTER_NAME_LENGTH,
    is_probable_character_name,
    parse_dialog,
)
from vntts.ocr.result import OcrData, OCRLine, default_minimum_ocr_confidence


class VoiceRegistry(Protocol):
    def resolve_closest_character(self, text: str) -> str | None: ...


def recognize_speaker_from_data(
    data: OcrData,
    voice_registry: VoiceRegistry | None = None,
    *,
    image_width: int | None = None,
    image_height: int | None = None,
) -> tuple[str, OCRLine] | None:
    if not has_ocr_geometry(data):
        return None
    lines = extract_ocr_lines(data)[:6]

    if voice_registry is not None:
        for line in lines:
            if len(line.text) > MAX_CHARACTER_NAME_LENGTH:
                continue
            character = voice_registry.resolve_closest_character(line.text)
            if character is not None and _has_dialog_below(line, lines):
                return character, line

    candidates = []
    for position, line in enumerate(lines[:-1]):
        if len(line.text) > MAX_CHARACTER_NAME_LENGTH:
            continue
        if _normalize_unknown_nameplate(
            line.text
        ) != "???" and not is_probable_character_name(line.text):
            continue
        if image_height is not None and line.top > image_height * 0.6:
            continue

        dialog_lines = [
            candidate
            for candidate in lines[position + 1 :]
            if candidate.top > line.bottom
        ]
        if image_width is not None:
            if line.right - line.left > image_width * 0.45:
                continue
            dialog_lines = [
                candidate
                for candidate in dialog_lines
                if abs(line.left - candidate.left) <= image_width * 0.15
            ]
        if not dialog_lines:
            continue
        first_dialog_line = dialog_lines[0]
        # Short, complete lines such as ``This ...``, ``No.`` or ``...`` are
        # common in visual novels. Geometry already proves that this line sits
        # below a plausible nameplate; requiring twelve characters here loses
        # those lines before the checksum-bound sequence matcher can see them.
        if len(first_dialog_line.text.strip()) < 3:
            continue

        score = len(first_dialog_line.text)
        if len(line.text.split()) == 1 and line.text.istitle():
            score += 100
        score -= position
        candidates.append((score, line))

    if not candidates:
        return None
    _score, speaker_line = max(candidates, key=lambda candidate: candidate[0])
    character = _normalize_unknown_nameplate(speaker_line.text)
    # The game's ``???`` nameplate is consistently read as ``22``. Keep this
    # normalization local to the geometrically isolated label; other numbers pass.
    return character, speaker_line


def _normalize_unknown_nameplate(text: str) -> str:
    value = text.strip()
    glyphs = "".join(value.split()).replace("？", "?")
    # Tesseract reads the game's ``???`` as 22, 22?, or 2???; do not turn
    # ordinary numeric NPC labels such as 6 or 37 into an unknown speaker.
    if value == "22" or (
        2 <= len(glyphs) <= 4 and "?" in glyphs and set(glyphs) <= {"2", "?"}
    ):
        return "???"
    return value


def is_speaker_ocr_noise(
    text: str,
    confidence: float,
    minimum_confidence: float = default_minimum_ocr_confidence,
) -> bool:
    name = _normalize_unknown_nameplate(" ".join(text.split()))
    if not name or name == "???":
        return False
    if not any(character.isalnum() for character in name):
        return True
    # Low confidence alone cannot distinguish an unusual name from scenery.
    return confidence < minimum_confidence and any(
        not any(character.isalnum() for character in word) for word in name.split()
    )


def normalize_recognized_speaker(
    text: str, voice_registry: VoiceRegistry | None = None
) -> str:
    character = _normalize_unknown_nameplate(" ".join(text.split())) or "Narrator"
    if voice_registry is not None and character != "Narrator":
        return voice_registry.resolve_closest_character(character) or character
    return character


def _has_dialog_below(speaker_line: OCRLine, lines: Sequence[OCRLine]) -> bool:
    return any(line.top > speaker_line.bottom and len(line.text) >= 3 for line in lines)


def has_ocr_geometry(data: OcrData) -> bool:
    return {
        "block_num",
        "par_num",
        "line_num",
        "left",
        "top",
        "width",
        "height",
    }.issubset(data)


def normalize_dialogue_ocr_text(
    text: str, data: OcrData, image: Image.Image, language: str
) -> str:
    # The explicit dialogue rectangle supplies layout authority. Keep
    # one-letter words and punctuation instead of nameplate/UI heuristics.
    text = " ".join(line.strip() for line in text.splitlines()).strip()
    words = recognized_words(data)
    cleaned = _trim_trailing_ocr_noise(words)
    if len(cleaned) < len(words):
        text = " ".join(word for word, _confidence in cleaned)
    return recover_initial_pronoun(text, data, image, language)


def calculate_ocr_confidence(data: OcrData) -> float:
    weighted_confidence = 0.0
    total_weight = 0
    for text, confidence in _trim_trailing_ocr_noise(recognized_words(data)):
        weight = max(1, sum(character.isalnum() for character in text))
        weighted_confidence += confidence * weight
        total_weight += weight
    return weighted_confidence / total_weight if total_weight else 0.0


_WordBox = tuple[str, int, int, int, int]


def words_by_line(data: OcrData) -> Iterator[list[_WordBox]]:
    grouped_words: dict[tuple[object, object, object], list[_WordBox]] = {}
    for position, raw_text in enumerate(data.get("text", [])):
        if not isinstance(raw_text, str):
            continue
        text = raw_text.strip()
        if not text:
            continue
        try:
            left = data["left"][position]
            top = data["top"][position]
            width = data["width"][position]
            height = data["height"][position]
            block = data["block_num"][position]
            paragraph = data["par_num"][position]
            line = data["line_num"][position]
        except IndexError:
            continue
        if not (
            isinstance(left, int)
            and isinstance(top, int)
            and isinstance(width, int)
            and isinstance(height, int)
        ):
            continue
        key = (
            block,
            paragraph,
            line,
        )
        try:
            words = grouped_words.setdefault(key, [])
        except TypeError:
            continue
        words.append((text, left, top, width, height))
    yield from grouped_words.values()


def extract_ocr_lines(data: OcrData) -> list[OCRLine]:
    lines = []
    for words in words_by_line(data):
        left = min(word[1] for word in words)
        top = min(word[2] for word in words)
        right = max(word[1] + word[3] for word in words)
        bottom = max(word[2] + word[4] for word in words)
        lines.append(
            OCRLine(
                text=" ".join(word[0] for word in words),
                left=left,
                top=top,
                right=right,
                bottom=bottom,
            )
        )
    return sorted(lines, key=lambda line: (line.top, line.left))


def _split_initial(word: _WordBox, image: Image.Image) -> list[_WordBox] | None:
    """Split a single OCR box only across a visible word-sized space."""
    text, x, y, width, height = word
    if not (0 <= x < x + width <= image.width and 0 <= y < y + height <= image.height):
        return None
    ink = np.asarray(image.crop((x, y, x + width, y + height))) < 128
    columns = np.flatnonzero(ink.any(axis=0))
    gaps = np.flatnonzero(np.diff(columns) > 1)
    if not gaps.size:
        return None
    start = int(columns[0])
    end = int(columns[gaps[0]]) + 1
    following = int(columns[gaps[0] + 1])
    rows = np.flatnonzero(ink[:, start:end].any(axis=1))
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    if following - end < (bottom - top) / 3:
        return None
    return [
        (text[0], x + start, y + top, end - start, bottom - top),
        (text[1:], x + following, y, width - following, height),
    ]


def _split_quoted_initial(
    words: list[_WordBox], prefix: str, image: Image.Image
) -> list[_WordBox]:
    prefix_tokens = prefix.split()
    prefix_boxes = words[: len(prefix_tokens)]
    if [word[0] for word in prefix_boxes] != prefix_tokens:
        return []

    left = prefix_boxes[0][1]
    top = min(box[2] for box in prefix_boxes)
    right = prefix_boxes[-1][1] + prefix_boxes[-1][3]
    bottom = max(box[2] + box[4] for box in prefix_boxes)
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        return []

    # Tesseract can put the opening quote and the stem in one word box.
    # The quote is short ink near the top, separated from the rightmost stroke.
    ink = np.asarray(image.crop((left, top, right, bottom))) < 128
    columns = np.flatnonzero(ink.any(axis=0))
    gaps = np.flatnonzero(np.diff(columns) > 1)
    if not gaps.size:
        return []
    quote_end = int(columns[gaps[-1]]) + 1
    start, end = int(columns[gaps[-1] + 1]), int(columns[-1]) + 1
    quote_rows = np.flatnonzero(ink[:, :quote_end].any(axis=1))
    rows = np.flatnonzero(ink[:, start:end].any(axis=1))
    stem_top, stem_bottom = int(rows[0]), int(rows[-1]) + 1
    height = stem_bottom - stem_top
    if (
        abs(int(quote_rows[0]) - stem_top) > height / 5
        or int(quote_rows[-1]) >= stem_top + height / 2
        or start - quote_end > height / 2
    ):
        return []
    return [
        ("|", left + start, top + stem_top, end - start, height),
        *words[len(prefix_tokens) :],
    ]


def _initial_stroke_reference(
    sample: np.ndarray, height: int, *, grayscale: bool
) -> float | None:
    ink = sample < 128
    edges = np.diff(np.pad(ink.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, starts = np.nonzero(edges == 1)
    ends = np.nonzero(edges == -1)[1]
    runs = ends - starts
    stems = (runs > height * 0.04) & (runs < height * 0.35)
    if not stems.any():
        return None
    if not grayscale:
        return float(np.quantile(runs[stems], 1 / 3))

    # Binary runs can round down by a pixel and hide the difference between
    # a cap-height I and a thinner literal pipe. Include their gray edges.
    intensity = np.pad(np.cumsum(255 - sample, axis=1), ((0, 0), (1, 0)))
    left = np.maximum(0, starts[stems] - 1)
    right = np.minimum(sample.shape[1], ends[stems] + 1)
    weight = intensity[rows[stems], right] - intensity[rows[stems], left]
    return float(np.median(weight) / 255)


def recover_initial_pronoun(
    text: str, data: OcrData, image: Image.Image, language: str
) -> str:
    """Disambiguate an English initial using the same line's printed strokes."""
    quote = re.match(r"""["'“‘] *(?=\| )""", text)
    initial_at = quote.end() if quote else 0
    candidate = text[initial_at:]
    # Tesseract sometimes capitalizes the word after a bar as the start
    # of a sentence. Require more prose in that case, not a menu label.
    if (
        not re.match(r"(?:[Il|][a-z]|\| (?:[a-z]|[A-Z][a-z]+ [a-z]))", candidate)
        or "|" in candidate[1:]
        or language.casefold() not in {"eng", "en"}
        or not has_ocr_geometry(data)
    ):
        return text
    words = next(words_by_line(data), [])
    if quote:
        words = _split_quoted_initial(words, text[: initial_at + 1], image)
    if not words or words[0][0] != candidate.split(maxsplit=1)[0]:
        return text
    merged = words[0][0] != "|"
    if merged:
        split = _split_initial(words[0], image)
        if split is None:
            return text
        words[:1] = split
    elif len(words) < 2 or not candidate[2:].startswith(words[1][0]):
        return text
    _, x, y, width, height = words[0]
    # A pipe often descends below the baseline. In some sans-serif fonts
    # it ends at the baseline but is thinner than a normal letter stem.
    baseline = np.median([top + h for _, _, top, _, h in words[1:]])
    # At small sizes a single edge pixel can erase the difference in weight.
    if height < 40 or width > height * 0.3 or y + height > baseline + height * 0.05:
        return text
    left = words[1][1]
    right = min(left + 15 * height, words[-1][1] + words[-1][3])
    if not (
        0 <= x < x + width < left < right <= image.width
        and 0 <= y <= image.height - height
    ):
        return text
    glyph = np.asarray(image.crop((x, y, x + width, y + height)))
    foreground = glyph < 128
    if not foreground.any(axis=1).all():
        return text

    # Sample the lower middle of nearby letters, away from caps and serifs.
    # Curves and joins widen runs, so compare with the thinner part of the
    # distribution. Count partial edge pixels in the initial stroke.
    start, stop = height // 2, height * 4 // 5
    if quote:
        # A few wider pixels at the ends can expand the split OCR box.
        middle = foreground[start:stop]
        columns = np.flatnonzero(middle.any(axis=0))
        foreground = middle[:, columns[0] : columns[-1] + 1]
    if foreground.mean() < 0.85:
        return text
    sample = np.asarray(image.crop((left, y + start, right, y + stop)))
    reference = _initial_stroke_reference(sample, height, grayscale=bool(quote))
    if reference is None:
        return text
    stroke = (255 - glyph[start:stop]).mean() * width / 255
    initial = candidate[0]
    if stroke >= reference:
        initial = "I"
    elif (
        not quote
        and initial == "|"
        and 12 <= width <= height / 6
        and reference - stroke <= 1
        and len(words) >= 4
    ):
        # A lowercase l can be slightly lighter than I. Only resolve this
        # subpixel difference on large, slender stems with matching ascenders
        # and ordinary word spacing. Small or bold glyphs are ambiguous.
        gaps = [b[1] - a[1] - a[3] for a, b in pairwise(words[1:])]
        if (
            sum(word[2] == y for word in words[1:]) >= 2
            and left - x - width <= np.median(gaps) + reference / 2
        ):
            initial = "l"
    return text[:initial_at] + initial + " " + candidate[1 if merged else 2 :]


def crop_dialog_text(image: Image.Image, speaker_line: OCRLine) -> Image.Image:
    horizontal_margin = round(image.width * 0.02)
    vertical_margin = round(image.height * 0.03)
    return image.crop(
        (
            max(0, speaker_line.left - horizontal_margin),
            min(image.height, speaker_line.bottom + vertical_margin),
            image.width,
            image.height,
        )
    )


def clean_dialog_lines(text: str) -> list[str]:
    lines = []
    for line in (text or "").splitlines():
        line = _strip_trailing_ocr_glyphs(line.strip())
        alphanumeric_characters = sum(character.isalnum() for character in line)
        if (
            (line and alphanumeric_characters == 0)
            or alphanumeric_characters >= 3
            or (alphanumeric_characters >= 2 and len(line.split()) == 1)
        ):
            lines.append(line)
    return lines


def clean_dialog_lines_from_data(
    data: OcrData, fallback_lines: Sequence[str]
) -> list[str]:
    """Remove trailing non-alphanumeric glyphs after a full sentence."""
    fallback_lines = list(fallback_lines)
    words = recognized_words(data)
    cleaned_words = _trim_trailing_ocr_noise(words)
    if len(cleaned_words) == len(words):
        return fallback_lines
    cleaned = clean_dialog_lines(" ".join(word for word, _ in cleaned_words))
    return cleaned or fallback_lines


def recognized_words(data: OcrData) -> list[tuple[str, float]]:
    words: list[tuple[str, float]] = []
    confidences = data.get("conf", [])
    for position, raw_text in enumerate(data.get("text", [])):
        if not isinstance(raw_text, str):
            continue
        text = raw_text.strip()
        if not text or position >= len(confidences):
            continue
        raw_confidence = confidences[position]
        if isinstance(raw_confidence, bool) or not isinstance(
            raw_confidence, (str, int, float)
        ):
            continue
        try:
            confidence = float(raw_confidence)
        except TypeError, ValueError, OverflowError:
            continue
        # Tesseract reports word confidence on a 0..100 percent scale.
        if not 0 <= confidence <= 100:
            continue
        words.append((text, confidence))
    return words


def _last_confident_terminal_position(words: Sequence[tuple[str, float]]) -> int | None:
    terminal_position = None
    for position, (text, confidence) in enumerate(words):
        if text.rstrip("\"'”’)]}").endswith((".", "!", "?", "…")) and confidence >= 60:
            terminal_position = position
    return terminal_position


def _trim_trailing_ocr_noise(
    words: Sequence[tuple[str, float]],
) -> Sequence[tuple[str, float]]:
    if not any(
        character.isalnum() for text, _confidence in words for character in text
    ):
        return words
    terminal_position = _last_confident_terminal_position(words)
    if terminal_position is None or terminal_position == len(words) - 1:
        return words
    suffix = words[terminal_position + 1 :]
    return (
        words[: terminal_position + 1]
        if not any(character.isalnum() for text, _ in suffix for character in text)
        else words
    )


def _strip_trailing_ocr_glyphs(line: str) -> str:
    if not any(character.isalnum() for character in line):
        return line
    tokens = line.split()
    while tokens:
        token = tokens[-1]
        if any(character.isalnum() for character in token):
            break
        if token and all(character in ".!?…" for character in token):
            break
        tokens.pop()
    return " ".join(tokens)


def parse_recognized_dialog(
    text: str, voice_registry: VoiceRegistry | None = None
) -> tuple[str, str]:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if voice_registry is not None:
        for position, line in enumerate(lines[:6]):
            if len(line) > MAX_CHARACTER_NAME_LENGTH:
                continue
            character = voice_registry.resolve_closest_character(line)
            if character is None:
                continue
            dialog_lines = clean_dialog_lines("\n".join(lines[position + 1 :]))
            if dialog_lines:
                return character, " ".join(dialog_lines)

    if lines and _normalize_unknown_nameplate(lines[0]) == "???":
        dialog_lines = clean_dialog_lines("\n".join(lines[1:]))
        if dialog_lines:
            return "???", " ".join(dialog_lines)

    if len(lines) >= 2 and is_probable_character_name(lines[0]):
        dialog_lines = clean_dialog_lines("\n".join(lines[1:]))
        if dialog_lines:
            return lines[0], " ".join(dialog_lines)

    character, dialog = parse_dialog(text)
    return character, dialog
