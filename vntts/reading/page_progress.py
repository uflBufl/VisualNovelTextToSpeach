"""Track the forward reading position of a scrolling OCR page."""

import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import accumulate, groupby
from unicodedata import category, normalize

from rapidfuzz.distance import Levenshtein, Opcodes

from vntts.reading.documents import PageLine


@dataclass(frozen=True, slots=True)
class _Word:
    text: str
    key: str
    line: PageLine
    starts_paragraph: bool
    ends_paragraph: bool


@dataclass(frozen=True, slots=True)
class _View:
    words: tuple[_Word, ...]
    # Each word's occurrence in document order, carried across viewport motion.
    positions: tuple[int, ...]


_SENTENCE_END = re.compile(r"[.!?…！？。]+[\"'”’»)}\]]*$")
_TITLE = frozenset({"dr", "mr", "mrs", "ms", "prof", "st"})
_SQUARE_DELIMITERS = str.maketrans("[]", "  ")
_MIN_ANCHOR_CHARS = 8


def without_marker_glyph(text: str) -> str:
    """Remove an attached OCR glyph while preserving decimals and initials."""
    body = text[:-1].rstrip()
    glyph = text[-1]
    if body.endswith(".") and body[:-1].rsplit(" ", 1)[-1].casefold() in _TITLE:
        return text
    if (
        _SENTENCE_END.search(body)
        or body.endswith((",", ";", ":", "，", "；", "：", "、"))
    ) and (
        category(glyph).startswith("S")
        or (glyph.isupper() and not re.search(r"\b\w\.$", body))
        or (category(glyph) == "Lo" and not any(category(c) == "Lo" for c in body))
    ):
        return body
    return text


def _words(lines: tuple[PageLine, ...]) -> tuple[_Word, ...]:
    words = []
    for line in lines:
        parts = line.text.split()
        if not parts and line.clipped:
            parts = [""]
        for index, part in enumerate(parts):
            key = "".join(c for c in normalize("NFKC", part).casefold() if c.isalnum())
            words.append(
                _Word(
                    part,
                    key,
                    line,
                    index == 0 and line.starts_paragraph and not line.clipped,
                    index == len(parts) - 1
                    and line.ends_paragraph
                    and not line.clipped,
                )
            )
    return tuple(words)


def _match_spacing(
    reference: _View, words: tuple[_Word, ...], finalized_through: int
) -> _View | None:
    """Match re-spaced text in place, keeping the pending word boundaries."""
    new_lines = groupby(words, key=lambda word: word.line)
    positions: list[int] = []
    matched = 0
    for old_line, old_group in groupby(reference.words, key=lambda word: word.line):
        next_line = next(new_lines, None)
        if next_line is None:
            return None
        new_line, new_group = next_line
        if (
            old_line.clipped
            or new_line.clipped
            or abs(old_line.top - new_line.top) >= old_line.height / 2
        ):
            return None
        old_row, new_row = tuple(old_group), tuple(new_group)
        old_ends = tuple(accumulate(len(word.text) for word in old_row))
        new_ends = tuple(accumulate(len(word.text) for word in new_row))
        width = old_ends[-1]
        new_count = bisect_right(new_ends, width)
        old_end = matched + len(old_row)
        if (
            not new_count
            or new_ends[new_count - 1] != width
            or (old_end < len(reference.words) and new_count != len(new_row))
            or "".join(word.text for word in old_row)
            != "".join(word.text for word in new_row[:new_count])
        ):
            return None

        old_positions = reference.positions[matched:old_end]
        finalized = bisect_right(old_positions, finalized_through)
        boundary = old_ends[finalized - 1] if finalized else 0
        new_ends = new_ends[:new_count]
        if any(end >= boundary for end in set(old_ends).symmetric_difference(new_ends)):
            return None
        # A joined word takes the position of its final character. The last
        # matched word stays at the same position even if OCR changes its spaces.
        positions.extend(old_positions[bisect_left(old_ends, end)] for end in new_ends)
        matched = old_end

    start = reference.positions[-1] + 1
    positions.extend(range(start, start + len(words) - len(positions)))
    return _View(words, tuple(positions))


def _overlap(
    reference: _View, words: tuple[_Word, ...], finalized_through: int = 0
) -> _View | None:
    old_keys = tuple(word.key for word in reference.words)
    new_keys = tuple(word.key for word in words)
    if old_keys == new_keys:
        return _View(words, reference.positions)

    # Text can grow in place even when a short opening sentence would
    # be too weak an anchor for a scroll. Keep its punctuation intact.
    last = reference.words[-1]
    if (
        len(words) >= len(old_keys)
        and last.key
        and old_keys[:-1] == new_keys[: len(old_keys) - 1]
    ):
        current = words[len(old_keys) - 1]
        shift = abs(last.line.top - current.line.top)
        if (
            not _ends_text(last)
            and current.key.startswith(last.key)
            and shift < last.line.height
        ) or (
            not last.line.clipped
            and not current.line.clipped
            and shift < last.line.height / 2
            and (
                last.text == current.text
                # An unconfirmed full stop can become a decimal point
                # or a longer pause before the next word appears.
                or (
                    reference.positions[-1] > finalized_through
                    and current.text.startswith(last.text)
                )
                # The icon can blink while a short, unfinished line is
                # pending. Require the next frame to confirm its exact text.
                or (
                    not _ends_text(last)
                    and current.key
                    and without_marker_glyph(last.text) == current.text
                )
            )
        ):
            start = reference.positions[-1] + 1
            tail = tuple(range(start, start + len(words) - len(old_keys)))
            return _View(words, reference.positions + tail)

    if finalized_through:
        view = _match_spacing(reference, words, finalized_through)
        if view is not None:
            return view

    # A pinned header can stay still while the body scrolls. Its words do
    # not establish overlap between two otherwise unrelated body windows.
    old_first = reference.words[0].line
    new_first = words[0].line
    if (
        old_first.ends_paragraph
        and new_first.ends_paragraph
        and old_first.text == new_first.text
        and abs(old_first.top - new_first.top) < old_first.height / 2
    ):
        count = len(old_first.text.split())
        if count < min(len(words), len(reference.words)):
            body = _align(
                _View(reference.words[count:], reference.positions[count:]),
                words[count:],
                old_keys[count:],
                new_keys[count:],
            )
            if body is None:
                return None
            return _View(words, reference.positions[:count] + body.positions)

    return _align(reference, words, old_keys, new_keys)


def _candidate_windows(
    old_keys: tuple[str, ...], new_keys: tuple[str, ...], frequency: Counter[str]
) -> Iterator[tuple[int, int, int, int]]:
    """Vote on the scroll offset before comparing short OCR insertions and deletions."""
    occurrences: dict[str, list[int]] = defaultdict(list)
    for index, key in enumerate(old_keys):
        if key:
            occurrences[key].append(index)
    # A word repeated down a ledger gives a vote to every possible row
    # pairing. Rank offsets by unambiguous anchors first, then total text.
    anchors: Counter[int] = Counter()
    offsets: Counter[int] = Counter()
    for index, key in enumerate(new_keys):
        for old_index in occurrences.get(key, ()):
            offset = old_index - index
            offsets[offset] += min(len(key), 12)
            if frequency[key] == 1:
                anchors[offset] += 1

    for offset in sorted(
        offsets, key=lambda offset: (anchors[offset], offsets[offset]), reverse=True
    )[:8]:
        old_start = max(0, offset)
        new_start = max(0, -offset)
        size = min(len(old_keys) - old_start, len(new_keys) - new_start)
        for adjustment in (0, 1, -1, 2, -2):
            # A small insertion or omission by OCR may change the right edge
            # of the overlap, even when its opening words match exactly.
            old_end = old_start + size
            new_end = new_start + size
            if old_end == len(old_keys):
                new_end += adjustment
            else:
                old_end += adjustment
            if not (old_start < old_end <= len(old_keys)) or not (
                new_start < new_end <= len(new_keys)
            ):
                continue
            yield old_start, old_end, new_start, new_end


def _map_positions(
    reference: _View,
    words: tuple[_Word, ...],
    old_start: int,
    new_start: int,
    edits: Opcodes,
) -> _View:
    """Reuse positions inside the match and extend them in both directions."""
    old_end = old_start + edits.src_len
    new_end = new_start + edits.dest_len
    start = reference.positions[old_start]
    positions = list(range(start - new_start, start))
    for edit in edits:
        src_size = edit.src_end - edit.src_start
        dest_size = edit.dest_end - edit.dest_start
        for step in range(dest_size):
            src_index = old_start + edit.src_start + step * src_size // dest_size
            if edit.tag == "insert":
                position = positions[-1] if positions else start - 1
            else:
                position = reference.positions[src_index]
            positions.append(position)
    end = reference.positions[old_end - 1] + 1
    positions.extend(range(end, end + len(words) - new_end))
    return _View(words, tuple(positions))


def _align(
    reference: _View,
    words: tuple[_Word, ...],
    old_keys: tuple[str, ...],
    new_keys: tuple[str, ...],
) -> _View | None:
    frequency = Counter(old_keys) | Counter(new_keys)
    best: tuple[float, int, float] | None = None
    match: tuple[int, int, Opcodes] | None = None
    for old_start, old_end, new_start, new_end in _candidate_windows(
        old_keys, new_keys, frequency
    ):
        old = old_keys[old_start:old_end]
        new = new_keys[new_start:new_end]
        limit = max(1, max(len(old), len(new)) // 4)
        distance = Levenshtein.distance(old, new, score_cutoff=limit)
        if distance > limit:
            continue
        edits = Levenshtein.opcodes(old, new)
        last_edit = edits[-1]
        if (
            old_end == len(old_keys)
            and new_end < len(new_keys)
            and last_edit.tag == "delete"
            and any(
                not word.line.clipped
                for word in reference.words[old_start + last_edit.src_start : old_end]
            )
        ):
            continue
        evidence = 0
        weight = 0.0
        shifts = []
        for edit in edits:
            if edit.tag != "equal":
                continue
            for step in range(edit.src_end - edit.src_start):
                prior = reference.words[old_start + edit.src_start + step]
                current = words[new_start + edit.dest_start + step]
                if prior.key:
                    size = min(len(prior.key), 12)
                    evidence += size
                    weight += size / frequency[prior.key]
                    shifts.append(current.line.top - prior.line.top)
        if not shifts:
            continue
        if evidence < _MIN_ANCHOR_CHARS:
            # Short replies can anchor a scroll when the entire reply is
            # visible and has a single possible occurrence in each view.
            short_paragraph = (
                distance == 0
                and evidence >= 3
                and reference.words[old_start].starts_paragraph
                and words[new_start].starts_paragraph
                and _ends_text(reference.words[old_end - 1])
                and _ends_text(words[new_end - 1])
                and sum(old_keys[i : i + len(old)] == old for i in range(len(old_keys)))
                == 1
                and sum(new_keys[i : i + len(new)] == new for i in range(len(new_keys)))
                == 1
            )
            if not short_paragraph:
                continue
        line_height = max(
            words[new_start].line.height, reference.words[old_start].line.height
        )
        shift_spread = max(shifts) - min(shifts)
        if shift_spread > 2.5 * line_height:
            continue
        score = (
            weight - 8 * distance - 4 * shift_spread / line_height,
            len(shifts),
            -abs(sum(shifts) / len(shifts)),
        )
        if best is not None and score <= best:
            continue
        best = score
        match = old_start, new_start, edits
    return _map_positions(reference, words, *match) if match is not None else None


def _ends_text(word: _Word) -> bool:
    return word.ends_paragraph or (
        bool(_SENTENCE_END.search(word.text))
        and not (word.text.endswith(".") and word.key in _TITLE)
    )


def _has_opening_anchor(initial: tuple[_Word, ...], words: tuple[_Word, ...]) -> bool:
    # A gap between a few stray glyphs can look like a paragraph break on
    # an empty background. Keep them provisional until there is enough text
    # to anchor a scroll, a prompt, or an explicit ending even on a short reply.
    last = words[-1]
    if last.ends_paragraph or last.line.has_prompt or initial[-1].line.has_prompt:
        return True
    size = 0
    for word in words:
        if word.line.clipped:
            continue
        size += len(word.key)
        if (
            size >= _MIN_ANCHOR_CHARS
            or word.line.speaker_label
            or _SENTENCE_END.search(word.text)
            or word.text.endswith("]")
        ):
            return True
    return False


class _PageText:
    """Keep the unsaid tail of a paragraph until a boundary is observed."""

    def __init__(self) -> None:
        self.pending: dict[int, _Word] = {}
        self.seen = 0
        self.have_start = True
        self._speaker: str | None = None
        self._brackets = 0

    @property
    def finalized_through(self) -> int:
        return next(iter(self.pending), self.seen + 1) - 1

    def accept(self, view: _View, *, hold_end: bool = False) -> tuple[str, ...]:
        previous = None
        for position, word in zip(view.positions, view.words, strict=True):
            if position == previous:
                continue
            previous = position
            if word.line.clipped:
                if self.seen == 0 and position == 1:
                    self.have_start = False
                    self.seen = position
                elif not self.have_start and position == self.seen + 1:
                    self.seen = position
                continue
            if position in self.pending:
                original = self.pending[position]
                self.pending[position] = _Word(
                    word.text,
                    word.key,
                    word.line,
                    # The leading line may look like a new paragraph after
                    # scrolling removes its predecessor from view.
                    original.starts_paragraph,
                    word.ends_paragraph or original.ends_paragraph,
                )
            if position != self.seen + 1:
                continue
            self.seen = position
            self.have_start |= word.starts_paragraph
            if self.have_start:
                self.pending[position] = word

        spoken = []
        sentence: list[str] = []
        consumed = 0
        brackets = self._brackets
        for position, word in self.pending.items():
            if word.starts_paragraph:
                if sentence:
                    spoken.append(" ".join(sentence))
                    sentence = []
                    consumed = position - 1
                self._brackets = 0
                brackets = 0
            closes_aside = False
            if brackets or (not sentence and word.text.startswith("[")):
                brackets = max(
                    0, brackets + word.text.count("[") - word.text.count("]")
                )
                closes_aside = brackets == 0 and word.text.endswith("]")
            sentence.append(word.text)
            if hold_end and position == view.positions[-1]:
                continue
            if _ends_text(word) or closes_aside:
                text = " ".join(sentence)
                if word.line.speaker_label and text == word.line.text:
                    # Keep every occurrence for alignment. Only the spoken
                    # announcement is redundant in consecutive quoted turns.
                    if text != self._speaker:
                        spoken.append(text)
                    self._speaker = text
                else:
                    spoken.append(text)
                sentence = []
                consumed = position
                self._brackets = brackets
        if consumed:
            self.pending = {
                position: word
                for position, word in self.pending.items()
                if position > consumed
            }
        return tuple(
            " ".join(text.translate(_SQUARE_DELIMITERS).split())
            for text in spoken
            if any(char.isalnum() for char in text)
        )


def visible_page_text(lines: tuple[PageLine, ...]) -> tuple[str, ...]:
    """Read the complete text of one explicitly requested page view."""
    words = _words(lines)
    return _PageText().accept(_View(words, tuple(range(1, len(words) + 1))))


class PageProgress:
    """Follow overlapping scrolls and confirmed turns of a marked page."""

    def __init__(self) -> None:
        self._text = _PageText()
        self._initial: _View | None = None
        self._view: _View | None = None
        self._frontier: _View | None = None
        self._turn_candidate: tuple[_Word, ...] = ()
        self._previous_page: _View | None = None
        self._uses_prompts = False

    def _accept(self, view: _View, previous: _View | None = None) -> tuple[str, ...]:
        # On a page with input prompts a newly printed full stop can still
        # acquire a closing quote or more dots. A blinking or missed prompt
        # must not stall reading: a repeated ending also confirms it.
        last = view.words[-1]
        self._uses_prompts |= last.line.has_prompt
        if previous is not None:
            self._uses_prompts |= previous.words[-1].line.has_prompt
        hold_end = (
            self._uses_prompts
            and previous is not None
            and not last.line.has_prompt
            and not last.ends_paragraph
            and not last.line.clipped
            and (
                previous.positions[-1] != view.positions[-1]
                or previous.words[-1].text != last.text
            )
        )
        return self._text.accept(view, hold_end=hold_end)

    def _confirms_opening(
        self, candidate: tuple[_Word, ...], words: tuple[_Word, ...]
    ) -> bool:
        if not candidate:
            return False
        last = words[-1]
        if len(candidate) == len(words) and all(
            old.key == new.key for old, new in zip(candidate, words, strict=True)
        ):
            # Word keys ignore punctuation. A new full stop can still become
            # a decimal point, an ellipsis or part of a closing quotation.
            if (
                last.text.endswith(".")
                and last.text != candidate[-1].text
                and not last.line.has_prompt
                and not last.ends_paragraph
            ):
                return False
            return _has_opening_anchor(candidate, words)

        # A prompt can confirm an opening that was still being typed. Require
        # its entire prefix in place, with no ambiguity about the previous page.
        first = candidate[0].line
        if (
            not last.line.has_prompt
            or abs(first.top - words[0].line.top) >= first.height / 2
            or sum(len(word.key) for word in candidate) < _MIN_ANCHOR_CHARS
        ):
            return False
        prefix = " ".join(word.text for word in candidate)
        return " ".join(word.text for word in words).startswith(prefix) and (
            self._previous_page is None
            or _overlap(self._previous_page, candidate) is None
        )

    def _confirm_turn(self, previous: _View, words: tuple[_Word, ...]) -> bool:
        # A jump in a scrolling document is ambiguous. Only a page-end
        # indicator at the reading frontier authorizes a fresh start.
        frontier = self._frontier
        first = previous.words[0].line
        opening = words[0].line
        candidate = self._turn_candidate
        self._turn_candidate = ()
        if (
            frontier is None
            or not frontier.words[-1].line.page_turn_marker
            or previous.positions[-1] != self._text.seen
            or abs(first.top - opening.top) >= first.height / 2
            or first.text == opening.text
            or any(word.line.clipped for word in words)
        ):
            return False
        if not self._confirms_opening(candidate, words):
            self._turn_candidate = words
            return False
        # Returning to the preceding page must not replay it or rewind
        # the current page. Remember only that page, not a global text set.
        if self._previous_page and _overlap(self._previous_page, words) is not None:
            return False
        self._previous_page = frontier
        return True

    def observe(
        self, lines: tuple[PageLine, ...], *, recent_repeat: bool = False
    ) -> tuple[str, ...]:
        words = _words(lines)
        if not any(word.key and not word.line.clipped for word in words):
            self._turn_candidate = ()
            return ()
        if (
            recent_repeat
            and not words[-1].line.has_prompt
            and not words[-1].ends_paragraph
        ):
            # Re-reading the same buffer does not confirm a typed ending.
            return ()
        previous = self._view
        if previous is None:
            initial = self._initial
            self._initial = _View(words, tuple(range(1, len(words) + 1)))
            if (
                initial is None
                or not _has_opening_anchor(initial.words, words)
                or (view := _overlap(initial, words)) is None
            ):
                return ()
            self._initial = None
            self._view = view
            self._frontier = view
            # Include the opening view if the player already started scrolling
            # while its text was being confirmed.
            prefix = max(0, view.positions[0] - 1)
            original = self._text.accept(
                _View(initial.words[:prefix], initial.positions[:prefix])
            )
            return original + self._accept(view, initial)

        frontier = self._frontier
        finalized = self._text.finalized_through
        view = _overlap(previous, words, finalized)
        if view is None and frontier is not None and frontier is not previous:
            view = _overlap(frontier, words, finalized)
        if (
            view is not None
            and frontier is not None
            and frontier.words[-1].line.page_turn_marker
            and frontier.positions[0] < view.positions[0]
            and view.positions[-1] < frontier.positions[-1]
        ):
            # A typed opening may briefly match an interior fragment of
            # the finished page. Keep the whole page as the anchor until
            # more text disambiguates a turn from an already read excerpt.
            self._turn_candidate = ()
            return ()
        if view is None:
            if not self._confirm_turn(previous, words):
                return ()
            self._text = _PageText()
            view = _View(words, tuple(range(1, len(words) + 1)))
            previous = None
        self._turn_candidate = ()
        self._view = view
        seen = self._text.seen
        result = self._accept(view, previous)
        # A blinking marker may first appear after the text has settled.
        # Keep that evidence until more text arrives at the frontier.
        if self._text.seen > seen or (
            view.positions[-1] == self._text.seen and words[-1].line.page_turn_marker
        ):
            self._frontier = view
        return result
