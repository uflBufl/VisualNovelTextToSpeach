"""Track the forward reading position of a scrolling OCR page."""

import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from unicodedata import normalize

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


def _overlap(reference: _View, words: tuple[_Word, ...]) -> _View | None:
    old_keys = tuple(word.key for word in reference.words)
    new_keys = tuple(word.key for word in words)
    if old_keys == new_keys:
        return _View(words, reference.positions)

    # A typewriter effect may show only part of the very first word for
    # several captures. There is no complete word to anchor a scroll yet.
    last = reference.words[-1]
    if (
        len(words) >= len(old_keys)
        and not _ends_text(last)
        and last.key
        and old_keys[:-1] == new_keys[: len(old_keys) - 1]
        and new_keys[len(old_keys) - 1].startswith(last.key)
        and abs(last.line.top - words[len(old_keys) - 1].line.top) < last.line.height
    ):
        start = reference.positions[-1] + 1
        tail = tuple(range(start, start + len(words) - len(old_keys)))
        return _View(words, reference.positions + tail)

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
        if evidence < 8:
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


class _PageText:
    """Keep the unsaid tail of a paragraph until a boundary is observed."""

    def __init__(self) -> None:
        self.pending: dict[int, _Word] = {}
        self.seen = 0
        self.have_start = True
        self._speaker: str | None = None
        self._brackets = 0

    def accept(self, view: _View) -> tuple[str, ...]:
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
    """Admit ordered page text once while successive views overlap."""

    def __init__(self) -> None:
        self._text = _PageText()
        self._initial: _View | None = None
        self._view: _View | None = None
        self._frontier: _View | None = None

    def observe(self, lines: tuple[PageLine, ...]) -> tuple[str, ...]:
        words = _words(lines)
        if not any(word.key and not word.line.clipped for word in words):
            return ()
        previous = self._view
        if previous is None:
            initial = self._initial
            self._initial = _View(words, tuple(range(1, len(words) + 1)))
            if initial is None or (view := _overlap(initial, words)) is None:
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
            return original + self._text.accept(view)

        frontier = self._frontier
        view = _overlap(previous, words)
        if view is None and frontier is not None and frontier is not previous:
            view = _overlap(frontier, words)
        if view is None:
            return ()
        self._view = view
        seen = self._text.seen
        result = self._text.accept(view)
        if self._text.seen > seen:
            self._frontier = view
        return result
