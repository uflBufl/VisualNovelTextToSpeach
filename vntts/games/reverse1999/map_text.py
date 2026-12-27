"""Identify unvoiced map text from visible, catalog-backed OCR evidence."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from vntts.dialog import symbol_text_key
from vntts.games.reverse1999.map_chapters import (
    DIALOGUE_PREFIX,
    DIALOGUE_STEPS,
    NOTE_PREFIX,
    is_map_row,
    panel_labels,
)
from vntts.ocr.screen_text import TextLine, group_text_lines
from vntts.story_text_matching import (
    MatchingText,
    compare_text,
    edit_budget,
    prepare_text,
)

if TYPE_CHECKING:
    from vntts.dialogue_search import DialogueStore
    from vntts.reading.dialogue import ChapterDialogue


@dataclass(frozen=True)
class MapMatch:
    """The audible payload and the on-screen lines that identify it."""

    rows: tuple[ChapterDialogue, ...]
    lines: tuple[TextLine, ...]
    kind: Literal["note", "dialogue"]
    id: str

    @property
    def continue_point(self) -> tuple[float, float] | None:
        # Only the two-sided map conversation (action 18) advances by
        # clicking its text. Other event players can offer choices.
        row = self.rows[0]
        if not row.chapter.startswith(f"{DIALOGUE_PREFIX}{DIALOGUE_STEPS}:"):
            return None
        label, *body = self.lines
        if not body or _speaker_key(label.text) != _speaker_key(row.speaker):
            return None
        box = max(body, key=lambda line: line.box.width).box
        return box.left + box.width / 2, box.top + box.height / 2


@dataclass(frozen=True)
class _Note:
    rows: tuple[ChapterDialogue, ...]
    title: str
    body: str


@dataclass(frozen=True)
class _Dialogue:
    row: ChapterDialogue
    text: MatchingText
    speaker: str


def _trigrams(key: str) -> set[str]:
    return {key[index : index + 3] for index in range(len(key) - 2)}


def _postings(texts: Iterable[tuple[str, str]]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    for identity, key in texts:
        for gram in _trigrams(key):
            result[gram].add(identity)
    return result


def _candidates(key: str, index: dict[str, set[str]], edits: int) -> Iterator[str]:
    postings = sorted((index.get(gram, ()) for gram in _trigrams(key)), key=len)
    # Each edit can remove at most three trigrams. Any candidate within budget
    # must share one of these rarest trigrams, even if the others are missing.
    missing = min(3 * edits, len(postings) - 1)
    possible: set[str] = set().union(*postings[: missing + 1])
    return (
        identity
        for identity in possible
        if sum(identity in posting for posting in postings) >= len(postings) - missing
    )


def _speaker_key(text: str) -> str:
    return prepare_text(text).key or symbol_text_key(text)


def _near_label(label: TextLine, body: TextLine) -> bool:
    a, b = label.box, body.box
    height = max(a.height, b.height)
    overlap = min(a.left + a.width, b.left + b.width) - max(a.left, b.left)
    below = b.top - a.top - a.height
    beside = b.left - a.left - a.width
    return (
        -0.25 * height <= below <= 3 * height
        and (overlap > 0 or abs(a.left - b.left) <= 2 * height)
    ) or (
        -0.25 * height <= beside <= 2 * height
        and abs(a.top + a.height / 2 - b.top - b.height / 2) <= 0.5 * height
    )


def _detached_right_label(label: TextLine, body: TextLine) -> bool:
    # A short reply can end before its right-aligned name.
    a, b = label.box, body.box
    return a.left >= b.left + b.width and 0 < b.top - a.top <= 2 * max(
        a.height, b.height
    )


def _wrapped(first: TextLine, second: TextLine) -> bool:
    # Wrapped OCR boxes can overlap. A blank line or a separate column
    # starts another paragraph, even within a single OCR text block.
    a, b = first.box, second.box
    return (
        b.top - a.top - a.height <= min(a.height, b.height)
        and a.left + a.width > b.left
        and b.left + b.width > a.left
    )


def _continue_icon(body: TextLine, mark: TextLine) -> bool:
    # The animated chevron below the chat can produce a single OCR glyph.
    # It is smaller than the text, detached and centred on the game window.
    box = mark.box
    glyph = mark.text.strip()
    return (
        len(glyph) == 1
        and (not glyph.isalnum() or glyph.casefold() == "v")
        and box.left <= 0.5 <= box.left + box.width
        and max(box.width, box.height) < body.box.height
        and box.top > body.box.top + body.box.height
        and not _wrapped(body, mark)
    )


def _bubble_lines(lines: list[TextLine]) -> tuple[TextLine, ...]:
    for i, (first, second) in enumerate(pairwise(lines), 1):
        if not _wrapped(first, second):
            return tuple(lines[:i])
    return tuple(lines)


def _stage_marker(lines: Collection[TextLine]) -> bool:
    # The map timeline overlaps the dialogue strip. Stars after the stage
    # number often become arbitrary OCR characters. Use the aligned title
    # and date below it instead of relying on the stars or a known title.
    for line in lines:
        stamp = line.box
        if stamp.top < 0.5 or not re.fullmatch(
            r"\d{1,2}/\d{1,2}\s+\d{1,2}:\d{2}", line.text.strip()
        ):
            continue
        column = [
            item
            for item in lines
            if abs(item.box.left - stamp.left) < stamp.height
            and 0 < stamp.top - item.box.top <= 5 * stamp.height
        ]
        if any(
            number.text.lstrip()[:1].isdigit()
            and number.box.top < title.box.top
            and title.box.height > stamp.height
            and any(c.isalpha() for c in title.text)
            for number in column
            for title in column
        ):
            return True
    return False


def _note_distance(key: str, body: str, edits: int) -> int | None:
    if f" {key} " in f" {body} ":
        return 0
    if not edits or len(key) > len(body) + edits:
        return None
    alignment = fuzz.partial_ratio_alignment(
        key, body, score_cutoff=100 * (1 - 2 * edits / len(key))
    )
    if alignment is None:
        return None
    # Extend the alignment to whole words. A shared substring inside a
    # different word is not evidence that the note is on screen.
    start = alignment.dest_start
    if start < len(body) and body[start] != " ":
        start = body.rfind(" ", 0, start) + 1
    end = body.find(" ", alignment.dest_end)
    segment = (body[start:] if end < 0 else body[start:end]).strip()
    distance = Levenshtein.distance(key, segment, score_cutoff=edits)
    return distance if distance <= edits else None


class MapTextIndex:
    def __init__(
        self,
        notes: dict[str, _Note],
        dialogue: dict[str, _Dialogue],
        store: DialogueStore,
    ) -> None:
        self._store = store
        self._other_speakers: dict[str, set[str]] = {}
        self._notes = notes
        self._dialogue = dialogue
        self._note_postings = _postings(
            (identity, note.body) for identity, note in notes.items()
        )
        self._dialogue_postings = _postings(
            (identity, entry.text.key) for identity, entry in dialogue.items()
        )
        exact: dict[str, list[str]] = defaultdict(list)
        for identity, entry in dialogue.items():
            exact[entry.text.key].append(identity)
        self._exact_dialogue = exact
        self._dialogue_keys = sorted(exact)
        self._speaker_keys = {entry.speaker for entry in dialogue.values()} - {
            "narrator"
        }
        # Non-verbal gestures are absent from the spoken index, so adjacent
        # turns need not have consecutive source sequence numbers.
        ordered = sorted(
            dialogue.values(), key=lambda e: (e.row.chapter, e.row.sequence)
        )
        self._following = {
            first.row.line_id: second
            for first, second in pairwise(ordered)
            if first.row.chapter == second.row.chapter
        }
        self._title_keys = {note.title for note in notes.values()} - {""}
        self._marker_actions: dict[str, set[str]] = defaultdict(set)
        self._ignored_headings: set[str] = set()
        for label, button in panel_labels(store):
            title = prepare_text(label).key
            action = prepare_text(button).key
            # Older packs marked all illustrated titles as silent. A catalog
            # with the actual note supersedes that hint, even after a merge.
            if title and not button and title not in self._title_keys:
                self._ignored_headings.add(title)
            elif title and action and title != action:
                self._marker_actions[title].add(action)
        self._available = bool(notes) or any(
            entry.row.source_audio_status == "absent" for entry in dialogue.values()
        )
        maximum_dialogue = max(map(len, exact), default=0)
        self._maximum_dialogue_key = maximum_dialogue + max(1, maximum_dialogue // 20)

    @classmethod
    def from_chapters(
        cls, store: DialogueStore, chapters: tuple[str, ...]
    ) -> MapTextIndex:
        notes: dict[str, _Note] = {}
        dialogue: dict[str, _Dialogue] = {}
        for chapter in chapters:
            # A merged chapter can contain unrelated rows with the same name.
            panel_rows = (
                row for row in store.chapter_rows(chapter) if is_map_row(store, row)
            )
            if chapter.startswith(NOTE_PREFIX):
                rows = tuple(sorted(panel_rows, key=lambda row: row.sequence))
                if any(row.source_audio_status != "absent" for row in rows):
                    continue
                title = next(
                    (prepare_text(row.text).key for row in rows if row.sequence == 0),
                    "",
                )
                body = prepare_text(
                    " ".join(row.text for row in rows if row.sequence >= 1)
                ).key
                if body:
                    notes[chapter] = _Note(rows, title, body)
            elif chapter.startswith(DIALOGUE_PREFIX):
                for row in panel_rows:
                    text = prepare_text(row.text)
                    if row.line_id and text.key:
                        dialogue[row.line_id] = _Dialogue(
                            row, text, _speaker_key(row.speaker)
                        )
        return cls(notes, dialogue, store)

    def __bool__(self) -> bool:
        return self._available

    def note_heading(
        self, lines: tuple[TextLine, ...], minimum_confidence: float
    ) -> str | None:
        headings = [
            key
            for line in lines
            if line.confidence >= minimum_confidence
            and (key := prepare_text(line.text).key) in self._title_keys
        ]
        return headings[0] if len(headings) == 1 else None

    def _card_heading(self, key: str) -> bool:
        # A long heading can have a single OCR error, e.g. Roman II read
        # as Il. Keep short titles and character names exact.
        return key in self._ignored_headings or (
            len(key) >= 20
            and key not in self._speaker_keys
            and any(
                abs(len(key) - len(title)) <= 1
                and Levenshtein.distance(key, title, score_cutoff=1) <= 1
                for title in self._ignored_headings
            )
        )

    def resolve(
        self,
        lines: tuple[TextLine, ...],
        minimum_confidence: float,
        *,
        current_id: str | None,
    ) -> MapMatch | Literal["pending", "typing"] | None:
        """Only unrelated frames may fall through to ordinary dialogue OCR."""
        match = self.match(lines, minimum_confidence, current_id=current_id)
        if self._controls_visible(lines, minimum_confidence, match):
            return "pending"
        if match is not None:
            return match
        return self._pending_dialogue(lines, minimum_confidence, current_id)

    def _controls_visible(
        self,
        lines: tuple[TextLine, ...],
        minimum_confidence: float,
        match: MapMatch | None,
    ) -> bool:
        """Keep the replay list and marker prompts out of dialogue auto-advance."""
        labels = {
            line: key
            for line in lines
            if line.confidence >= minimum_confidence
            and (key := prepare_text(line.text).key)
        }
        keys = set(labels.values())
        # A heading may be a speaker name. A nearby line can be ordinary
        # dialogue, even at the top of a custom capture area. For those names
        # require a column extending beyond the speaker label's reach.
        for heading, key in labels.items():
            box = heading.box
            if (
                self._card_heading(key)
                and not (
                    match and match.kind == "dialogue" and key in self._speaker_keys
                )
                and box.top < 0.5
                and any(
                    line.box.top > box.top + box.height
                    and line.box.height < box.height
                    and abs(line.box.left - box.left) < box.height
                    and (
                        key not in self._speaker_keys or not _near_label(heading, line)
                    )
                    for line in labels
                )
            ):
                return True
        if "end of dialogue" in keys:
            return True
        if "paper trail" in keys and any(
            key.split(" ", 1)[0].isdigit() for key in keys
        ):
            return True
        if match is None and _stage_marker(labels):
            return True
        return any(
            self._marker_actions[title] & keys
            for title in keys & self._marker_actions.keys()
        )

    def _overlaps_story(self, key: str, speakers: set[str]) -> bool:
        # Short turns also occur in ordinary chapters, sometimes with the
        # very same actor. Query only the observed map keys and cache by key.
        if key not in self._other_speakers:
            self._other_speakers[key] = {
                _speaker_key(row.speaker)
                for row in self._store.exact_rows(key, normalized=True)
                if not is_map_row(self._store, row)
            }
        other = self._other_speakers[key]
        return bool(other and (not speakers or not other.isdisjoint(speakers)))

    def _pending_dialogue(
        self,
        lines: tuple[TextLine, ...],
        minimum_confidence: float,
        current_id: str | None,
    ) -> Literal["pending", "typing"] | None:
        """An incomplete or ambiguous reply must not fall through to lower-box OCR."""
        adjacent = (
            (self._dialogue.get(current_id), self._following.get(current_id))
            if current_id
            else ()
        )
        labels = {
            line: key
            for line in lines
            if line.confidence >= minimum_confidence
            and (key := _speaker_key(line.text)) in self._speaker_keys
        }
        pending = False
        for line in lines:
            if line in labels:
                continue
            speaker, sep, body = line.text.partition(":")
            inline = _speaker_key(speaker) if sep else ""
            speakers = {
                name for label, name in labels.items() if _near_label(label, line)
            }
            if inline in self._speaker_keys:
                speakers = {inline}
            else:
                body = line.text
            observed = prepare_text(body)
            if observed.alphanumeric_length < 2:
                continue
            # A fragment of the current or next turn can retain the position,
            # but a speaker name or a complete ordinary story line cannot.
            if any(
                entry
                and (not speakers or entry.speaker in speakers)
                and entry.text.key.startswith(observed.key)
                for entry in adjacent
            ):
                if not self._overlaps_story(observed.key, speakers):
                    return "typing"
                continue
            if (
                pending
                or line.confidence < minimum_confidence
                or (not speakers and observed.alphanumeric_length < 18)
            ):
                continue
            if observed.key in self._exact_dialogue and self._overlaps_story(
                observed.key, speakers
            ):
                continue
            for i in range(
                bisect_left(self._dialogue_keys, observed.key), len(self._dialogue_keys)
            ):
                key = self._dialogue_keys[i]
                if not key.startswith(observed.key):
                    break
                if not speakers or any(
                    self._dialogue[identity].speaker in speakers
                    for identity in self._exact_dialogue[key]
                ):
                    if not adjacent:
                        return "pending"
                    pending = True
                    break
        return "pending" if pending else None

    def match(
        self,
        lines: Iterable[TextLine],
        minimum_confidence: float,
        *,
        current_id: str | None = None,
    ) -> MapMatch | None:
        """Resolve one occurrence without treating a heading as note text."""
        if not self:
            return None
        groups = group_text_lines(line for line in lines if line.text.strip())
        if not groups:
            return None
        labels: dict[str, list[TextLine]] = defaultdict(list)
        actors: dict[TextLine, str] = {}
        for group in groups:
            for line in group.lines:
                key = _speaker_key(line.text)
                # A faint name separates bubbles but cannot identify a voice.
                if key in self._speaker_keys:
                    actors[line] = key
                if line.confidence >= minimum_confidence and (
                    key in self._speaker_keys or key in self._title_keys
                ):
                    labels[key].append(line)
        speaker_labels = {
            key: boxes for key, boxes in labels.items() if key in self._speaker_keys
        }
        # A detached Continue is a control. Every other lower paragraph
        # prevents an older bubble from being spoken or clicked again.
        transcript = groups
        if len(groups) > 1 and groups[-1].text.strip().casefold() == "continue":
            transcript = groups[:-1]
        ordered = sorted(
            (line for group in transcript for line in group.lines),
            key=lambda line: line.box.top,
        )
        if actors and len(ordered) > 1 and _continue_icon(ordered[-2], ordered[-1]):
            ordered.pop()
        if current_id:
            turn = self._narrated_turn(ordered, actors, minimum_confidence, current_id)
            if turn:
                return turn
        if len(actors) >= 2 or (actors and current_id in self._dialogue):
            turn = self._transcript(ordered, actors, minimum_confidence, current_id)
            if turn or len(actors) >= 2:
                return turn if turn and ordered[-1] in turn.lines else None

        # A faint name cannot turn its own bubble into an unlabelled quote.
        faint = [line for line in actors if line.confidence < minimum_confidence]
        found: dict[tuple[str, str], MapMatch] = {}
        for group in groups:
            for start, first in enumerate(group.lines):
                if first.confidence < minimum_confidence:
                    continue
                uncertain = any(
                    _near_label(label, first) or _detached_right_label(label, first)
                    for label in faint
                )
                speakers = {
                    key: nearby
                    for key, boxes in speaker_labels.items()
                    if (nearby := self._nearby_labels(boxes, first))
                }
                raw = []
                for end in range(start, len(group.lines)):
                    line = group.lines[end]
                    if line.confidence < minimum_confidence:
                        break
                    raw.append(line.text)
                    actual = " ".join(raw)
                    observed = prepare_text(actual)
                    # Longer windows are useful for a complete NPC turn. A
                    # few consecutive rows already establish a note's identity.
                    note_span = end - start < 3
                    label, separator, body = actual.replace("：", ":").partition(":")
                    speaker = _speaker_key(label) if separator else ""
                    inline = speaker in self._speaker_keys and bool(body.strip())
                    dialogue_observed = prepare_text(body) if inline else observed
                    dialogue_length = len(dialogue_observed.key)
                    if not note_span and dialogue_length > self._maximum_dialogue_key:
                        break
                    if not observed.key:
                        continue
                    visible = group.lines[start : end + 1]
                    note = (
                        self._match_note(observed, visible, labels, current_id)
                        if note_span and self._notes
                        else None
                    )
                    dialogue = (
                        self._match_dialogue(
                            dialogue_observed,
                            visible,
                            {speaker: (first,)} if inline else speakers,
                            current_id if end == len(group.lines) - 1 else None,
                            body if inline else actual,
                        )
                        if not uncertain
                        and 0 < dialogue_length <= self._maximum_dialogue_key
                        else None
                    )
                    # A named turn can also be quoted inside a newspaper. The
                    # nearby speaker distinguishes it from an unlabelled excerpt.
                    if (
                        dialogue
                        and note
                        and note.lines == visible
                        and (inline or speakers)
                    ):
                        note = None
                    for match in (note, dialogue):
                        if match is None:
                            continue
                        match_key = match.kind, match.id
                        previous = found.get(match_key)
                        if previous is None or len(match.lines) > len(previous.lines):
                            found[match_key] = match
                    if len(found) > 1:
                        return None
        # Check the final line only after rejecting ambiguous alternatives.
        match = next(iter(found.values()), None)
        if (
            match
            and match.kind == "dialogue"
            and (actors or current_id in self._dialogue)
            and ordered[-1] not in match.lines
        ):
            return None
        return match

    def _narrated_turn(
        self,
        lines: list[TextLine],
        actors: dict[TextLine, str],
        minimum: float,
        current_id: str,
    ) -> MapMatch | None:
        # Some event conversations interleave unsigned paragraphs with
        # named bubbles. Accept only the current or next imported turn.
        current = self._dialogue.get(current_id)
        following = self._following.get(current_id)
        if not current or not (
            current.speaker == "narrator"
            or (following and following.speaker == "narrator")
        ):
            return None
        start = len(lines) - 1
        while start and _wrapped(lines[start - 1], lines[start]):
            start -= 1
        if (
            start
            and lines[start - 1] in actors
            and _detached_right_label(lines[start - 1], lines[start])
        ):
            start -= 1
        bottom = tuple(lines[start:])
        label = next((line for line in reversed(bottom) if line in actors), None)
        if label and label.confidence < minimum:
            return None
        body = bottom[bottom.index(label) + 1 :] if label else bottom
        if not body or any(line.confidence < minimum for line in body):
            return None
        raw = " ".join(line.text for line in body)
        latest = self._match_dialogue(
            prepare_text(raw),
            body,
            {actors[label]: (label,)} if label else {},
            current_id,
            raw,
        )
        if latest and self._dialogue[latest.id] in (current, following):
            if label or self._dialogue[latest.id].speaker == "narrator":
                return latest
        return None

    def _transcript(
        self,
        lines: list[TextLine],
        actors: dict[TextLine, str],
        minimum: float,
        current_id: str | None,
    ) -> MapMatch | None:
        # The map chat retains earlier bubbles, sometimes from the same
        # character. Only a complete bottom bubble may start a new reading.
        starts = [i for i, line in enumerate(lines) if line in actors]
        previous: MapMatch | None = None
        latest = None
        for start, end in zip(starts, [*starts[1:], len(lines)], strict=True):
            latest = None
            label = lines[start]
            if label.confidence < minimum:
                continue
            body = _bubble_lines(lines[start + 1 : end])
            if not body or any(line.confidence < minimum for line in body):
                continue
            anchor = previous.id if previous else current_id
            raw = " ".join(line.text for line in body)
            latest = self._match_dialogue(
                prepare_text(raw),
                body,
                {actors[label]: (label,)},
                anchor,
                raw,
            )
            if latest is None:
                continue
            if not any(_near_label(label, line) for line in body):
                # Require the known speaker and current or next scripted turn.
                if not (
                    anchor
                    and _detached_right_label(label, body[0])
                    and self._dialogue[latest.id]
                    in (self._dialogue.get(anchor), self._following.get(anchor))
                ):
                    latest = None
                    continue
            if previous:
                before, after = previous.rows[0], latest.rows[0]
                if before.chapter != after.chapter or before.sequence >= after.sequence:
                    return None
            previous = latest
        return latest

    @staticmethod
    def _nearby_labels(
        labels: Iterable[TextLine], body: TextLine
    ) -> tuple[TextLine, ...]:
        return tuple(
            line for line in labels if line != body and _near_label(line, body)
        )

    def _match_note(
        self,
        observed: MatchingText,
        visible: tuple[TextLine, ...],
        labels: dict[str, list[TextLine]],
        current_id: str | None,
    ) -> MapMatch | None:
        word_count = observed.key.count(" ") + 1
        if (
            word_count < 2
            or observed.alphanumeric_length < 8
            or observed.key in self._title_keys
        ):
            return None
        distinctive = word_count >= 4 and observed.alphanumeric_length >= 18
        edits = edit_budget(observed) if distinctive else 0
        candidates = []
        for identity in _candidates(observed.key, self._note_postings, edits):
            note = self._notes[identity]
            distance = _note_distance(observed.key, note.body, edits)
            if distance is not None:
                title = self._nearby_labels(labels.get(note.title, ()), visible[0])
                candidates.append((distance, not title, identity, title))
        if not candidates:
            return None
        best = min(candidate[:2] for candidate in candidates)
        choices = [candidate for candidate in candidates if candidate[:2] == best]
        if len(choices) != 1:
            return None
        _, no_title, identity, title = choices[0]
        note = self._notes[identity]
        if (
            not distinctive
            and (no_title or observed.key != note.body)
            and not (
                len(candidates) == 1
                and identity == current_id
                and word_count >= 3
                and observed.alphanumeric_length >= 16
            )
        ):
            return None
        return MapMatch(note.rows, title[:1] + visible, "note", identity)

    def _match_dialogue(
        self,
        observed: MatchingText,
        visible: tuple[TextLine, ...],
        speakers: dict[str, tuple[TextLine, ...]],
        current_id: str | None,
        raw: str,
    ) -> MapMatch | None:
        if len(speakers) > 1:
            return None
        speaker = next(iter(speakers), None)
        key = observed.key
        # A short reply can be a prefix of another turn. Within a known
        # exchange require the entire printed turn, including its punctuation.
        if current_id and (current := self._dialogue.get(current_id)):
            adjacent = [
                entry.row
                for identity in self._exact_dialogue.get(key, ())
                if (entry := self._dialogue[identity])
                in (current, self._following.get(current_id))
                and (
                    entry.speaker == speaker
                    or (speaker is None and entry.speaker == "narrator")
                )
                and entry.row.text.strip() == raw.strip()
                and raw.strip().endswith((".", "?", "!", "…"))
            ]
            if len(adjacent) == 1 and adjacent[0].source_audio_status == "absent":
                row = adjacent[0]
                assert row.line_id is not None
                labels = speakers.get(speaker, ()) if speaker is not None else ()
                return MapMatch(
                    (row,),
                    tuple(dict.fromkeys((*labels[:1], *visible))),
                    "dialogue",
                    row.line_id,
                )
        short = observed.alphanumeric_length < 14 or key.count(" ") < 2
        if short and speaker is None:
            return None
        edits = 0 if short else edit_budget(observed)
        choices: list[tuple[int, str]] = []
        prefix_cost = edits + 1
        start = bisect_right(self._dialogue_keys, key)
        for index in range(start, len(self._dialogue_keys)):
            longer = self._dialogue_keys[index]
            if not longer.startswith(key):
                break
            if speaker is None or any(
                self._dialogue[identity].speaker == speaker
                for identity in self._exact_dialogue[longer]
            ):
                return None
        identities = dict.fromkeys(self._exact_dialogue.get(key, ()))
        if edits:
            identities.update(
                dict.fromkeys(_candidates(key, self._dialogue_postings, edits))
            )
        for identity in identities:
            entry = self._dialogue[identity]
            if speaker is not None and speaker != entry.speaker:
                continue
            evidence = compare_text(observed, entry.text, edits)
            if evidence.prefix_distance is not None:
                prefix_cost = min(prefix_cost, evidence.prefix_distance)
            if (
                evidence.complete
                and evidence.distance <= edits
                and key[-1:] == entry.text.key[-1:]
            ):
                choices.append((evidence.distance, identity))
        if not choices:
            return None
        best = min(distance for distance, _ in choices)
        selected = [identity for distance, identity in choices if distance == best]
        if len(selected) != 1 or prefix_cost <= best:
            return None
        identity = selected[0]
        row = self._dialogue[identity].row
        if self._overlaps_story(self._dialogue[identity].text.key, set(speakers)):
            # Some opening interjections differ from ordinary voiced lines
            # only by a printed question mark. Require that extra evidence.
            if (
                not speaker
                or raw.strip() != row.text.strip()
                or any(
                    not is_map_row(self._store, other)
                    and _speaker_key(other.speaker) == speaker
                    for other in self._store.exact_rows(row.text)
                )
            ):
                return None
        if row.source_audio_status != "absent":
            return None
        labels = speakers.get(speaker, ()) if speaker is not None else ()
        return MapMatch(
            (row,), tuple(dict.fromkeys((*labels[:1], *visible))), "dialogue", identity
        )
