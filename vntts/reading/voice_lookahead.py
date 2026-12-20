"""Select nearby dialogue and likely voices for one reading observation."""

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from vntts.dialogue_search import DialogueStore
from vntts.reading import dialogue_keys
from vntts.reading.dialogue import ChapterDialogue, ChapterMatch, story_position

DEFAULT_LOOKAHEAD_ROWS = 80


@dataclass(frozen=True)
class VoiceLookahead:
    store: DialogueStore
    current: ChapterMatch | None
    lookahead_rows: int = field(default=DEFAULT_LOOKAHEAD_ROWS, kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "lookahead_rows", max(1, int(self.lookahead_rows)))

    def recommend(
        self, character: object, text: object, *, limit: int = 3
    ) -> tuple[str, ...]:
        if limit <= 0 or not self.store.has_dialogue:
            return ()
        match = self.current or self._match(character, text)
        if match is None:
            return ()

        rows = self.store.chapter_rows(match.chapter)
        ranked = []
        seen = {dialogue_keys.normalized(character), "narrator", ""}
        for row in self._nearby_rows(rows, match):
            key = dialogue_keys.normalized(row.speaker)
            if key in seen:
                continue
            seen.add(key)
            ranked.append(row.speaker)
            if len(ranked) >= limit:
                return tuple(ranked)

        frequency = Counter(
            row.speaker
            for row in rows
            if dialogue_keys.normalized(row.speaker) not in seen
        )
        ranked.extend(speaker for speaker, _count in frequency.most_common())
        return tuple(ranked[:limit])

    def preflight_rows(self) -> tuple[ChapterDialogue, ...] | None:
        """Return the current chapter lookahead, or ``None`` before it is known."""
        if not self.store.has_dialogue:
            return ()
        if self.current is None:
            return None
        return self._nearby_rows(
            self.store.chapter_rows(self.current.chapter), self.current
        )

    def _nearby_rows(
        self, rows: tuple[ChapterDialogue, ...], match: ChapterMatch
    ) -> tuple[ChapterDialogue, ...]:
        start = bisect_left(rows, story_position(match), key=story_position)
        return rows[start : start + self.lookahead_rows]

    def _match(self, character: object, text: object) -> ChapterMatch | None:
        speaker = dialogue_keys.normalized(character)
        normalized_text = dialogue_keys.normalized(text)
        indexed = self.store.candidates(text)
        candidates = tuple(
            row for row in indexed if dialogue_keys.normalized(row.speaker) == speaker
        )
        speaker_matched = bool(candidates)
        if not candidates:
            candidates = indexed

        if len(normalized_text) < 8:
            chapters = {row.chapter for row in candidates}
            if speaker_matched and len(chapters) == 1:
                row = candidates[0]
                return ChapterMatch(row.chapter, row.sequence, 0.5, row.story_order)
            return None

        best_row = None
        best_score = 0.0
        for row in candidates:
            candidate_text = self.store.normalized_text(row)
            if not candidate_text:
                continue
            if normalized_text in candidate_text or candidate_text in normalized_text:
                score = min(len(normalized_text), len(candidate_text)) / max(
                    len(normalized_text), len(candidate_text)
                )
                score = max(score, 0.9)
            else:
                score = SequenceMatcher(None, normalized_text, candidate_text).ratio()
            if score > best_score:
                best_row = row
                best_score = score

        minimum = 0.62 if speaker_matched else 0.88
        if best_row is None or best_score < minimum:
            return None
        return ChapterMatch(
            best_row.chapter, best_row.sequence, best_score, best_row.story_order
        )
