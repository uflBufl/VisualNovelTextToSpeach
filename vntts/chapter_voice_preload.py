from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack, nullcontext
from copy import copy
from difflib import SequenceMatcher
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING
from weakref import finalize

from durable_file import atomic_output_path

from vntts.bounded_cache import BoundedCache
from vntts.cleanup import temporary_directory
from vntts.dialog import is_symbol_only_text
from vntts.dialogue_search import (
    DialogueRows,
    DialogueStore,
    IndexedDialogueStore,
    MemoryDialogueStore,
)
from vntts.path_safety import copy_regular_file
from vntts.reading import dialogue_keys
from vntts.reading.content.dialogue_projection import (
    dialogue_from_document,
    load_optional_dialogue,
)
from vntts.reading.dialogue import (
    EXACT_STORY_MATCHES,
    ChapterDialogue,
    ChapterMatch,
    ResolutionDiagnostics,
    StoryMatchingCancelled,
    StoryObservationMatch,
    story_position,
)
from vntts.reading.matching.query import Observation
from vntts.reading.matching.resolution import resolve
from vntts.story_text_matching import (
    MatchingText,
    compare_text,
    prepare_text,
)

if TYPE_CHECKING:
    from vntts.reading.map_text import MapTextIndex


class ChapterVoicePreloader:
    """Infer the current story chapter and rank voices likely to speak next."""

    def __init__(
        self, dialogue: Iterable[ChapterDialogue] = (), *, lookahead_rows: int = 80
    ) -> None:
        source = MemoryDialogueStore(dialogue)
        self.store: DialogueStore = source
        self.dialogue: Sequence[ChapterDialogue] = source.rows
        self._indexed_line_count: int | None = len(self.dialogue)
        self.last_resolution_diagnostics: ResolutionDiagnostics = {}
        self.lookahead_rows = max(1, int(lookahead_rows))
        self._matching_shapes: BoundedCache[ChapterDialogue, MatchingText] = (
            BoundedCache(512)
        )
        self._normalized_shapes: BoundedCache[ChapterDialogue, str] = BoundedCache(512)
        self.speaker_names = self.store.speakers()
        self.current_match: ChapterMatch | None = None
        self._matching_cancelled: Callable[[], bool] | None = None

    @classmethod
    def from_store(
        cls, store: DialogueStore, *, lookahead_rows: int = 80
    ) -> "ChapterVoicePreloader":
        preloader = cls(lookahead_rows=lookahead_rows)
        preloader.store = store
        preloader.dialogue = DialogueRows(store)
        preloader._indexed_line_count = (
            len(store)
            if isinstance(store, (IndexedDialogueStore, MemoryDialogueStore))
            else None
        )
        preloader.speaker_names = store.speakers()
        return preloader

    @cached_property
    def map_text(self) -> "MapTextIndex":
        from vntts.reading.map_text import MapTextIndex

        return MapTextIndex.from_store(self.store)

    @property
    def has_dialogue(self) -> bool:
        return self.store.has_dialogue

    @property
    def has_original_speech(self) -> bool:
        return self.store.has_original_speech

    @property
    def has_full_source_audio(self) -> bool:
        return self.store.has_full_source_audio

    def chapter_rows(self, chapter: str) -> tuple[ChapterDialogue, ...]:
        return self.store.chapter_rows(chapter)

    def matching_shape(self, row: ChapterDialogue) -> MatchingText:
        shape = self._matching_shapes.get(row)
        if shape is None:
            shape = prepare_text(row.text)
            self._matching_shapes.put(row, shape)
        return shape

    def normalized_shape(self, row: ChapterDialogue) -> str:
        if isinstance(self.store, MemoryDialogueStore):
            return self.store.normalized_values[row]
        value = self._normalized_shapes.get(row)
        if value is None:
            value = dialogue_keys.normalized(row.text)
            self._normalized_shapes.put(row, value)
        return value

    def matching_snapshot(
        self, *, cancelled: Callable[[], bool] | None = None
    ) -> "ChapterVoicePreloader":
        """Share indexed content, isolating query context and diagnostics."""
        snapshot = copy(self)
        snapshot.last_resolution_diagnostics = self.last_resolution_diagnostics.copy()
        snapshot._matching_cancelled = cancelled
        return snapshot

    def _check_matching_cancelled(self) -> None:
        if self._matching_cancelled is not None and self._matching_cancelled():
            raise StoryMatchingCancelled

    def has_exact_observation(self, character: object, text: object) -> bool:
        """Check the existing index before expanding an incomplete chapter query."""
        return bool(
            self.store.exact_rows(text, speaker=dialogue_keys.normalized(character))
        )

    @classmethod
    def from_document(
        cls, document: Mapping[str, object], *, lookahead_rows: int = 80
    ) -> ChapterVoicePreloader:
        return cls(dialogue_from_document(document), lookahead_rows=lookahead_rows)

    @classmethod
    def load_snapshot(
        cls, path: str | Path, payload: bytes, *, lookahead_rows: int = 80
    ) -> ChapterVoicePreloader:
        """Load captured story bytes with their optional checksum-bound evidence."""
        with ExitStack() as stack:
            directory = stack.enter_context(
                temporary_directory(prefix="vntts-story-snapshot-")
            )
            snapshot = Path(directory) / "story-index.jsonl"
            snapshot.write_bytes(payload)
            evidence = Path(path).with_name("source-audio-semantic-evidence.json")
            try:
                if evidence.is_file() and not evidence.is_symlink():
                    with atomic_output_path(
                        snapshot.with_name(evidence.name)
                    ) as staged:
                        copy_regular_file(evidence, staged)
            except OSError:
                # Unavailable optional evidence cannot authorise source audio.
                pass
            preloader = cls.load_optional(snapshot, lookahead_rows=lookahead_rows)
            if isinstance(preloader.store, IndexedDialogueStore):
                # Matching snapshots share the admitted file until its last SQL owner retires.
                finalize(preloader.store.catalog, stack.pop_all().close)
            return preloader

    @classmethod
    def load_optional(
        cls, path: str | Path | None = None, *, lookahead_rows: int = 80
    ) -> ChapterVoicePreloader:
        if not path:
            return cls(lookahead_rows=lookahead_rows)
        from vntts.reading.content.story_cache import story_catalog_minimum_bytes
        from vntts.reading.content.story_index import open_reading_catalog

        try:
            indexed = Path(path).stat().st_size >= story_catalog_minimum_bytes
        except OSError:
            indexed = False
        if indexed:
            return cls.from_store(
                open_reading_catalog(path).store, lookahead_rows=lookahead_rows
            )
        return cls(load_optional_dialogue(path), lookahead_rows=lookahead_rows)

    def resolve_exact(self, character: object, text: object) -> ChapterDialogue | None:
        """Resolve an OCR line without fuzzy text substitution."""
        line, _result = self.resolve_exact_with_result(character, text)
        return line

    def resolve_unambiguous_original(
        self, character: object, text: object
    ) -> ChapterDialogue | None:
        """Suppress known game speech even when OCR has no speaker or stable ID."""
        speaker = dialogue_keys.normalized(character)
        candidates = self.store.exact_rows(
            text, speaker=None if speaker in {"", "narrator"} else speaker
        )
        if len(candidates) == 1 and candidates[0].has_original_speech:
            return candidates[0]
        return None

    def line_for_id(self, line_id: object) -> ChapterDialogue | None:
        return self.store.line_for_id(str(line_id))

    def story_title_for(self, chapter: str, line_id: object = None) -> str | None:
        line = self.line_for_id(line_id)
        if line is not None:
            return line.story_title
        # Silent events have no line ID. Only an unambiguous chapter identifies
        # their story; a chapter may contain several distinct collections.
        titles = {row.story_title for row in self.chapter_rows(chapter)}
        return next(iter(titles)) if len(titles) == 1 else None

    def select_line_id(self, line_id: object) -> ChapterDialogue | None:
        """Select one checksum-bound canonical line without text re-resolution."""
        line = self.line_for_id(line_id)
        if line is None or not line.line_id or not line.text_sha256:
            return None
        self.current_match = ChapterMatch(
            line.chapter, line.sequence, 1.0, line.story_order
        )
        return line

    def resolve_exact_with_result(
        self, character: object, text: object, *, update_context: bool = True
    ) -> tuple[ChapterDialogue | None, str]:
        """Return an exact line plus an explicit match result for diagnostics."""
        speaker_key = dialogue_keys.normalized(character)
        exact_text = dialogue_keys.exact(text)
        if not exact_text:
            return None, "no-match"
        all_candidates = self.store.exact_rows(text, speaker=speaker_key)
        match_result = "exact"
        normalized_text = dialogue_keys.normalized(text)
        if not all_candidates and normalized_text:
            all_candidates = self.store.exact_rows(
                text, speaker=speaker_key, normalized=True
            )
            match_result = "normalized-exact"
        if match_result == "normalized-exact":
            observed = prepare_text(text)
            all_candidates = tuple(
                row
                for row in all_candidates
                if compare_text(observed, self.matching_shape(row), limit=0).complete
            )
        if not all_candidates:
            return None, "no-match"
        candidates = [row for row in all_candidates if row.line_id and row.text_sha256]
        if not candidates:
            return None, "incomplete-identity"
        if len(candidates) == 1:
            selected = candidates[0]
        elif self.current_match is not None:
            nearby = [
                row for row in candidates if row.chapter == self.current_match.chapter
            ]
            if not nearby:
                return None, "ambiguous"
            distances = [
                (abs(story_position(row) - story_position(self.current_match)), row)
                for row in nearby
            ]
            closest_distance = min(distance for distance, _row in distances)
            closest = [
                row for distance, row in distances if distance == closest_distance
            ]
            if len(closest) != 1:
                return None, "ambiguous"
            selected = closest[0]
        else:
            return None, "ambiguous"
        return self._finish_exact_resolution(selected, match_result, update_context)

    def _finish_exact_resolution(
        self, selected: ChapterDialogue, match_result: str, update_context: bool
    ) -> tuple[ChapterDialogue, str]:
        if update_context:
            self.current_match = ChapterMatch(
                selected.chapter, selected.sequence, 1.0, selected.story_order
            )
        return selected, match_result

    def equivalent_speech_candidates(
        self,
        character: object,
        text: object,
        *,
        line_id: str | None = None,
    ) -> tuple[ChapterDialogue, ...]:
        """Return exact speech equivalents without assigning canonical ownership."""
        speaker = dialogue_keys.normalized(character)
        exact_text = dialogue_keys.exact(text)
        if not speaker or not exact_text:
            return ()
        symbol_only = is_symbol_only_text(text)
        observed = prepare_text(text)
        candidates = tuple(
            row
            for row in self.store.exact_rows(text, speaker=speaker)
            if row.line_id
            and row.text_sha256
            and not row.has_original_speech
            and (
                symbol_only
                or compare_text(observed, self.matching_shape(row), limit=0).complete
            )
        )
        if not candidates:
            return ()
        if line_id is not None:
            return candidates if self.line_for_id(line_id) in candidates else ()

        scope = (
            self.store.candidates(text)
            if self.current_match is None
            else self.chapter_rows(self.current_match.chapter)
        )
        representatives: dict[tuple[str, bool, str], ChapterDialogue] = {}
        for row in scope:
            if (
                row.line_id
                and row.text_sha256
                and not row.has_original_speech
                and dialogue_keys.exact(row.text).startswith(exact_text)
            ):
                representatives.setdefault(
                    (
                        dialogue_keys.normalized(row.speaker),
                        is_symbol_only_text(row.text),
                        dialogue_keys.exact(row.text),
                    ),
                    row,
                )
        # Exact speech reuse retains punctuation when testing typed continuations.
        diagnostics = self.last_resolution_diagnostics
        try:
            match = self.resolve_observation_among(
                character,
                text,
                (row.line_id for row in representatives.values()),
                update_context=False,
            )
        finally:
            self.last_resolution_diagnostics = diagnostics
        return (
            candidates
            if match.complete
            and match.method == "expected-exact"
            and match.line in candidates
            else ()
        )

    def resolve_exact_among(
        self,
        character: object,
        text: object,
        line_ids: Iterable[object],
        *,
        update_context: bool = True,
    ) -> tuple[ChapterDialogue | None, str]:
        """Resolve one OCR observation only among explicit cursor candidates."""
        self._check_matching_cancelled()
        allowed = {str(line_id) for line_id in line_ids if line_id}
        if not allowed:
            return None, "no-expected-candidates"
        exact_text = dialogue_keys.exact(text)
        normalized_text = dialogue_keys.normalized(text)
        speaker_key = dialogue_keys.normalized(character)
        valid = tuple(
            row
            for line_id in allowed
            if (row := self.line_for_id(line_id)) is not None
            and row.text_sha256
            and is_symbol_only_text(row.text) == is_symbol_only_text(text)
        )
        candidates = []
        shape = prepare_text(text)
        match_result = "expected-no-match"
        for exact, observed, require_speaker, result in (
            (True, exact_text, True, "expected-exact"),
            (True, exact_text, False, "expected-text-only"),
            (False, normalized_text, True, "expected-normalized-exact"),
            (False, normalized_text, False, "expected-normalized-text-only"),
        ):
            self._check_matching_cancelled()
            if not observed:
                continue
            candidates = [
                row
                for row in valid
                if (
                    dialogue_keys.exact(row.text)
                    if exact
                    else self.normalized_shape(row)
                )
                == observed
                and (
                    not require_speaker
                    or dialogue_keys.normalized(row.speaker) == speaker_key
                )
                and (
                    exact
                    or compare_text(shape, self.matching_shape(row), limit=0).complete
                )
            ]
            if candidates:
                match_result = result
                break
        if len(candidates) != 1:
            return None, "expected-ambiguous" if candidates else "expected-no-match"
        selected = candidates[0]
        if update_context:
            self.current_match = ChapterMatch(
                selected.chapter, selected.sequence, 1.0, selected.story_order
            )
        return selected, match_result

    def resolve_complete_among(
        self,
        character: object,
        text: object,
        line_ids: Iterable[object] | None,
        *,
        update_context: bool = True,
        prefer_synthesis: bool = False,
        fully_observed_line_id: str | None = None,
    ) -> tuple[ChapterDialogue | None, str]:
        match = self.resolve_observation_among(
            character,
            text,
            line_ids,
            update_context=update_context,
            prefer_synthesis=prefer_synthesis,
            fully_observed_line_id=fully_observed_line_id,
        )
        return match.line, match.method

    def resolve_indexed_complete(
        self,
        character: object,
        text: object,
        *,
        update_context: bool = True,
        prefer_synthesis: bool = False,
        fully_observed_line_id: str | None = None,
    ) -> tuple[ChapterDialogue | None, str]:
        """Discover exact text through the index, retaining chapter completeness."""
        self._check_matching_cancelled()
        indexed = dict.fromkeys(
            (
                *self.store.exact_rows(text),
                *self.store.exact_rows(text, normalized=True),
            )
        )
        line, method = self.resolve_complete_among(
            character,
            text,
            (row.line_id for row in indexed),
            update_context=False,
            prefer_synthesis=prefer_synthesis,
            fully_observed_line_id=fully_observed_line_id,
        )
        if line is None:
            return None, method
        # An exact short row may still be the typed opening of a longer line.
        chapters = dict.fromkeys(row.chapter for row in indexed)
        if self.current_match is not None:
            chapters[self.current_match.chapter] = None
        line, method = self.resolve_complete_among(
            character,
            text,
            (row.line_id for chapter in chapters for row in self.chapter_rows(chapter)),
            update_context=False,
            prefer_synthesis=prefer_synthesis,
            fully_observed_line_id=fully_observed_line_id,
        )
        if line is None or line not in indexed or method not in EXACT_STORY_MATCHES:
            return None, method
        return self._finish_exact_resolution(line, method, update_context)

    def resolve_bounded_among(
        self,
        character: object,
        text: object,
        line_ids: Iterable[object],
        *,
        allow_speaker_evidence: bool = True,
    ) -> tuple[ChapterDialogue | None, str]:
        match = self.resolve_observation_among(
            character,
            text,
            line_ids,
            allow_prefix=True,
            recover_crop_noise=True,
            allow_speaker_evidence=allow_speaker_evidence,
        )
        return match.line, match.method

    def resolve_observation_among(
        self,
        character: object,
        text: object,
        line_ids: Iterable[object] | None = None,
        *,
        allow_prefix: bool = False,
        recover_crop_noise: bool = False,
        allow_speaker_evidence: bool = True,
        update_context: bool = True,
        prefer_synthesis: bool = False,
        fully_observed_line_id: str | None = None,
    ) -> StoryObservationMatch:
        """Assess the same source coverage for canonical text and cursor ownership."""
        self._check_matching_cancelled()
        query = Observation(
            source=self,
            text=text,
            character=character,
            line_ids=line_ids,
            allow_prefix=allow_prefix,
            recover_crop_noise=recover_crop_noise,
            allow_speaker_evidence=allow_speaker_evidence,
            prefer_synthesis=prefer_synthesis,
            fully_observed_line_id=fully_observed_line_id,
        )
        with (
            self.store.query(self._matching_cancelled)
            if query.indexed
            else nullcontext()
        ):
            result = resolve(query)
        self._check_matching_cancelled()
        self.last_resolution_diagnostics = result.diagnostics
        line = result.match.line
        if update_context and line is not None:
            self.current_match = ChapterMatch(
                line.chapter, line.sequence, 1.0, line.story_order
            )
        return result.match

    def resolve_successor_prefix(self, text: str) -> ChapterDialogue | None:
        """Use a shorter stable opening only for an unambiguous next line."""
        current = self.current_match
        if current is None:
            return None
        observed = prepare_text(text)
        if observed.alphanumeric_length < 10:
            return None
        rows = self.chapter_rows(current.chapter)
        position = story_position(current)
        successor = next((row for row in rows if story_position(row) > position), None)
        if successor is None or not successor.line_id or not successor.text_sha256:
            return None
        shape = self.matching_shape(successor)
        if compare_text(observed, shape, limit=0).prefix_distance != 0:
            return None
        # A noisy nameplate and the presence of a WAV cannot break a tie.
        # Include unvoiced lines and near-identical openings by other speakers.
        for row in rows:
            self._check_matching_cancelled()
            if row is successor:
                continue
            if story_position(row) == story_position(successor):
                return None
            evidence = compare_text(observed, self.matching_shape(row), limit=1)
            if evidence.complete or evidence.prefix_distance is not None:
                return None
        # A scene change can invalidate the chapter hint before the next OCR.
        for row in self.store.iter_candidates(observed.key, distance=0):
            if row.chapter != current.chapter and self._matches_prefix(row, observed):
                return None
        return successor

    def resolve_unique_prefix(
        self,
        character: object,
        text: object,
        *,
        minimum_characters: int = 20,
        prefer_synthesis: bool = False,
    ) -> ChapterDialogue | None:
        """Find an unambiguous full line without committing a partial observation."""
        speaker_key = dialogue_keys.normalized(character or "")
        if speaker_key == "narrator":
            speaker_key = ""
        prefix = dialogue_keys.normalized(text)
        if not prefix or len(prefix) < minimum_characters:
            return None
        candidates = self._prefix_candidates(
            speaker_key, prepare_text(text), prefer_synthesis=prefer_synthesis
        )
        if len(candidates) != 1:
            return None
        return candidates[0]

    def resolve_unique_prefix_by_text(
        self, text: object, *, minimum_characters: int = 20
    ) -> ChapterDialogue | None:
        """Find one indexed line when OCR lost or corrupted its nameplate."""
        prefix = dialogue_keys.normalized(text)
        if not prefix or len(prefix) < minimum_characters:
            return None

        observed = prepare_text(text)

        def matches(rows: Iterable[ChapterDialogue]) -> list[ChapterDialogue]:
            return [row for row in rows if self._matches_prefix(row, observed)]

        if self.current_match is not None:
            nearby = matches(self.chapter_rows(self.current_match.chapter))
            return nearby[0] if len(nearby) == 1 else None

        candidates = matches(self.store.candidates(text, distance=0))
        return candidates[0] if len(candidates) == 1 else None

    def is_unique_incomplete_prefix(
        self,
        character: object,
        text: object,
        *,
        minimum_characters: int | None = None,
    ) -> bool:
        """Return whether OCR has one known line prefix but not its full text."""
        speaker_key = dialogue_keys.normalized(character or "")
        if speaker_key == "narrator":
            speaker_key = ""
        prefix = dialogue_keys.normalized(text)
        if not prefix or (
            minimum_characters is not None and len(prefix) < minimum_characters
        ):
            return False
        # Even a short first sentence can belong to a longer game-voiced line.
        short_prefix = minimum_characters is None and len(prefix) < 10
        if short_prefix and not self.has_original_speech:
            return False
        observed = prepare_text(text)
        candidates = self._prefix_candidates(speaker_key, observed)
        return (
            len(candidates) == 1
            and (not short_prefix or candidates[0].has_original_speech)
            and not compare_text(
                observed, self.matching_shape(candidates[0]), limit=0
            ).complete
        )

    def _prefix_candidates(
        self,
        speaker_key: str,
        observed: MatchingText,
        *,
        prefer_synthesis: bool = False,
    ) -> list[ChapterDialogue]:
        def matches(rows: Iterable[ChapterDialogue]) -> list[ChapterDialogue]:
            return [
                row
                for row in rows
                if (
                    not speaker_key
                    or dialogue_keys.normalized(row.speaker) == speaker_key
                )
                and (not prefer_synthesis or not row.has_original_speech)
                and self._matches_prefix(row, observed)
            ]

        if self.current_match is not None:
            nearby = matches(self.chapter_rows(self.current_match.chapter))
            if nearby:
                return nearby
        # Exact prefix lookup uses the same normalized key as source evidence.
        rows = self.store.candidates(observed.key, distance=0)
        return matches(rows)

    def _matches_prefix(self, row: ChapterDialogue, observed: MatchingText) -> bool:
        self._check_matching_cancelled()
        if not row.line_id or not row.text_sha256 or not observed.alphanumeric_length:
            return False
        evidence = compare_text(observed, self.matching_shape(row), limit=0)
        return evidence.complete or evidence.prefix_distance == 0

    def canonical_speaker(
        self,
        character: object,
        *,
        minimum_similarity: float = 0.86,
        margin: float = 0.08,
    ) -> str:
        """Correct a unique, high-confidence OCR drift to a story speaker name."""
        original = str(character or "").strip()
        normalized = dialogue_keys.normalized(original)
        if not normalized or normalized == "narrator":
            return original or "Narrator"
        exact = self.speaker_names.get(normalized)
        if exact is not None:
            return exact
        if len(normalized) < 5 or not self.speaker_names:
            return original

        ranked = sorted(
            (
                SequenceMatcher(None, normalized, candidate).ratio(),
                candidate,
            )
            for candidate in self.speaker_names
            if len(candidate) >= 5
        )
        if not ranked:
            return original
        best_score, best_key = ranked[-1]
        second_score = ranked[-2][0] if len(ranked) > 1 else 0.0
        if best_score < minimum_similarity or best_score - second_score < margin:
            return original
        return self.speaker_names[best_key]

    def recommend(
        self, character: object, text: object, *, limit: int = 3
    ) -> tuple[str, ...]:
        if limit <= 0 or not self.has_dialogue:
            return ()
        # Voice warmup must not change the story scope used by OCR resolution.
        match = self.current_match or self._match(character, text)
        if match is None:
            return ()

        current_speaker = dialogue_keys.normalized(character)
        chapter_rows = self.chapter_rows(match.chapter)
        nearby = [
            row for row in chapter_rows if story_position(row) >= story_position(match)
        ][: self.lookahead_rows]
        ranked = []
        seen = {current_speaker, "narrator", ""}
        for row in nearby:
            key = dialogue_keys.normalized(row.speaker)
            if key in seen:
                continue
            seen.add(key)
            ranked.append(row.speaker)
            if len(ranked) >= limit:
                return tuple(ranked)

        frequency = Counter(
            row.speaker
            for row in chapter_rows
            if dialogue_keys.normalized(row.speaker) not in seen
        )
        ranked.extend(speaker for speaker, _count in frequency.most_common())
        return tuple(ranked[:limit])

    def live_voice_preflight_rows(self) -> tuple[ChapterDialogue, ...] | None:
        """Return the current chapter lookahead, or ``None`` before it is known."""
        if not self.has_dialogue:
            return ()
        if self.current_match is None:
            return None
        rows = self.chapter_rows(self.current_match.chapter)
        return tuple(
            row
            for row in rows
            if story_position(row) >= story_position(self.current_match)
        )[: self.lookahead_rows]

    def _match(self, character: object, text: object) -> ChapterMatch | None:
        speaker = dialogue_keys.normalized(character)
        normalized_text = dialogue_keys.normalized(text)
        indexed = self.store.candidates(text)
        candidates: Sequence[ChapterDialogue] = tuple(
            row for row in indexed if dialogue_keys.normalized(row.speaker) == speaker
        )
        speaker_matched = bool(candidates)
        if not candidates:
            candidates = indexed

        if len(normalized_text) < 8:
            chapters = {row.chapter for row in candidates}
            if speaker_matched and len(chapters) == 1:
                row = next(iter(candidates))
                return ChapterMatch(row.chapter, row.sequence, 0.5, row.story_order)
            return None

        best_row = None
        best_score = 0.0
        for row in candidates:
            candidate_text = self.normalized_shape(row)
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
