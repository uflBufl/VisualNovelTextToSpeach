"""Match one OCR reading against a snapshot, without mutating the active story."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property, partial

from vntts.audio.events import plan_inline_audio_events
from vntts.dialog_capture import CapturedDialogFrame
from vntts.ocr.corrections import OCRCorrectionDictionary
from vntts.ocr.result import OCRResult
from vntts.ocr.worker import recognize_dialogue_band, recognize_native_dialogue
from vntts.reading import dialogue_keys
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.dialogue import (
    EXACT_STORY_MATCHES,
    ChapterDialogue,
    ResolutionDiagnostics,
    story_position,
)
from vntts.reading.live import LiveDialogReader
from vntts.reading.live_ocr.contracts import RecognizedDialog
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.sequence.candidates import SequenceCandidates
from vntts.reading.transition import TransitionKind
from vntts.settings import AppSettings
from vntts.story_text_matching import compare_text, prepare_text
from vntts.voices import is_unattributed_speaker


@dataclass(frozen=True)
class StoryOCRResolution:
    ocr_result: OCRResult
    match_result: str
    line: ChapterDialogue | None = None
    equivalent_speech: ChapterDialogue | None = None
    rechecked_text: str | None = None
    diagnostics: ResolutionDiagnostics | None = None


@dataclass(frozen=True, kw_only=True)
class Confirmation:
    """Evidence limiting uncertain OCR to an already admitted line or its successor."""

    line_id: str | None = None
    candidate_ids: tuple[str, ...] = ()
    current: ChapterDialogue | None = None
    dispatched: bool = False
    using_advance_origin: bool = False
    sequence_line: ChapterDialogue | None = None
    recover_initial: bool = False


@dataclass(frozen=True, kw_only=True)
class StoryMatch:
    matcher: DialogueMatcher
    cancelled: Callable[[], bool]
    settings: AppSettings
    reader: LiveDialogReader | None
    corrections: OCRCorrectionDictionary
    backend: GeneratedAudioFallbackBackend | None
    automatic: bool
    has_plan: bool
    sequence: SequenceCandidates | None
    fully_observed: RecognizedDialog | None
    transition: TransitionKind
    confirmation: Confirmation

    @property
    def fully_observed_line_id(self) -> str | None:
        return self.fully_observed.line_id if self.fully_observed is not None else None

    @cached_property
    def line_ids(self) -> tuple[str, ...] | None:
        if self.sequence is not None:
            return self.sequence.line_ids
        current = self.matcher.current_match
        if current is None:
            return None
        return tuple(
            row.line_id
            for row in self.matcher.chapter_rows(current.chapter)
            if row.line_id
        )

    def resolve(
        self,
        result: OCRResult,
        speaker: str,
        confidence: float,
        *,
        allow_prefix_speaker: bool,
        frame: CapturedDialogFrame | None,
    ) -> StoryOCRResolution:
        """Resolve bounded evidence first, then try complete lines and visual rechecks."""
        confident = confidence >= self.settings.ocr_minimum_confidence
        confirmation_line_id, prepared_line_match, result, rechecked_text = (
            self._confirm(result, speaker, frame)
        )
        line_ids = self.line_ids
        equivalent_speech = None
        if not result.text.strip() and prepared_line_match is None:
            return StoryOCRResolution(result, "empty")
        if (
            self.confirmation.using_advance_origin
            and prepared_line_match is None
            and not confident
        ):
            return StoryOCRResolution(result, "ocr-uncertain")
        if confirmation_line_id is not None:
            line_ids = (confirmation_line_id,)
        if (
            self.transition is TransitionKind.SUCCESSOR_PREFIX
            and prepared_line_match is None
        ):
            return StoryOCRResolution(result, "owned-prefix")
        line: ChapterDialogue | None
        if prepared_line_match is not None:
            line, match = prepared_line_match
        else:
            line, match = self._match_complete_text(
                speaker,
                result.text,
                line_ids,
                confident=confident,
                confirming=confirmation_line_id is not None,
            )
        if line is not None and match == "appending":
            # Keep tracking the spoken line without committing a half-typed
            # extension as part of the prefix for the next frame.
            return StoryOCRResolution(
                replace(result, character=line.speaker, text=line.text),
                "expected-incomplete",
            )
        if line is None and confident and self.automatic and self.sequence is None:
            if (
                allow_prefix_speaker
                and match == "expected-incomplete"
                and not speaker
                and not result.is_readable(self.settings.ocr_minimum_confidence)
                and self.backend is not None
            ):
                successor = self.matcher.resolve_successor_prefix(result.text)
                if (
                    successor is not None
                    and self.backend.reserve_generated_line_for_early_playback(
                        successor
                    )
                ):
                    # Recover only the name. The tracker still needs a stable
                    # prefix and navigation still requires visual completion.
                    result = replace(
                        result,
                        character=successor.speaker,
                        confidence=confidence,
                        speaker_note="Speaker from the next prepared story line",
                    )
                    match = "expected-prefix-speaker"
            equivalent_speech = next(
                iter(
                    self.matcher.equivalent_speech_candidates(
                        result.character, result.text
                    )
                ),
                None,
            )
        if (
            match == "expected-no-match"
            and equivalent_speech is None
            and line_ids is not None
            and frame is not None
        ):
            retry = self._recheck_dialogue(
                frame,
                result,
                speaker,
                line_ids,
                allow_successor=(
                    self.automatic
                    and self.sequence is None
                    and self.backend is not None
                    and self.backend.library is not None
                ),
            )
            if retry is not None:
                line, match, result = retry
                rechecked_text = result.text
                confidence = result.confidence
        if line is not None:
            result = replace(
                result,
                character=line.speaker,
                text=line.text,
                confidence=(
                    result.confidence if prepared_line_match is not None else confidence
                ),
                source_text_confirmed=not confident or prepared_line_match is not None,
                speaker_note=(
                    f"Speaker from the prepared story; OCR name ignored: {result.character}"
                ),
            )
        return StoryOCRResolution(
            result,
            match,
            line,
            equivalent_speech,
            rechecked_text,
            self.matcher.last_resolution_diagnostics,
        )

    def _match_appended_text(
        self, speaker: str, text: str
    ) -> tuple[ChapterDialogue, str] | None:
        """A live dialogue box may retain several previously spoken lines."""
        previous = self.fully_observed
        if previous is None or not previous.line_id or self.reader is None:
            return None
        if speaker and dialogue_keys.normalized(speaker) != dialogue_keys.normalized(
            previous.character
        ):
            return None
        # Compare the entire box, including older lines that may have reflowed.
        # Keep punctuation in the new text for pauses such as "I...".
        prior, _ = self.corrections.correct_text(
            previous.observed_text or previous.text
        )
        prefix = dialogue_keys.normalized(prior)
        last = dialogue_keys.normalized(previous.text)
        if not last or (prefix != last and not prefix.endswith(" " + last)):
            return None
        tail = dialogue_keys.after_prefix(text, prefix)
        if tail is None:
            return None
        current, _, _ = story_ocr_anchor(
            self.reader, self.matcher, allow_advance_origin=False
        )
        if current is None or current.line_id != previous.line_id:
            return None
        if not tail:
            return (
                current,
                "expected-normalized-exact"
                if speaker
                else "expected-normalized-text-only",
            )
        successor = _unique_successor(
            self.matcher.chapter_rows(current.chapter), current
        )
        if (
            successor is None
            or not successor.line_id
            or successor.speaker != current.speaker
        ):
            return None
        line, match = self.matcher.resolve_exact_among(
            speaker, tail, (successor.line_id,), update_context=False
        )
        if line is not None:
            return line, match
        if dialogue_keys.normalized(successor.text).startswith(
            dialogue_keys.normalized(tail)
        ):
            return current, "appending"
        return None

    def _match_complete_text(
        self,
        speaker: str,
        text: str,
        line_ids: tuple[str, ...] | None,
        *,
        confident: bool,
        confirming: bool,
    ) -> tuple[ChapterDialogue | None, str]:
        line, match = self.matcher.resolve_complete_among(
            speaker,
            text,
            line_ids,
            update_context=False,
            prefer_synthesis=(
                self.sequence is None
                and self.matcher.current_match is None
                and not confirming
            ),
            fully_observed_line_id=self.fully_observed_line_id,
        )
        if (
            line is None
            and (
                match in {"expected-no-match", "no-expected-candidates"}
                or (
                    match == "expected-incomplete"
                    and bool(speaker)
                    and self.matcher.has_exact_observation(speaker, text)
                )
            )
            and confident
            and self.automatic
            and not self.has_plan
            and self.matcher.current_match is not None
        ):
            line, match = self.matcher.resolve_indexed_complete(
                speaker,
                text,
                update_context=False,
                prefer_synthesis=True,
                fully_observed_line_id=self.fully_observed_line_id,
            )
            if (
                line is None
                and not confirming
                and self.sequence is None
                and match in {"expected-no-match", "no-expected-candidates"}
            ):
                appended = self._match_appended_text(speaker, text)
                if appended is not None:
                    return appended
        if not confident and (
            match not in {"expected-exact", "expected-text-only"}
            or (confirming and speaker and match != "expected-exact")
        ):
            return None, "ocr-uncertain"
        if (
            line is not None
            or not confident
            or self.sequence is None
            or self.sequence.current is None
        ):
            return line, match
        chapter_ids = self.sequence.matching_chapter(
            self.matcher.indexed_line_ids(text), self.cancelled
        )
        if chapter_ids:
            chapter_line, chapter_match = resolve_complete_exact_line(
                self.matcher,
                speaker,
                text,
                chapter_ids,
                fully_observed_line_id=self.fully_observed_line_id,
            )
            if chapter_line is not None:
                return chapter_line, chapter_match
        return line, match

    def _confirm_initial(self, speaker: str) -> tuple[ChapterDialogue, str] | None:
        """Only a confirmed occurrence and its visible name can resolve l... or |..."""
        claim = self.confirmation
        target = claim.sequence_line
        if claim.current is not None:
            if claim.dispatched:
                target = _unique_successor(
                    self.matcher.chapter_rows(claim.current.chapter), claim.current
                )
            elif claim.current.line_id == self.fully_observed_line_id:
                target = claim.current
        if (
            target is None
            or not target.line_id
            or self.line_ids is None
            or target.line_id not in self.line_ids
            or target.text not in {"I...", "I ...", "I…", "I …"}
            or dialogue_keys.normalized(target.speaker)
            != dialogue_keys.normalized(speaker)
        ):
            return None
        rows = self.matcher.chapter_rows(target.chapter)
        if any(dialogue_keys.visible(row.text) in {"l...", "|..."} for row in rows):
            return None
        candidate, method = resolve_complete_exact_line(
            self.matcher,
            speaker,
            target.text,
            tuple(row.line_id for row in rows if row.line_id),
            fully_observed_line_id=self.fully_observed_line_id,
        )
        if candidate == target and method == "expected-exact":
            return target, "expected-complete-edit-distance"
        return None

    def _confirm(
        self,
        result: OCRResult,
        speaker: str,
        frame: CapturedDialogFrame | None,
    ) -> tuple[str | None, tuple[ChapterDialogue, str] | None, OCRResult, str | None]:
        confirmation_line_id = self.confirmation.line_id
        if self.confirmation.recover_initial:
            return None, self._confirm_initial(speaker), result, None
        prepared_line_match = None
        rechecked_text = None
        if self.confirmation.candidate_ids:
            candidate, candidate_match = resolve_complete_exact_line(
                self.matcher,
                speaker,
                result.text,
                self.confirmation.candidate_ids,
                fully_observed_line_id=self.fully_observed_line_id,
            )
            if (
                candidate is not None
                and candidate_match == "expected-exact"
                and self.backend is not None
                and self.backend.library is not None
                and self.backend.speed == 1.0
                and candidate.line_id
                and candidate.text_sha256
                and self.backend.library.has_entry(
                    candidate.line_id, candidate.text_sha256
                )
            ):
                confirmation_line_id = candidate.line_id
        if (
            self.confirmation.sequence_line is not None
            and self.backend is not None
            and self.backend.library is not None
        ):
            prepared_line_match = confirm_prepared_line(
                self.matcher,
                None,
                speaker,
                result.text,
                self.backend,
                fully_observed_line_id=self.fully_observed_line_id,
                sequence_line=self.confirmation.sequence_line,
            )
        elif (
            self.confirmation.current is not None
            and confirmation_line_id in (None, self.confirmation.current.line_id)
            and self.backend is not None
            and self.backend.library is not None
        ):
            confirm = partial(
                confirm_prepared_line,
                self.matcher,
                self.confirmation.current,
                speaker,
                backend=self.backend,
                transition_dispatched=self.confirmation.dispatched,
                fully_observed_line_id=self.fully_observed_line_id,
                include_current=not self.confirmation.using_advance_origin,
            )
            prepared_line_match = confirm(result.text)
            if (
                prepared_line_match is None
                and not result.is_readable(self.settings.ocr_minimum_confidence)
                and (
                    self.fully_observed_line_id == self.confirmation.current.line_id
                    or self.confirmation.dispatched
                )
                and frame is not None
                and frame.ocr_regions is not None
                and self.settings.ocr_language.casefold() in {"en", "eng"}
                and not self.matcher.store.exact_rows(result.text)
            ):
                # A moving overlay can break OCR even after the line finished typing.
                # The second reading can only confirm the same bounded candidates.
                band = recognize_dialogue_band(
                    frame.ocr_regions.dialogue.crop(frame.image),
                    cancelled=self.cancelled,
                )
                if band and band[1] >= self.settings.ocr_minimum_confidence:
                    prepared_line_match = confirm(band[0])
                    if prepared_line_match is not None:
                        rechecked_text = band[0]
                        result = replace(
                            result,
                            profile="ppocrv5-band",
                            attempts=result.attempts + 1,
                            dialogue_confidence=band[1],
                        )
        return confirmation_line_id, prepared_line_match, result, rechecked_text

    def _recheck_dialogue(
        self,
        frame: CapturedDialogFrame,
        result: OCRResult,
        speaker: str,
        line_ids: tuple[str, ...],
        *,
        allow_successor: bool,
    ) -> tuple[ChapterDialogue, str, OCRResult] | None:
        # Upscaling can turn moving highlights into confident extra words.
        matcher, reader = self.matcher, self.reader
        settings, current_id = self.settings, self.fully_observed_line_id
        if frame.ocr_regions is None or not isinstance(reader, LiveDialogReader):
            return None
        target = None
        if current_id and reader.can_recheck_dialogue(current_id, result.text):
            target = matcher.line_for_id(current_id)
        elif allow_successor and speaker:
            # A noisy first read can otherwise reach live TTS before we learn
            # the line ID. A dispatched key owns only its immediate successor,
            # including the first visual generation after the transition.
            if (
                reader.advance.callback is None
                or not reader.layout_navigation_allowed()
            ):
                return None
            previous, dispatched, _ = story_ocr_anchor(
                reader, matcher, allow_advance_origin=True
            )
            if previous is None or not dispatched:
                return None
            target = _unique_successor(matcher.chapter_rows(previous.chapter), previous)
            if target is None or target.line_id not in line_ids:
                return None
            key = matcher.matching_shape(target).key
            if not key or f" {key} " not in f" {prepare_text(result.text).key} ":
                return None
        if target is None or (
            speaker
            and dialogue_keys.normalized(speaker)
            != dialogue_keys.normalized(target.speaker)
        ):
            return None
        text, score = recognize_native_dialogue(
            frame.ocr_regions.dialogue.crop(frame.image),
            settings.ocr_language,
            cancelled=self.cancelled,
        )
        if score < settings.ocr_minimum_confidence:
            return None
        corrected, changes = self.corrections.correct_text(text)
        # Require a fresh complete match against all candidates. Prior completion
        # must not turn a prefix into permission to advance.
        candidate, method = matcher.resolve_complete_among(
            speaker, corrected, line_ids, update_context=False
        )
        if candidate != target:
            return None
        return (
            target,
            method,
            replace(
                result,
                text=text,
                profile="native-grayscale",
                attempts=result.attempts + 1,
                confidence=score,
                dialogue_confidence=score,
                corrections=changes,
            ),
        )


def story_ocr_anchor(
    reader: LiveDialogReader,
    matcher: DialogueMatcher,
    *,
    allow_advance_origin: bool,
) -> tuple[ChapterDialogue | None, bool, bool]:
    """Return the accepted line, its key dispatch and use of the prior generation."""
    using_origin = False
    with reader.state_lock:
        chunk = reader.current_canonical_chunk()
        if chunk is None and allow_advance_origin:
            chunk = reader.current_canonical_chunk(confirmed_advance_origin=True)
            using_origin = chunk is not None
        if chunk is None or not chunk.line_id:
            return None, False, False
        dispatched = reader.advance.last_dispatched_generation == chunk.generation
    line = matcher.line_for_id(chunk.line_id)
    if line is None or (chunk.character, chunk.text) != (line.speaker, line.text):
        return None, False, False
    return line, dispatched, using_origin


def _unique_successor(
    rows: Sequence[ChapterDialogue], current: ChapterDialogue
) -> ChapterDialogue | None:
    position = story_position(current)
    following = (row for row in rows if story_position(row) > position)
    first = next(following, None)
    if first is None:
        return None
    second = next(following, None)
    if second is not None and story_position(second) == story_position(first):
        return None
    return first


def resolve_complete_exact_line(
    matcher: DialogueMatcher,
    character: str,
    text: str,
    line_ids: Sequence[str],
    *,
    fully_observed_line_id: str | None,
) -> tuple[ChapterDialogue | None, str]:
    line, match = matcher.resolve_exact_among(
        character, text, line_ids, update_context=False
    )
    if line is None:
        return None, match
    line, match = matcher.resolve_complete_among(
        character,
        text,
        line_ids,
        update_context=False,
        fully_observed_line_id=fully_observed_line_id,
    )
    if match not in EXACT_STORY_MATCHES:
        return None, match
    return line, match


def confirm_prepared_line(
    matcher: DialogueMatcher,
    current: ChapterDialogue | None,
    speaker: str,
    text: str,
    backend: GeneratedAudioFallbackBackend,
    *,
    fully_observed_line_id: str | None,
    transition_dispatched: bool = False,
    include_current: bool = True,
    sequence_line: ChapterDialogue | None = None,
) -> tuple[ChapterDialogue, str] | None:
    library = backend.library
    assert library is not None
    anchor = sequence_line or current
    assert anchor is not None
    rows = matcher.chapter_rows(anchor.chapter)
    expected = [current] if include_current and current is not None else []
    successor = sequence_line
    if transition_dispatched and current is not None:
        successor = _unique_successor(rows, current)
    speaker_key = dialogue_keys.normalized(speaker)
    if sequence_line is not None and (
        speaker and dialogue_keys.normalized(sequence_line.speaker) != speaker_key
    ):
        return None
    if successor is not None:
        expected.append(successor)
    if (
        include_current
        and current is not None
        and not transition_dispatched
        and fully_observed_line_id is not None
        and current.line_id == fully_observed_line_id
        and text == current.text
        and is_unattributed_speaker(current.speaker)
        and (not speaker_key or speaker_key not in matcher.speaker_names)
    ):
        # The same fully seen cue can also prefix its successor. A new
        # misreading of the nameplate must not restart the advance timer.
        return current, "expected-text-only"
    events = {
        row: plan
        for row in expected
        if row.line_id
        and row.text_sha256
        and (not speaker or dialogue_keys.normalized(row.speaker) == speaker_key)
        and (plan := plan_inline_audio_events(row.text)).requires_composition
    }
    # A dispatched next line can establish authority; fresh full observation
    # keeps that authority while its accepted occurrence remains current.
    speech = tuple(
        row
        for row in expected
        if row not in events
        and (
            row == successor
            or (
                fully_observed_line_id is not None
                and row.line_id == fully_observed_line_id
            )
        )
        and (not speaker or dialogue_keys.normalized(row.speaker) == speaker_key)
    )
    if not events and not speech:
        return None
    context = matcher.current_match
    try:
        # Anchor comparisons to the active line while the next line settles.
        if current is not None:
            matcher.select_line_id(current.line_id)
        candidate, match = resolve_complete_exact_line(
            matcher,
            speaker,
            text,
            tuple(row.line_id for row in rows if row.line_id),
            fully_observed_line_id=fully_observed_line_id,
        )
    finally:
        matcher.current_match = context
    if candidate is None and match != "expected-ambiguous":
        observed = prepare_text(text)
        edit_candidates = tuple(events)
        if match != "expected-incomplete":
            edit_candidates += speech
        for expected_line in edit_candidates:
            canonical = matcher.matching_shape(expected_line)
            # Keep a majority of very short lines, even with a two-edit cap.
            limit = max(0, min(2, (canonical.alphanumeric_length - 1) // 2))
            evidence = compare_text(observed, canonical, limit=limit)
            if not evidence.complete:
                continue
            for row in rows:
                if row == expected_line:
                    continue
                competing = compare_text(
                    observed,
                    matcher.matching_shape(row),
                    limit=evidence.distance + 1,
                )
                if competing.distance <= evidence.distance + 1:
                    break
                # A standalone cue can also start the next, longer spoken line.
                if (
                    expected_line not in events
                    and competing.prefix_distance is not None
                    and competing.prefix_distance <= evidence.distance
                    and competing.prefix_ends_at_boundary
                ):
                    break
            else:
                candidate = expected_line
                match = "expected-complete-edit-distance"
                break
    if sequence_line is not None and candidate != sequence_line:
        return None
    if candidate is not None and candidate in speech:
        return candidate, match
    if candidate is None or candidate not in events:
        return None
    assert candidate.line_id is not None and candidate.text_sha256 is not None
    event = events[candidate]
    if (
        not event.spoken_text
        and library.has_rendered_audio_events(candidate.line_id, candidate.text_sha256)
        is not True
    ):
        return (
            (candidate, match)
            if library.find_audio_event_omission(
                candidate.line_id, candidate.text_sha256
            )
            is not None
            else None
        )
    if (
        backend.audio_source_policy == "prefer-generated"
        and backend.speed == 1.0
        and (
            backend.voice_override is None
            or not backend.voice_override(candidate.speaker)
        )
        and library.has_entry(candidate.line_id, candidate.text_sha256)
    ):
        return candidate, match
    return None
