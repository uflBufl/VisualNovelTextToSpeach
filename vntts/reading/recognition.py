"""Coordinate live and manual OCR with the current story and reading session."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from time import monotonic
from typing import TYPE_CHECKING

from vntts.caption_layout import StoryMatcher, select_caption
from vntts.dialog_capture import (
    CapturedDialogFrame,
    DialogFrameEquivalence,
    OCRUncertainError,
    recognize_live_frame,
)
from vntts.games.reverse1999.anecdote_caption import requires_script
from vntts.games.reverse1999.map_chapters import is_map_chapter
from vntts.ocr.result import OCRResult
from vntts.ocr.screen_text import ScreenTextDetection
from vntts.ocr.timeout import CancellationSignal, OCRPreviewCancelled
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.dialogue import (
    EXACT_STORY_MATCHES,
    ChapterDialogue,
    StoryMatchingCancelled,
    StoryObservationMatch,
)
from vntts.reading.live import LiveDialogReader, RecognizedDialog
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.sequence.cursor import StoryCursorState
from vntts.reading.story_matching import (
    Confirmation,
    StoryMatch,
    StoryOCRResolution,
    story_ocr_anchor,
)
from vntts.reading.transition import ReadingTransition, TransitionKind
from vntts.reading_diagnostics import record_diagnostic_event, retain_ocr_resolution
from vntts.voices import is_narrator, is_unattributed_speaker, normalize_character_name

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.ocr.corrections import OCRCorrectionDictionary


@dataclass
class StoryObservationLease:
    owner: tuple[object, ...]
    stale: bool = False
    request_cancelled: Callable[[], bool] | None = None


class StoryRecognition:
    """Capture a bounded search under the story lock, then search without holding it."""

    def __init__(self, app: AppController) -> None:
        self._app = app
        self.serial = 0

    def invalidate(self) -> None:
        self.serial += 1

    def _session_identity(self) -> tuple[object, ...]:
        app = self._app
        cursor, reader = app.navigation.cursor, app.live_reader
        return (
            id(app.settings),
            id(app.capture_target),
            id(app.correction_dictionary),
            app.dialogue_matcher.current_match,
            id(app.navigation.plan),
            id(cursor),
            None if cursor is None else cursor.current_event_id,
            None if cursor is None else cursor.occurrence_id,
            None if cursor is None else cursor.state,
            self.serial,
            id(reader),
            getattr(reader, "run_id", None),
            getattr(reader, "frame_route_epoch", None),
            id(getattr(reader, "stop_event", None)),
            reader.stop_event.is_set()
            if isinstance(reader, LiveDialogReader)
            else None,
            app.shutdown_requested.is_set(),
        )

    def observation_owner(self) -> tuple[object, ...]:
        """Poll without blocking OCR. Only authorize publication under the navigation lock."""
        return self._session_identity(), id(self._app.dialogue_matcher)

    def observation_cancelled(self, lease: StoryObservationLease) -> bool:
        # A match can legitimately advance its own lease. Poll its current owner
        # without taking the navigation lock while holding the OCR request lock.
        return (
            self._app.shutdown_requested.is_set()
            or lease.stale
            or (lease.request_cancelled is not None and lease.request_cancelled())
            or self.observation_owner() != lease.owner
        )

    def _refresh_lease(
        self, request_cancelled: Callable[[], bool] | None = None
    ) -> StoryObservationLease:
        app = self._app
        # Refresh may replace the index. It must never give an old frame
        # permission to match a later run, cursor occurrence or capture.
        with app.navigation.lock:
            session = self._session_identity()

        def cancelled() -> bool:
            return (
                request_cancelled is not None and request_cancelled()
            ) or session != self._session_identity()

        app.prepared_audio.refresh(cancelled=cancelled)
        with app.navigation.lock:
            return StoryObservationLease(
                self.observation_owner(),
                stale=cancelled(),
                request_cancelled=request_cancelled,
            )

    def snapshot_locked(
        self, request_cancelled: Callable[[], bool] | None = None
    ) -> DialogueMatcher:
        app = self._app
        reader = app.live_reader
        stop = reader.stop_event if isinstance(reader, LiveDialogReader) else None
        stopped = stop is not None and stop.is_set()
        shutdown = app.shutdown_requested
        observation_serial = self.serial
        return app.dialogue_matcher.matching_snapshot(
            cancelled=lambda: (
                shutdown.is_set()
                or (request_cancelled is not None and request_cancelled())
                or self.serial != observation_serial
                or (stop is not None and not stopped and stop.is_set())
            )
        )

    def lease_locked(
        self, lease: StoryObservationLease | None = None
    ) -> StoryObservationLease:
        if lease is None:
            return StoryObservationLease(self.observation_owner())
        if self.observation_cancelled(lease):
            lease.stale = True
        return lease

    def recognize_frame(self, frame: object) -> tuple[str, str] | RecognizedDialog:
        app = self._app
        voice_router = app.voice_router
        if voice_router is None:
            raise RuntimeError("The speech engine is not ready")
        lease = self._refresh_lease()
        if lease.stale:
            raise OCRPreviewCancelled("Reading session changed during audio refresh")
        try:
            image = getattr(frame, "image", None)
            provenance = getattr(image, "info", {}).get("capture_provenance")
            identity = (
                {key: provenance.get(key) for key in ("run_id", "capture_id")}
                if isinstance(provenance, dict)
                else {}
            )
            if not identity:
                frame_provenance = getattr(frame, "provenance", None)
                if frame_provenance is not None:
                    identity = {
                        key: getattr(frame_provenance, key, None)
                        for key in ("run_id", "capture_id")
                    }
        except Exception:
            identity = {}

        raw_result: OCRResult | None = None
        resolution: StoryOCRResolution | None = None
        reader = app.live_reader
        comparison = (
            reader.frame_equivalent if isinstance(reader, LiveDialogReader) else None
        )
        evidence_context = app._live_frame_evidence_context()

        def observe_raw_result(result: OCRResult) -> None:
            nonlocal raw_result
            raw_result = result

        def resolve_result(result: OCRResult) -> OCRResult:
            nonlocal resolution
            started = monotonic()
            outcome = "success"
            error_type: str | None = None
            try:
                if isinstance(frame, CapturedDialogFrame) and frame.silent_event_id:
                    resolution = StoryOCRResolution(result, "expected-silent-event")
                    return result
                resolution = self.resolve_result(
                    result,
                    lease=lease,
                    allow_prefix_speaker=True,
                    frame=frame if isinstance(frame, CapturedDialogFrame) else None,
                )
                if lease.stale:
                    raise OCRPreviewCancelled("Reading session changed during matching")
                return resolution.ocr_result
            except OCRPreviewCancelled:
                outcome = "cancelled"
                raise
            except BaseException as error:
                outcome = "error"
                error_type = type(error).__name__
                raise
            finally:
                try:
                    retain_ocr_resolution(
                        frame,
                        raw_result or result,
                        match_result=resolution.match_result
                        if resolution
                        else "resolver-error",
                        line=resolution.line if resolution else None,
                        **identity,
                    )
                    record_diagnostic_event(
                        "ocr",
                        "story-result-resolution",
                        **identity,
                        outcome=outcome,
                        error_type=error_type,
                        resolver_ms=round((monotonic() - started) * 1000, 3),
                    )
                except Exception:
                    pass

        character, text = recognize_live_frame(
            frame,
            voice_router.registry,
            app.settings.ocr_minimum_confidence,
            self._reject_uncertain,
            app.uncertain_frame_recorder,
            app.diagnostics.publish,
            app._resolve_voice_label,
            app.settings.ocr_language,
            app.correction_dictionary,
            ellipsis_speaker_resolver=app.dialogue_matcher,
            result_resolver=resolve_result,
            raw_result_observer=observe_raw_result,
            cancelled=lambda: self.observation_cancelled(lease),
        )
        character = self.canonical_character(character, text, lease=lease)
        with app.navigation.lock:
            if self.lease_locked(lease).stale:
                raise OCRPreviewCancelled("Reading session changed during recognition")
        if (
            isinstance(comparison, DialogFrameEquivalence)
            and evidence_context is not None
        ):
            comparison.record_admitted(frame, character, text, evidence_context)
        if resolution is None:
            return character, text
        canonical_line = resolution.line
        if (
            canonical_line is not None
            and canonical_line.line_id is not None
            and canonical_line.text_sha256 is not None
            and (character, text) == (canonical_line.speaker, canonical_line.text)
        ):
            replacement = bool(
                isinstance(app.speech_backend, GeneratedAudioFallbackBackend)
                and app.speech_backend.reserve_generated_line_for_early_playback(
                    canonical_line
                )
            )
            return RecognizedDialog(
                character,
                text,
                canonical_line.line_id,
                exact_match=resolution.match_result in EXACT_STORY_MATCHES,
                allow_unheard_replacement=replacement,
                observed_text=resolution.rechecked_text
                or (raw_result.text if raw_result is not None else text),
            )
        equivalent_speech = resolution.equivalent_speech
        if equivalent_speech is not None:
            return RecognizedDialog(
                equivalent_speech.speaker,
                equivalent_speech.text,
                None,
                exact_match=True,
                allow_unheard_replacement=False,
                observed_text=raw_result.text if raw_result is not None else text,
            )
        return character, text

    @staticmethod
    def _reject_uncertain(result: OCRResult, minimum_confidence: float) -> None:
        raise OCRUncertainError(result, minimum_confidence)

    def resolve_text(
        self,
        result: OCRResult,
        cancelled: Callable[[], bool] | None = None,
        *,
        lease: StoryObservationLease | None = None,
    ) -> OCRResult:
        return self.resolve_result(
            result, lease=lease, request_cancelled=cancelled
        ).ocr_result

    def resolve_result(
        self,
        result: OCRResult,
        *,
        lease: StoryObservationLease | None = None,
        request_cancelled: Callable[[], bool] | None = None,
        allow_prefix_speaker: bool = False,
        frame: CapturedDialogFrame | None = None,
    ) -> StoryOCRResolution:
        app = self._app
        if not result.text.strip() and (frame is None or frame.ocr_regions is None):
            return StoryOCRResolution(result, "empty")
        if lease is None:
            lease = self._refresh_lease(request_cancelled)
        with app.navigation.lock:
            if self.lease_locked(lease).stale:
                return StoryOCRResolution(result, "stale-observation")
            matcher = app.dialogue_matcher
            speaker, confidence = self._read_speaker(result)
            # Unlike "22?", "222" can be a real name. Only repair it when
            # the active story has an unknown speaker and no such numeric NPC.
            if (
                "".join(result.character.split()) == "222"
                and "222" not in matcher.speaker_names
                and matcher.current_match is not None
                and any(
                    is_unattributed_speaker(row.speaker)
                    for row in matcher.chapter_rows(matcher.current_match.chapter)
                )
            ):
                result = replace(result, character="???")
                if speaker:
                    speaker = result.character
            confident = confidence >= app.settings.ocr_minimum_confidence
            transition = app.navigation.transitions.reading_transition_locked(
                speaker, result.text
            )
            if transition.kind is TransitionKind.AMBIGUOUS:
                return StoryOCRResolution(result, "ambiguous-transition")
            confirmation = self._confirmation_locked(
                result, speaker, confident, transition
            )
            if confirmation is None:
                return StoryOCRResolution(result, "ocr-uncertain")
            backend = app.speech_backend
            query = StoryMatch(
                matcher=self.snapshot_locked(lease.request_cancelled),
                cancelled=lambda: self.observation_cancelled(lease),
                settings=app.settings,
                reader=app.live_reader,
                corrections=app.correction_dictionary,
                backend=backend
                if isinstance(backend, GeneratedAudioFallbackBackend)
                else None,
                automatic=app.prepared_audio.active,
                has_plan=app.navigation.plan is not None,
                line_ids=self._candidate_ids_locked(),
                chapter_line_ids=app.navigation.transitions._chapter_line_ids_locked(),
                fully_observed_line_id=self.fully_observed_line_id(),
                transition=transition.kind,
                confirmation=confirmation,
            )
        try:
            resolution = query.resolve(
                result,
                speaker,
                confidence,
                allow_prefix_speaker=allow_prefix_speaker,
                frame=frame,
            )
        except StoryMatchingCancelled, OCRPreviewCancelled:
            lease.stale = True
            return StoryOCRResolution(result, "stale-observation")
        with app.navigation.lock:
            if self.lease_locked(lease).stale:
                return StoryOCRResolution(result, "stale-observation")
            if resolution.diagnostics is not None:
                matcher.last_resolution_diagnostics = resolution.diagnostics
            if resolution.line is not None and query.automatic:
                matcher.select_line_id(resolution.line.line_id)
            lease.owner = self.observation_owner()
        if resolution.line is not None:
            app.audio_routing.request_original(resolution.line)
        return resolution

    def _read_speaker(self, result: OCRResult) -> tuple[str, float]:
        app = self._app
        confidence = (
            result.confidence
            if result.dialogue_confidence is None
            else result.dialogue_confidence
        )
        confident = confidence >= app.settings.ocr_minimum_confidence
        speaker_confidence = (
            result.confidence
            if result.speaker_confidence is None
            else result.speaker_confidence
        )
        speaker = (
            result.character
            if (confident or result.speaker_confidence is not None)
            and speaker_confidence >= app.settings.ocr_minimum_confidence
            and not is_narrator(result.character)
            and not result.speaker_note
            else ""
        )
        return speaker, confidence

    def _candidate_ids_locked(self) -> tuple[str, ...] | None:
        app = self._app
        plan, cursor = app.navigation.plan, app.navigation.cursor
        matcher = app.dialogue_matcher
        settings = app.settings
        if plan is not None and settings.live_sequence_mode != "off":
            events = (
                (cursor.current_event, *cursor.bounded_visible_successors())
                if cursor is not None
                and cursor.current_event is not None
                and cursor.state
                not in {StoryCursorState.UNSYNCHRONIZED, StoryCursorState.ANCHORING}
                else tuple(plan.events.values())
            )
            return tuple(
                event.line_id
                for event in events
                if event is not None and event.is_speech and event.line_id is not None
            )
        if matcher.current_match is None:
            return None
        return tuple(
            row.line_id
            for row in matcher.chapter_rows(matcher.current_match.chapter)
            if row.line_id
        )

    def _confirmation_locked(
        self,
        result: OCRResult,
        speaker: str,
        confident: bool,
        transition: ReadingTransition,
    ) -> Confirmation | None:
        app = self._app
        matcher = app.dialogue_matcher
        settings = app.settings
        automatic = app.prepared_audio.active
        cursor = app.navigation.cursor
        sequence_active = (
            app.navigation.plan is not None and settings.live_sequence_mode != "off"
        )
        if (
            sequence_active
            and cursor is not None
            and cursor.current_event is not None
            and cursor.state
            not in {
                StoryCursorState.UNSYNCHRONIZED,
                StoryCursorState.ANCHORING,
                StoryCursorState.DESYNCHRONIZED,
            }
        ):
            if transition.kind is TransitionKind.CURRENT:
                assert transition.current is not None
                return Confirmation(line_id=transition.current.line_id)
            if confident and "*" not in result.text:
                return Confirmation()
            sequence_line = (
                transition.expected
                or app.navigation.transitions.dispatched_line_locked()
                if cursor.state == StoryCursorState.WAITING_TRANSITION
                else transition.current
            )
            return Confirmation(sequence_line=sequence_line)

        # A confident OCR result can still misspell a short audio-event label.
        check_event = automatic and (
            result.confidence < settings.ocr_minimum_confidence or "*" in result.text
        )
        if confident and not check_event:
            return Confirmation()
        reader = app.live_reader
        if sequence_active or not isinstance(reader, LiveDialogReader):
            return Confirmation() if confident else None
        current, dispatched, using_origin = story_ocr_anchor(
            reader, matcher, allow_advance_origin=automatic
        )
        if current is None:
            return Confirmation() if confident else None
        confirm_current = not confident and not using_origin
        candidates: tuple[str, ...] = ()
        if (
            confirm_current
            and automatic
            and speaker
            and (speaker, result.text) != (current.speaker, current.text)
        ):
            candidates = tuple(
                row.line_id
                for row in matcher.chapter_rows(current.chapter)
                if row.line_id
            )
        return Confirmation(
            line_id=current.line_id if confirm_current else None,
            candidate_ids=candidates,
            current=current if automatic else None,
            dispatched=dispatched,
            using_advance_origin=using_origin,
        )

    def fully_observed_line_id(self) -> str | None:
        app = self._app
        reader = app.live_reader
        observed = (
            reader.fully_observed_dialog()
            if isinstance(reader, LiveDialogReader)
            else None
        )
        line = (
            app.dialogue_matcher.line_for_id(observed.line_id)
            if observed is not None and observed.line_id is not None
            else None
        )
        current = app.dialogue_matcher.current_match
        return (
            line.line_id
            if line is not None
            and observed is not None
            and (line.speaker, line.text) == (observed.character, observed.text)
            and current is not None
            and (line.chapter, line.sequence, line.story_order)
            == (current.chapter, current.sequence, current.story_order)
            else None
        )

    def select_caption(
        self,
        frame: CapturedDialogFrame,
        detection: ScreenTextDetection,
        minimum_confidence: float,
        cancellation: CancellationSignal,
        *,
        corrections: OCRCorrectionDictionary | None = None,
        expected_matcher: DialogueMatcher | None = None,
    ) -> CapturedDialogFrame:
        app = self._app
        with app.navigation.lock:
            if cancellation.is_set() or app.shutdown_requested.is_set():
                raise OCRPreviewCancelled("Story caption selection cancelled")
            # The catalog also determined which parts of the frame OCR could
            # inspect. Never admit its pixels under a replacement catalog.
            if (
                expected_matcher is not None
                and expected_matcher is not app.dialogue_matcher
            ):
                raise OCRPreviewCancelled("Story source changed during scene detection")
            if detection.dialogue_text_present:
                return frame
            lease = StoryObservationLease(
                self.observation_owner(), request_cancelled=cancellation.is_set
            )
        try:
            silent_id = (
                app.anecdotes.silent_reply(detection) if detection.anecdote else None
            )
            match = None
            if silent_id is None and not requires_script(detection):
                match = self._caption_matcher(cancellation, corrections)
            selected = select_caption(
                frame,
                detection,
                minimum_confidence,
                story_matcher=match,
                silent_event_id=silent_id,
            )
        except StoryMatchingCancelled:
            raise OCRPreviewCancelled("Story caption selection cancelled") from None
        with app.navigation.lock:
            if self.observation_cancelled(lease):
                raise OCRPreviewCancelled("Story caption selection cancelled")
        return selected

    def _caption_matcher(
        self,
        cancellation: CancellationSignal,
        corrections: OCRCorrectionDictionary | None,
    ) -> StoryMatcher | None:
        app = self._app
        with app.navigation.lock:
            matcher = self.snapshot_locked(cancellation.is_set)
            dictionary = (
                app.correction_dictionary if corrections is None else corrections
            )
        if not matcher.has_dialogue:
            return None
        fully_observed_line_id = self.fully_observed_line_id()

        def match(speaker: str, text: str) -> StoryObservationMatch:
            if cancellation.is_set() or app.shutdown_requested.is_set():
                raise StoryMatchingCancelled
            speaker, _ = dictionary.correct_text(speaker)
            corrected, _ = dictionary.correct_text(text)
            matched = matcher.resolve_observation_among(
                speaker,
                corrected,
                update_context=False,
                recover_crop_noise=True,
                fully_observed_line_id=fully_observed_line_id,
            )
            if matched.line is not None and is_map_chapter(matched.line.chapter):
                # A fragment must pass the map matcher, including when the
                # setting is disabled or the game is still typing a reply.
                return StoryObservationMatch(None, "expected-no-match")
            if matched.complete:
                return matched
            equivalents = matcher.equivalent_speech_candidates(
                speaker or "Narrator", corrected
            )
            if equivalents:
                # Ambiguous duplicates have no matched.line. Only an ordinary
                # story occurrence can authorize the caption in that case.
                if all(is_map_chapter(row.chapter) for row in equivalents):
                    return StoryObservationMatch(None, "expected-no-match")
                return StoryObservationMatch(
                    None, "expected-equivalent-speech", complete=True
                )
            return matched

        return match

    def resolve_initial_line(
        self,
        character: str,
        text: str,
        *,
        matcher: DialogueMatcher,
        line_ids: Sequence[str] | None,
        prefer_synthesis: bool,
    ) -> tuple[ChapterDialogue | None, object]:
        """Resolve one complete startup line inside the configured sequence."""
        match = matcher.resolve_observation_among(
            character,
            text,
            line_ids,
            recover_crop_noise=True,
            prefer_synthesis=prefer_synthesis,
        )
        return match.line, match.method

    def initial_line_ids_locked(self) -> tuple[str, ...] | None:
        app = self._app
        plan = app.navigation.plan
        if plan is None or app.settings.live_sequence_mode == "off":
            return None
        return tuple(
            event.line_id
            for event in plan.events.values()
            if event.is_speech and event.line_id is not None
        )

    def resolve_early_dialogue(
        self, character: str, text: str, *, stable: bool = False
    ) -> ChapterDialogue | None:
        app = self._app
        backend = app.speech_backend
        if not isinstance(backend, GeneratedAudioFallbackBackend):
            return None
        # Unprepared story lines must still count: they may share this prefix.
        line = app.dialogue_matcher.resolve_unique_prefix(
            character,
            text,
            prefer_synthesis=app.dialogue_matcher.current_match is None,
        )
        if (
            line is None
            and stable
            and app.prepared_audio.active
            and (
                app.navigation.plan is None or app.settings.live_sequence_mode == "off"
            )
        ):
            line = app.dialogue_matcher.resolve_successor_prefix(text)
            if line is not None and character != line.speaker:
                return None
        if line is None or not backend.reserve_generated_line_for_early_playback(line):
            return None
        return line

    def canonical_character(
        self,
        character: str | None,
        text: str | None = None,
        *,
        lease: StoryObservationLease | None = None,
    ) -> str:
        app = self._app
        original = str(character or "Narrator").strip() or "Narrator"
        if is_unattributed_speaker(original):
            return original
        with app.navigation.lock:
            lease = self.lease_locked(lease)
            if lease.stale:
                return original
            if app.navigation.transitions.expected_prefix_line_locked() is not None:
                lease.owner = self.observation_owner()
                return original
            owner_matcher = app.dialogue_matcher
            matcher = self.snapshot_locked()
            owner = self.observation_owner()
        try:
            canonical = self.canonical_from_story(matcher, original, text)
        except StoryMatchingCancelled:
            lease.stale = True
            return original
        with app.navigation.lock:
            if self.observation_owner() != owner:
                lease.stale = True
                return original
            owner_matcher.current_match = matcher.current_match
            owner_matcher.last_resolution_diagnostics = (
                matcher.last_resolution_diagnostics
            )
            lease.owner = self.observation_owner()
        return canonical

    def canonical_from_story(
        self,
        matcher: DialogueMatcher,
        original: str,
        text: str | None,
    ) -> str:
        app = self._app
        canonicalize = getattr(matcher, "canonical_speaker", None)
        if callable(canonicalize):
            canonical = canonicalize(original)
            if isinstance(canonical, str) and normalize_character_name(
                canonical
            ) != normalize_character_name(original):
                original = canonical

        if text:
            resolve_by_text = getattr(
                matcher,
                "resolve_unique_prefix_by_text",
                None,
            )
            if callable(resolve_by_text):
                line = resolve_by_text(text)
                if line is not None and isinstance(line.speaker, str):
                    return line.speaker

        registry = getattr(app.voice_router, "registry", None)
        if registry is not None:
            canonical = registry.resolve_closest_character(
                original, minimum_similarity=0.86
            )
            if isinstance(canonical, str):
                return canonical

        return self._narrator_fallback(original)

    def _narrator_fallback(self, original: str) -> str:
        app = self._app
        normalized = normalize_character_name(original)
        ranked = sorted(
            (
                SequenceMatcher(None, normalized, candidate).ratio(),
                candidate,
            )
            for candidate in app.narrator_fallback_speakers
            if len(normalized) >= 5 and len(candidate) >= 5
        )
        if ranked:
            best_score, best_key = ranked[-1]
            second_score = ranked[-2][0] if len(ranked) > 1 else 0.0
            if best_score >= 0.86 and best_score - second_score >= 0.08:
                return app.narrator_fallback_names.get(best_key, original)
        return original
