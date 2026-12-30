"""Bind recognized text and low-confidence observations to the active reader."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from time import monotonic
from typing import TYPE_CHECKING
from weakref import ref

from vntts.bounded_cache import BoundedCache
from vntts.dialog import ocr_texts_equivalent
from vntts.reading.live import LiveDialogReader

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.dialog_capture import OCRUncertainError
    from vntts.ocr.result import OCRResult
    from vntts.reading.frames import FrameSnapshot
    from vntts.reading.live_ocr.recognition import LiveOCRCheck
    from vntts.reading.recognition import StoryObservationLease


def _frame_reference(frame: object) -> Callable[[], object | None]:
    # Reader snapshots own the captured pixels. Only compare frames still alive.
    try:
        return ref(frame)
    except TypeError:
        # Callback adapters may supply objects without weak-reference support.
        return lambda: frame


@dataclass(frozen=True, slots=True)
class _FrameEvidence:
    frame: Callable[[], object | None]
    context: tuple[str, str | None]
    character: str
    text: str


class DialogFrameEquivalence:
    """Compare admitted dialogue identities within their original frame/run/owner."""

    def __init__(
        self,
        context: Callable[[], tuple[str, str | None] | None],
    ) -> None:
        self.context = context
        self._results: BoundedCache[int, _FrameEvidence] = BoundedCache(8)

    def _lookup(self, frame: object) -> _FrameEvidence | None:
        evidence = self._results.get(id(frame))
        # Python can reuse an expired frame's id for a new capture.
        if evidence is not None and evidence.frame() is frame:
            return evidence
        return None

    def record_admitted(
        self,
        frame: object,
        character: str,
        text: str,
        context: tuple[str, str | None],
    ) -> None:
        if text.strip():
            self._results.put(
                id(frame),
                _FrameEvidence(_frame_reference(frame), context, character, text),
            )

    def bind_route(self, frame: object, context: tuple[str, str | None]) -> None:
        evidence = self._lookup(frame)
        if evidence is not None and evidence.context[0] == context[0]:
            self._results.put(id(frame), replace(evidence, context=context))

    def __call__(self, previous: object, current: object) -> bool:
        # Touch the fixed route anchor even while the latest frame lacks OCR.
        before = self._lookup(previous)
        after = self._lookup(current)
        context = self.context()
        if (
            context is not None
            and before is not None
            and after is not None
            and before.context == after.context == context
        ):
            equivalent = ocr_texts_equivalent(
                before.character, after.character
            ) and ocr_texts_equivalent(
                before.text, after.text, punctuation_fallback=True
            )
            return equivalent and self.context() == context
        return False


class OCREvidence:
    """Own frame comparison, route binding and admission of uncertain OCR."""

    def __init__(self, app: AppController) -> None:
        self._app = app

    def new_comparison(self) -> DialogFrameEquivalence:
        return DialogFrameEquivalence(self._context)

    def _context_locked(self, reader: LiveDialogReader) -> tuple[str, str | None]:
        return reader.run_id, self._app.navigation.transitions.stable_frame_owner()

    def _context(self) -> tuple[str, str | None] | None:
        app = self._app
        with app.navigation.lock:
            reader = app.live_reader
            if not isinstance(reader, LiveDialogReader):
                return None
            return self._context_locked(reader)

    def begin(self, frame: object) -> Callable[[str, str], None] | None:
        """Capture the original cache and owner before running OCR without locks."""
        app = self._app
        with app.navigation.lock:
            reader = app.live_reader
            if not isinstance(reader, LiveDialogReader):
                return None
            comparison = reader.frame_equivalent
            if not isinstance(comparison, DialogFrameEquivalence):
                return None
            return partial(
                comparison.record_admitted, frame, context=self._context_locked(reader)
            )

    def bind_route(
        self,
        snapshot: FrameSnapshot,
        _route_kind: str,
        _character: str | None,
        _text: str,
    ) -> None:
        """A newly accepted route can legitimately establish a new story owner."""
        app = self._app
        with app.navigation.lock:
            reader = app.live_reader
            if not isinstance(reader, LiveDialogReader):
                return
            context = self._context_locked(reader)
            with reader.state_lock:
                if (
                    reader is app.live_reader
                    and reader.frames.routed is snapshot
                    and reader.run_id == context[0]
                    and not reader.frames.uncertain
                    and isinstance(reader.frame_equivalent, DialogFrameEquivalence)
                ):
                    reader.frame_equivalent.bind_route(snapshot.frame, context)

    def admit_uncertain(
        self, error: OCRUncertainError, check: LiveOCRCheck
    ) -> str | None:
        return self.uncertain(error.result, error.minimum_confidence, check=check)

    def uncertain(
        self,
        result: OCRResult,
        minimum_confidence: float,
        *,
        check: LiveOCRCheck | None = None,
        lease: StoryObservationLease | None = None,
    ) -> str | None:
        """Return a refusal or commit a visual hold without cancelling speech."""
        app = self._app
        # A native focus probe can yield to another reader or a different cursor.
        if check is not None:
            if check.reader is not app.live_reader:
                return "ocr-run-changed"
            refusal = check.focus_refusal()
            if refusal is not None:
                return refusal
        report = None
        with app.navigation.lock:
            reader = app.live_reader
            if check is not None:
                if check.reader is not reader:
                    return "ocr-run-changed"
                refusal = check.story_refusal()
                if refusal is not None:
                    return refusal
            with reader.state_lock if reader is not None else nullcontext():
                if reader is not app.live_reader:
                    return "ocr-run-changed"
                if check is not None:
                    refusal = check.state_refusal_locked()
                    if refusal is not None:
                        return refusal
                if lease is not None and app.recognition.lease_locked(lease).stale:
                    return "ocr-not-current"
                transition_owned = app.navigation.prefix.uncertain_locked()
                if reader is not None and not transition_owned:
                    reader.invalidate_observation()
                    report = reader.pipeline.event_locked(
                        "observation-invalidated",
                        reader.active_generation,
                        monotonic(),
                        reason="ocr-uncertain",
                        ocr_confidence=result.confidence,
                        minimum_confidence=minimum_confidence,
                        **reader.speech.diagnostic_context_locked(),
                    )
                warn = app.reading_feedback.ocr_uncertain_locked(
                    reader, result.confidence, minimum_confidence
                )

        # Always deliver the historical event. Only the warning can expire.
        if report is not None:
            report()
        warn()
        return None
