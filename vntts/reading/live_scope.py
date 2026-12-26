"""Identify an initial story line without publishing it until Start is accepted."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from uuid import uuid4

from vntts.capture.screenshot import ScreenCaptureError
from vntts.dialog import is_empty
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.dialogue import StoryMatchingCancelled
from vntts.reading.snapshot import SnapshotSource, read_scope_snapshot
from vntts.reading_diagnostics import record_diagnostic_event

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.diagnostics import DiagnosticSnapshot
    from vntts.ocr.result import OCRResult
    from vntts.ocr.timeout import CancellationSignal
    from vntts.reading.dialogue import ChapterDialogue


@dataclass(slots=True, repr=False)
class PreparedLiveScope:
    """A private match that only its original request can publish."""

    _request: _ScopeRequest
    _line: ChapterDialogue
    _claimed: bool = field(default=False, init=False)

    def accept(self) -> bool:
        request = self._request
        app = request.app
        # Either the native probe or the dialog handler can reenter Start.
        with app.navigation.lock:
            if self._claimed:
                return False
            self._claimed = True
        try:
            with request.checked() as refusal:
                if refusal is None:
                    request.matcher.current_match = request.matching.current_match
                    request.matcher.last_resolution_diagnostics = (
                        request.matching.last_resolution_diagnostics
                    )
            if refusal is not None:
                request.finish(refusal)
                return False
            app.dialog_handler(self._line.speaker, self._line.text)
            request.finish("matched")
            return True
        except Exception as error:
            request.finish("error", error_type=type(error).__name__)
            raise


class _ScopeRequest:
    """Own one attempt across audio refresh, OCR, story search and UI acceptance."""

    def __init__(
        self, app: AppController, cancellation: CancellationSignal | None
    ) -> None:
        self.app = app
        self.cancellation = cancellation
        self.token = uuid4().hex
        self.text_length = 0
        self.match_result: str | None = None

    def claim(self) -> bool:
        app = self.app
        with app.navigation.lock:
            # A cancelled queued task must not displace a newer request.
            if self.cancellation is not None and self.cancellation.is_set():
                return False
            app.live_scope_identification_token = self.token
            app.live_scope_identification_failure = None
            app.live_scope_identification_match_result = None
            app.live_scope_identification_diagnostics = {}
            self.source = SnapshotSource.current(app)
            self.serial = app.observation_serial
            self.window = self._window()
            return (
                not app.shutdown_requested.is_set()
                and app.is_ready
                and not app.is_live_running
                and self.source.voice_router is not None
            )

    def finish(self, outcome: str, **details: object) -> None:
        app = self.app
        with app.navigation.lock:
            if app.live_scope_identification_token == self.token:
                app.live_scope_identification_token = None
                app.live_scope_identification_failure = (
                    None if outcome == "matched" else outcome
                )
        record_diagnostic_event(
            "runtime",
            "live-scope-bootstrap",
            bootstrap_id=self.token,
            outcome=outcome,
            ocr_text_characters=self.text_length,
            match_result=self.match_result,
            **details,
        )

    def cancelled(self) -> bool:
        return (
            self.app.live_scope_identification_token != self.token
            or (self.cancellation is not None and self.cancellation.is_set())
            or self.app.observation_serial != self.serial
            or self.app.shutdown_requested.is_set()
        )

    def _window(self) -> object | None:
        if self.source.settings.capture_mode == "window":
            return getattr(self.source.target, "last_window", None)
        return None

    def _target_changed(self) -> bool:
        app = self.app
        return (
            app.capture_target is not self.source.target
            or app.settings is not self.source.settings
            or app.dialogue_matcher is not self.matcher
            or (self.window is not None and self._window() != self.window)
        )

    def capture_cancelled(self) -> bool:
        # Polled under the OCR request lock. Only read cached identities here.
        return self.cancelled() or self._target_changed()

    def _refusal_locked(self) -> str | None:
        if self.cancelled() or self.app.is_live_running:
            return "cancelled"
        if self._target_changed():
            return "target-changed"
        if self.app.recognition.lease_locked(self.lease).stale:
            return "cancelled"
        return None

    @contextmanager
    def checked(self) -> Iterator[str | None]:
        """Probe focus unlocked, then hold navigation for the caller's commit."""
        app = self.app
        with app.navigation.lock:
            refusal = self._refusal_locked()
            target = app.capture_target
        if refusal is None:
            mode = self.source.settings.capture_mode
            if mode == "screen":
                if not app._is_live_capture_available():
                    refusal = "capture-target-unavailable"
            elif mode != "window" or target is None:
                refusal = "capture-target-unavailable"
            elif not target.is_focused():
                refusal = "focus-lost"
        # Even a negative probe can have raced Stop or a different window.
        with app.navigation.lock:
            yield self._refusal_locked() or refusal

    def _publish_capture(self, snapshot: DiagnosticSnapshot) -> None:
        diagnostics = self.app.diagnostics
        with self.checked() as refusal:
            if refusal is not None:
                return
            committed = diagnostics.publish(snapshot, notify=False)
        diagnostics.notify_if_current(committed)

    def _read(self) -> tuple[str | None, str, tuple[OCRResult, float] | None]:
        uncertain: tuple[OCRResult, float] | None = None

        def defer(result: OCRResult, minimum: float) -> None:
            nonlocal uncertain
            # Admission invalidates the serial, including this request's.
            uncertain = result, minimum

        read = self.source.prepare(
            "scope", diagnostic_handler=self._publish_capture, lease=self.lease
        )
        speaker, text = read_scope_snapshot(read, defer)
        return speaker, text, uncertain

    def prepare(self) -> PreparedLiveScope | None:
        app = self.app
        app.prepared_audio.refresh(cancelled=self.cancelled)
        with app.navigation.lock:
            self.matcher = app.dialogue_matcher
            self.lease = app.recognition.lease_locked()
            self.lease.request_cancelled = self.capture_cancelled

        with self.checked() as refusal:
            # The first native lookup can bind a previously unknown window.
            if refusal is None:
                self.window = self._window()
                self.matching = app.recognition.snapshot_locked(self.capture_cancelled)
                self.lease.staged_matcher = self.matching
        if refusal is not None:
            self.finish("focus-wait" if refusal == "focus-lost" else refusal)
            return None

        try:
            speaker, text, uncertain = self._read()
        except (OCRPreviewCancelled, ScreenCaptureError) as error:
            if isinstance(error, ScreenCaptureError) and not error.cancelled:
                raise
            with self.checked() as refusal:
                reason = refusal or "cancelled"
            self.finish(reason)
            return None

        self.text_length = len(text)
        with self.checked() as refusal:
            if refusal is None and uncertain is None:
                if is_empty(text):
                    refusal = "no-dialog-text"
                else:
                    expected = app.navigation.transitions.expected_prefix_line_locked()
                    line_ids = app.recognition.initial_line_ids_locked()
        if refusal is not None:
            self.finish(refusal)
            return None
        if uncertain is not None:
            refusal = app.recognition.evidence.uncertain(*uncertain, lease=self.lease)
            self.finish("ocr-uncertain" if refusal is None else "cancelled")
            return None
        return self._match(speaker, text, expected is None, line_ids)

    def _match(
        self,
        speaker: str | None,
        text: str,
        canonicalize: bool,
        line_ids: tuple[str, ...] | None,
    ) -> PreparedLiveScope | None:
        app = self.app
        character = str(speaker or "Narrator").strip() or "Narrator"
        try:
            if canonicalize:
                character = app.recognition.canonical_from_story(
                    self.matching, character, text
                )
            line, result = app.recognition.resolve_initial_line(
                character,
                text,
                matcher=self.matching,
                line_ids=line_ids,
                prefer_synthesis=line_ids is None,
            )
        except StoryMatchingCancelled:
            self.finish("cancelled")
            return None
        self.match_result = str(result)
        with self.checked() as refusal:
            if refusal is None:
                app.live_scope_identification_match_result = self.match_result
                self._record_diagnostics_locked(speaker != character)
                if line is not None:
                    return PreparedLiveScope(self, line)
        self.finish(refusal or "story-line-no-match")
        return None

    def _record_diagnostics_locked(self, speaker_canonicalized: bool) -> None:
        app = self.app
        latest = app.get_latest_diagnostic()
        plan = app.navigation.plan
        app.live_scope_identification_diagnostics = {
            **self.matching.last_resolution_diagnostics,
            "live_sequence_mode": app.settings.live_sequence_mode,
            "plan_speech_line_count": (
                sum(event.is_speech for event in plan.events.values())
                if plan is not None
                else 0
            ),
            "speaker_canonicalized": speaker_canonicalized,
            "ocr_confidence": round(latest.confidence, 2)
            if latest is not None
            else 0.0,
            "correction_count": len(latest.corrections) if latest is not None else 0,
        }


def prepare_live_scope(
    app: AppController, *, cancellation: CancellationSignal | None = None
) -> PreparedLiveScope | None:
    request = _ScopeRequest(app, cancellation)
    if not request.claim():
        request.finish("cancelled")
        return None
    try:
        return request.prepare()
    except Exception as error:
        request.finish("error", error_type=type(error).__name__)
        raise
