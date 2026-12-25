"""Report OCR worker progress and timing without retaining frame contents."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, ParamSpec, TypeVar

from vntts.numeric_values import optional_finite_number

if TYPE_CHECKING:
    from vntts.dialog_capture import OCRUncertainError
    from vntts.reading.frames import FrameSnapshot
    from vntts.reading.live import LiveDialogReader
    from vntts.reading.tracking import IncrementalDialogTracker

_P = ParamSpec("_P")
_R = TypeVar("_R")


def frame_capture_evidence(frame: object) -> tuple[str | None, float | None]:
    try:
        provenance = getattr(frame, "provenance", None)
        capture_id = getattr(provenance, "capture_id", None)
        captured_at = optional_finite_number(
            getattr(provenance, "completed_monotonic", None)
        )
        return capture_id if isinstance(capture_id, str) else None, captured_at
    except Exception:
        return None, None


class TrackerAdmissionDiagnostics:
    def __init__(self, report: Callable[..., object]) -> None:
        self.report = report
        self.identity: tuple[str, int, str, str] | None = None
        self.started_at = self.last_at = 0.0
        self.observations = 0
        self.details: dict[str, object] = {}

    def observe(
        self,
        tracker: IncrementalDialogTracker,
        run_id: str,
        route_kind: str,
        snapshot: FrameSnapshot,
        reason: str | None = None,
    ) -> None:
        try:
            tracker_reason = getattr(tracker, "admission_reason", None)
            if not isinstance(tracker_reason, str):
                return
            details: dict[str, object] = {
                "capture_id": frame_capture_evidence(snapshot.frame)[0],
                "frame_version": snapshot.version,
                "committed_characters": len(tracker.committed_text),
                "latest_characters": len(tracker.latest_text),
                "stable_characters": len(tracker.stable_text),
                "transition_expected": tracker.transition_expected,
            }
            identity = run_id, tracker.generation, reason or tracker_reason, route_kind
        except Exception:
            return
        now = monotonic()
        changed = identity != self.identity
        if changed:
            self.finish()
            self.identity = identity
            self.started_at = now
        self.last_at = now
        self.observations += 1
        self.details = details
        if changed:
            self._emit("started")

    def _emit(self, phase: str) -> None:
        assert self.identity is not None
        run_id, generation, reason, route_kind = self.identity
        try:
            self.report(
                "tracker-admission",
                generation,
                self.last_at,
                run_id=run_id,
                reason=reason,
                route_kind=route_kind,
                phase=phase,
                observations=self.observations,
                started_monotonic=self.started_at,
                completed_monotonic=self.last_at,
                span_ms=(self.last_at - self.started_at) * 1000,
                **self.details,
            )
        except Exception:
            pass

    def finish(self) -> None:
        if self.identity is not None and self.observations > 1:
            # The summary includes the first observation; it is not another attempt.
            self._emit("summary")
        self.identity = None
        self.observations = 0


@dataclass(slots=True)
class OCRAttempt:
    started: float
    outcome: str = "error"
    error_type: str | None = None
    call_ms: float | None = None
    uncertainty: OCRUncertainError | None = None
    refusal: str | None = None
    latest: FrameSnapshot | None = None

    def call_finished(self) -> None:
        self.call_ms = (monotonic() - self.started) * 1000


class OCRDiagnostics:
    def __init__(self, reader: LiveDialogReader) -> None:
        self._reader = reader
        self._stage = "not-started"
        self._progress_at = monotonic()

    def snapshot(self) -> dict[str, object]:
        with self._reader.state_lock:
            future = self._reader.workers.ocr_future
            error = None
            if future is None:
                state = "not-started"
            elif not future.done():
                state = "running" if future.running() else "queued"
            elif future.cancelled():
                state = "cancelled"
            else:
                error = future.exception()
                state = "failed" if error is not None else "finished"
            return {
                "worker_state": state,
                "worker_stage": self._stage,
                "worker_error_type": type(error).__name__ if error else None,
                "worker_progress_age_ms": round(
                    (monotonic() - self._progress_at) * 1000
                ),
                "worker_frame_version": self._reader.frames.processed_version,
                "latest_frame_version": self._reader.frames.latest.version,
            }

    def progress(self, stage: str) -> None:
        with self._reader.state_lock:
            self._stage = stage
            self._progress_at = monotonic()

    def call(
        self,
        stage: str,
        callback: Callable[_P, _R],
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> _R:
        self.progress(stage)
        return callback(*args, **kwargs)

    @contextmanager
    def attempt(
        self,
        run_id: str,
        generation: int,
        snapshot: FrameSnapshot,
    ) -> Iterator[OCRAttempt]:
        attempt = OCRAttempt(monotonic())
        capture_id, provenance_time = frame_capture_evidence(snapshot.frame)
        captured_at = (
            provenance_time
            if provenance_time is not None
            else optional_finite_number(snapshot.captured_at)
        )
        try:
            yield attempt
        except BaseException as error:
            attempt.error_type = type(error).__name__
            raise
        finally:
            completed = monotonic()
            latest = attempt.latest
            freshness: dict[str, object] = {}
            if latest is not None:
                freshness["latest_frame_version"] = latest.version
                freshness["latest_capture_id"] = (
                    capture_id
                    if latest.same_capture(snapshot)
                    else frame_capture_evidence(latest.frame)[0]
                )
            reason = None
            if attempt.outcome == "stale":
                reason = attempt.refusal or "ocr-not-current"
            elif attempt.outcome == "accepted":
                reason = "ocr-current"
            uncertainty = attempt.uncertainty
            self._reader.pipeline.report(
                "ocr-attempt",
                generation,
                completed,
                run_id=run_id,
                capture_id=capture_id,
                frame_version=snapshot.version,
                started_monotonic=attempt.started,
                completed_monotonic=completed,
                frame_age_ms=(attempt.started - captured_at) * 1000
                if captured_at is not None
                else None,
                ocr_call_ms=attempt.call_ms,
                attempt_ms=(completed - attempt.started) * 1000,
                outcome=attempt.outcome,
                reason=reason,
                error_type=attempt.error_type,
                ocr_confidence=uncertainty.result.confidence if uncertainty else None,
                minimum_confidence=uncertainty.minimum_confidence
                if uncertainty
                else None,
                **freshness,
            )
