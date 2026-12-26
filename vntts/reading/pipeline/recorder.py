"""Live reading diagnostics share the reader's lock, never a second lock."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from time import monotonic
from typing import TYPE_CHECKING

from vntts.audio.lifecycle import audio_lifecycle_context
from vntts.reading.pipeline.advance import AdvanceDiagnostics
from vntts.reading.pipeline.ocr import OCRDiagnostics, frame_capture_evidence
from vntts.reading.pipeline.timing import LivePipelineMetrics, SpeechTiming

if TYPE_CHECKING:
    from vntts.reading.frames import FrameSnapshot
    from vntts.reading.live import LiveDialogReader
    from vntts.reading.tracking import SpeechChunk


def deliver_event(
    handler: Callable[..., object] | None,
    report_error: Callable[[Exception], object],
    stage: str,
    generation: int,
    occurred_at: float,
    /,
    **details: object,
) -> None:
    """A broken sink cannot change the result of reading or a sent input."""
    if handler is None:
        return
    try:
        handler(stage, generation, occurred_at, **details)
    except Exception as error:
        try:
            report_error(error)
        except Exception:
            pass


class PipelineRecorder:
    def __init__(
        self, reader: LiveDialogReader, handler: Callable[..., object] | None
    ) -> None:
        self._reader = reader
        self.handler = handler
        self.ocr = OCRDiagnostics(reader)
        self.advance = AdvanceDiagnostics(reader)
        self._timings: dict[str, SpeechTiming] = {}
        self._started_at = monotonic()
        self._metrics = LivePipelineMetrics()

    def restart_locked(self) -> None:
        self._started_at = monotonic()
        self._metrics = LivePipelineMetrics()
        self._timings.clear()
        self.ocr.progress("queued")

    def snapshot(self) -> LivePipelineMetrics:
        with self._reader.state_lock:
            return self._metrics

    def chunk_context(self, chunk: SpeechChunk) -> dict[str, object]:
        return {
            "run_id": chunk.run_id or self._reader.run_id,
            "playback_id": chunk.playback_id,
            "generation": chunk.generation,
            "chunk_id": chunk.chunk_id,
            "capture_id": chunk.capture_id,
        }

    def event_locked(
        self,
        stage: str,
        generation: int,
        occurred_at: float | None = None,
        **details: object,
    ) -> Callable[[], None]:
        """Bind context at the transition. Deliver only after releasing the lock."""
        reader = self._reader
        context = audio_lifecycle_context.get()
        if not context and stage in {
            "key-input",
            "key-dispatch",
            "confirmed-next-dialogue",
            "auto-advance-withheld",
            "auto-advance-timeout",
            "reading-control",
        }:
            chunk = reader.playback.last_dispatched
            if (
                chunk is not None
                and chunk.generation == generation
                and chunk.run_id == reader.run_id
            ):
                context = self.chunk_context(chunk)
        if stage in {"key-dispatch", "confirmed-next-dialogue", "auto-advance-timeout"}:
            dispatch_id = reader.advance.dispatch_id_locked(generation)
            if dispatch_id is not None:
                details.setdefault("dispatch_id", dispatch_id)
        details = {"run_id": reader.run_id, **(context or {}), **details}
        details.pop("generation", None)
        if details["run_id"] == reader.run_id:
            details.setdefault("run_started_at", self._started_at)
        return partial(
            deliver_event,
            self.handler,
            reader.report_error,
            stage,
            generation,
            monotonic() if occurred_at is None else occurred_at,
            **details,
        )

    def report(
        self,
        stage: str,
        generation: int,
        occurred_at: float | None = None,
        **details: object,
    ) -> None:
        with self._reader.state_lock:
            emit = self.event_locked(stage, generation, occurred_at, **details)
        emit()

    def captured_locked(self) -> None:
        self._metrics = replace(
            self._metrics,
            captured_frames=self._metrics.captured_frames + 1,
            last_capture_at=monotonic(),
        )

    def routed_locked(self, snapshot: FrameSnapshot, kind: str) -> None:
        capture_id, _ = frame_capture_evidence(snapshot.frame)
        metrics = self._metrics
        if kind == "ocr":
            now = monotonic()
            metrics = replace(
                metrics,
                recognized_frames=metrics.recognized_frames + 1,
                last_ocr_at=now,
                last_ocr_capture_at=snapshot.captured_at,
                last_ocr_capture_id=capture_id,
                last_ocr_frame_version=snapshot.version,
                last_speaker_resolved_at=now,
            )
        self._metrics = replace(
            metrics,
            last_route_capture_at=snapshot.captured_at,
            last_route_capture_id=capture_id,
            last_route_frame_version=snapshot.version,
            last_route_ocr_at=metrics.last_ocr_at
            if kind in {"ocr", "cached"}
            else None,
            last_route_kind=kind,
        )

    def generation_locked(self, generation: int, reports: ExitStack) -> None:
        metrics = self._metrics
        captured = metrics.last_route_capture_at
        ocr = (
            metrics.last_ocr_at
            if metrics.last_route_kind is None
            else metrics.last_route_ocr_at
        )
        # ExitStack runs callbacks in reverse. Deliver capture, OCR, stable text.
        for stage, timestamp in (
            ("stable-text", monotonic()),
            ("ocr", ocr),
            ("capture", metrics.last_capture_at if captured is None else captured),
        ):
            if timestamp is not None:
                reports.callback(
                    self.event_locked(
                        stage,
                        generation,
                        timestamp,
                        capture_id=metrics.last_ocr_capture_id
                        if stage == "ocr"
                        else metrics.last_route_capture_id,
                        frame_version=metrics.last_ocr_frame_version
                        if stage == "ocr"
                        else metrics.last_route_frame_version,
                        visibility_provenance="canonical-visual-frame"
                        if metrics.last_route_kind == "canonical"
                        else "recognized-captured-frame",
                    )
                )

    def dispatched_locked(self, at: float) -> None:
        self._metrics = replace(self._metrics, last_auto_advance_dispatched_at=at)

    def confirmed_locked(self, generation: int, attempt: int) -> Callable[[], None]:
        now = monotonic()
        self._metrics = replace(self._metrics, last_auto_advance_at=now)
        return self.event_locked(
            "confirmed-next-dialogue", generation, now, attempt=attempt
        )

    def text_visible_locked(self) -> None:
        now = monotonic()
        captured = self._metrics.last_ocr_capture_at
        self._metrics = replace(
            self._metrics,
            last_text_visible_at=now if captured is None else captured,
            last_speaker_resolved_at=now,
        )

    def queue_changed_locked(self) -> None:
        depth = self._reader.speech.depth_locked()
        if depth != self._metrics.speech_queue_depth:
            self._metrics = replace(
                self._metrics,
                speech_queue_depth=depth,
                max_speech_queue_depth=max(self._metrics.max_speech_queue_depth, depth),
            )

    def sentence_ready_locked(self, chunk: SpeechChunk) -> None:
        now = monotonic()
        self.queue_changed_locked()
        self._metrics = replace(
            self._metrics, last_sentence_ready_at=now, last_ocr_stable_at=now
        )
        # A later preparation may already start before this attempt plays.
        self._timings[chunk.playback_id] = SpeechTiming(
            chunk.generation,
            self._metrics.last_text_visible_at,
            now,
            canonical_full=self._canonical_at(chunk.generation),
        )

    def discard_locked(self, chunk: SpeechChunk) -> None:
        if self._reader.playback.current is not chunk:
            self._timings.pop(chunk.playback_id, None)
        if not self._timings:
            # Drop the table allocated for a whole document, including rows
            # already removed by playback_finished_locked.
            self._timings.clear()
        self.queue_changed_locked()

    def clear_locked(self) -> None:
        # A player can still report audio it wrote before the interruption.
        # Its finally block retires these origins after that last callback.
        playing = self._reader.playback.current
        self._timings = {
            key: timing
            for key, timing in self._timings.items()
            if playing is not None and key == playing.playback_id
        }
        self.queue_changed_locked()

    def preparing_locked(self, chunk: SpeechChunk) -> float:
        now = monotonic()
        self._metrics = replace(self._metrics, last_generation_started_at=now)
        timing = self._timings.get(chunk.playback_id)
        if timing is not None:
            timing.generation_started = now
        return now

    def synthesized_locked(self) -> None:
        self._metrics = replace(self._metrics, last_synthesis_at=monotonic())

    def playback_started_locked(self, chunk: SpeechChunk) -> float:
        now = monotonic()
        timing = self._timings.get(chunk.playback_id)
        if timing is None:
            timing = self._latest_timing(chunk.generation)
            self._timings[chunk.playback_id] = timing
        timing.playback_started = now
        self._metrics = replace(self._metrics, last_playback_started_at=now)
        return now

    def playback_finished_locked(self, chunk: SpeechChunk, completed: bool) -> float:
        now = monotonic()
        self._timings.pop(chunk.playback_id, None)
        if chunk.run_id in (None, self._reader.run_id):
            self._metrics = replace(
                self._metrics,
                last_playback_completed_at=now,
                last_playback_at=now if completed else self._metrics.last_playback_at,
            )
        return now

    def _canonical_at(self, generation: int) -> float | None:
        if self._metrics.last_canonical_full_text_generation == generation:
            return self._metrics.last_canonical_full_text_at
        return None

    def _latest_timing(self, generation: int) -> SpeechTiming:
        metrics = self._metrics
        return SpeechTiming(
            generation,
            metrics.last_text_visible_at,
            metrics.last_ocr_stable_at,
            metrics.last_generation_started_at,
            metrics.last_playback_started_at,
            self._canonical_at(generation),
        )

    def _record_first_pcm_locked(self, generation: int, timestamp: float) -> None:
        if generation == self._reader.active_generation:
            self._metrics = replace(
                self._metrics,
                last_first_pcm_at=timestamp,
                last_first_pcm_generation=generation,
            )

    def prepared_pcm(self, chunk: SpeechChunk) -> None:
        """Opaque prepared audio has no player callback to measure its onset."""
        with self._reader.state_lock:
            if not self._reader.playback.is_allowed_locked(chunk):
                return
            now = monotonic()
            self._record_first_pcm_locked(chunk.generation, now)
            emit = self.event_locked(
                "first-pcm",
                chunk.generation,
                now,
                chunk_id=chunk.chunk_id,
                chunk_ordinal=chunk.ordinal,
                chunk_characters=len(chunk.text),
            )
        emit()

    def first_pcm(
        self,
        timestamp: float | None = None,
        *,
        provenance: str = "measured",
        chunk: SpeechChunk | None = None,
    ) -> None:
        reader = self._reader
        occurred_at = monotonic() if timestamp is None else timestamp
        measured = provenance == "measured"
        with reader.state_lock:
            chunk = chunk or reader.playback.current
            generation = (
                chunk.generation if chunk is not None else reader.active_generation
            )
            timing = None
            if chunk is not None and chunk.run_id in (None, reader.run_id):
                timing = self._timings.get(chunk.playback_id)
            # Direct observations have no queue admission. A retired attempt
            # must never borrow the timings of its successor, even on one line.
            if timing is None and (chunk is None or chunk.run_id is None):
                timing = self._latest_timing(generation)
            if timing is None:
                timing = SpeechTiming(generation, None, None)
            elif measured:
                self._record_first_pcm_locked(generation, occurred_at)

            context: dict[str, object] = {}
            details: dict[str, object] = {}
            if chunk is not None:
                if not chunk.explicit_replay and chunk.first_observed_at is not None:
                    timing = replace(timing, visible=chunk.first_observed_at)
                context = self.chunk_context(chunk)
                context.pop("generation")
                details.update(
                    chunk_ordinal=chunk.ordinal,
                    chunk_characters=len(chunk.text),
                    explicit_replay=chunk.explicit_replay,
                )
            details.update(timing.delays(occurred_at))
            emit = self.event_locked(
                "first-pcm" if measured else "audio-onset-estimate",
                generation,
                occurred_at,
                timing_provenance=provenance,
                measurement="first-pcm-write-returned"
                if measured
                else "backend-offset-from-controller-dispatch",
                **context,
                **details,
            )
            canonical = timing.canonical_full
            correction = None
            if measured and canonical is not None and canonical > occurred_at:
                correction = self.event_locked(
                    "canonical-full-text",
                    generation,
                    canonical,
                    first_pcm_before_canonical_full_ms=round(
                        (canonical - occurred_at) * 1000
                    ),
                    **context,
                )
        emit()
        if correction is not None:
            correction()

    def canonical_full_text(
        self, *, line_id: str | None = None, timestamp: float | None = None
    ) -> bool:
        occurred_at = monotonic() if timestamp is None else timestamp
        with self._reader.state_lock:
            generation = self._reader.active_generation
            if generation < 1:
                return False
            previous = self._metrics
            self._metrics = replace(
                previous,
                last_canonical_full_text_at=occurred_at,
                last_canonical_full_text_generation=generation,
            )
            for timing in self._timings.values():
                if timing.generation == generation:
                    timing.canonical_full = occurred_at
            details: dict[str, object] = (
                {"line_id": line_id} if line_id is not None else {}
            )
            if (
                previous.last_first_pcm_generation == generation
                and previous.last_first_pcm_at is not None
                and previous.last_first_pcm_at <= occurred_at
            ):
                details["first_pcm_before_canonical_full_ms"] = round(
                    (occurred_at - previous.last_first_pcm_at) * 1000
                )
            emit = self.event_locked(
                "canonical-full-text", generation, occurred_at, **details
            )
        emit()
        return True
