"""Own the current Reading capture and the metrics shown with it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import Lock
from typing import TYPE_CHECKING

from vntts.audio.playback import PlaybackOutcome
from vntts.diagnostics import DiagnosticSnapshot
from vntts.reading.sequence.contracts import sequence_read

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.reading.audio_diagnostics import DiagnosticRouteMetrics
    from vntts.reading.audio_routes import AudioRouteTrace
    from vntts.reading.live import LiveDialogReader
    from vntts.reading.pipeline.timing import LivePipelineMetrics
    from vntts.reading.sequence.contracts import SequenceEventLease
    from vntts.reading.tracking import SpeechChunk


@dataclass(frozen=True)
class AudioTarget:
    capture: object
    reader: LiveDialogReader | None
    run_id: str | None

    def matches(self, capture: object, reader: LiveDialogReader | None) -> bool:
        return (
            self.capture is capture
            and self.reader is reader
            and (
                self.run_id is None
                or (reader is not None and reader.run_id == self.run_id)
            )
        )


class ReadingDiagnostics:
    def __init__(
        self,
        app: AppController,
        handler: Callable[[DiagnosticSnapshot], object] | None,
        interval_seconds: float,
    ) -> None:
        self._app = app
        self._handler = handler or (lambda _snapshot: None)
        self._lock = Lock()
        self._snapshot: DiagnosticSnapshot | None = None
        self._capture = object()
        self._focused = True
        self._interval_ms = interval_seconds * 1000
        self._source = "Not selected"
        self._trace: AudioRouteTrace | None = None
        self._visible_route: tuple[SequenceEventLease, AudioRouteTrace] | None = None

    def latest(self) -> DiagnosticSnapshot | None:
        with self._lock:
            return self._snapshot

    def notify_if_current(self, snapshot: DiagnosticSnapshot) -> None:
        # A manual capture or game change can supersede a commit before dispatch.
        if self.latest() is snapshot:
            self._handler(snapshot)

    @property
    def focused(self) -> bool:
        with self._lock:
            return self._focused

    @property
    def source(self) -> str:
        with self._lock:
            return self._source

    @property
    def trace(self) -> AudioRouteTrace | None:
        with self._lock:
            return self._trace

    def record_route(
        self,
        source: str,
        trace: AudioRouteTrace | None,
        *,
        chunk: SpeechChunk | None = None,
    ) -> None:
        # The diagnostic log follows the audio queue, which can finish preparing
        # older speech after the visible story has moved on.
        if trace is None or not trace.line_id:
            with self._lock:
                self._source, self._trace = source, trace
                if chunk is None:
                    self._visible_route = None
            return
        nav = self._app.navigation
        with nav.lock, self._lock:
            self._source, self._trace = source, trace
            owner = nav.route_owner_locked(chunk)
            if owner is not None:
                self._visible_route = owner, trace

    def sequence_route(
        self, *, blocking: bool
    ) -> tuple[SequenceEventLease, AudioRouteTrace] | None:
        with sequence_read(self._lock, blocking=blocking):
            return self._visible_route

    def clear_sequence_route(self) -> None:
        with self._lock:
            self._visible_route = None

    def clear(self) -> None:
        with self._lock:
            self._snapshot = None
            self._capture = object()
            self._source = "Not selected"
            self._trace = None
            self._visible_route = None

    def update_capture(self, focused: bool, interval_seconds: float) -> bool:
        """Return the previous focus so the controller can handle transitions."""
        with self._lock:
            previous = self._focused
            self._focused = focused
            self._interval_ms = interval_seconds * 1000
            snapshot = self._snapshot
            if snapshot is not None:
                self._snapshot = snapshot = replace(
                    snapshot,
                    game_focused=focused,
                    capture_interval_ms=self._interval_ms,
                )
        if snapshot is not None:
            self.notify_if_current(snapshot)
        return previous

    def _pipeline(self) -> LivePipelineMetrics | None:
        # The reader acquires its own state lock. Never nest it inside ours.
        reader = self._app.live_reader
        return None if reader is None else reader.pipeline.snapshot()

    def _with_runtime(
        self, snapshot: DiagnosticSnapshot, pipeline: LivePipelineMetrics | None
    ) -> DiagnosticSnapshot:
        return replace(
            snapshot,
            capture_interval_ms=self._interval_ms,
            game_focused=self._focused,
            speech_queue_depth=pipeline.speech_queue_depth if pipeline else 0,
            max_speech_queue_depth=pipeline.max_speech_queue_depth if pipeline else 0,
        )

    def publish(
        self, snapshot: DiagnosticSnapshot, *, notify: bool = True
    ) -> DiagnosticSnapshot:
        pipeline = self._pipeline()
        with self._lock:
            self._capture = object()
            self._snapshot = snapshot = self._with_runtime(snapshot, pipeline)
        if notify:
            self.notify_if_current(snapshot)
        return snapshot

    def audio_target(self, chunk: SpeechChunk) -> AudioTarget | None:
        """Bind work to one capture without retaining its images during playback."""
        with self._lock:
            if self._snapshot is None or chunk.explicit_replay:
                return None
            # One-shot captures precede admission to the reader and lack a run ID.
            frame = self._snapshot.capture_provenance or {}
            if frame.get("capture_id") != chunk.capture_id:
                return None
            if frame.get("run_id") not in (None, chunk.run_id):
                return None
            return AudioTarget(self._capture, self._app.live_reader, chunk.run_id)

    def refresh(
        self,
        metrics: DiagnosticRouteMetrics | PlaybackOutcome | None = None,
        source: str | None = None,
        *,
        target: AudioTarget | None = None,
    ) -> None:
        pipeline = self._pipeline()
        with self._lock:
            if self._snapshot is None:
                return
            if target is not None and not target.matches(
                self._capture, self._app.live_reader
            ):
                return
            if metrics is not None and target is None:
                return
            snapshot = self._with_runtime(self._snapshot, pipeline)
            if metrics is not None:
                # Another chunk may already have played for this same frame.
                outcome = metrics if isinstance(metrics, PlaybackOutcome) else None
                snapshot = replace(
                    snapshot,
                    synthesis_ms=metrics.synthesis_ms,
                    playback_ms=outcome.playback_ms if outcome else None,
                    last_first_audio_ms=outcome.first_audio_ms if outcome else None,
                    cache_source=metrics.cache_source,
                    audio_source=source or metrics.audio_source or "Not selected",
                )
            self._snapshot = snapshot
        self.notify_if_current(snapshot)
