"""Follow voice matching and offline generation for the Stories progress panel."""

from collections.abc import Callable
from threading import Event
from time import monotonic

from PySide6.QtCore import QObject, QThreadPool, QTimer, Signal

from vntts.async_ui import LatestTaskRunner
from vntts.pregeneration.contract import OfflineGenerationResult
from vntts.pregeneration.jobs.generation import (
    OfflineGenerationProgress,
    OfflineGenerationWorker,
)
from vntts.pregeneration.jobs.pack import OfflinePreparationChanges
from vntts.pregeneration.jobs.queue import PregenerationInput
from vntts.pregeneration.state import PreparationStage, PreparationState
from vntts.pregeneration.ui.progress import GenerationProgressPanel
from vntts.source_audio_progress import SourceAudioProgress


class GenerationProgressController(QObject):
    voiceUpdated = Signal()
    reportRendered = Signal(object)

    def __init__(
        self,
        panel: GenerationProgressPanel,
        workflow: PreparationState,
        generator: OfflineGenerationWorker,
        *,
        preparing_output: Event,
        current_input: Callable[[], PregenerationInput | None],
        thread_pool: QThreadPool,
    ) -> None:
        super().__init__(panel)
        self._panel = panel
        self._workflow = workflow
        self._generator = generator
        self._preparing_output = preparing_output
        self._current_input = current_input
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.poll)
        self.runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.runner.finished.connect(self.report_finished)
        self._voice_started: float | None = None
        self._voice_updated = monotonic()
        self._last_runtime: str | None = None
        self.snapshot: OfflineGenerationProgress | None = None
        self._baseline: tuple[float, int] | None = None
        self._changed_at = monotonic()
        self._error: str | None = None
        self._failure_counts: tuple[int, int] | None = None
        self._changes: OfflinePreparationChanges | None = None

    def stop(self) -> None:
        """End live updates but retain readiness for recovery and publication."""
        self.timer.stop()
        self.runner.cancel()
        self._voice_started = None
        self._last_runtime = None
        self._error = None
        self._panel.read_hint.hide()
        self._panel.set_timing("")
        self._panel.timing.setToolTip("")
        self._panel.set_runtime("")

    def reset(self) -> None:
        """Discard the last report before presenting a different job."""
        self.stop()
        self.snapshot = None
        self._baseline = None
        self._failure_counts = None
        self._changes = None
        self._panel.clear_counts()

    def start_matching(self) -> None:
        self._voice_started = self._voice_updated = monotonic()
        self._refresh_voice_timing()
        self.timer.start()

    def decoder_progress(self, message: str) -> None:
        if self._workflow.matching_voices and not self._workflow.stop_destination:
            self._panel.phase.setText(message)
            self._panel.set_detail("")
            self._panel.bar.setRange(0, 0)
            self._panel.bar.setFormat("")
            self._panel.clear_counts()
            self._record_voice_update()

    def source_audio_progress(self, value: object) -> None:
        if (
            not isinstance(value, SourceAudioProgress)
            or not self._workflow.matching_voices
            or self._workflow.stop_destination
        ):
            return
        self._panel.show_source_audio_progress(value)
        self._record_voice_update()

    def _record_voice_update(self) -> None:
        self._voice_updated = monotonic()
        self._refresh_voice_timing()
        self.voiceUpdated.emit()

    def _refresh_voice_timing(self) -> None:
        if self._voice_started is None:
            return
        now = monotonic()
        elapsed = max(0, int(now - self._voice_started))
        age = max(0, int(now - self._voice_updated))
        self._panel.set_timing(
            f"Voice matching: {elapsed}s elapsed. Last update {age}s ago."
        )

    def start_generation(self, changes: OfflinePreparationChanges | None) -> None:
        source = self._current_input()
        assert source is not None
        self._changes = changes
        self._changed_at = monotonic()
        self._panel.failures.set_input(source)
        self._panel.set_runtime("Generation device: waiting for the worker.")
        self._panel.bar.setRange(0, 0)
        self._panel.bar.setFormat("")
        if changes is not None:
            self._panel.show_counts(
                OfflineGenerationProgress(
                    generated=changes.reused,
                    failed=changes.failed,
                    other_terminal=changes.live_fallbacks,
                    live_fallbacks=changes.live_fallbacks,
                ),
                source.progress_items,
                changes,
            )
        self.timer.start()
        self.poll()

    def start_recovery(self) -> None:
        self.timer.start()

    def poll(self) -> None:
        if self._workflow.stop_destination:
            return
        if self._workflow.matching_voices:
            self._refresh_voice_timing()
            return
        source = self._current_input()
        if source is None or not self._workflow.audio_active:
            self.timer.stop()
            return
        self.refresh_timing()
        if self._preparing_output.is_set() or self.runner.active:
            return
        inspect = getattr(self._generator, "inspect_progress", None)
        if callable(inspect):
            self.runner.start(inspect, source)

    def report_finished(self, progress: object, error: Exception | None) -> None:
        if not self._workflow.audio_active or self._workflow.stop_destination:
            return
        if error is not None or not isinstance(progress, OfflineGenerationProgress):
            self._error = str(error or "Invalid progress response")
            self._last_runtime = None
            self._panel.set_runtime("Generation device: report unavailable.")
            self.refresh_timing()
            return
        self._error = None
        self._show_runtime(progress.runtime_status)
        now = monotonic()
        if progress != self.snapshot:
            self._changed_at = now
        self.snapshot = progress
        if progress.available and self._baseline is None:
            self._baseline = (now, progress.completed)
        self.refresh_timing()
        if progress.available:
            self.render(progress)
        else:
            self.reportRendered.emit(progress)

    def _show_runtime(self, runtime: str | None) -> None:
        if (
            runtime
            and runtime.startswith(("Compute: ", "GPU:", "CPU:", "MOSS C++:"))
            and not any(
                unknown in runtime.lower()
                for unknown in (
                    "unconfirmed",
                    "unknown",
                    "not running",
                    "not loaded",
                    "still loading",
                )
            )
        ):
            # Each line may use a new worker; report its last confirmed placement.
            self._last_runtime = "Last confirmed compute: " + runtime.removeprefix(
                "Compute: "
            )
            runtime = self._last_runtime
        self._panel.set_runtime(
            runtime
            or self._last_runtime
            or "Generation device: waiting for the worker to confirm CPU/GPU use."
        )

    def refresh_timing(self) -> None:
        source = self._current_input()
        assert source is not None
        self._panel.timing.setToolTip(
            self._error
            or "Time since a line or stage changed, not a process-health check. "
            "Model loading and long lines may take time. The estimate excludes final checks."
        )
        if self._error:
            self._panel.set_timing(
                "Progress unavailable; generation may still be running. Retrying..."
            )
            return
        age = max(0, int(monotonic() - self._changed_at))
        progress = self.snapshot
        if progress is None or not progress.available:
            self._panel.set_timing(
                f"Waiting for progress ({age}s). Model loading may take time."
            )
            return
        estimate = ""
        if (
            self._workflow.stage is not PreparationStage.RECOVERING
            and self._baseline is not None
        ):
            started, baseline = self._baseline
            completed = progress.completed - baseline
            remaining = max(0, source.progress_items - progress.completed)
            if remaining == 0:
                estimate = "Generation processed; final checks may still be needed."
            elif completed >= 2:
                # ponytail: per-line average; weight by text length if ETA proves misleading.
                seconds = (monotonic() - started) * remaining / completed
                estimate = (
                    f"About {max(1, round(seconds / 60))} min of generation left."
                )
        self._panel.timing.setToolTip(
            f"Last progress change {age}s ago. " + self._panel.timing.toolTip()
        )
        self._panel.set_timing(
            f"Last progress change {age}s ago. {estimate}".rstrip()
            if age >= 30
            else estimate
        )

    def render(
        self, progress: OfflineGenerationProgress, *, final: bool = False
    ) -> None:
        source = self._current_input()
        assert source is not None
        counts = (progress.failed, progress.other_terminal)
        failures = self._panel.failures
        if final or counts != self._failure_counts:
            self._failure_counts = counts
            if final or any(counts) or failures.failures:
                failures.set_input(source)
            if (
                any(counts)
                or failures.failures
                or (final and failures.inspector.active)
            ):
                failures.refresh()
        if self._workflow.stage is PreparationStage.GENERATING:
            durable_phase = (
                {
                    "generating": "Generating offline audio",
                    "validating": "Checking generated audio",
                    "publishing": "Saving generated audio",
                }.get(progress.active_phase)
                if progress.active_phase is not None
                else None
            )
            if durable_phase is not None:
                self._panel.phase.setText(durable_phase)
        self._panel.show_counts(progress, source.progress_items, self._changes)
        self.reportRendered.emit(progress)

    def render_result(self, result: OfflineGenerationResult) -> None:
        if self._current_input() is None:
            return
        self.render(
            OfflineGenerationProgress(
                result.generated,
                result.failed,
                result.other_terminal,
                live_fallbacks=result.live_fallbacks,
                ready_line_ids=(
                    self.snapshot.ready_line_ids if self.snapshot is not None else ()
                ),
            ),
            final=True,
        )
