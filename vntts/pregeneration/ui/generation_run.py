"""Run one confirmed Stories request through generation, repair and final save."""

from collections.abc import Callable

from PySide6.QtCore import QObject, QThreadPool, Signal

from vntts.async_ui import LatestTaskRunner
from vntts.pregeneration.contract import OfflineGenerationResult
from vntts.pregeneration.jobs.pipeline import (
    GenerationPipeline,
    GenerationRequest,
    PublishedGeneration,
)
from vntts.pregeneration.jobs.recovery import OfflineRecoveryResult
from vntts.pregeneration.state import PreparationStage, PreparationState
from vntts.pregeneration.ui.generation_progress import GenerationProgressController
from vntts.reading.sequence.status import PreparedSequenceResult


class GenerationRunController(QObject):
    """Keep the foreground busy across worker handoffs, including synchronous failures."""

    started = Signal()
    waiting = Signal()
    paused = Signal(object, object)
    cancelled = Signal()
    published = Signal(object)

    def __init__(
        self,
        progress: GenerationProgressController,
        workflow: PreparationState,
        *,
        pipeline: GenerationPipeline,
        sequence: Callable[[], PreparedSequenceResult],
        thread_pool: QThreadPool,
    ) -> None:
        super().__init__(progress)
        self._progress = progress
        self._workflow = workflow
        self._pipeline = pipeline
        self._sequence = sequence
        self.runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.runner.finished.connect(self._finished)
        self._request: GenerationRequest | None = None
        self.generation: OfflineGenerationResult | None = None
        self.recovery: OfflineRecoveryResult | None = None

    def reset(self) -> None:
        self.generation = None
        self.recovery = None

    def start(self, request: GenerationRequest) -> None:
        self.reset()
        self._request = request
        self._workflow.stage = PreparationStage.GENERATING
        self._pipeline.preparing_output.set()
        self.started.emit()
        self.runner.start(self._pipeline.generate, request)

    def _finish(self) -> None:
        self._request = None
        self._workflow.finish()

    def _finished(self, result: object, error: Exception | None) -> None:
        stage = self._workflow.stage
        if stage is PreparationStage.GENERATING:
            # Also clear the gate if the pool refused to start the worker.
            self._pipeline.preparing_output.clear()
        if self._workflow.audio_active:
            self._progress.stop()

        # A committed pack must reach the dialog even if cancellation arrived
        # while the worker was returning. The dialog chooses where to navigate.
        if stage is PreparationStage.PUBLISHING_PACK and isinstance(
            result, PublishedGeneration
        ):
            self._finish()
            self.published.emit(result)
            return
        if self._workflow.stop_destination:
            self._finish()
            self.cancelled.emit()
            return
        if error is None:
            if stage is PreparationStage.PUBLISHING_PACK:
                error = TypeError("Offline pack save returned an invalid result")
            elif isinstance(result, OfflineRecoveryResult):
                self.recovery = result
                self._advance(
                    result.generation, result.remaining_failed, recovered=True
                )
                return
            elif stage is PreparationStage.RECOVERING:
                error = TypeError("Automatic recovery returned an invalid result")
            elif isinstance(result, OfflineGenerationResult):
                self._advance(result, result.failed, recovered=False)
                return
            else:
                error = TypeError("Offline generation returned an invalid result")
        self._finish()
        self.paused.emit(stage, error)

    def _advance(
        self, generation: OfflineGenerationResult, failed: int, *, recovered: bool
    ) -> None:
        self.generation = generation
        stage = self._workflow.audio_finished(failed, recovered=recovered)
        if stage is PreparationStage.IDLE:
            self._progress.render_result(generation)
            self._finish()
            self.paused.emit(PreparationStage.RECOVERING, None)
            return

        assert self._request is not None
        if stage is PreparationStage.RECOVERING:
            self.waiting.emit()
            self._progress.render_result(generation)
            self._progress.start_recovery()
            self.runner.start(self._pipeline.recover, self._request, generation)
            return

        self._progress.render_result(generation)
        sequence = self._sequence()
        self.waiting.emit()
        self.runner.start(self._pipeline.publish, self._request, generation, sequence)
