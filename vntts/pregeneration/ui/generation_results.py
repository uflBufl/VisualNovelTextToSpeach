"""Show published Stories results and apply verified replacements to the review."""

from collections.abc import Callable
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, QThreadPool, Signal

from vntts.async_ui import LatestTaskRunner
from vntts.pregeneration.jobs.audio_index import StoryAudioIndex, record_publication
from vntts.pregeneration.jobs.failures import PreparationFailure
from vntts.pregeneration.jobs.generation import OfflineGenerationWorker
from vntts.pregeneration.jobs.pack import OfflinePackError, OfflinePackResult
from vntts.pregeneration.jobs.queue import PregenerationInputStore
from vntts.pregeneration.jobs.restoration import (
    SavedGenerationResults,
    load_saved_selection,
)
from vntts.pregeneration.jobs.retakes import (
    RetakeResult,
    StoryRetakeError,
    generate_story_retakes,
)
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.pregeneration.jobs.voices import VoicePlanStore
from vntts.pregeneration.state import PreparationStage, PreparationState
from vntts.pregeneration.ui.progress import GenerationProgressPanel
from vntts.reading.content.story_content import GameContent


class GenerationResultsController(QObject):
    activityChanged = Signal(bool)
    loadingStarted = Signal()
    loadingFinished = Signal(object)
    presenting = Signal()
    reviewChanged = Signal()
    recordingsChanged = Signal()
    progressChanged = Signal()

    def __init__(
        self,
        panel: GenerationProgressPanel,
        workflow: PreparationState,
        *,
        store: PregenerationJobStore,
        inputs: PregenerationInputStore,
        generator: OfflineGenerationWorker,
        plans: VoicePlanStore,
        current_content: Callable[[], GameContent | None],
        thread_pool: QThreadPool,
    ) -> None:
        super().__init__(panel)
        self._panel = panel
        self._workflow = workflow
        self._store = store
        self._inputs = inputs
        self._generator = generator
        self._plans = plans
        self._current_content = current_content
        self.pack: OfflinePackResult | None = None
        self._accepted: frozenset[str] = frozenset()
        self._selected_lines = 0
        self._retake_count = 0
        self._load_cancel = Event()
        self._retake_cancel = Event()
        self._loader = LatestTaskRunner(self, thread_pool=thread_pool)
        self._loader.finished.connect(self._loaded)
        self._retakes = LatestTaskRunner(self, thread_pool=thread_pool)
        self._retakes.progressChanged.connect(self._retake_progress)
        self._retakes.finished.connect(self._retakes_finished)
        for runner in (self._loader, self._retakes):
            runner.activeChanged.connect(self.activityChanged.emit)
        panel.failures.retakesRequested.connect(self._start_retakes)
        panel.failures.acceptanceChanged.connect(self._acceptance_changed)
        panel.failures.recordingAccepted.connect(
            lambda line_id: self._add_recordings(frozenset({line_id}))
        )
        panel.failures.recordingsRestored.connect(self._add_recordings)

    def reset(self) -> None:
        self.pack = None
        self._accepted = frozenset()
        self._selected_lines = 0
        self._panel.failures.set_input(None)

    def ready_line_ids(self) -> set[str]:
        assert self.pack is not None
        return set(self.pack.ready_line_ids).union(self._accepted)

    def open_saved(
        self,
        selected: tuple[str, ...],
        manifest: Path,
        index: StoryAudioIndex,
    ) -> None:
        content = self._current_content()
        assert content is not None
        self._workflow.stage = PreparationStage.LOADING_RESULTS
        self._load_cancel = Event()
        self.loadingStarted.emit()
        self._loader.start(
            load_saved_selection,
            self._store,
            self._inputs,
            content,
            selected,
            manifest,
            self._load_cancel,
            index.manifests_by_pack(),
            index.review_counts(manifest, selected),
        )

    def cancel_load(self) -> None:
        self._load_cancel.set()
        self._loader.cancel()

    def _loaded(self, result: object, error: Exception | None) -> None:
        self._workflow.finish()
        if error is not None or not isinstance(result, SavedGenerationResults):
            self.loadingFinished.emit(error or OfflinePackError("Invalid saved pack"))
            return
        self.loadingFinished.emit(None)
        self._panel.failures.set_review_sources(result.review_sources)
        if result.review_sources:
            self.recordingsChanged.emit()
        self.show(result.pack, accepted=result.accepted_line_ids)
        self._panel.failures.refresh()

    def show(
        self,
        pack: OfflinePackResult,
        *,
        selected_lines: int = 0,
        accepted: frozenset[str] = frozenset(),
    ) -> None:
        self.pack = pack
        self._selected_lines = selected_lines
        self._accepted = accepted
        # The dialog sets the chapter scope before we count the selected routes.
        self.presenting.emit()
        self._panel.bar.hide()
        self._update_counts()

    def _update_counts(self) -> None:
        assert self.pack is not None
        self._panel.show_results(self.pack, self._accepted, self._selected_lines)
        self.progressChanged.emit()

    def _add_recordings(self, line_ids: frozenset[str]) -> None:
        pack = self.pack
        if pack is None:
            return
        added = (line_ids & pack.fallback_line_ids) - self._accepted
        if not added:
            return
        self._accepted |= added
        source = self._panel.failures.generation_input
        content = self._current_content()
        if content is not None and source is not None:
            # The first review source owns the publication, even for an
            # inherited fallback whose recording came from a base job.
            record_publication(
                self._store,
                content,
                source.directory.parent.name,
                pack,
                reviewed=self._accepted,
            )
        self.recordingsChanged.emit()
        self._update_counts()

    def _acceptance_changed(self, active: bool) -> None:
        if active:
            self._workflow.stage = PreparationStage.ACCEPTING_RECORDING
        else:
            self._workflow.finish()
        self.reviewChanged.emit()
        self.activityChanged.emit(active)

    def _start_retakes(self, selected: tuple[PreparationFailure, ...]) -> None:
        failures = self._panel.failures
        if self._workflow.busy or not failures.review_sources or self.pack is None:
            return
        self._workflow.stage = PreparationStage.RETAKING
        self._retake_count = len(selected)
        self._retake_cancel = Event()
        failures.set_retaking(True)
        self.reviewChanged.emit()
        self._panel.set_detail("")
        self._retake_progress("Preparing new takes...")
        self._retakes.start_with_progress(
            generate_story_retakes,
            self._generator,
            self._plans,
            failures.review_sources,
            selected,
            self._retake_cancel,
        )

    def cancel_retakes(self) -> None:
        self._retake_cancel.set()
        self._panel.phase.setText("Cancelling new takes...")
        self.progressChanged.emit()

    def _retake_progress(self, message: str) -> None:
        if message and not self._retake_cancel.is_set():
            self._panel.phase.setText(message)
            self.progressChanged.emit()

    def _retakes_finished(self, result: object, error: Exception | None) -> None:
        self._workflow.finish()
        total, self._retake_count = self._retake_count, 0
        failures = self._panel.failures
        failures.set_retaking(False)
        if error is not None or not isinstance(result, RetakeResult):
            message = "Could not generate new takes"
            self._panel.set_detail(
                str(error)
                if isinstance(error, StoryRetakeError)
                else "Check the saved voices and model, then try again."
            )
        else:
            if result.saved:
                self._add_recordings(result.saved)
                failures.remove_resolved(result.saved)
            if result.cancelled:
                message = "New takes cancelled"
                if result.saved:
                    message += f". Saved {len(result.saved)} of {total} new takes"
            elif not result.saved:
                message = "No new takes passed the checks"
            elif total == 1:
                message = "New take saved"
            else:
                message = f"Saved {len(result.saved)} of {total} new takes"
        self._panel.phase.setText(message)
        if not self._workflow.stop_destination:
            failures.refresh()
        self.reviewChanged.emit()
        self.progressChanged.emit()
