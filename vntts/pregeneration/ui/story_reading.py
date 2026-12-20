"""Connect Stories audio to Reading without blocking generation on story order."""

import logging
from collections.abc import Callable
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, QThreadPool, Signal
from PySide6.QtWidgets import QPushButton

from vntts.async_ui import LatestTaskRunner
from vntts.pregeneration.jobs.generation import (
    OfflineGenerationProgress,
    runtime_generation_state_path,
)
from vntts.pregeneration.jobs.pack import OfflinePackResult
from vntts.pregeneration.jobs.pipeline import GenerationPipeline
from vntts.pregeneration.jobs.queue import PregenerationInput
from vntts.pregeneration.jobs.sequence import prepare_runtime_sequence
from vntts.pregeneration.jobs.setup import PregenerationJob
from vntts.pregeneration.state import PreparationState
from vntts.reading.content.story_content import GameContent
from vntts.reading.sequence.status import (
    PreparedSequenceResult,
    SequenceUnavailableReason,
)
from vntts.settings import AppSettings


class StoryReadingController(QObject):
    requested = Signal(bool)
    positionChanged = Signal()
    stopReady = Signal()

    def __init__(
        self,
        button: QPushButton,
        workflow: PreparationState,
        *,
        pipeline: GenerationPipeline,
        current_input: Callable[[], PregenerationInput | None],
        current_pack: Callable[[], OfflinePackResult | None],
        thread_pool: QThreadPool,
    ) -> None:
        super().__init__(button)
        self._button = button
        self._workflow = workflow
        self._pipeline = pipeline
        self._current_input = current_input
        self._current_pack = current_pack
        self.line_id: str | None = None
        self.runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.runner.finished.connect(self._sequence_finished)
        self._sequence = PreparedSequenceResult()
        self._cancel = Event()
        button.clicked.connect(self._request)

    def prepare_sequence(self, source: PregenerationInput) -> None:
        # A previous worker may still be unwinding when the next input arrives.
        # It must never share a resettable cancellation event with the next run.
        self._cancel.set()
        self._cancel = Event()
        self._sequence = PreparedSequenceResult()
        self.runner.start(
            prepare_runtime_sequence,
            source,
            self._cancel,
            self._pipeline.input_store.sequence_preparation(source),
        )

    def request_stop(self) -> None:
        """Leave the runner connected while a native close waits for completion."""
        self._cancel.set()

    def discard_sequence(self) -> None:
        self.request_stop()
        self.runner.cancel()
        self._sequence = PreparedSequenceResult()

    def sequence_result(self) -> PreparedSequenceResult:
        """Take a snapshot for publication or a new Reading session."""
        if self.runner.active:
            return PreparedSequenceResult(reason=SequenceUnavailableReason.NOT_READY)
        return self._sequence

    def _sequence_finished(self, result: object, error: Exception | None) -> None:
        if self._workflow.ready_to_finish_stop:
            self.stopReady.emit()
            return
        generation_input = self._current_input()
        if generation_input is None:
            return
        if error is None and not isinstance(result, PreparedSequenceResult):
            error = TypeError("Story-order preparation returned an invalid result")
        if error is not None:
            logging.getLogger(__name__).error(
                "Unable to prepare story order",
                exc_info=(type(error), error, error.__traceback__),
            )
            result = PreparedSequenceResult(
                reason=SequenceUnavailableReason.PREPARATION_FAILED
            )
        assert isinstance(result, PreparedSequenceResult)
        if result.plan is not None and result.plan.parent != generation_input.directory:
            return
        self._sequence = result

    def _state_path(self, source: PregenerationInput) -> Path | None:
        if self._pipeline.preparing_output.is_set():
            return None
        path = runtime_generation_state_path(source)
        return path if path.is_file() else None

    def runtime_settings(
        self, settings: AppSettings, playback: AppSettings
    ) -> AppSettings | None:
        generation_input = self._current_input()
        if generation_input is None:
            return None
        state_path = self._state_path(generation_input)
        if state_path is None:
            return None
        sequence = self.sequence_result()
        context_plan = (
            generation_input.directory / "live-sequence.json"
            if generation_input.fish_context_plan_sha256 is not None
            and sequence.reason != SequenceUnavailableReason.INVALID_PLAN
            else None
        )
        reading_plan = sequence.plan or context_plan
        return settings.updated(
            game_pack=None,
            story_index=str(generation_input.story_index),
            voice_manifest=str(generation_input.voice_manifest),
            live_sequence_plan=str(reading_plan) if reading_plan is not None else None,
            live_sequence_mode=(
                "audio-auto"
                if sequence.plan is not None and settings.auto_advance_enabled
                else "off"
            ),
            live_speaker_corpus=None,
            generated_audio_manifest=str(state_path),
            audio_source_policy=playback.audio_source_policy,
            speech_rate_percent=100,
            force_live_narrator=False,
        )

    def _request(self) -> None:
        # Only unfinished audio attaches the current job. Ordinary Reading
        # discovers saved recordings even if the results were reopened.
        self.requested.emit(self._current_pack() is None)

    def show_generation(self) -> None:
        self._button.setAccessibleName("Start reading selected story")
        self._button.setAccessibleDescription(
            "Start reading while audio is generated in the background"
        )
        self._button.setToolTip(
            "Read while generation continues. Playback may pause for unfinished lines."
        )
        self._button.show()
        self._button.setEnabled(False)

    def show_results(self) -> None:
        self._button.show()
        self._button.setEnabled(True)
        self._button.setAccessibleName("Start reading")
        description = "Start Reading with your current settings."
        self._button.setAccessibleDescription(description)
        self._button.setToolTip(description)

    def update_progress(
        self,
        progress: OfflineGenerationProgress,
        job: PregenerationJob | None,
        content: GameContent | None,
    ) -> None:
        if not progress.available:
            self._button.setEnabled(False)
            return
        ready = set(progress.ready_line_ids)
        selected = set(job.selected_story_ids) if job is not None else set()
        has_audio = any(
            line_id in ready
            for selection in (content.selections if content is not None else ())
            if not selected or selection.selection_id in selected
            for line_id in selection.line_ids
        )
        source = self._current_input()
        self._button.setEnabled(
            has_audio and source is not None and self._state_path(source) is not None
        )

    def prioritize_line(self, line_id: str, text_sha256: str) -> bool:
        return self._pipeline.recovery.prioritize_line(line_id, text_sha256)

    def observe_line(self, line_id: str, text_sha256: str) -> None:
        self._pipeline.recovery.observe_reading_line(line_id, text_sha256)
        if line_id == self.line_id:
            return
        self.line_id = line_id
        self.positionChanged.emit()

    def clear_reading_position(self) -> None:
        self._pipeline.recovery.clear_reading_position()
        if self.line_id is not None:
            self.line_id = None
            self.positionChanged.emit()
