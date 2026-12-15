"""Coordinate resumable Stories generation and publication outside the UI thread."""

from dataclasses import dataclass, field
from threading import Event
from time import monotonic, process_time

from vntts.pregeneration.contract import (
    OfflineGenerationCancelled,
    OfflineGenerationResult,
)
from vntts.pregeneration.jobs.audio_index import record_interruption, record_publication
from vntts.pregeneration.jobs.pack import (
    OfflinePackPublisher,
    OfflinePackResult,
    OfflinePreparationChanges,
)
from vntts.pregeneration.jobs.queue import (
    PregenerationInput,
    PregenerationInputStore,
    PregenerationQueueCancelled,
)
from vntts.pregeneration.jobs.recovery import (
    OfflineRecoveryResult,
    OfflineRecoveryWorker,
)
from vntts.pregeneration.jobs.setup import (
    GameContent,
    PregenerationJob,
    PregenerationJobStore,
)
from vntts.pregeneration.jobs.voices import VoicePlan
from vntts.reading.sequence.status import PreparedSequenceResult
from vntts.support import record_background_operation


@dataclass
class GenerationPipeline:
    job_store: PregenerationJobStore
    input_store: PregenerationInputStore
    recovery: OfflineRecoveryWorker
    publisher: OfflinePackPublisher
    preparing_output: Event = field(default_factory=Event, init=False)

    def prepare(
        self, job: PregenerationJob, plan: VoicePlan, cancel: Event
    ) -> tuple[PregenerationInput, OfflinePreparationChanges]:
        started, cpu_started = monotonic(), process_time()
        prepared = self.input_store.materialize(
            job, plan, cancellation=cancel, defer_recordings=True
        )
        record_background_operation(
            "pregeneration-acceptance-materialize",
            (monotonic() - started) * 1000,
            "complete",
            cpu_ms=(process_time() - cpu_started) * 1000,
        )
        started, cpu_started = monotonic(), process_time()
        changes = self.publisher.inspect_changes(
            job, prepared, cancel, prepared_by=self.input_store
        )
        record_background_operation(
            "pregeneration-acceptance-inspect-changes",
            (monotonic() - started) * 1000,
            "complete",
            cpu_ms=(process_time() - cpu_started) * 1000,
        )
        return prepared, changes

    def confirm(self, job: PregenerationJob, source: PregenerationInput) -> None:
        self.input_store.confirm(source)
        self.job_store.catalog.invalidate_job_progress(job.job_id)

    def generate(
        self,
        job: PregenerationJob,
        content: GameContent,
        source: PregenerationInput,
        plan: VoicePlan,
        cancel: Event,
    ) -> OfflineRecoveryResult:
        try:
            try:
                self.input_store.prepare_output(source, cancellation=cancel)
            except PregenerationQueueCancelled as error:
                raise OfflineGenerationCancelled(str(error)) from error
            # Progress and live playback must not read the previous output.
            self.preparing_output.clear()
            result = self.recovery.generate_and_recover(source, plan, cancel)
        except Exception:
            record_interruption(self.job_store, content, job)
            raise
        if isinstance(result, OfflineRecoveryResult) and result.remaining_failed:
            record_interruption(self.job_store, content, job)
        return result

    def publish(
        self,
        job: PregenerationJob,
        content: GameContent,
        source: PregenerationInput,
        generation_result: OfflineGenerationResult,
        cancel: Event,
        sequence: PreparedSequenceResult,
    ) -> OfflinePackResult:
        """Publish with the sequence status captured when the save was scheduled."""
        try:
            result = self.publisher.publish(
                job, source, generation_result, cancel, sequence.plan, sequence.reason
            )
        except Exception:
            record_interruption(self.job_store, content, job)
            raise
        if isinstance(result, OfflinePackResult):
            record_publication(self.job_store, content, job.job_id, result)
        return result
