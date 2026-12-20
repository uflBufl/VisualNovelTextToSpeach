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
from vntts.pregeneration.jobs.setup import PregenerationJob, PregenerationJobStore
from vntts.pregeneration.jobs.voices import VoicePlan
from vntts.prepared_audio import PregenerationSetupError
from vntts.reading.content.story_content import GameContent
from vntts.reading.sequence.status import PreparedSequenceResult
from vntts.support import record_background_operation


@dataclass(frozen=True)
class GenerationRequest:
    """The confirmed inputs shared by all workers for one run."""

    job: PregenerationJob
    content: GameContent
    source: PregenerationInput
    plan: VoicePlan
    cancel: Event


@dataclass(frozen=True)
class PublishedGeneration:
    pack: OfflinePackResult
    job: PregenerationJob
    status_error: OSError | PregenerationSetupError | None = None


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

    def generate(self, request: GenerationRequest) -> OfflineRecoveryResult:
        try:
            try:
                self.input_store.prepare_output(
                    request.source, cancellation=request.cancel
                )
            except PregenerationQueueCancelled as error:
                raise OfflineGenerationCancelled(str(error)) from error
            # Progress and live playback must not read the previous output.
            self.preparing_output.clear()
            result = self.recovery.generate_and_recover(
                request.source, request.plan, request.cancel
            )
        except Exception:
            record_interruption(self.job_store, request.content, request.job)
            raise
        if isinstance(result, OfflineRecoveryResult) and result.remaining_failed:
            record_interruption(self.job_store, request.content, request.job)
        return result

    def recover(
        self, request: GenerationRequest, generation: OfflineGenerationResult
    ) -> OfflineRecoveryResult:
        try:
            result = self.recovery.recover(
                request.source, request.plan, generation, request.cancel
            )
        except Exception:
            record_interruption(self.job_store, request.content, request.job)
            raise
        if result.remaining_failed:
            record_interruption(self.job_store, request.content, request.job)
        return result

    def publish(
        self,
        request: GenerationRequest,
        generation_result: OfflineGenerationResult,
        sequence: PreparedSequenceResult,
    ) -> PublishedGeneration:
        """Publish with the sequence status captured when the save was scheduled."""
        job = request.job
        try:
            pack = self.publisher.publish(
                job,
                request.source,
                generation_result,
                request.cancel,
                sequence.plan,
                sequence.reason,
            )
            if not isinstance(pack, OfflinePackResult):
                raise TypeError("Offline pack save returned an invalid result")
        except Exception:
            record_interruption(self.job_store, request.content, job)
            raise
        # The pack is committed. A late cancellation can change navigation only.
        record_publication(self.job_store, request.content, job.job_id, pack)
        try:
            prepared = self.job_store.mark_prepared(job)
        except (OSError, PregenerationSetupError) as error:
            return PublishedGeneration(pack, job, error)
        return PublishedGeneration(pack, prepared)
