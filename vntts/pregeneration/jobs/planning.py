"""Build a voice plan against the final selected story and its reference catalog."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from time import monotonic, process_time

from vntts.games import GameContentImportCancelled
from vntts.games.reverse1999.importer import (
    CoveringVoiceCatalog,
    Reverse1999GameImporter,
)
from vntts.pregeneration.jobs.queue import PregenerationInputStore
from vntts.pregeneration.jobs.setup import PregenerationJob, PregenerationJobStore
from vntts.pregeneration.jobs.voice_confirmation import confirmed_covering_jobs
from vntts.pregeneration.jobs.voices import (
    PregenerationVoiceCancelled,
    VoicePlan,
    VoicePlanStore,
    player_voice_catalog_is_current,
)
from vntts.reading.content.story_content import GameContent
from vntts.settings import AppSettings
from vntts.source_audio_progress import SourceAudioProgress
from vntts.source_audio_semantics import source_audio_semantics_need_migration
from vntts.speech.offline_settings import resolve_pregeneration_settings
from vntts.support import record_background_operation
from vntts.voices import find_default_voice_manifest


@dataclass(frozen=True)
class PlannedVoices:
    plan: VoicePlan
    job: PregenerationJob
    unconfirmed: frozenset[str] | None = None


@dataclass(frozen=True)
class PreparedCandidates:
    """A completed search, including one that found no game voices."""

    job_id: str
    manifest: Path | None


def review_scope(
    content: GameContent | None, job: PregenerationJob | None
) -> frozenset[str]:
    """Reuse episode choices only within a single story in the same catalog."""
    if (
        not content
        or not job
        or content.catalog_story_index_sha256 != job.catalog_story_index_sha256
    ):
        return frozenset()
    parents = {
        item.selection_id: item.parent_story_id or item.selection_id
        for item in content.selections
    }
    selected = {parents.get(key) for key in job.selected_story_ids}
    if len(selected) != 1 or None in selected:
        return frozenset()
    return frozenset(key for key, parent in parents.items() if parent in selected)


@dataclass
class VoicePlanner:
    job_store: PregenerationJobStore
    voice_plan_store: VoicePlanStore
    input_store: PregenerationInputStore
    importer: Reverse1999GameImporter
    progress: Callable[[str], None]
    scan_progress: Callable[[SourceAudioProgress], None]
    qualify: Callable[[VoicePlan, Event], dict[str, str]]
    cached: PreparedCandidates | None = field(default=None, init=False)

    @property
    def prepared_manifest(self) -> Path | None:
        return self.cached.manifest if self.cached else None

    def create(
        self,
        job: PregenerationJob,
        settings: AppSettings,
        cancel: Event,
        *,
        ignore_decisions: bool = False,
        semantic_enabled: bool = False,
        queued_at: float | None = None,
        story_ids: frozenset[str] = frozenset(),
    ) -> PlannedVoices:
        self.importer._record(
            "stories-preparation-worker",
            outcome="started",
            elapsed_ms=(monotonic() - queued_at) * 1000 if queued_at is not None else 0,
        )
        started, cpu_started = monotonic(), process_time()
        resolved = resolve_pregeneration_settings(settings)
        # Replans already have the final, possibly ASR-enriched job.
        if semantic_enabled or self.cached is None or self.cached.job_id != job.job_id:
            job = self._prepare_selected_job(job, semantic_enabled, cancel)
        self.progress("Matching character voices...")
        self.voice_plan_store.validate_saved_voice_access(job, resolved)
        manifest, covering = self._candidates(
            job, resolved.speech_backend, semantic_enabled, story_ids, cancel
        )
        record_background_operation(
            "pregeneration-voice-plan-candidate-preparation",
            (monotonic() - started) * 1000,
            "complete",
            cpu_ms=(process_time() - cpu_started) * 1000,
        )
        started, cpu_started = monotonic(), process_time()
        self.progress("Matching character voices...")
        plan = self.voice_plan_store.create(
            job,
            resolved,
            manifest_path=(
                manifest or settings.voice_manifest or find_default_voice_manifest()
            ),
            managed_catalog=covering is not None
            or (
                manifest is not None
                and self.importer.owns_prepared_voice_catalog(Path(manifest)) is True
            ),
            covering_catalog=covering,
            cancellation=cancel,
            ignore_decisions=ignore_decisions,
            reference_qualifier=lambda plan: self.qualify(plan, cancel),
            progress=self.progress,
        )
        record_background_operation(
            "pregeneration-voice-plan-store",
            (monotonic() - started) * 1000,
            "complete",
            cpu_ms=(process_time() - cpu_started) * 1000,
        )
        unconfirmed = (
            self.input_store.unconfirmed_voice_groups(job, plan, story_ids=story_ids)
            if story_ids
            else None
        )
        return PlannedVoices(plan, job, unconfirmed)

    def _candidates(
        self,
        job: PregenerationJob,
        backend: str,
        semantic_enabled: bool,
        story_ids: frozenset[str],
        cancel: Event,
    ) -> tuple[Path | None, CoveringVoiceCatalog | None]:
        cached = self.cached
        if (
            cached is not None
            and cached.job_id == job.job_id
            and (
                cached.manifest is None
                or player_voice_catalog_is_current(
                    cached.manifest,
                    speech_backend=backend,
                    prepared_by=self.voice_plan_store,
                )
            )
        ):
            return cached.manifest, None
        try:
            if semantic_enabled and len(story_ids) > len(job.selected_story_ids):
                covering = self.importer.find_covering_voice_candidates(
                    job,
                    confirmed_covering_jobs(self.job_store, job, story_ids),
                    cancel,
                    speech_backend=backend,
                )
                if isinstance(covering, CoveringVoiceCatalog):
                    # A broader catalog is bound to the original selection.
                    return covering.manifest, covering
            manifest = self.importer.prepare_voice_candidates(
                job,
                cancel,
                speech_backend=backend,
                progress=self.progress,
                scan_progress=self.scan_progress,
            )
        except GameContentImportCancelled as error:
            raise PregenerationVoiceCancelled(
                "Voice candidate preparation was cancelled"
            ) from error
        self.cached = PreparedCandidates(job.job_id, manifest)
        return manifest, None

    def _prepare_selected_job(
        self, job: PregenerationJob, semantic_enabled: bool, cancel: Event
    ) -> PregenerationJob:
        self.importer._record("stories-selected-job-preparation", outcome="started")
        started = monotonic()
        if cancel.is_set():
            raise PregenerationVoiceCancelled("Voice matching was cancelled")
        content = self.job_store.selected_content(job)
        if cancel.is_set():
            raise PregenerationVoiceCancelled("Voice matching was cancelled")
        if (
            content.story_index_sha256 != job.story_index_sha256
            or str(content.story_index) != job.story_index
        ):
            job = self.job_store.create_or_resume(content, job.selected_story_ids)
        self.importer._record(
            "stories-selected-job-preparation",
            outcome="complete",
            elapsed_ms=(monotonic() - started) * 1000,
        )
        if not semantic_enabled and not source_audio_semantics_need_migration(
            content.story_index
        ):
            return job
        try:
            successor = self.importer.prepare_source_audio_semantics(
                job,
                cancel,
                progress=self.progress,
                provision_model=True,
                scan_progress=self.scan_progress,
            )
        except GameContentImportCancelled as error:
            raise PregenerationVoiceCancelled(
                "Source-audio semantic preparation was cancelled"
            ) from error
        if successor is not None:
            return self.job_store.create_or_resume(successor, job.selected_story_ids)
        return job
