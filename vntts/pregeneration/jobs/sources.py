"""Discover and import game sources without depending on the Stories UI."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import monotonic

from vntts.games.reverse1999.importer import Reverse1999GameImporter
from vntts.pregeneration.jobs.setup import (
    ContentDiscovery,
    PregenerationJobStore,
    discover_game_content,
)
from vntts.prepared_audio import PregenerationSetupError
from vntts.reading.content.story_content import GameContent
from vntts.settings import AppSettings
from vntts.source_audio_progress import SourceAudioProgress
from vntts.support import record_game_import
from vntts.voice_candidate_cache import prune_obsolete_voice_candidate_caches


@dataclass(frozen=True)
class SourceScan:
    discovery: ContentDiscovery
    update_required: bool = False
    warning: str = ""


class StoryTiming:
    """Separate worker queue time, processing and time spent waiting for input."""

    def __init__(self, importer: Reverse1999GameImporter) -> None:
        self.importer = importer
        self._selection_wait_started: float | None = None

    def record(self, stage: str, **details: object) -> None:
        self.importer._record(f"stories-{stage}", **details)

    def wait_for_action(self) -> None:
        self._selection_wait_started = monotonic()
        self.record("user-action", outcome="waiting")

    def action(self, action: str) -> None:
        if self._selection_wait_started is not None:
            self.record(
                "user-action",
                outcome=action,
                elapsed_ms=(monotonic() - self._selection_wait_started) * 1000,
            )
            self._selection_wait_started = None
        self.record("intent", outcome=action)


class GameSourceLoader:
    def __init__(
        self,
        job_store: PregenerationJobStore,
        importer: Reverse1999GameImporter,
        discovery: Callable[[], ContentDiscovery] | None = None,
    ) -> None:
        self.job_store = job_store
        self.importer = importer
        self.discovery = discovery
        self.timing = StoryTiming(importer)

    def discover(self, settings: AppSettings) -> ContentDiscovery:
        started = monotonic()
        self.timing.record("discovery", outcome="started")
        try:
            if self.discovery is not None:
                discovery = self.discovery()
            else:
                errors: tuple[str, ...] = ()
                try:
                    extra_paths = self.job_store.source_story_indexes()
                except (OSError, ValueError, PregenerationSetupError) as error:
                    extra_paths = ()
                    errors = (str(error),)
                    record_game_import(
                        "preparation-catalog", outcome="failed", reason=str(error)
                    )
                discovery = discover_game_content(settings, extra_paths=extra_paths)
                discovery = ContentDiscovery(
                    discovery.content, discovery.errors + errors
                )
        except (OSError, PregenerationSetupError) as error:
            discovery = ContentDiscovery((), (str(error),))
        if not isinstance(discovery, ContentDiscovery):
            raise TypeError("discovery must return ContentDiscovery")
        self.timing.record(
            "discovery", outcome="complete", elapsed_ms=(monotonic() - started) * 1000
        )
        return discovery

    def scan(self, settings: AppSettings, queued_at: float) -> SourceScan:
        self.timing.record(
            "discovery-worker",
            outcome="started",
            elapsed_ms=(monotonic() - queued_at) * 1000,
        )
        discovery = self.discover(settings)
        # A missing optional extractor must not hide an already usable library.
        try:
            changed = (
                self.importer.availability().available
                and self.importer.installed_story_changed()
            )
        except (ImportError, OSError, ValueError, PregenerationSetupError) as error:
            self.timing.record(
                "discovery-result", outcome="update-check-failed", reason=str(error)
            )
            return SourceScan(
                discovery, warning=f"Unable to check for game updates: {error}"
            )
        self.timing.record(
            "discovery-result", outcome="update-required" if changed else "unchanged"
        )
        return SourceScan(discovery, update_required=changed)

    def import_game(
        self,
        cancel_event: Event,
        installation_root: str | None,
        protected: tuple[str | Path, ...],
        *,
        progress: Callable[[SourceAudioProgress], None],
        queued_at: float,
    ) -> GameContent:
        self.timing.record(
            "import-worker",
            outcome="started",
            elapsed_ms=(monotonic() - queued_at) * 1000,
        )
        content = self.importer.import_installed(
            cancel_event, installation_root, progress=progress
        )
        if isinstance(self.importer.output_root, Path):
            prune_obsolete_voice_candidate_caches(
                self.importer.output_root / "reverse1999" / "voice-candidates",
                self.job_store.root,
                protected_paths=protected,
            )
        self.timing.record("import-result", outcome="complete")
        return content
