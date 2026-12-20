"""Restore Stories selections and recording reviews from saved local state."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event

from vntts.document_identity import sha256_file
from vntts.pregeneration.jobs.audio_index import (
    record_publication,
    reopen_saved_reviews,
)
from vntts.pregeneration.jobs.failures import ReviewSource
from vntts.pregeneration.jobs.pack import (
    OfflinePackError,
    OfflinePackResult,
    StoryAudioInspector,
    load_saved_pack,
)
from vntts.pregeneration.jobs.queue import PregenerationInputStore
from vntts.pregeneration.jobs.setup import (
    ContentDiscovery,
    PregenerationJob,
    PregenerationJobStore,
)
from vntts.prepared_audio import PregenerationSetupError
from vntts.reading.content.story_content import GameContent
from vntts.reading.content.story_source import StoryContentChanged


@dataclass
class StorySelections:
    """Keep edits by source revision until Continue or close saves them."""

    store: PregenerationJobStore
    _drafts: dict[str, set[str]] = field(default_factory=dict, init=False)
    # A replaced revision keeps its unsaved edit without a current source to write.
    _pending: dict[str, GameContent | None] = field(default_factory=dict, init=False)

    def has_draft(self, content: GameContent) -> bool:
        return content.story_index_sha256 in self._drafts

    def adopt(self, checksum: str, selected: tuple[str, ...]) -> None:
        self._drafts[checksum] = set(selected)

    def restore(self, content: GameContent, resumed: tuple[str, ...]) -> set[str]:
        if not self.has_draft(content):
            saved = self.store.selection_for_content(content)
            # An explicitly empty selection takes precedence over a previous job.
            self.adopt(content.story_index_sha256, resumed if saved is None else saved)
        return self._drafts[content.story_index_sha256]

    def fallback(self, content: GameContent, resumed: tuple[str, ...]) -> set[str]:
        """Keep the current display on a catalog error without caching a failed read."""
        return self._drafts.get(content.story_index_sha256, set(resumed))

    def remember(self, content: GameContent, selected: tuple[str, ...]) -> None:
        key = content.story_index_sha256
        ids = set(selected)
        if ids != self._drafts.get(key):
            self._pending[key] = content
            self._drafts[key] = ids

    def save(self) -> None:
        for checksum, content in tuple(self._pending.items()):
            if content is None:
                continue
            self.store.save_selection(
                content, _selected_ids(content, self._drafts[checksum])
            )
            del self._pending[checksum]

    def discard_pending(self) -> None:
        self._pending.clear()

    def carry(self, content: GameContent, sources: Sequence[GameContent]) -> set[str]:
        if content.story_index_sha256 in self._pending:
            self._pending[content.story_index_sha256] = content
        pending = (draft for draft in self._pending.values() if draft is not None)
        previous = next(
            (
                source
                for source in (*sources, *pending)
                if source.story_index == content.story_index
                and source.story_index_sha256 != content.story_index_sha256
                and source.story_index_sha256 in self._drafts
            ),
            None,
        )
        if previous is None:
            return set()
        previous_checksum = previous.story_index_sha256
        if previous_checksum in self._pending:
            self._pending[previous_checksum] = None
        if content.story_index_sha256 in self._drafts:
            return set()
        previous_ids = self._drafts[previous_checksum]
        selected = _selected_ids(content, previous_ids)
        self.remember(content, selected)
        return previous_ids.difference(selected)


def _selected_ids(content: GameContent, draft: set[str]) -> tuple[str, ...]:
    return tuple(
        item.selection_id for item in content.selections if item.selection_id in draft
    )


def refresh_story_job(
    job: PregenerationJob,
    store: PregenerationJobStore,
    discover: Callable[[], ContentDiscovery],
) -> tuple[ContentDiscovery, GameContent | None, PregenerationJob | None, str | None]:
    discovery = discover()
    source = Path(job.catalog_story_index).expanduser().resolve()
    content = next(
        (
            value
            for value in discovery.content
            if Path(value.story_index).expanduser().resolve() == source
        ),
        None,
    )
    if content is None:
        return (
            discovery,
            None,
            None,
            (
                "The game story source changed and could not be found again. "
                "Your voice choice was saved; select the story source and continue."
            ),
        )
    available = {selection.selection_id for selection in content.selections}
    missing = set(job.selected_story_ids) - available
    if missing:
        return (
            discovery,
            content,
            None,
            (
                "The updated game content no longer contains every selected story. "
                "Your voice choice was saved; review the story selection and continue."
            ),
        )
    try:
        if sha256_file(source) != content.story_index_sha256:
            raise StoryContentChanged("Game story content changed again")
        fresh_job = store.create_or_resume(content, job.selected_story_ids)
    except (OSError, PregenerationSetupError, StoryContentChanged) as error:
        return (
            discovery,
            content,
            None,
            (
                f"Unable to refresh the selected stories: {error}. "
                "Your voice choice was saved; refresh Stories and retry."
            ),
        )
    return discovery, content, fresh_job, None


@dataclass(frozen=True)
class SavedGenerationResults:
    pack: OfflinePackResult
    review_sources: tuple[ReviewSource, ...]
    accepted_line_ids: frozenset[str] = frozenset()


def load_saved_selection(
    store: PregenerationJobStore,
    inputs: PregenerationInputStore,
    content: GameContent,
    selected: tuple[str, ...],
    manifest: Path,
    cancel: Event,
    manifests: dict[str, Path],
    previous_live: dict[str, int] | None = None,
) -> SavedGenerationResults:
    result = load_saved_pack(manifest)
    inspector = StoryAudioInspector(
        content, store, selection_ids=selected, cancel_event=cancel
    )
    for selection_id in selected:
        coverage = inspector.inspect(selection_id, imported_pack=result.imported)
        if coverage.missing:
            raise OfflinePackError(
                "Saved audio no longer covers this selection. Generate audio for the missing stories."
            )
    if not result.fallback_line_ids:
        return SavedGenerationResults(result, ())
    wanted = set(selected)
    selected_fallbacks = result.fallback_line_ids.intersection(
        line
        for story in content.selections
        if story.selection_id in wanted
        for line in story.line_ids
    )
    sources, accepted = reopen_saved_reviews(
        result, selected_fallbacks, inputs, manifests, cancel
    )
    if sources and previous_live and not cancel.is_set():
        # Missing base jobs leave unknown routes. Never revoke an approval
        # unless all selected fallbacks were located in their original queues.
        unresolved = selected_fallbacks.difference(
            *(source.line_ids or () for source in sources)
        )
        if unresolved or sum(previous_live.values()) >= len(selected_fallbacks):
            previous_live = None
    if sources and (accepted or previous_live) and not cancel.is_set():
        record_publication(
            store,
            content,
            sources[0].generation_input.directory.parent.name,
            result,
            reviewed=accepted,
            previous_live=previous_live,
        )
    return SavedGenerationResults(result, sources, accepted)
