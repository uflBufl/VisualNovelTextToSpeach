"""Choose the active story revision for Fish without pre-rendering its dialogue."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vntts.audio.events import fish_story_text, spoken_text_for_tts
from vntts.reading.sequence.cursor import (
    LiveSequenceEvent,
    LiveSequencePlan,
    LiveSequencePlanError,
)
from vntts.speech.backends.fish.context import FishContextIndex

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.dialogue_search import DialogueStore
    from vntts.reading.dialogue import ChapterDialogue
    from vntts.settings import AppSettings


@dataclass(frozen=True, slots=True)
class _ConfiguredPlan:
    settings: AppSettings
    store: DialogueStore
    plan: LiveSequencePlan | None


class ReadingFishContext:
    """Share only the story graph. Read dialogue from the current catalog."""

    def __init__(self, app: AppController) -> None:
        self._app = app
        self._configured: _ConfiguredPlan | None = None
        self._index: FishContextIndex | None = None

    def invalidate(self) -> None:
        self._index = None
        self._configured = None

    def instruction(self, text: str, line_id: str | None) -> str | None:
        if line_id is None:
            return None
        app = self._app
        with app.navigation.lock:
            store = app.dialogue_matcher.store
            line = store.line_for_id(line_id)
            if (
                line is None
                or line.line_id != line_id
                or (
                    text != line.text
                    and text != spoken_text_for_tts(line.text)
                    and text != fish_story_text(line.text)
                )
            ):
                return None
            plan = self._active_plan(store)
            if plan is not None:
                return self._for_line(plan, store, line)
            return self._from_prepared(line)

    def _active_plan(self, store: DialogueStore) -> LiveSequencePlan | None:
        app = self._app
        active = app.navigation.plan
        if active is not None:
            return active if isinstance(active, LiveSequencePlan) else None
        # The configured story can still supply context with sequence playback off.
        settings = app.settings
        if not settings.live_sequence_plan or not settings.story_index:
            return None
        cached = self._configured
        if cached is not None and cached.store is store and cached.settings == settings:
            return cached.plan
        try:
            loaded = app.live_sequence_plan_factory(
                settings.live_sequence_plan, settings.story_index
            )
            plan = loaded if isinstance(loaded, LiveSequencePlan) else None
        except OSError, ValueError, LiveSequencePlanError:
            plan = None
        self._configured = _ConfiguredPlan(settings, store, plan)
        return plan

    def _from_prepared(self, line: ChapterDialogue) -> str | None:
        snapshot = self._app.prepared_audio.snapshot
        if snapshot is None or line.line_id is None:
            return None
        catalog = snapshot.catalog_for(line)
        sources = [
            (source, candidate)
            for source in snapshot.sources
            if source.context_plan is not None
            and (
                catalog is None
                or source.content_sha256 == catalog.revision.source_sha256
            )
            and (candidate := source.store.line_for_id(line.line_id)) is not None
            and (
                candidate.line_id,
                candidate.speaker,
                candidate.text,
                candidate.text_sha256,
            )
            == (line.line_id, line.speaker, line.text, line.text_sha256)
        ]
        if len({source.scope for source, _ in sources}) != 1:
            return None
        contexts = {
            self._for_line(source.context_plan, source.store, candidate)
            for source, candidate in sources
            if source.context_plan is not None
        }
        return next(iter(contexts)) if len(contexts) == 1 else None

    def _for_line(
        self, plan: LiveSequencePlan, store: DialogueStore, line: ChapterDialogue
    ) -> str | None:
        line_id = line.line_id
        if line_id is None:
            return None
        if self._index is None or self._index.plan is not plan:
            self._index = FishContextIndex(plan)

        def lookup(event: LiveSequenceEvent) -> ChapterDialogue | None:
            if not event.line_id or plan.event_for_line(event.line_id) != event:
                return None
            row = line if event.line_id == line_id else store.line_for_id(event.line_id)
            if (
                row is None
                or row.line_id != event.line_id
                or row.chapter != event.chapter
                or not row.has_valid_text_checksum
            ):
                return None
            return row

        return self._index.instruction(line_id, lookup)
