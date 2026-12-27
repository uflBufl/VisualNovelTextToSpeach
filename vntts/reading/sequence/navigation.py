"""Reading session cursor, plan and occurrence ownership."""

from __future__ import annotations

import logging
from hashlib import sha256
from threading import Lock, RLock
from typing import TYPE_CHECKING, TypeGuard
from weakref import ReferenceType

from vntts.reading.advance.dispatch import AdvanceDispatch
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.sequence.contracts import (
    SequenceCursor,
    SequenceEventLease,
    SequencePlan,
)
from vntts.reading.sequence.cursor import (
    LiveSequenceEvent,
    StoryCursor,
)
from vntts.reading.sequence.playback import SequencePlayback
from vntts.reading.sequence.recovery import SequenceRecovery
from vntts.reading.sequence.reporting import SequenceStatusReporter
from vntts.reading.sequence.transitions import SequenceTransitions
from vntts.settings import is_live_sequence_audio_mode

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.reading.tracking import SpeechChunk


def _is_story_cursor(value: object) -> TypeGuard[SequenceCursor]:
    return isinstance(value, SequenceCursor)


class ReadingNavigation:
    """Own the cursor and the permissions issued for each visit to a story event."""

    def __init__(self, app: AppController) -> None:
        self._app = app
        self.prefetch_lock = Lock()
        self.prefetch_keys: set[tuple[object, ...]] = set()
        self.terminal_routes: dict[SequenceEventLease, str] = {}
        self.advance_leases: set[SequenceEventLease] = set()
        # OCR needs the occurrence after playback releases the original chunk.
        self.admissions: dict[str, dict[int, ReferenceType[SpeechChunk]]] = {}
        self.playback_leases: set[SequenceEventLease] = set()
        self.lock = RLock()
        self.plan: SequencePlan | None = None
        self.cursor: SequenceCursor | None = None
        self.explicit_anchor_pending = False
        self.last_prefix_gate: tuple[object, ...] | None = None
        self.prefix_dispatch_lease: SequenceEventLease | None = None
        self.prefix_confirmation_event_id: str | None = None
        self.continuation_owner: tuple[object, object] | None = None
        self.continuation_line_ids: dict[str, tuple[str, ...]] = {}
        self.status = SequenceStatusReporter(self, app)
        self.recovery = SequenceRecovery(self, app)
        self.transitions = SequenceTransitions(self, app)
        self.playback = SequencePlayback(self, app)
        self.advance = AdvanceDispatch(self, app)

    def revoke_dispatch(self) -> None:
        with self.lock:
            self.prefix_dispatch_lease = None

    def invalidate_observation_locked(self) -> None:
        self._app.recognition.invalidate()
        self.recovery.discard_locked()

    def stop_session(self) -> None:
        with self.lock:
            self.invalidate_observation_locked()
            self.prefix_dispatch_lease = None

    def _clear_admission_locked(self, *, preserve_position: bool = False) -> None:
        self.admissions.clear()
        self.playback_leases.clear()
        self.prefix_dispatch_lease = None
        if not preserve_position:
            self.recovery.discard_locked()
            self.prefix_confirmation_event_id = None
            self.last_prefix_gate = None

    def has_admission_locked(self, lease: SequenceEventLease) -> bool:
        occurrences = self.admissions.get(lease.event_id)
        return occurrences is not None and lease.occurrence_id in occurrences

    def admitted_chunk_locked(self, lease: SequenceEventLease) -> SpeechChunk | None:
        occurrences = self.admissions.get(lease.event_id)
        owner = None if occurrences is None else occurrences.get(lease.occurrence_id)
        return None if owner is None else owner()

    def canonical_line_locked(
        self, event_id: str | None, *, observed_line_id: str | None = None
    ) -> ChapterDialogue | None:
        """Return the checksum-bound story payload owned by one plan event.

        OCR and visual tracking may identify an event, but they are never speech
        payload authorities. Every sequence speech route crosses this boundary
        and receives speaker/text from the story index selected by the plan's
        line identity.
        """
        app = self._app
        plan = self.plan
        if plan is None or event_id is None:
            return None
        event = plan.events.get(str(event_id))
        if event is None or not event.is_speech or not event.line_id:
            return None
        if observed_line_id is not None and str(observed_line_id) != event.line_id:
            return None
        if plan.event_for_line(event.line_id) != event:
            return None
        line = app.dialogue_matcher.line_for_id(event.line_id)
        if line is None or line.line_id != event.line_id or not line.text_sha256:
            return None
        if sha256(line.text.encode("utf-8")).hexdigest() != line.text_sha256:
            return None
        return line

    def cursor_for_lease_locked(
        self, lease: SequenceEventLease
    ) -> SequenceCursor | None:
        cursor = self.cursor
        if (
            cursor is None
            or cursor.current_event_id != lease.event_id
            or cursor.occurrence_id != lease.occurrence_id
        ):
            return None
        return cursor

    def route_owner_locked(
        self, chunk: SpeechChunk | None
    ) -> SequenceEventLease | None:
        cursor = self.cursor
        if cursor is None or cursor.current_event_id is None:
            return None
        lease = SequenceEventLease.from_chunk(chunk) if chunk is not None else None
        if lease is None:
            return SequenceEventLease(cursor.current_event_id, cursor.occurrence_id)
        # Reloading a plan can reuse both the event and the occurrence number.
        if (
            self.cursor_for_lease_locked(lease) is None
            or self.admitted_chunk_locked(lease) is not chunk
        ):
            return None
        return lease

    def seal_route_locked(
        self, cursor: SequenceCursor, lease: SequenceEventLease, route: str
    ) -> bool:
        existing = self.terminal_routes.setdefault(lease, route)
        if existing != route:
            cursor.desynchronize("conflicting-terminal-audio-route")
            self.status.publish()
            return False
        return True

    def start_session(self, *, preserve_position: bool = False) -> None:
        with self.lock:
            self._clear_admission_locked(preserve_position=preserve_position)
            if (
                not preserve_position
                and self._app.prepared_audio.active
                and not self.audio_active()
            ):
                self._app.dialogue_matcher.current_match = None
            cursor = self.cursor
            if cursor is None:
                return
            if self.explicit_anchor_pending:
                self.explicit_anchor_pending = False
            elif not preserve_position:
                cursor.reset("live-session-started")
            self.status.publish()

    def anchor_locked(
        self,
        event: LiveSequenceEvent,
        line: ChapterDialogue | None,
        *,
        reason: str,
        pending_start: bool,
    ) -> bool:
        """Start a new occurrence only after the manual selection is authorized."""
        cursor = self.cursor
        if cursor is None:
            return False
        self._clear_admission_locked()
        cursor.anchor_event(event.event_id, reason)
        if line is not None:
            self._app.dialogue_matcher.select_line(line)
        elif not self.mark_silence_locked(event.event_id):
            return False
        self.explicit_anchor_pending = pending_start
        return True

    def mark_silence_locked(self, event_id: str) -> bool:
        cursor = self.cursor
        if cursor is None or cursor.current_event_id != event_id:
            return False
        event = cursor.current_event
        if event is None or event.kind != "silent":
            return False
        lease = SequenceEventLease(event.event_id, cursor.occurrence_id)
        return self.seal_route_locked(cursor, lease, "silence")

    def load_plan(self) -> bool:
        with self.lock:
            loaded = self._load_plan_locked()
            self.status.publish()
            return loaded

    def _load_plan_locked(self) -> bool:
        app = self._app
        app.audio_routing.invalidate_context()
        self.continuation_owner = None
        self.continuation_line_ids.clear()
        self.plan = None
        self.cursor = None
        app.diagnostics.clear_sequence_route()
        self.status.refresh_context_locked()
        self.explicit_anchor_pending = False
        with self.prefetch_lock:
            self.prefetch_keys.clear()
        self.terminal_routes.clear()
        self._clear_admission_locked()
        self.advance_leases.clear()
        if app.settings.read_screen_pages or app.settings.live_sequence_mode == "off":
            return False
        if (
            app.settings.live_sequence_mode == "audio-auto"
            and not app.settings.live_sequence_plan
            and not app.settings.story_index
        ):
            return False
        if not app.settings.live_sequence_plan:
            app.status_handler(
                "Sequence-first rollout disabled: configure a live sequence plan"
            )
            return False
        if not app.settings.story_index:
            app.status_handler(
                "Sequence-first rollout disabled: configure its story index"
            )
            return False
        try:
            plan = app.live_sequence_plan_factory(
                app.settings.live_sequence_plan,
                app.settings.story_index,
            )
            cursor = StoryCursor(plan)
            if not _is_story_cursor(cursor):
                raise TypeError(
                    "Live sequence cursor factory returned an invalid cursor"
                )
        except Exception as error:
            logging.getLogger(__name__).exception(
                "Unable to load live sequence plan %s with story index %s",
                app.settings.live_sequence_plan,
                app.settings.story_index,
            )
            app.status_handler(f"Sequence-first rollout disabled: {error}")
            return False
        self.plan = plan
        self.cursor = cursor
        app.status_handler(
            f"Sequence-first {app.settings.live_sequence_mode} ready: "
            f"{len(plan.events)} planned events"
        )
        return True

    def audio_active(self) -> bool:
        app = self._app
        return bool(
            self.cursor is not None
            and is_live_sequence_audio_mode(app.settings.live_sequence_mode)
        )
