"""Queue ownership and the audio evidence needed by the visible story visit."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from weakref import ReferenceType, ref

from vntts.reading.sequence.contracts import SequenceEventLease

if TYPE_CHECKING:
    from vntts.reading.tracking import SpeechChunk


@dataclass(frozen=True, slots=True)
class TerminalRoute:
    lease: SequenceEventLease
    route: str
    owner: ReferenceType[SpeechChunk] | None = None


@dataclass(slots=True)
class _Playback:
    lease: SequenceEventLease
    cancelled: bool = False


class SequenceVisits:
    """Access under the navigation lock. A completed queue entry needs no payload."""

    def __init__(self) -> None:
        self.queued: dict[str, dict[int, ReferenceType[SpeechChunk]]] = {}
        self.heard: set[str] = set()
        self.terminal: TerminalRoute | None = None
        # The same position can be issued again after a reload. Only the exact
        # token returned by begin() can complete playback.
        self.active: dict[int, _Playback] = {}

    def reset(self, *, preserve_position: bool) -> None:
        self.queued.clear()
        self.heard.clear()
        self.active.clear()
        if not preserve_position:
            self.terminal = None
        elif self.terminal is not None:
            # Keep the route for input, not the previous session's chunk.
            self.terminal = replace(self.terminal, owner=None)

    def seen(self, event_id: str) -> bool:
        """Reject an older OCR frame even after its speech has drained."""
        return event_id in self.heard or event_id in self.queued

    def route(self, lease: SequenceEventLease) -> str | None:
        if self.terminal is not None and self.terminal.lease == lease:
            return self.terminal.route
        return None

    def _owner(self, lease: SequenceEventLease) -> ReferenceType[SpeechChunk] | None:
        if self.terminal is not None and self.terminal.lease == lease:
            return self.terminal.owner
        visits = self.queued.get(lease.event_id)
        return None if visits is None else visits.get(lease.occurrence_id)

    def admitted(self, lease: SequenceEventLease) -> bool:
        return self._owner(lease) is not None

    def chunk(self, lease: SequenceEventLease) -> SpeechChunk | None:
        owner = self._owner(lease)
        return None if owner is None else owner()

    def admit(
        self, lease: SequenceEventLease, chunk: SpeechChunk
    ) -> SpeechChunk | None:
        if self.route(lease) is not None or self.admitted(lease):
            return None
        accepted = replace(
            chunk,
            sequence_event_id=lease.event_id,
            sequence_occurrence_id=lease.occurrence_id,
        )
        self.queued.setdefault(lease.event_id, {})[lease.occurrence_id] = ref(accepted)
        return accepted

    def _remove(self, lease: SequenceEventLease) -> ReferenceType[SpeechChunk] | None:
        visits = self.queued.get(lease.event_id)
        if visits is None:
            return None
        owner = visits.pop(lease.occurrence_id, None)
        if not visits:
            del self.queued[lease.event_id]
        return owner

    def reject(self, lease: SequenceEventLease, chunk: SpeechChunk) -> None:
        if self.chunk(lease) is not chunk:
            return
        playing = self.active.get(lease.occurrence_id)
        if playing is None:
            self._remove(lease)
        else:
            # Only the player knows if audio reached the output before Clear.
            playing.cancelled = True

    def begin_playback(self, lease: SequenceEventLease) -> None:
        self.active[lease.occurrence_id] = _Playback(lease)

    def owns_playback(self, lease: SequenceEventLease) -> bool:
        playing = self.active.get(lease.occurrence_id)
        return playing is not None and playing.lease is lease

    def end_playback(self, lease: SequenceEventLease, *, heard: bool) -> bool:
        if not self.owns_playback(lease):
            return False
        playing = self.active.pop(lease.occurrence_id)
        if playing.cancelled and not heard:
            self._remove(lease)
        return True

    def seal(self, lease: SequenceEventLease, route: str, *, visible: bool) -> bool:
        """Late FIFO completion consumes the admission without granting a key."""
        existing = self.route(lease)
        if existing is not None:
            return existing == route
        owner = self._remove(lease)
        if owner is not None:
            self.heard.add(lease.event_id)
        if visible:
            self.terminal = TerminalRoute(lease, route, owner)
        return True
