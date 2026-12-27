"""Desktop lifecycle decisions, independent of Qt signals and timers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import Event

    from vntts.player_session import PlayerSessionOwner
    from vntts.reading.sequence.status import SequenceUnavailableReason
    from vntts.settings import AppSettings


@dataclass(frozen=True)
class ReadingStart:
    generation: int
    start_live: bool = False
    settings: AppSettings | None = None
    sequence_reason: SequenceUnavailableReason | None = None
    reuse_runtime: bool = False
    read_once: bool = False

    @property
    def autostart(self) -> bool:
        return self.start_live or self.read_once


@dataclass(frozen=True)
class ConfigurationApply:
    generation: int
    cancellation: Event
    restart: bool
    refresh_hotkeys: bool
    success_status: str | None
    after_apply: Callable[[], object] | None


class QuitPhase(Enum):
    IDLE = auto()
    CLOSING_VOICES = auto()
    CLOSING_STORIES = auto()
    QUEUED = auto()


class ApplicationLifecycle:
    """The UI thread owns transitions. The player owns worker generations."""

    def __init__(self, session: PlayerSessionOwner) -> None:
        self.session = session
        self.ready = False
        self.busy = False
        self.reading_start: ReadingStart | None = None
        self.configuration: ConfigurationApply | None = None
        self.continuation_token = object()
        self._operation_token = self.continuation_token
        self.shutting_down = False
        self.quit_phase = QuitPhase.IDLE

    @property
    def closing(self) -> bool:
        return self.shutting_down or self.quit_phase is not QuitPhase.IDLE

    @property
    def accepting_actions(self) -> bool:
        return not self.busy and not self.closing

    @property
    def controller_available(self) -> bool:
        return self.ready and self.accepting_actions

    @property
    def loading_voice(self) -> bool:
        return self.busy and (
            self.reading_start is not None
            or (self.configuration is not None and self.configuration.restart)
        )

    @property
    def can_begin_stop(self) -> bool:
        # Capture changes may interrupt a pending start. Replacing another
        # operation would strand its busy state when the completion goes stale.
        return not self.closing and (not self.busy or self.reading_start is not None)

    def is_current(self, generation: int | None) -> bool:
        return not self.shutting_down and self.session.is_current(generation)

    def may_continue(self, generation: int | None) -> bool:
        # A pending quit can be vetoed. Settle the worker, but do not launch
        # reading or another dialog while waiting for the decision.
        return self.quit_phase is QuitPhase.IDLE and self.is_current(generation)

    def begin(
        self, cancellation: Event | None = None, *, preserve_runtime: bool = False
    ) -> int:
        self._operation_token = self.continuation_token
        generation = self.session.begin(cancellation, preserve_runtime=preserve_runtime)
        self.reading_start = None
        self.configuration = None
        self.busy = True
        return generation

    def finish(self, generation: int) -> bool:
        if not self.is_current(generation):
            return False
        self.busy = False
        self.configuration = None
        self.reading_start = None
        return True

    def take_reading_start(self) -> ReadingStart | None:
        # Consume before any UI callback can start a new operation.
        start, self.reading_start = self.reading_start, None
        if start is None or not self.is_current(start.generation):
            return None
        return start

    def cancel_continuations(self) -> None:
        # Stop can run inside a Qt callback, even between closing the editor
        # and starting its apply, or after finish() has cleared the request.
        self.continuation_token = object()

    def may_resume(self, generation: int) -> bool:
        return self._operation_token is self.continuation_token and self.may_continue(
            generation
        )

    def begin_stop(self) -> int:
        if self.reading_start is not None:
            self.reading_start = None
            self.ready = False
            self.busy = False
        return self.session.begin(preserve_runtime=True)

    def advance_quit(
        self,
        *,
        voices_open: bool,
        stories_open: bool,
        after: QuitPhase = QuitPhase.IDLE,
    ) -> QuitPhase | None:
        if (
            self.shutting_down
            or self.quit_phase is not after
            or after is QuitPhase.QUEUED
        ):
            return None
        # Commit before rejecting a dialog. Its completion may be synchronous.
        self.cancel_continuations()
        if voices_open:
            self.quit_phase = QuitPhase.CLOSING_VOICES
        elif stories_open:
            self.quit_phase = QuitPhase.CLOSING_STORIES
        else:
            self.quit_phase = QuitPhase.QUEUED
        return self.quit_phase

    def stories_close_cancelled(self) -> bool:
        if self.shutting_down or self.quit_phase is not QuitPhase.CLOSING_STORIES:
            return False
        self.quit_phase = QuitPhase.IDLE
        return True

    def begin_shutdown(self) -> bool:
        if self.shutting_down:
            return False
        self.shutting_down = True
        self.busy = True
        self.reading_start = None
        self.configuration = None
        return True
