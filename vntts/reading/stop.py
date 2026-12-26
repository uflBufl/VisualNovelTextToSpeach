"""Own reading stops and the actions that may follow them, independently of Qt."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

from vntts.reading.commands import ReadingCommandTarget
from vntts.support import record_background_operation

if TYPE_CHECKING:
    from threading import Event

    from vntts.application_lifecycle import ApplicationLifecycle
    from vntts.player_session import PlayerSessionOwner


@dataclass(frozen=True, eq=False)
class ReadingStop:
    generation: int
    include_speech: bool
    continuation: Callable[[], object] | None = None
    on_failure: Callable[[Exception | None], None] | None = None


class ReadingStopCoordinator:
    """Keep the worker and its cancellable UI action on separate lifetimes."""

    def __init__(self, lifecycle: ApplicationLifecycle) -> None:
        self.lifecycle = lifecycle
        self.running: ReadingStop | None = None
        self.pending: ReadingStop | None = None
        self.needs_drain = False

    def needs_stop(self, *, speaking: bool, queued: bool) -> bool:
        controller = self.lifecycle.session.controller
        return (
            self.running is not None
            or self.pending is not None
            or self.needs_drain
            or controller.is_live_running is True
            or controller.is_one_shot_read_running is True
            or speaking
            or queued
        )

    def before_action(
        self,
        continuation: Callable[[], object],
        *,
        include_speech: bool = True,
        on_failure: Callable[[Exception | None], None] | None = None,
    ) -> ReadingStop | None:
        if self.running is None:
            # Releasing an earlier action can itself start another operation.
            self.cancel_action()
        if (
            self.running is not None
            or self.pending is not None
            or not self.lifecycle.can_begin_stop
        ):
            if on_failure is not None:
                on_failure(None)
            return None
        request = ReadingStop(
            self.lifecycle.begin_stop(), include_speech, continuation, on_failure
        )
        self.running = self.pending = request
        self.needs_drain |= include_speech
        return request

    def interrupt(self) -> ReadingStop | None:
        """Revoke playback immediately. Reuse an in-flight full stop."""
        session = self.lifecycle.session
        schedule = session.controller.schedule_dialog_read
        if schedule is not None:
            schedule.request_cancel()
        reader = session.controller.live_reader
        # A retained editor result can already be waiting for its UI turn.
        # Replacing that completed stop would strand the result.
        existing = self.running or self.pending
        if (
            existing is not None
            and existing.include_speech
            and self.lifecycle.is_current(existing.generation)
        ):
            if reader is not None:
                reader.request_emergency_stop(reuse=True)
            return None
        if reader is not None:
            reader.request_emergency_stop()
        self.cancel_action()
        self.running = ReadingStop(session.generation, include_speech=True)
        self.needs_drain = True
        return self.running

    def cancel_action(self, error: Exception | None = None) -> None:
        request, self.pending = self.pending, None
        if request is not None and request.on_failure is not None:
            request.on_failure(error)

    def finish(self, result: object, error: Exception | None) -> ReadingStop | None:
        request, self.running = self.running, None
        if request is None:
            return None
        if not self.lifecycle.is_current(request.generation):
            self.cancel_action()
            return None
        if error is not None or result is not True:
            self.cancel_action(error)
        elif request.include_speech:
            self.needs_drain = False
        return request

    def dispatch(self, request: ReadingStop) -> bool:
        # A timer can outlive a cancellation, even when the next action uses
        # exactly the same callable. Consume its identity before re-entering UI.
        if self.pending is not request or self.running is not None:
            return False
        if not self.lifecycle.may_continue(request.generation):
            self.cancel_action()
            return False
        self.pending = None
        assert request.continuation is not None
        request.continuation()
        return True

    def shutdown(self) -> None:
        self.running = None
        self.cancel_action()


def stop_reading(
    session: PlayerSessionOwner, generation: int, include_speech: bool
) -> bool:
    """Interrupt and drain on the serialized player worker, without retaining UI."""
    controller = session.controller

    def stop(_cancellation: Event) -> bool:
        target = ReadingCommandTarget(controller)
        started = perf_counter()
        outcome = "failed"
        try:
            if include_speech:
                controller.emergency_stop()
            else:
                controller.stop_live()
            outcome = "complete"
        finally:
            record_background_operation(
                "live-stop-interrupt", (perf_counter() - started) * 1000, outcome
            )
        if not target.current():
            return False
        started = perf_counter()
        outcome = "failed"
        try:
            controller.wait_for_reading(
                timeout_seconds=5.0, include_speech=include_speech
            )
            outcome = "complete"
        finally:
            record_background_operation(
                "live-stop-quiescence", (perf_counter() - started) * 1000, outcome
            )
        return target.current()

    return session.run(generation, stop, False)
