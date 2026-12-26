"""Sample auto-advance refusals at the decision, before releasing the reader lock."""

from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING

from vntts.support_timeline_acquisition import CONTINUATION_GATE_REASONS

if TYPE_CHECKING:
    from contextlib import ExitStack

    from vntts.reading.live import LiveDialogReader


class AdvanceDiagnostics:
    def __init__(self, reader: LiveDialogReader) -> None:
        self._reader = reader
        self._reported: dict[str, tuple[str, int, float]] = {}

    def withheld_locked(
        self,
        reports: ExitStack,
        generation: int,
        reason: str,
        *,
        timer_serial: int | None = None,
        focused: bool | None = None,
    ) -> None:
        reader = self._reader
        reason = reason if reason in CONTINUATION_GATE_REASONS else "callback-blocked"
        now = monotonic()
        previous = self._reported.get(reason)
        if (
            previous is not None
            and previous[:2] == (reader.run_id, generation)
            and now - previous[2] < 1.0
        ):
            return
        self._reported[reason] = reader.run_id, generation, now
        if len(self._reported) > 16:
            del self._reported[next(iter(self._reported))]
        reports.callback(
            reader.pipeline.event_locked(
                "auto-advance-withheld",
                generation,
                now,
                reason=reason,
                focused=focused,
                **self._details_locked(timer_serial),
            )
        )

    def _details_locked(self, timer_serial: int | None) -> dict[str, object]:
        reader = self._reader
        advance = reader.advance
        return {
            "run_id": reader.run_id,
            "active_generation": reader.active_generation,
            "dialog_ready_generation": advance.ready_generation,
            "pending_auto_advance_generation": advance.pending_generation,
            "failed_auto_advance_generation": advance.failed_generation,
            "blocked_generation": advance.blocked_generation,
            "suppressed_generation": reader.suppressed_generation,
            "auto_advance_enabled": advance.callback is not None,
            "already_dispatched": (
                advance.last_dispatched_generation == reader.active_generation
            ),
            "timer_pending": advance.timers.current is not None,
            "timer_serial": timer_serial,
            "current_timer_serial": advance.timers.serial,
            "frame_version": reader.frames.latest.version,
            "processed_frame_version": reader.frames.processed_version,
            "frame_route_epoch": reader.frames.epoch,
            "routed_latest_equal": (
                reader.frames.routed.fingerprint == reader.frames.latest.fingerprint
            ),
            "routed_frame_present": reader.frames.routed.fingerprint is not None,
            "latest_frame_present": reader.frames.latest.fingerprint is not None,
            "visible": reader.frames.latest.visible,
            "completion_cue": reader.frames.latest.complete,
            "observation_uncertain": reader.frames.uncertain,
            **reader.speech.gate_details_locked(),
            "paused": reader.paused,
            "emergency_stopped": reader.emergency_stopped,
            "shutting_down": reader.is_shutting_down,
            "stop_requested": reader.stop_event.is_set(),
        }
