"""Explicit, bounded acquisition of timeline evidence before in-memory eviction."""

import json
import math
import re
from collections.abc import Callable
from datetime import datetime, timezone
from hashlib import sha256
from itertools import islice
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from typing import Mapping
from uuid import UUID, uuid4

from vntts.capture.provenance import CAPTURE_GEOMETRY_FIELDS, sanitize_capture_geometry
from vntts.cleanup import attempt_cleanup

ANECDOTE_CLICK_REASONS = frozenset(
    {
        "dispatched",
        "click-accessibility-denied",
        "click-backend-unavailable",
        "click-backend-unsupported",
        "click-blocked",
        "click-button-held",
        "click-button-held-after-hover",
        "click-capture-bounds-invalid",
        "click-capture-bounds-missing",
        "click-capture-coordinate-space-mismatch",
        "click-capture-failed",
        "click-capture-mechanism-mismatch",
        "click-capture-scope-mismatch",
        "click-capture-window-mismatch",
        "click-client-size-changed",
        "click-display-query-failed",
        "click-event-creation-failed",
        "click-focus-query-failed",
        "click-focus-query-failed-after-hover",
        "click-focus-unavailable",
        "click-focus-unavailable-after-hover",
        "click-game-window-mismatch",
        "click-hit-window-identity-changed",
        "click-hit-window-identity-changed-after-hover",
        "click-hover-failed",
        "click-incomplete-frame",
        "click-mouse-down-rejected",
        "click-mouse-down-uncertain",
        "click-mouse-up-button-held",
        "click-mouse-up-recovered",
        "click-mouse-up-uncertain",
        "click-mouse-up-window-changed",
        "click-native-error",
        "click-platform-unsupported",
        "click-point-invalid",
        "click-point-off-display",
        "click-point-outside-client-range",
        "click-point-outside-window",
        "click-point-outside-window-after-hover",
        "click-process-identity-unverified",
        "click-window-bounds-query-failed",
        "click-window-geometry-changed",
        "click-window-geometry-changed-after-hover",
        "click-window-identity-changed",
        "click-window-list-query-failed",
        "click-window-list-query-failed-after-hover",
        "click-window-list-unavailable",
        "click-window-list-unavailable-after-hover",
        "click-window-minimized",
        "click-window-missing",
        "click-window-not-onscreen",
        "click-window-not-onscreen-after-hover",
        "click-window-occluded",
        "click-window-occluded-after-hover",
        "click-window-query-failed",
        "click-window-unfocused",
        "click-window-unfocused-after-hover",
        "click-window-unselected",
    }
)
INPUT_DIAGNOSTIC_TIMINGS = frozenset(
    f"{phase}_{edge}_monotonic"
    for phase in ("press", "release", "batch")
    for edge in ("started", "completed")
) | {"started_monotonic", "completed_monotonic"}
INPUT_DIAGNOSTIC_ERRORS = frozenset(
    {"error_type", "press_error_type", "release_error_type", "batch_error_type"}
    | {f"{phase}_focus_error_type" for phase in ("before", "after")}
)
INPUT_DIAGNOSTIC_INTS = frozenset(
    {
        "key_code",
        "input_events_requested",
        "input_events_sent",
        "cleanup_events_sent",
        "native_error_code",
    }
    | {
        f"{phase}_{field}"
        for phase in ("before", "after")
        for field in (
            "selected_window_id",
            "selected_pid",
            "foreground_window_id",
            "foreground_pid",
        )
    }
)
INPUT_DIAGNOSTIC_BOOLS = frozenset(
    {
        "success",
        "before_focused",
        "after_focused",
        "dispatched",
        "retryable_before_dispatch",
    }
)
INPUT_DIAGNOSTIC_ENUMS = {
    "input_origin": {"automatic", "user-diagnostic"},
    "input_method": {"anecdote-click", "map-click"},
    "mechanism": {"quartz", "sendinput", "pynput", "custom"},
    "input_key": {"space", "enter", "right", "down"},
    "reason": ANECDOTE_CLICK_REASONS,
}
INPUT_DIAGNOSTIC_FIELDS = (
    INPUT_DIAGNOSTIC_TIMINGS
    | INPUT_DIAGNOSTIC_ERRORS
    | INPUT_DIAGNOSTIC_INTS
    | INPUT_DIAGNOSTIC_BOOLS
    | INPUT_DIAGNOSTIC_ENUMS.keys()
    | {"dispatch_id"}
)


def sanitize_input_diagnostics(details: Mapping[str, object]) -> dict[str, object]:
    """Keep only bounded input evidence, never exception messages or window titles."""
    safe: dict[str, object] = {}
    for key in INPUT_DIAGNOSTIC_FIELDS:
        value = details.get(key)
        if key == "dispatch_id":
            if isinstance(value, str) and len(value) <= 36:
                try:
                    UUID(value)
                except ValueError:
                    continue
                safe[key] = value
        elif key in INPUT_DIAGNOSTIC_BOOLS and isinstance(value, bool):
            safe[key] = value
        elif (
            key in INPUT_DIAGNOSTIC_INTS
            and type(value) is int
            and value.bit_length() <= 64
        ):
            safe[key] = value
        elif (
            key in INPUT_DIAGNOSTIC_TIMINGS
            and (type(value) is int or type(value) is float)
            and (not isinstance(value, int) or value.bit_length() <= 64)
            and math.isfinite(value)
        ):
            safe[key] = value
        elif (
            key in INPUT_DIAGNOSTIC_ERRORS
            and isinstance(value, str)
            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", value)
        ):
            safe[key] = value
        elif (
            key in INPUT_DIAGNOSTIC_ENUMS
            and isinstance(value, str)
            and value in INPUT_DIAGNOSTIC_ENUMS[key]
        ):
            safe[key] = value
    return safe


_IDENTITY_FIELDS = {
    "stage",
    "category",
    "operation",
    "backend",
    "provider",
    "completion",
    "cache_source",
    "stream_id",
    "action",
    "session_id",
    "capture_session_id",
    "run_id",
    "playback_id",
    "capture_id",
    "compared_capture_id",
    "latest_capture_id",
    "mechanism",
    "scope",
    "coordinate_space",
    "chunk_id",
    "line_id",
    "audio_line_id",
    "event_id",
    "previous_event_id",
    "target_event_id",
    "timing_provenance",
    "onset_provenance",
    "end_provenance",
    "measurement",
    "effective_source",
    "outcome",
    "worker_stage",
    "worker_state",
    "error_type",
    "bootstrap_id",
    "match_result",
    "phase",
    "worker_id",
    "query_id",
    "query_operation",
    "route_kind",
}
# Reasons are application symbols, never user, OCR or exception text.
PREROUTE_DIAGNOSTIC_REASONS = frozenset(
    {
        "ocr-current",
        "ocr-not-current",
        "ocr-purpose-changed",
        "ocr-owner-changed",
        "ocr-focus-lost",
        "ocr-stopped",
        "ocr-paused",
        "ocr-emergency-stopped",
        "ocr-shutting-down",
        "ocr-epoch-changed",
        "ocr-run-changed",
        "ocr-visibility-changed",
        "ocr-frame-not-visible",
        "ocr-frame-unavailable",
        "ocr-frame-not-equivalent",
        "ocr-capture-replaced-during-validation",
        "empty",
        "waiting-stability",
        "committed-prefix",
        "committed-conflict",
        "canonical-held",
        "speaker-noise",
        "incomplete-source-prefix",
        "waiting-boundary",
        "unchanged",
        "emitted",
        "silent",
        "routing-held",
        "visual-only",
    }
)
CONTINUATION_GATE_REASONS = frozenset(
    {
        "armed",
        "cancelled",
        "capture-failed",
        "timeout",
        "recorder-stopped",
        "ocr-uncertain",
        "clear-queue",
        "start-capture",
        "emergency-stop",
        "explicit-sequence-replacement",
        "indexed-current-recovery",
        "prefix-cursor-unavailable",
        "prefix-owner-changed",
        "prefix-render-not-quiet",
        "prefix-observation-unavailable",
        "schedule-precondition",
        "dispatch-precondition",
        "stale-auto-advance-timer",
        "ownership-changed-after-focus",
        "ownership-changed-after-render",
        "game-focus-not-owned",
        "owned-frame-not-visible-and-stable",
        "game-focus-lost-before-dispatch",
        "canonical-full-text-not-confirmed",
        "reading-control-barrier",
        "layout-navigation-disabled",
        "callback-blocked",
        "cursor-not-auto-advance-eligible",
        "event-route-not-terminal",
        "event-advance-already-dispatched",
        "dispatch-disabled",
        "cursor-dispatch-failed",
        "audio-preparation-failed",
        "owner-render-quiet",
        "context-enter",
        "context-exit",
        "caller-request",
        "native-probe-identity-changed",
        "native-probe-recovered",
        "qt-audio-outputs-changed",
        "output-stream-construction",
        "convenience-play",
        "convenience-stop",
        "convenience-replaced",
        "isolated-preloaded-pcm",
        "blocking-pcm-loop",
        "first-pcm-write-returned",
        "playback-started",
        "playback-completed",
        "playback-failed",
        "audio-output-changed",
        "advance-dispatched",
        "visual-transition-confirmed",
        "transition-confirmed",
        "passive-transition-confirmed",
        "observation-anchor",
        "observation-successor",
        "observation-successor-chain",
    }
) | (PREROUTE_DIAGNOSTIC_REASONS | ANECDOTE_CLICK_REASONS)
_NUMERIC_FIELDS = (
    frozenset(
        """
native_elapsed_ms query_trace ocr_text_characters active_generation dialog_ready_generation pending_auto_advance_generation
failed_auto_advance_generation blocked_generation suppressed_generation auto_advance_enabled
already_dispatched timer_pending timer_serial current_timer_serial processed_frame_version
frame_equivalence_ms routed_frame_equivalent frame_route_epoch routed_latest_equal routed_frame_present latest_frame_present
observation_uncertain candidate_owner_present candidate_started_at stable_minimum_ms
render_owner_present render_changed_at render_quiet_minimum_ms current_chunk_present
speech_future_count deferred_chunk_present paused emergency_stopped shutting_down stop_requested
prefix_confirmation_pending prefix_owner_current cursor_present reader_present line_present
bind_frame_available capture_target_present render_quiet_ms

ocr_confidence ocr_speaker_confidence ocr_dialogue_confidence minimum_confidence wait_ms
raw_character_length raw_text_length canonical_character_length canonical_text_length
generation occurred_at monotonic_at clock_origin clock_elapsed_ms event_sequence run_started_at
worker_progress_age_ms worker_frame_version latest_frame_version compared_frame_version frame_version started_monotonic
completed_monotonic acquired_monotonic source_monotonic clock_uncertainty_ms frame_sequence layout_epoch window_id owner_pid success attempt underflowed generation_limited synthesis_ms
frame_age_ms ocr_call_ms attempt_ms span_ms committed_characters latest_characters stable_characters
transition_expected queue_wait_ms worker_call_ms resolver_ms
playback_ms first_audio_ms chunk_ordinal chunk_characters occurrence_id next_event_count visible
focused completion_cue recheck_interval_ms candidate_frames settled_ms ready prefetch_ms
from_text_visible_ms from_ocr_stable_ms from_generation_started_ms from_playback_started_ms
from_canonical_full_text_ms source_audio_lead_ms first_pcm_before_canonical_full_ms
source_sample_rate playback_sample_rate sample_count expected_playback_ms allowed_line_count
eligible_line_count prefix_matches speaker_matches reservation_ready normalized_text_characters
normalized_text_tokens speaker_candidate_count missing_identity_candidate_count
bounded_candidate_count best_candidate_edit_distance best_candidate_covered_characters observations
candidate_restarts fingerprint_changes ready_observations

worker_pid worker_startup_ms preload_ms frames_played callback_count elapsed_ms
first_callback_received_ms output_latency_seconds actual_sample_rate total_frames position_frames
audible_position_frames system_write_attempts system_write_failures device_reopens
max_output_lock_ms max_stream_lock_ms max_refresh_ms max_conversion_ms max_native_write_ms
sample_rate channels written_frames write_count underflow_count producer_starvation_count
first_underflow_frame max_guard_ms max_write_ms max_write_gap_ms source_samples timing_output_frames
timing_sample_rate process_id generation_owner_pid seed chunk_count first_chunk_ms
""".split()
    )
    | {
        f"{prefix}_{field}"
        for prefix in ("first_underflow", "max_write", "max_native_write")
        for field in (
            "write_index",
            "input_frame_offset",
            "input_frames",
            "sample_rate",
            "native_sample_rate",
            "native_frames",
            "started_monotonic",
            "ended_monotonic",
            "guard_ms",
            "write_gap_ms",
            "write_ms",
            "attempt",
            "output_lock_ms",
            "refresh_ms",
            "conversion_ms",
            "stream_lock_ms",
            "native_write_ms",
        )
    }
    | {
        f"{prefix}_{field}"
        for prefix in ("callback_timing", "dac_timing")
        for field in (
            "observation_count",
            "unavailable_count",
            "discontinuity_count",
            "max_gap_seconds",
            "max_offset_seconds",
            "max_offset_position_frames",
            "max_offset_output_frame",
        )
    }
)
_FINAL_RESERVE = 2048


def _line(value: dict[str, object]) -> bytes:
    return (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _record_symbolic_event_field(
    safe: dict[str, object], key: str, value: object
) -> None:
    if key == "reason" and isinstance(value, str):
        if value in CONTINUATION_GATE_REASONS:
            safe[key] = value
    elif key == "source_sha256" and isinstance(value, str):
        if re.fullmatch(r"[a-f0-9]{64}", value):
            safe[key] = value
    elif key == "fingerprint" and isinstance(value, str):
        if re.fullmatch(r"[a-f0-9]{16}", value):
            safe[key] = value
    elif key == "owner" and isinstance(value, str) and len(value) <= 160:
        safe[key] = sha256(value.encode("utf-8", errors="replace")).hexdigest()[:16]
    elif (
        key in _IDENTITY_FIELDS
        and isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}", value)
    ):
        safe[key] = value


class TimelineAcquisition:
    """One new file per opt-in acquisition; record never waits for disk I/O."""

    def __init__(
        self,
        path: str | Path,
        *,
        maximum_events: int = 20_000,
        maximum_bytes: int = 8 * 1024 * 1024,
        accepting_events: Callable[[], bool] | None = None,
    ) -> None:
        if (
            type(maximum_events) is not int
            or type(maximum_bytes) is not int
            or maximum_events < 1
            or maximum_bytes < 4096
            or maximum_events.bit_length() > 64
            or maximum_bytes.bit_length() > 64
        ):
            raise ValueError(
                "Acquisition limits must fit 64 bits, with at least one event and 4096 bytes"
            )
        self.acquisition_id = uuid4().hex
        self.maximum_events = maximum_events
        self.maximum_bytes = maximum_bytes
        self._accepting_events = accepting_events
        self.lock = Lock()
        self.stop_requested = Event()
        self.queue: Queue[bytes] = Queue(maxsize=128)
        self.accepted = self.written = self.dropped = self.written_bytes = 0
        self.late_rejected = 0
        self.reserved_bytes = 0
        self.capped = False
        self.error_type: str | None = None
        self.file_closed = False
        self.file = Path(path).expanduser().open("xb", buffering=0)
        try:
            marker = _line(
                {
                    "kind": "start",
                    "version": 1,
                    "status": "recording",
                    "complete": False,
                    "acquisition_id": self.acquisition_id,
                    "scope": "explicit-acquisition-cutoff",
                    "started_at": datetime.now(timezone.utc).isoformat(),
                    "maximum_events": maximum_events,
                    "maximum_bytes": maximum_bytes,
                }
            )
            self._write(marker)
            self.reserved_bytes = len(marker)
            self.thread = Thread(
                target=self._run, name="timeline-acquisition", daemon=True
            )
            self.thread.start()
        except BaseException as error:
            attempt_cleanup(
                self.file.close,
                description="Timeline journal close",
                primary_error=error,
            )
            raise

    def _write(self, payload: bytes) -> None:
        if self.file.write(payload) != len(payload):
            raise OSError("Incomplete acquisition write")

    def record(self, event: Mapping[str, object]) -> None:
        self._record(event)

    def record_ocr_resolution(self, event: Mapping[str, object], **text: str) -> None:
        """Media-consented OCR evidence; ordinary record() remains text-free."""
        safe_text = {
            key: value[:limit]
            for key, limit in (
                ("raw_character", 256),
                ("raw_text", 4096),
                ("canonical_character", 256),
                ("canonical_text", 4096),
            )
            if isinstance((value := text.get(key)), str)
        }
        self._record(
            {
                **event,
                **{f"{key}_length": len(text[key]) for key in safe_text},
            },
            safe_text,
        )

    def _record(
        self,
        event: Mapping[str, object],
        media_text: Mapping[str, str] | None = None,
    ) -> None:
        # Only bounded symbolic identities and numeric evidence, never free-text reasons.
        safe: dict[str, object] = {}
        input_details = sanitize_input_diagnostics(event)
        for key, value in islice(event.items(), 128):
            if (
                key == "dispatch_id"
                or event.get("stage") == "key-input"
                and key in INPUT_DIAGNOSTIC_FIELDS
            ):
                if key in input_details:
                    safe[key] = input_details[key]
                continue
            if key in (
                "frame_version",
                "compared_frame_version",
                "latest_frame_version",
                "frame_equivalence_ms",
            ) and isinstance(value, bool):
                continue
            if key in CAPTURE_GEOMETRY_FIELDS and event.get("stage") == "capture":
                geometry = sanitize_capture_geometry(key, value)
                if geometry is not None:
                    safe[key] = geometry
            elif key == "frame_comparison_passed" and isinstance(value, bool):
                safe[key] = value
            elif key in _NUMERIC_FIELDS and isinstance(value, (bool, int)):
                if isinstance(value, bool) or value.bit_length() <= 64:
                    safe[key] = value
            elif (
                key in _NUMERIC_FIELDS
                and isinstance(value, float)
                and math.isfinite(value)
            ):
                safe[key] = value
            else:
                _record_symbolic_event_field(safe, key, value)
        payload = _line(
            {
                "kind": "event",
                "acquisition_id": self.acquisition_id,
                **safe,
                **(media_text or {}),
            }
        )
        with self.lock:
            if self.stop_requested.is_set() or (
                self._accepting_events is not None and not self._accepting_events()
            ):
                self.late_rejected += 1
                return
            if self.error_type is not None:
                self.dropped += 1
                return
            if (
                self.accepted >= self.maximum_events
                or self.reserved_bytes + len(payload) + _FINAL_RESERVE
                > self.maximum_bytes
            ):
                self.capped = True
                self.dropped += 1
                return
            try:
                self.queue.put_nowait(payload)
            except Full:
                self.dropped += 1
                return
            self.accepted += 1
            self.reserved_bytes += len(payload)

    def status(self) -> dict[str, object]:
        with self.lock:
            return {
                "acquisition_id": self.acquisition_id,
                "scope": "explicit-acquisition-cutoff",
                "maximum_events": self.maximum_events,
                "maximum_bytes": self.maximum_bytes,
                "accepted_events": self.accepted,
                "written_events": self.written,
                "pending_events": self.accepted - self.written,
                "dropped_events": self.dropped,
                "late_rejected_events": self.late_rejected,
                "written_event_bytes": self.written_bytes,
                "capped": self.capped,
                "error_type": self.error_type,
                "stop_requested": self.stop_requested.is_set(),
                "writer_running": self.thread.is_alive(),
                "file_closed": self.file_closed,
            }

    def close_admission(self) -> None:
        with self.lock:
            self.stop_requested.set()
            self._accepting_events = None

    def stop(self, timeout: float = 1.0) -> dict[str, object]:
        self.close_admission()
        self.thread.join(timeout=max(0.0, min(1.0, timeout)))
        return self.status()

    def _run(self) -> None:
        try:
            while True:
                try:
                    payload = self.queue.get(timeout=0.05)
                except Empty:
                    with self.lock:
                        if self.stop_requested.is_set() and self.queue.empty():
                            break
                    continue
                self._write(payload)
                with self.lock:
                    self.written += 1
                    self.written_bytes += len(payload)
            final = self.status()
            final.update(
                kind="stop",
                status="cutoff-written",
                complete=False,
                file_close="unobserved",
            )
            self._write(_line(final))
        except Exception as error:
            with self.lock:
                self.error_type = type(error).__name__
        finally:
            try:
                self.file.close()
                with self.lock:
                    self.file_closed = True
            except OSError as error:
                with self.lock:
                    self.error_type = type(error).__name__
