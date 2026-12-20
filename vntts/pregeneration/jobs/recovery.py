"""Bounded automatic recovery for player-owned offline generation."""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import islice
from threading import Event, Lock
from typing import Protocol

from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueueError,
    VoiceGenerationQueueItem,
)
from vntts_artifacts.voice_manifest import VoiceManifestError

from vntts.authoring.bulk_generation import (
    BulkGenerationError,
    FishBatchPrefetch,
    _state_items,
    fish_generation_text,
    is_spoken_queue_item,
)
from vntts.authoring.generation_failures import (
    generation_failure_repair_plan,
    generation_queue_repair_plan,
)
from vntts.authoring.generation_fallback import authorize_live_fallback
from vntts.authoring.generation_state import (
    LIVE_FALLBACK_AUTOMATIC_RECOVERY_EXHAUSTED,
    generation_item_status,
)
from vntts.document_identity import is_lowercase_sha256, sha256_file
from vntts.generation_database import measure_generation_run
from vntts.pregeneration.contract import (
    OfflineGenerationCancelled,
    OfflineGenerationError,
    OfflineGenerationResult,
    PlannedLiveFallback,
)
from vntts.pregeneration.jobs.generation import (
    OfflineGenerationWorker,
    generation_result_from_items,
    runtime_generation_state_path,
    validate_offline_generation_result,
)
from vntts.pregeneration.jobs.queue import PregenerationInput
from vntts.pregeneration.jobs.voices import VoicePlan
from vntts.prepared_audio.live_fallback import use_automatic_live_fallback
from vntts.speech.backends.fish.batch import FISH_BASE_BATCH_SIZE
from vntts.voices import (
    CharacterVoiceRegistry,
    pocket_tts_preset_voices,
    synthesis_character_for_line,
)

AUTOMATIC_ACTION_ORDER = (
    "safe_resume",
    "sentence_boundary_segmentation",
    "edge_silence_trim",
    "bounded_seed_retry",
)
_FINISHED_STATUSES = frozenset(
    {"generated", "approved", "live_fallback", "omitted", "not_reproducible"}
)


class _RecoveryGenerator(Protocol):
    def generate(
        self,
        generation_input: PregenerationInput,
        voice_plan: VoicePlan,
        cancel_event: Event | None = None,
        *,
        queue_ids: tuple[str, ...] | None = None,
    ) -> OfflineGenerationResult: ...

    def repair(
        self,
        generation_input: PregenerationInput,
        voice_plan: VoicePlan,
        generation_result: OfflineGenerationResult,
        *,
        action: str,
        queue_ids: tuple[str, ...],
        cancel_event: Event | None = None,
    ) -> OfflineGenerationResult: ...

    def inspect(
        self, generation_input: PregenerationInput
    ) -> OfflineGenerationResult: ...


class _RecoveryTerminalizer(Protocol):
    def __call__(
        self,
        generation_input: PregenerationInput,
        generation_result: OfflineGenerationResult,
        decisions: tuple[PlannedLiveFallback, ...],
        cancel_event: Event | None,
        *,
        generator: _RecoveryGenerator,
    ) -> OfflineGenerationResult: ...


class OfflineRecoveryError(OfflineGenerationError):
    """The current generated output cannot be recovered safely."""


@dataclass(frozen=True)
class OfflineRecoveryBatch:
    action: str
    queue_ids: tuple[str, ...]


@dataclass(frozen=True)
class OfflineRecoveryPlan:
    state_sha256: str
    queue_sha256: str
    failure_count: int
    automatic_batches: tuple[OfflineRecoveryBatch, ...]
    deferred_action_counts: tuple[tuple[str, int], ...]
    deferred_batches: tuple[OfflineRecoveryBatch, ...] = ()
    live_fallbacks: tuple[PlannedLiveFallback, ...] = ()
    cancelled_queue_ids: tuple[str, ...] = ()

    @property
    def automatic_count(self) -> int:
        return sum(len(batch.queue_ids) for batch in self.automatic_batches)

    @property
    def deferred_count(self) -> int:
        return sum(count for _action, count in self.deferred_action_counts)


@dataclass(frozen=True)
class OfflineRecoveryResult:
    generation: OfflineGenerationResult
    attempted_actions: int
    recovered: int
    remaining_failed: int
    remaining_action_counts: tuple[tuple[str, int], ...]
    live_fallbacks: int = 0


def _validate_recovery_request(
    generation_input: PregenerationInput,
    voice_plan: VoicePlan,
    generation_result: OfflineGenerationResult,
) -> None:
    validate_offline_generation_result(
        generation_input,
        generation_result,
        "recovery",
        error_type=OfflineRecoveryError,
    )
    if not isinstance(voice_plan, VoicePlan):
        raise OfflineRecoveryError("Offline voice plan is invalid")


def _excludes_failure(result: OfflineGenerationResult, queue_id: str) -> bool:
    return (
        result.recovery_queue_ids is not None
        and queue_id not in result.recovery_queue_ids
    )


def _check_recovery_cancelled(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise OfflineGenerationCancelled("Automatic recovery was cancelled")


def plan_automatic_recovery(
    generation_input: PregenerationInput,
    voice_plan: VoicePlan,
    generation_result: OfflineGenerationResult,
    *,
    queue_id: str | None = None,
) -> OfflineRecoveryPlan:
    """Derive exact safe batches from current checksum-bound failure evidence."""
    _validate_recovery_request(generation_input, voice_plan, generation_result)
    try:
        if queue_id is None:
            document = generation_failure_repair_plan(
                generation_result.state, generation_input.queue
            )
        else:
            document = generation_queue_repair_plan(
                generation_result.state,
                generation_input.checked_queue(),
                generation_input.queue_sha256,
                queue_id=queue_id,
            )
    except (BulkGenerationError, OSError, ValueError) as error:
        raise OfflineRecoveryError(
            f"Unable to inspect offline generation failures: {error}"
        ) from error
    records = document.get("records")
    if not isinstance(records, list):
        raise OfflineRecoveryError("Offline recovery plan is malformed")
    grouped: dict[str, list[str]] = {action: [] for action in AUTOMATIC_ACTION_ORDER}
    deferred_queue_ids: dict[str, list[str]] = {}
    live_fallbacks: list[PlannedLiveFallback] = []
    cancelled_queue_ids: list[str] = []
    seen_queue_ids: set[str] = set()
    for record in records:
        queue_id, action = _recovery_record_identity(record, seen_queue_ids)
        seen_queue_ids.add(queue_id)
        if record.get("failure_kind") == "cancelled":
            cancelled_queue_ids.append(queue_id)
        source_digest = record.get("source_result_sha256")
        if use_automatic_live_fallback(
            action, record.get("provider"), record.get("failure_kind")
        ):
            if isinstance(source_digest, str):
                live_fallbacks.append(
                    PlannedLiveFallback(queue_id, action, source_digest)
                )
        elif action in grouped:
            grouped[action].append(queue_id)
            continue
        deferred_queue_ids.setdefault(action, []).append(queue_id)
    failure_count = document.get("failure_count")
    if (
        not isinstance(failure_count, int)
        or isinstance(failure_count, bool)
        or failure_count < 0
        or failure_count != len(records)
    ):
        raise OfflineRecoveryError("Offline recovery failure count changed")
    return OfflineRecoveryPlan(
        state_sha256=_sha256(document.get("state_sha256"), "state"),
        queue_sha256=_sha256(document.get("queue_sha256"), "queue"),
        failure_count=failure_count,
        automatic_batches=tuple(
            OfflineRecoveryBatch(action, tuple(sorted(grouped[action])))
            for action in AUTOMATIC_ACTION_ORDER
            if grouped[action]
        ),
        deferred_action_counts=tuple(
            (action, len(queue_ids))
            for action, queue_ids in sorted(deferred_queue_ids.items())
        ),
        deferred_batches=tuple(
            OfflineRecoveryBatch(action, tuple(sorted(queue_ids)))
            for action, queue_ids in sorted(deferred_queue_ids.items())
        ),
        live_fallbacks=tuple(
            sorted(live_fallbacks, key=lambda fallback: fallback.queue_id)
        ),
        cancelled_queue_ids=tuple(sorted(cancelled_queue_ids)),
    )


def _recovery_record_identity(
    record: object,
    seen_queue_ids: set[str],
) -> tuple[str, str]:
    if not isinstance(record, dict):
        raise OfflineRecoveryError("Offline recovery record is malformed")
    queue_id = record.get("queue_id")
    action = record.get("action")
    if (
        not isinstance(queue_id, str)
        or not queue_id.strip()
        or queue_id != queue_id.strip()
        or queue_id in seen_queue_ids
        or not isinstance(action, str)
        or not action
    ):
        raise OfflineRecoveryError("Offline recovery record is malformed")
    return queue_id, action


class OfflineRecoveryWorker:
    """Apply each safe queue/action pair at most once, replanning after changes."""

    def __init__(
        self,
        generator: _RecoveryGenerator | None = None,
        *,
        planner: Callable[
            [PregenerationInput, VoicePlan, OfflineGenerationResult],
            OfflineRecoveryPlan,
        ]
        | None = None,
        terminalizer: _RecoveryTerminalizer | None = None,
    ) -> None:
        self.generator = generator or OfflineGenerationWorker()
        self.planner = planner
        self.terminalizer = terminalizer or _terminalize_exhausted_failures
        self._priority_lock = Lock()
        self._priority_line: tuple[str, str] | None = None
        self._reading_line: tuple[str, str] | None = None

    def observe_reading_line(self, line_id: str, text_sha256: str) -> None:
        with self._priority_lock:
            self._reading_line = line_id, text_sha256

    def clear_reading_position(self) -> None:
        with self._priority_lock:
            self._reading_line = self._priority_line = None

    def prioritize_line(self, line_id: str, text_sha256: str) -> bool:
        if not all(
            isinstance(value, str) and value for value in (line_id, text_sha256)
        ):
            return False
        with self._priority_lock:
            self._priority_line = line_id, text_sha256
        return True

    def recover(
        self,
        generation_input: PregenerationInput,
        voice_plan: VoicePlan,
        generation_result: OfflineGenerationResult,
        cancel_event: Event | None = None,
        *,
        queue_id: str | None = None,
    ) -> OfflineRecoveryResult:
        _validate_recovery_request(generation_input, voice_plan, generation_result)
        if generation_result.failed == 0 and generation_result.cancelled == 0:
            return OfflineRecoveryResult(generation_result, 0, 0, 0, ())
        initial_failures = generation_result.failed if queue_id is None else None
        current = generation_result
        applied: set[tuple[str, str]] = set()
        terminalized = 0
        terminalization_attempted = False
        remaining: Counter[str] = Counter()
        remaining_failed = 0
        while current.failed or current.cancelled:
            _check_recovery_cancelled(cancel_event)
            # External callers may supply an older result. Only a new commit
            # from our own repair or fallback can end replanning early.
            if (
                current is not generation_result
                and queue_id is not None
                and _excludes_failure(current, queue_id)
            ):
                _validate_recovery_request(generation_input, voice_plan, current)
                break
            plan = (
                plan_automatic_recovery(
                    generation_input, voice_plan, current, queue_id=queue_id
                )
                if self.planner is None
                else self.planner(generation_input, voice_plan, current)
            )
            if queue_id is not None and initial_failures is None:
                if not _plan_contains(plan, queue_id):
                    return OfflineRecoveryResult(current, 0, 0, 0, ())
                initial_failures = int(queue_id not in plan.cancelled_queue_ids)
            next_batch = _next_recovery_batch(plan, applied, queue_id)
            if next_batch is None:
                decisions = tuple(
                    candidate
                    for candidate in plan.live_fallbacks
                    if queue_id is None or candidate.queue_id == queue_id
                )
                if decisions and not terminalization_attempted:
                    current = self.terminalizer(
                        generation_input,
                        current,
                        decisions,
                        cancel_event,
                        generator=self.generator,
                    )
                    terminalized = len(decisions)
                    terminalization_attempted = True
                    continue
                remaining = (
                    Counter(dict(plan.deferred_action_counts))
                    if queue_id is None
                    else Counter(
                        batch.action
                        for batch in plan.deferred_batches
                        if queue_id in batch.queue_ids
                    )
                )
                remaining.update(
                    batch.action
                    for batch in plan.automatic_batches
                    for candidate in batch.queue_ids
                    if queue_id is None or candidate == queue_id
                )
                remaining_failed = (
                    current.failed
                    if queue_id is None
                    else int(
                        _plan_contains(plan, queue_id)
                        and queue_id not in plan.cancelled_queue_ids
                    )
                )
                break
            current = self.generator.repair(
                generation_input,
                voice_plan,
                current,
                action=next_batch.action,
                queue_ids=next_batch.queue_ids,
                cancel_event=cancel_event,
            )
            applied.update((key, next_batch.action) for key in next_batch.queue_ids)
        assert initial_failures is not None
        return OfflineRecoveryResult(
            generation=current,
            attempted_actions=len(applied),
            recovered=max(0, initial_failures - remaining_failed - terminalized),
            remaining_failed=remaining_failed,
            remaining_action_counts=tuple(sorted(remaining.items())),
            live_fallbacks=terminalized,
        )

    @measure_generation_run()
    def generate_and_recover(
        self,
        generation_input: PregenerationInput,
        voice_plan: VoicePlan,
        cancel_event: Event | None = None,
    ) -> OfflineRecoveryResult:
        """Generate in order and recover failures at each generation boundary."""
        # Look up the concrete class capability: loose Mock generators must not
        # manufacture a session method and silently change recovery behavior.
        session = getattr(type(self.generator), "generation_session", None)
        with (
            session(self.generator, generation_input, voice_plan)
            if callable(session)
            else nullcontext()
        ) as prefetch:
            return self._generate_and_recover(
                generation_input, voice_plan, cancel_event, prefetch
            )

    def _generate_and_recover(
        self,
        generation_input: PregenerationInput,
        voice_plan: VoicePlan,
        cancel_event: Event | None,
        prefetch: FishBatchPrefetch | None,
    ) -> OfflineRecoveryResult:
        queue_ids, line_queue_ids, lengths = _ordered_generation_queue_ids(
            generation_input, voice_plan
        )
        if not queue_ids:
            generation = self.generator.generate(
                generation_input, voice_plan, cancel_event
            )
            return OfflineRecoveryResult(generation, 0, 0, generation.failed, ())
        current, statuses = _resume_generation(
            self.generator, generation_input, cancel_event, voice_plan
        )
        attempted = recovered = live_fallbacks = 0
        remaining: Counter[str] = Counter()
        pending = OrderedDict.fromkeys(queue_ids)
        fish = (
            self.generator
            if isinstance(self.generator, OfflineGenerationWorker)
            else None
        )
        batch_size = fish.generation_batch_size if fish is not None else 1
        # A saved line is never the next scalar render. Remove it before
        # looking ahead or handling a seek, keeping repairs in queue order.
        # Multi-lane Fish still uses saved rows as group boundaries.
        if batch_size == 1:
            for key, status in statuses.items():
                if status in _FINISHED_STATUSES:
                    pending.pop(key, None)
        deferred: list[str] = []
        if prefetch is not None and batch_size > 1:
            prefetch.deferred_retries = deferred
        projections = set(generation_input.audio_event_projection_queue_ids)
        opening = frozenset(queue_ids[:_FISH_OPENING_SIZE])
        positions = (
            {key: i for i, key in enumerate(queue_ids)} if batch_size > 1 else {}
        )

        def requested_id() -> str | None:
            with self._priority_lock:
                identity = self._priority_line
            return line_queue_ids.get(identity) if identity else None

        def priority_pending() -> bool:
            # Reading may be waiting for a line already in the current batch.
            requested = requested_id()
            if requested not in pending:
                return False
            # A request for the very next line benefits from starting it now.
            return batch_size > 1 or requested != next(iter(pending))

        def ready_batch(priority: str | None) -> tuple[str, ...]:
            # Preserve the exact lanes for the renderer's provenance and
            # request checks unless Reading is waiting for a different line.
            ready = fish.prefetched_fish_queue_ids if fish is not None else ()
            if (
                ready
                and (priority is None or priority == ready[0])
                and all(key in pending for key in ready)
            ):
                return ready
            return ()

        def plan_batch(limit: int, start: int | None) -> tuple[str, ...]:
            following = iter(pending)
            first = next(following)
            if limit == 1:
                return (first,)
            if start is not None and positions[first] < start:
                # Only jump over work behind the reader. While ahead, keep
                # the same length-matched groups as background generation.
                nearby = queue_ids[start : start + _FISH_WIDE_WINDOW]
                local = (key for key in nearby if key in pending)
                target = next(local, None)
                if target is not None:
                    first, following = target, local
            return _fish_generation_batch(
                first,
                following,
                statuses,
                projections,
                lengths,
                limit,
                opening=opening,
            )

        # Preserve time to first audio, including when resuming a partial job.
        current_limit = min(batch_size, FISH_BASE_BATCH_SIZE)
        while pending:
            with self._priority_lock:
                requested, self._priority_line = self._priority_line, None
                observed = self._reading_line
            priority = line_queue_ids.get(requested) if requested else None
            cursor = line_queue_ids.get(observed) if observed else None
            start = positions.get(cursor) if cursor is not None else None
            if priority not in pending:
                priority = None
            batch = ready_batch(priority) or (
                (priority,)
                if priority is not None
                else plan_batch(current_limit, start)
            )
            queue_id = batch[0]
            for key in batch:
                del pending[key]
            if batch_size > 1 and statuses.get(queue_id) in _FINISHED_STATUSES:
                continue
            generate_batch = (
                statuses.get(queue_id) not in {"failed", "cancelled"} or current is None
            )
            if generate_batch:
                if len(batch) > 1 and pending:
                    assert fish is not None
                    next_batch = plan_batch(batch_size, start)
                    if len(next_batch) > 1:
                        fish.plan_fish_prefetch(next_batch, priority_pending)
                elif batch_size == 1 and prefetch is not None and pending:
                    # A seek can leave a rendered line waiting behind the urgent
                    # one. Keep that slot until its turn instead of rendering twice.
                    following = next(iter(pending))
                    if (
                        (prefetch.ready is None or prefetch.ready.queue_ids == batch)
                        and queue_id not in statuses
                        and following not in statuses
                        and queue_id not in projections
                        and following not in projections
                    ):
                        assert fish is not None
                        fish.plan_fish_prefetch((following,), priority_pending)
                current = self.generator.generate(
                    generation_input,
                    voice_plan,
                    cancel_event,
                    queue_ids=batch,
                )
                if deferred:
                    assert fish is not None
                    # Admit at most one already rendered group. Do not start
                    # another prefetch ahead of the outstanding retries.
                    urgent = requested_id()
                    ready = ready_batch(
                        urgent if urgent in pending or urgent in deferred else None
                    )
                    if (
                        not ready
                        and urgent is not None
                        and urgent in pending
                        and urgent not in statuses
                    ):
                        # A seek during prefetch can supersede both groups.
                        ready = (urgent,)
                    if ready:
                        for key in ready:
                            del pending[key]
                        fish.generate(
                            generation_input, voice_plan, cancel_event, queue_ids=ready
                        )
                        batch += ready
                    # The bulk selector restores source order. Retry the
                    # requested line separately if several lanes failed.
                    urgent = requested_id()
                    if len(deferred) > 1 and urgent is not None and urgent in deferred:
                        deferred.remove(urgent)
                        fish.generate(
                            generation_input,
                            voice_plan,
                            cancel_event,
                            queue_ids=(urgent,),
                        )
                    retry_ids = tuple(deferred)
                    deferred.clear()
                    current = fish.generate(
                        generation_input, voice_plan, cancel_event, queue_ids=retry_ids
                    )
                current_limit = batch_size
            if not isinstance(current, OfflineGenerationResult):
                raise OfflineRecoveryError("Offline generation produced no result")
            for queue_id in batch:
                # Use the latest commit after Fish retries and each lane's
                # repair. Saved failures still require a fresh plan on resume.
                if generate_batch and _excludes_failure(current, queue_id):
                    _validate_recovery_request(generation_input, voice_plan, current)
                    if current.failed or current.cancelled:
                        _check_recovery_cancelled(cancel_event)
                    continue
                result = self.recover(
                    generation_input,
                    voice_plan,
                    current,
                    cancel_event,
                    queue_id=queue_id,
                )
                current = result.generation
                attempted += result.attempted_actions
                recovered += result.recovered
                live_fallbacks += result.live_fallbacks
                remaining.update(dict(result.remaining_action_counts))
        if current is None:
            current = self.generator.generate(
                generation_input,
                voice_plan,
                cancel_event,
                queue_ids=(queue_ids[0],),
            )
        return OfflineRecoveryResult(
            current,
            attempted,
            recovered,
            current.failed,
            tuple(sorted(remaining.items())),
            live_fallbacks,
        )


def _next_recovery_batch(
    plan: OfflineRecoveryPlan,
    applied: set[tuple[str, str]],
    queue_id: str | None,
) -> OfflineRecoveryBatch | None:
    for batch in plan.automatic_batches:
        fresh = tuple(
            candidate
            for candidate in batch.queue_ids
            if (queue_id is None or candidate == queue_id)
            and (candidate, batch.action) not in applied
        )
        if fresh:
            return OfflineRecoveryBatch(batch.action, fresh)
    return None


def _plan_contains(plan: OfflineRecoveryPlan, queue_id: str) -> bool:
    return any(
        queue_id in batch.queue_ids
        for batch in (*plan.automatic_batches, *plan.deferred_batches)
    )


def _ordered_generation_queue_ids(
    generation_input: PregenerationInput,
    voice_plan: VoicePlan,
) -> tuple[tuple[str, ...], dict[tuple[str, str], str], dict[str, int]]:
    try:
        if (
            sha256_file(generation_input.voice_manifest)
            != generation_input.voice_manifest_sha256
        ):
            raise OfflineRecoveryError("Offline voice manifest changed")
        queue = generation_input.checked_queue()
        voices = CharacterVoiceRegistry.from_file(generation_input.voice_manifest)
        projections = set(generation_input.audio_event_projection_queue_ids)
        omissions = set(generation_input.audio_event_omission_queue_ids)
        narrator_roles = set(generation_input.narrator_fallback_roles)

        def has_voice(item: VoiceGenerationQueueItem) -> bool:
            requested = synthesis_character_for_line(item.speaker, item.voice_character)
            voice = voices.resolve(requested)
            return (
                requested in narrator_roles
                or voice is not None
                and (
                    bool(voice.references)
                    or voice_plan.synthesis_backend == "pocket-tts"
                    and voice.speaker in pocket_tts_preset_voices
                )
            )

        queue_ids = tuple(
            item.queue_id
            for item in queue.items
            if item.action == "generate"
            and item.queue_id not in omissions
            and (
                item.queue_id in projections
                or is_spoken_queue_item(item, backend=voice_plan.synthesis_backend)
            )
            and has_voice(item)
        )
    except (
        BulkGenerationError,
        OSError,
        VoiceGenerationQueueError,
        VoiceManifestError,
        ValueError,
    ) as error:
        raise OfflineRecoveryError(
            f"Unable to sequence offline generation: {error}"
        ) from error
    if len(queue_ids) != generation_input.ready_items:
        raise OfflineRecoveryError("Offline generation queue readiness changed")
    selected_ids = set(queue_ids)
    identities = {
        (item.line_id, item.text_sha256): item.queue_id
        for item in queue.items
        if item.queue_id in selected_ids
    }
    lengths = (
        {
            item.queue_id: len(fish_generation_text(item.text))
            for item in queue.items
            if item.queue_id in selected_ids
        }
        if voice_plan.synthesis_backend == "fish-s2-pro"
        else {}
    )
    return queue_ids, identities, lengths


_FISH_OPENING_SIZE = 12
_FISH_WIDE_WINDOW = 36
_FISH_WIDE_MAX_CHARS = 80


def _fish_generation_batch(
    first: str,
    following: Iterable[str],
    statuses: Mapping[str, str],
    projections: set[str],
    lengths: Mapping[str, int],
    batch_size: int,
    *,
    opening: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    """Keep the first line ready soon and fill its batch with nearby lengths."""
    if batch_size == 1 or first in statuses or first in projections:
        return (first,)
    window = _FISH_WIDE_WINDOW if batch_size > FISH_BASE_BATCH_SIZE else 12
    in_opening = first in opening
    candidates: list[str] = []
    for queue_id in islice(following, window - 1):
        if queue_id in statuses or queue_id in projections:
            break
        # Keep the opening playable in order. Only reach past it to fill a trio.
        if (
            in_opening
            and queue_id not in opening
            and len(candidates) >= FISH_BASE_BATCH_SIZE - 1
        ):
            break
        candidates.append(queue_id)
    anchor_length = lengths[first]
    closest = sorted(
        candidates, key=lambda queue_id: abs(lengths[queue_id] - anchor_length)
    )
    selected = closest[: min(batch_size, FISH_BASE_BATCH_SIZE) - 1]
    if batch_size > FISH_BASE_BATCH_SIZE and anchor_length <= _FISH_WIDE_MAX_CHARS:
        # Every lane waits for the longest one. Widen only for a close match.
        tolerance = max(4, anchor_length // 4)
        similar = [
            key
            for key in closest
            if lengths[key] <= _FISH_WIDE_MAX_CHARS
            and abs(lengths[key] - anchor_length) <= tolerance
        ]
        if len(similar) >= FISH_BASE_BATCH_SIZE:
            selected = similar[: batch_size - 1]
    return (first, *(key for key in candidates if key in selected))


def _queue_status(item: Mapping[str, object]) -> object:
    if item.get("status") == "failed" and item.get("fish_retry_pending") is True:
        return "retrying"
    return generation_item_status(item)


def _resume_generation(
    generator: _RecoveryGenerator,
    source: PregenerationInput,
    cancel_event: Event | None,
    voice_plan: VoicePlan,
) -> tuple[OfflineGenerationResult | None, dict[str, str]]:
    recover_audio = getattr(type(generator), "recover_unavailable_audio", None)
    if callable(recover_audio):
        audited = recover_audio(generator, source, cancel_event, voice_plan)
        if audited is None:
            # The audit already checked the output and found no saved database.
            return None, {}
        return _resume_from_state(source, audited)
    try:
        current = generator.inspect(source)
    except OfflineGenerationError:
        return _saved_generation_state(source)
    return current, _generation_queue_statuses(current, source)


def _generation_queue_statuses(
    generation_result: OfflineGenerationResult,
    generation_input: PregenerationInput,
) -> dict[str, str]:
    try:
        state = generation_input.load_state(
            generation_result.state, validate_files=True
        )
    except (BulkGenerationError, OSError, ValueError) as error:
        raise OfflineRecoveryError(
            f"Unable to resume offline generation: {error}"
        ) from error
    items = state.get("items")
    if not isinstance(items, dict):
        raise OfflineRecoveryError("Offline generation state is invalid")
    statuses: dict[str, str] = {}
    for queue_id, item in items.items():
        if not isinstance(item, dict):
            continue
        status = _queue_status(item)
        if isinstance(queue_id, str) and isinstance(status, str):
            statuses[queue_id] = status
    return statuses


def _saved_generation_state(
    generation_input: PregenerationInput,
) -> tuple[OfflineGenerationResult | None, dict[str, str]]:
    state_path = runtime_generation_state_path(generation_input)
    if not state_path.is_file():
        return None, {}
    try:
        state = generation_input.load_state(state_path, validate_files=True)
    except (BulkGenerationError, OSError, ValueError) as error:
        raise OfflineRecoveryError(
            f"Unable to resume offline generation: {error}"
        ) from error
    result, statuses = _resume_from_state(generation_input, state)
    return (None if state.get("active") is not None else result), statuses


def _resume_from_state(
    generation_input: PregenerationInput, state: dict[str, object]
) -> tuple[OfflineGenerationResult, dict[str, str]]:
    items = _state_items(state)
    statuses: dict[str, str] = {}
    for queue_id, item in items.items():
        status = _queue_status(item)
        if not isinstance(status, str):
            raise OfflineRecoveryError("Saved offline generation status is invalid")
        statuses[queue_id] = status
    return generation_result_from_items(generation_input, items), statuses


def _terminalize_exhausted_failures(
    generation_input: PregenerationInput,
    generation_result: OfflineGenerationResult,
    decisions: tuple[PlannedLiveFallback, ...],
    cancel_event: Event | None,
    *,
    generator: _RecoveryGenerator,
) -> OfflineGenerationResult:
    validate_offline_generation_result(
        generation_input,
        generation_result,
        "recovery",
        error_type=OfflineRecoveryError,
    )
    for decision in decisions:
        _check_recovery_cancelled(cancel_event)
        try:
            authorize_live_fallback(
                generation_result.state,
                generation_input.queue,
                decision.queue_id,
                planned=decision,
                reason=LIVE_FALLBACK_AUTOMATIC_RECOVERY_EXHAUSTED,
                model="pocket-tts",
            )
            refresh_progress = getattr(generator, "refresh_progress", None)
            if callable(refresh_progress):
                refresh_progress(generation_input)
        except (BulkGenerationError, OSError, ValueError) as error:
            raise OfflineRecoveryError(
                f"Unable to preserve live fallback for {decision.queue_id!r}: {error}"
            ) from error
    return generator.inspect(generation_input)


def _sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or not is_lowercase_sha256(value):
        raise OfflineRecoveryError(f"Offline recovery {label} hash is invalid")
    return value


__all__ = [
    "AUTOMATIC_ACTION_ORDER",
    "OfflineRecoveryBatch",
    "OfflineRecoveryError",
    "OfflineRecoveryPlan",
    "OfflineRecoveryResult",
    "OfflineRecoveryWorker",
    "plan_automatic_recovery",
]
