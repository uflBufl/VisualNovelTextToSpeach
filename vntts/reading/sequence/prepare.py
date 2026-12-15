"""Prepare a verified Reverse: 1999 live-sequence plan for selected chapters."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from os import PathLike
from pathlib import Path
from typing import Protocol, TypeAlias

from vntts_artifacts.live_sequence import (
    LiveSequencePlan,
    LiveSequencePlanError,
)
from vntts_artifacts.story_index import StoryIndexDocument, StoryIndexError

from vntts.authoring.publication import staged_directory
from vntts.cleanup import cleanup_on_exit
from vntts.content_revision import SourceSignature, reusable_file_signature
from vntts.document_identity import sha256_file
from vntts.path_safety import read_regular_bytes
from vntts.reading.sequence.chapters import ChapterCache, ChapterSelection
from vntts.reading.sequence.cursor import load_live_sequence_snapshot
from vntts.reading.sequence.status import SequenceUnavailableReason
from vntts.story_index_snapshot import load_story_index_snapshot
from vntts.subprocess_utils import last_output_line, terminate_running_process

PathInput: TypeAlias = str | PathLike[str]
PopenFactory: TypeAlias = Callable[..., subprocess.Popen[str]]


class Cancellation(Protocol):
    def is_set(self) -> bool: ...


class PreparedSequenceError(RuntimeError):
    """The selected story chapters cannot safely use sequence-led playback."""

    def __init__(
        self,
        message: str,
        *,
        reason: SequenceUnavailableReason = SequenceUnavailableReason.PREPARATION_FAILED,
    ) -> None:
        super().__init__(message)
        self.reason = reason


class PreparedSequenceCancelled(PreparedSequenceError):
    """Sequence preparation was cancelled before publishing a replacement."""

    def __init__(self, message: str) -> None:
        super().__init__(message, reason=SequenceUnavailableReason.CANCELLED)


@dataclass(frozen=True)
class SequenceSnapshot:
    """Keep the playback facts, without retaining a graph or its old file paths."""

    sha256: str
    story_sha256: str
    source_sha256: str
    game_id: str
    chapters: tuple[str, ...]
    automatic_issue: tuple[SequenceUnavailableReason, str] | None

    @classmethod
    def from_plan(cls, digest: str, plan: LiveSequencePlan) -> SequenceSnapshot:
        return cls(
            digest,
            plan.story_index_sha256,
            plan.source_extract_sha256,
            plan.game_id,
            tuple(chapter.chapter for chapter in plan.chapters),
            _automatic_issue(plan),
        )


@dataclass(frozen=True)
class StagedSequence:
    """Keep the graph tied to its exact bytes until the caller publishes it."""

    plan: LiveSequencePlan
    snapshot: SequenceSnapshot
    payload: bytes


@dataclass(frozen=True)
class _StorySelection:
    bundle: str
    chapters: tuple[str, ...]
    cache: ChapterSelection | None


@dataclass
class SequencePreparation:
    """Keep the last selection and graph checks for one generation input store."""

    sequence: SequenceSnapshot | None = None
    cache_root: Path | None = None
    _story: tuple[str, _StorySelection] | None = None
    _projection: tuple[str, StoryIndexDocument] | None = None
    _source: tuple[Path, SourceSignature, str] | None = None

    def use_projection(self, digest: str, story: StoryIndexDocument) -> None:
        # A selection with an external origin requires a fresh admission.
        if "selection_origin" not in story.metadata and (
            self._story is None or self._story[0] != digest
        ):
            self._projection = digest, story

    def projection_for(self, digest: str) -> StoryIndexDocument | None:
        """Share the checked document with the forecast until playback consumes it."""
        projection = self._projection
        return (
            projection[1]
            if projection is not None and projection[0] == digest
            else None
        )

    def _selection(
        self, path: Path, payload: bytes, digest: str, *, bound: bool
    ) -> _StorySelection:
        previous = self._story
        if previous is not None and previous[0] == digest:
            return previous[1]
        story = self.projection_for(digest)
        self._projection = None
        if story is None:
            story = load_story_index_snapshot(path, payload)
        # Fish playback is bound to the exact graph used for prompts. It must
        # never rebuild the plan or prepare a second chapter lookup.
        selection = _story_selection(
            story, cache_root=None if bound else self.cache_root, story_sha256=digest
        )
        if "selection_origin" not in story.metadata:
            self._story = digest, selection
        return selection

    def prepare(
        self,
        story_index: Path,
        output: Path,
        story_sha256: str,
        plan_sha256: str | None,
        cancellation: Cancellation,
    ) -> Path:
        """Check the current generation input before allowing automatic playback."""
        _raise_if_cancelled(cancellation)
        story_index = _required_file(story_index, "Story index")
        try:
            payload = read_regular_bytes(story_index)
            if hashlib.sha256(payload).hexdigest() != story_sha256:
                raise PreparedSequenceError(
                    "Prepared story changed",
                    reason=SequenceUnavailableReason.INCOMPATIBLE_SOURCE,
                )
            selection = self._selection(
                story_index, payload, story_sha256, bound=plan_sha256 is not None
            )
        except (OSError, StoryIndexError) as error:
            raise PreparedSequenceError(
                f"Unable to read prepared story: {error}"
            ) from error
        source = _required_file(selection.bundle, "Story source bundle")
        digest = self.source_digest(source)
        _raise_if_cancelled(cancellation)
        try:
            snapshot = self._load(
                output, story_index, payload, story_sha256, plan_sha256
            )
            _check_plan(snapshot, digest, selection.chapters)
        except (OSError, LiveSequencePlanError, PreparedSequenceError) as error:
            # A Fish queue is bound to the exact graph used for its prompts.
            # Only independent playback plans may be regenerated.
            if plan_sha256 is not None:
                if isinstance(error, PreparedSequenceError):
                    raise
                raise PreparedSequenceError(
                    f"Invalid live-sequence plan: {error}",
                    reason=SequenceUnavailableReason.INVALID_PLAN,
                ) from error
            _, self.sequence = _publish_sequence(
                story_index,
                source,
                digest,
                selection.chapters,
                output,
                cancellation=cancellation,
                expected_story_sha256=story_sha256,
                selection=selection.cache,
            )
        else:
            _require_automatic(snapshot.automatic_issue)
        _raise_if_cancelled(cancellation)
        return output

    def source_digest(self, path: Path) -> str:
        try:
            before = reusable_file_signature(path)
            if self._source is not None and (path, before) == self._source[:2]:
                return self._source[2]
            digest = _checksum(path, "Story source bundle")
            if before is not None:
                if reusable_file_signature(path) != before:
                    raise PreparedSequenceError(
                        "Story source bundle changed while reading",
                        reason=SequenceUnavailableReason.INCOMPATIBLE_SOURCE,
                    )
                self._source = path, before, digest
            return digest
        except OSError as error:
            raise PreparedSequenceError(
                f"Unable to read story source bundle: {error}",
                reason=SequenceUnavailableReason.SOURCE_UNAVAILABLE,
            ) from error

    def _load(
        self,
        path: Path,
        story_index: Path,
        story_payload: bytes,
        story_sha256: str,
        expected_plan_sha256: str | None,
    ) -> SequenceSnapshot:
        payload = read_regular_bytes(path)
        digest = hashlib.sha256(payload).hexdigest()
        if expected_plan_sha256 is not None and digest != expected_plan_sha256:
            raise LiveSequencePlanError("Prepared Fish sequence changed")
        previous = self.sequence
        if (
            previous is not None
            and previous.sha256 == digest
            and previous.story_sha256 == story_sha256
        ):
            return previous
        plan = load_live_sequence_snapshot(path, story_index, payload, story_payload)
        self.sequence = SequenceSnapshot.from_plan(digest, plan)
        return self.sequence


def reverse1999_live_sequence_command() -> tuple[str, ...] | None:
    """Return the installed publisher command without importing Qt."""
    executable = shutil.which("r1999-live-sequence")
    if executable:
        return (executable,)
    try:
        available = importlib.util.find_spec("r1999extractor.live_sequence") is not None
    except ImportError, ModuleNotFoundError, ValueError:
        available = False
    if not available:
        return None
    if getattr(sys, "frozen", False):
        # The desktop entry point will forward this worker flag without Qt.
        return (sys.executable, "--prepared-sequence-worker")
    return (sys.executable, "-m", "r1999extractor.live_sequence")


def prepare_reverse1999_sequence(
    story_index: PathInput,
    source_bundle: PathInput,
    chapters: Sequence[object],
    output: PathInput,
    *,
    cancellation: Cancellation | None = None,
    command: Sequence[str] | None = None,
    popen_factory: PopenFactory = subprocess.Popen,
    require_automatic: bool = True,
) -> LiveSequencePlan:
    """Reuse or atomically publish a selected-chapter plan."""
    _raise_if_cancelled(cancellation)
    story_index = _required_file(story_index, "Story index")
    source_bundle = _required_file(source_bundle, "Story source bundle")
    output = Path(output).expanduser().resolve()
    selected = _chapters(chapters)
    source_sha256 = _checksum(source_bundle, "Story source bundle")

    try:
        existing = _validated_plan(output, story_index, source_sha256, selected)
    except PreparedSequenceError:
        pass
    else:
        if require_automatic:
            _require_automatic(existing.snapshot.automatic_issue)
        return existing.plan

    plan, _ = _publish_sequence(
        story_index,
        source_bundle,
        source_sha256,
        selected,
        output,
        cancellation=cancellation,
        command=command,
        popen_factory=popen_factory,
        require_automatic=require_automatic,
    )
    return plan


def stage_context_sequence(
    story: StoryIndexDocument,
    source_sha256: str,
    output: Path,
    *,
    cancellation: Cancellation | None,
    cache_root: Path | None = None,
    story_sha256: str | None = None,
) -> StagedSequence:
    """Build a graph in the Fish input's private staging directory.

    The caller owns publication and may use manual or branching paths for context.
    """
    selection = _story_selection(
        story, cache_root=cache_root, story_sha256=story_sha256
    )
    return _build_sequence(
        story.path,
        _required_file(selection.bundle, "Story source bundle"),
        source_sha256,
        selection.chapters,
        output,
        cancellation=cancellation,
        selection=selection.cache,
    )


def _build_sequence(
    story_index: Path,
    source_bundle: Path,
    source_sha256: str,
    selected: tuple[str, ...],
    output: Path,
    *,
    cancellation: Cancellation | None,
    command: Sequence[str] | None = None,
    popen_factory: PopenFactory = subprocess.Popen,
    selection: ChapterSelection | None = None,
) -> StagedSequence:
    _raise_if_cancelled(cancellation)
    publisher = (
        tuple(command) if command is not None else reverse1999_live_sequence_command()
    )
    if not publisher:
        raise PreparedSequenceError(
            "Reverse: 1999 live-sequence publisher is not installed.",
            reason=SequenceUnavailableReason.PUBLISHER_UNAVAILABLE,
        )
    cache = (
        ChapterCache.for_selection(selection, publisher, source_sha256)
        if selection is not None
        else None
    )
    if cache is not None:
        payload = cache.assemble(partial(_raise_if_cancelled, cancellation))
        if payload is not None:
            _raise_if_cancelled(cancellation)
            try:
                staged = _validated_plan(
                    output, story_index, source_sha256, selected, payload=payload
                )
            except PreparedSequenceError:
                # The assembled graph must pass the same checks as fresh output.
                pass
            else:
                _raise_if_cancelled(cancellation)
                try:
                    output.write_bytes(payload)
                except OSError as error:
                    raise PreparedSequenceError(
                        f"Unable to stage live sequence: {error}"
                    ) from error
                return staged
    arguments = [
        *publisher,
        "--story-index",
        str(story_index),
        "--bundle",
        str(source_bundle),
        "--output",
        str(output),
    ]
    for chapter in selected:
        arguments.extend(("--chapter", chapter))
    _run(arguments, cancellation, popen_factory)
    _raise_if_cancelled(cancellation)
    staged = _validated_plan(output, story_index, source_sha256, selected)
    if (
        cache is not None
        and staged.snapshot.story_sha256 == cache.selection.story_sha256
    ):
        cache.remember(staged.payload, partial(_raise_if_cancelled, cancellation))
        _raise_if_cancelled(cancellation)
    return staged


def _publish_sequence(
    story_index: Path,
    source_bundle: Path,
    source_sha256: str,
    selected: tuple[str, ...],
    output: Path,
    *,
    cancellation: Cancellation | None,
    command: Sequence[str] | None = None,
    popen_factory: PopenFactory = subprocess.Popen,
    require_automatic: bool = True,
    expected_story_sha256: str | None = None,
    selection: ChapterSelection | None = None,
) -> tuple[LiveSequencePlan, SequenceSnapshot]:
    _raise_if_cancelled(cancellation)
    output.parent.mkdir(parents=True, exist_ok=True)
    with staged_directory(output.parent, prefix=f".{output.name}-") as directory:
        candidate = Path(directory) / output.name
        staged = _build_sequence(
            story_index,
            source_bundle,
            source_sha256,
            selected,
            candidate,
            cancellation=cancellation,
            command=command,
            popen_factory=popen_factory,
            selection=selection,
        )
        if _checksum(source_bundle, "Story source bundle") != source_sha256:
            raise PreparedSequenceError(
                "Story source bundle changed while sequence was prepared.",
                reason=SequenceUnavailableReason.INCOMPATIBLE_SOURCE,
            )
        snapshot = staged.snapshot
        if (
            expected_story_sha256 is not None
            and snapshot.story_sha256 != expected_story_sha256
        ):
            raise PreparedSequenceError(
                "Prepared story changed",
                reason=SequenceUnavailableReason.INCOMPATIBLE_SOURCE,
            )
        if require_automatic:
            _require_automatic(snapshot.automatic_issue)
        _raise_if_cancelled(cancellation)
        os.replace(candidate, output)
    if (
        _checksum(output, "Live sequence") != snapshot.sha256
        or _checksum(story_index, "Story index") != snapshot.story_sha256
    ):
        raise PreparedSequenceError(
            "Live sequence changed during publication",
            reason=SequenceUnavailableReason.INVALID_PLAN,
        )
    return replace(staged.plan, path=output), snapshot


def prepare_sequence_for_prepared_story(
    story_index: PathInput,
    output: PathInput,
    *,
    cancellation: Cancellation | None = None,
    command: Sequence[str] | None = None,
    popen_factory: PopenFactory = subprocess.Popen,
    require_automatic: bool = True,
) -> LiveSequencePlan:
    """Prepare an exact Reverse: 1999 plan using only prepared-story inputs."""
    _raise_if_cancelled(cancellation)
    story_index = _required_file(story_index, "Story index")
    try:
        story = load_story_index_snapshot(story_index, read_regular_bytes(story_index))
    except (OSError, StoryIndexError) as error:
        raise PreparedSequenceError(
            f"Unable to read prepared story: {error}"
        ) from error
    selection = _story_selection(story)
    return prepare_reverse1999_sequence(
        story_index,
        selection.bundle,
        selection.chapters,
        output,
        cancellation=cancellation,
        command=command,
        popen_factory=popen_factory,
        require_automatic=require_automatic,
    )


def _story_selection(
    story: StoryIndexDocument,
    *,
    cache_root: Path | None = None,
    story_sha256: str | None = None,
) -> _StorySelection:
    source_bundle = story.metadata.get("source_bundle")
    if not isinstance(source_bundle, str) or not source_bundle.strip():
        raise PreparedSequenceError(
            "Prepared story has no installed source bundle.",
            reason=SequenceUnavailableReason.SOURCE_UNAVAILABLE,
        )
    if story.game != "Reverse: 1999":
        raise PreparedSequenceError(
            "Prepared story is not for Reverse: 1999.",
            reason=SequenceUnavailableReason.UNSUPPORTED_SOURCE,
        )
    cache = None
    if cache_root is not None and story_sha256 is not None:
        cache = ChapterSelection.from_story(cache_root, story_sha256, story)
        chapters = _chapters(tuple(cache.lines))
    else:
        chapters = _chapters(
            tuple(record.chapter for record in story.records if record.chapter)
        )
    return _StorySelection(source_bundle, chapters, cache)


def _validated_plan(
    path: Path,
    story_index: Path,
    source_sha256: str,
    selected: tuple[str, ...],
    *,
    payload: bytes | None = None,
) -> StagedSequence:
    try:
        if payload is None:
            payload = read_regular_bytes(path)
        plan = load_live_sequence_snapshot(
            path, story_index, payload, read_regular_bytes(story_index)
        )
    except (OSError, LiveSequencePlanError) as error:
        raise PreparedSequenceError(
            f"Invalid live-sequence plan: {error}",
            reason=SequenceUnavailableReason.INVALID_PLAN,
        ) from error
    snapshot = SequenceSnapshot.from_plan(hashlib.sha256(payload).hexdigest(), plan)
    _check_plan(snapshot, source_sha256, selected)
    return StagedSequence(plan, snapshot, payload)


def _check_plan(
    plan: SequenceSnapshot, source_sha256: str, selected: tuple[str, ...]
) -> None:
    if plan.game_id != "reverse1999":
        raise PreparedSequenceError(
            "Live-sequence plan is not for Reverse: 1999.",
            reason=SequenceUnavailableReason.INVALID_PLAN,
        )
    if plan.source_sha256 != source_sha256:
        raise PreparedSequenceError(
            "Live-sequence plan belongs to different story source bytes.",
            reason=SequenceUnavailableReason.INCOMPATIBLE_SOURCE,
        )
    if plan.chapters != selected:
        raise PreparedSequenceError(
            "Live-sequence plan does not cover exactly the selected chapters.",
            reason=SequenceUnavailableReason.INCOMPLETE_COVERAGE,
        )


def _automatic_issue(
    plan: LiveSequencePlan,
) -> tuple[SequenceUnavailableReason, str] | None:
    for event in plan.events.values():
        if event.control == "manual":
            return (
                SequenceUnavailableReason.MANUAL_BOUNDARY,
                f"Live-sequence plan has a manual boundary at {event.event_id!r}.",
            )
        if event.control != "terminal" and len(event.successors) != 1:
            return (
                SequenceUnavailableReason.NONLINEAR,
                f"Live-sequence plan has no unique successor at {event.event_id!r}.",
            )
    return None


def _require_automatic(issue: tuple[SequenceUnavailableReason, str] | None) -> None:
    if issue is not None:
        reason, message = issue
        raise PreparedSequenceError(message, reason=reason)


def _run(
    arguments: Sequence[str],
    cancellation: Cancellation | None,
    popen_factory: PopenFactory,
) -> None:
    _raise_if_cancelled(cancellation)
    try:
        process = popen_factory(
            tuple(arguments), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
    except OSError as error:
        raise PreparedSequenceError(
            f"Unable to start live-sequence publisher: {error}",
            reason=SequenceUnavailableReason.PUBLISHER_UNAVAILABLE,
        ) from error
    with cleanup_on_exit(
        lambda: terminate_running_process(process),
        description="Live-sequence publisher process cleanup",
    ):
        while True:
            if (
                cancellation is not None
                and cancellation.is_set()
                and process.poll() is None
            ):
                raise PreparedSequenceCancelled("Sequence preparation cancelled")
            try:
                stdout, stderr = process.communicate(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                continue
    if process.returncode:
        detail = last_output_line(stderr) or last_output_line(stdout)
        suffix = f": {detail}" if detail else ""
        raise PreparedSequenceError(f"Live-sequence publisher failed{suffix}")


def _required_file(value: PathInput, label: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise PreparedSequenceError(
            f"{label} is not a regular file: {path}",
            reason=SequenceUnavailableReason.SOURCE_UNAVAILABLE,
        )
    return path


def _chapters(chapters: Sequence[object]) -> tuple[str, ...]:
    normalized = (str(chapter).strip() for chapter in chapters)
    selected = tuple(sorted({chapter for chapter in normalized if chapter}))
    if not selected:
        raise PreparedSequenceError("At least one story chapter is required.")
    return selected


def _checksum(path: Path, label: str) -> str:
    try:
        return sha256_file(path)
    except OSError as error:
        raise PreparedSequenceError(
            f"Unable to checksum {label.casefold()}: {error}",
            reason=SequenceUnavailableReason.SOURCE_UNAVAILABLE,
        ) from error


def _raise_if_cancelled(cancellation: Cancellation | None) -> None:
    if cancellation is not None and cancellation.is_set():
        raise PreparedSequenceCancelled("Sequence preparation cancelled")


__all__ = [
    "PreparedSequenceCancelled",
    "PreparedSequenceError",
    "SequencePreparation",
    "SequenceSnapshot",
    "StagedSequence",
    "prepare_sequence_for_prepared_story",
    "prepare_reverse1999_sequence",
    "reverse1999_live_sequence_command",
    "stage_context_sequence",
]
