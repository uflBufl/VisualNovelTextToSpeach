"""Transactional per-item working state and immutable SQLite review snapshots."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import stat
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import get_ident
from time import perf_counter, process_time
from uuid import uuid4

from vntts.audio.store import _sync_directory, _sync_regular_file
from vntts.content_revision import can_reuse_stat
from vntts.document_identity import canonical_document_sha256, sha256_file
from vntts.generation_profile import PROFILE_DIRECTORY, write_sample
from vntts.json_types import decode_json
from vntts.path_safety import read_regular_bytes

STATE_SCHEMA = "vntts.authoring-generation-state"
STATE_VERSION = 1

_APPLICATION_ID = 0x564E4753
_VERSION = 1
_SCHEMA = """
CREATE TABLE run (
 id INTEGER PRIMARY KEY CHECK(id=1),
 queue_sha256 TEXT NOT NULL,
 metadata TEXT NOT NULL,
 revision INTEGER NOT NULL CHECK(revision>=1),
 controls_kind TEXT NOT NULL CHECK(controls_kind IN ('absent','null','object'))
) STRICT;
CREATE TABLE items (
 queue_id TEXT PRIMARY KEY,
 line_id TEXT,
 text_sha256 TEXT,
 status TEXT NOT NULL CHECK(status IN ('generated','approved','failed','live_fallback','omitted')),
 review_status TEXT,
 voice_character TEXT,
 audio_path TEXT,
 audio_sha256 TEXT,
 attempts INTEGER NOT NULL CHECK(attempts>=0),
 payload TEXT NOT NULL
) STRICT;
CREATE INDEX items_line ON items(line_id, text_sha256);
CREATE INDEX items_status ON items(status);
CREATE TABLE controls (identity TEXT PRIMARY KEY, payload TEXT NOT NULL) STRICT;
"""
_SCHEMA_OBJECTS = {
    statement.split()[2]: statement.strip()
    for statement in _SCHEMA.split(";")
    if statement.strip()
}
_REVIEWS: dict[str, set[str | None]] = {
    "generated": {"pending_review", "rejected"},
    "approved": {"approved"},
    "failed": {None},
    "live_fallback": {"live_fallback"},
    "omitted": {"omitted"},
}
_ITEM_COLUMNS = "queue_id,line_id,text_sha256,status,review_status,voice_character,audio_path,audio_sha256,attempts,payload"


@dataclass
class _PhaseMeasurement:
    elapsed: float = 0.0
    cpu: float = 0.0
    count: int = 0
    failed: bool = False


@dataclass
class _RunMeasurements:
    phases: dict[str, _PhaseMeasurement] = field(default_factory=dict)
    profile_directory: str | None = field(
        default_factory=lambda: os.getenv(PROFILE_DIRECTORY)
    )
    selected_items: int = 0
    selected_batches: int = 0


_generation_measurements: ContextVar[_RunMeasurements | None] = ContextVar(
    "generation_measurements", default=None
)
_NO_TIMING = nullcontext()


def _sqlite_phase(name: str) -> AbstractContextManager[None]:
    run = _generation_measurements.get()
    if run is None or not run.profile_directory:
        return _NO_TIMING
    return measure_generation_phase(name)


@contextmanager
def measure_generation_phase(name: str) -> Iterator[None]:
    """Aggregate repeated work without publishing a log event for each item."""
    measurements = _generation_measurements.get()
    if measurements is None:
        yield
        return
    started, cpu_started = perf_counter(), process_time()
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        phase = measurements.phases.setdefault(name, _PhaseMeasurement())
        phase.elapsed += perf_counter() - started
        phase.cpu += process_time() - cpu_started
        phase.count += 1
        phase.failed |= failed


@contextmanager
def measure_generation_run(*, selected: int = 0) -> Iterator[None]:
    """Flush bounded inclusive phase totals once, including failed executions."""
    from vntts.support import performance_operation_id, record_background_operation

    current = _generation_measurements.get()
    measurements = current or _RunMeasurements()
    if selected:
        measurements.selected_items += selected
        measurements.selected_batches += 1
    if current is not None:
        yield
        return
    token = _generation_measurements.set(measurements)
    operation_id = uuid4().hex
    operation_token = performance_operation_id.set(operation_id)
    try:
        with measure_generation_phase("total"):
            yield
    finally:
        _generation_measurements.reset(token)
        performance_operation_id.reset(operation_token)
        if measurements.profile_directory and measurements.selected_batches:
            write_sample(
                Path(measurements.profile_directory),
                measurements.selected_batches,
                measurements.selected_items,
                {name: (p.count, p.elapsed) for name, p in measurements.phases.items()},
                failed=measurements.phases["total"].failed,
            )
        for name, phase in measurements.phases.items():
            if name.startswith("sqlite-"):
                continue
            record_background_operation(
                f"bulk-generation-{name}",
                phase.elapsed * 1000,
                "failed" if phase.failed else "complete",
                cpu_ms=phase.cpu * 1000,
                count=phase.count,
                operation_id=operation_id,
                parent_operation="bulk-generation-total" if name != "total" else None,
                timing_scope="inclusive",
            )


@dataclass(frozen=True)
class GenerationProgressItem:
    queue_id: str
    status: str | None
    line_id: str | None


@dataclass(eq=False)
class GenerationProgressCursor:
    """Commits not delivered to this observer yet, including out-of-band edits."""

    _pending: dict[str, GenerationProgressItem] = field(default_factory=dict)

    def acknowledge(self, items: tuple[GenerationProgressItem, ...]) -> None:
        for item in items:
            if self._pending.get(item.queue_id) == item:
                del self._pending[item.queue_id]


@dataclass(frozen=True)
class GenerationBatch:
    """Evidence needed by a run, plus progress for the complete queue."""

    state: dict[str, object]
    initial_progress: tuple[GenerationProgressItem, ...] | None = None
    unselected_failures: int = 0
    progress_cursor: GenerationProgressCursor | None = None
    reset_progress: bool = True


@dataclass(frozen=True)
class GenerationProgress:
    queue_sha256: str
    generated: int
    failed: int
    other_terminal: int
    active: object
    ready_lines: tuple[tuple[str, str], ...]
    pending_review: int = 0
    cancelled: int = 0
    live_fallbacks: int = 0
    recovery_queue_ids: frozenset[str] | None = None


@dataclass
class _BatchFailures:
    """Preflight checks both failed and cancelled rows before opening a renderer."""

    failed: set[str] = field(default_factory=set)
    cancelled: set[str] = field(default_factory=set)
    _recovery_ids: frozenset[str] | None = None

    def replace(self, key: str, status: str | None) -> None:
        needs_recovery = status in ("failed", "cancelled")
        if (
            self._recovery_ids is not None
            and (key in self._recovery_ids) != needs_recovery
        ):
            self._recovery_ids = None
        self.failed.discard(key)
        self.cancelled.discard(key)
        if status == "failed":
            self.failed.add(key)
        elif status == "cancelled":
            self.cancelled.add(key)

    @property
    def recovery_ids(self) -> frozenset[str]:
        if self._recovery_ids is None:
            self._recovery_ids = frozenset(chain(self.failed, self.cancelled))
        return self._recovery_ids


@dataclass
class _BatchProgress:
    """Keep terminal IDs from the verified headers and undelivered observer edits."""

    allowed: frozenset[str]
    cursor: GenerationProgressCursor | None = None
    terminal: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    pending_review: set[str] = field(default_factory=set)

    def add_terminal(self, key: str, status: str, review: object) -> None:
        self.terminal[status].add(key)
        if review == "pending_review":
            self.pending_review.add(key)

    def replace(
        self, key: str, status: str | None, item: dict[str, object] | None
    ) -> None:
        for keys in self.terminal.values():
            keys.discard(key)
        self.pending_review.discard(key)
        if item is not None and status not in (None, "failed", "cancelled"):
            self.add_terminal(key, status, item.get("review_status"))
        if self.cursor is not None:
            line = item.get("line_id") if item else None
            self.cursor._pending[key] = GenerationProgressItem(
                key,
                status,
                line if isinstance(line, str) and line else None,
            )


@dataclass
class _BatchSession:
    path: Path
    owner: int | None
    connection: sqlite3.Connection | None = None
    identity: os.stat_result | None = None
    data_version: int | None = None
    unmarked: bool = False
    preflight: _BatchFailures | None = None
    progress: _BatchProgress | None = None

    def begin_read(self, connection: sqlite3.Connection) -> None:
        # Compare on the same connection inside the transaction that supplies
        # the snapshot. Other writers change data_version. Our own writes do not.
        version = connection.execute("PRAGMA data_version").fetchone()[0]
        if self.data_version != version:
            self.data_version = version
            self.unmarked = False
            self.preflight = None
            self.progress = None

    def record_change(
        self, key: str, status: str | None, item: dict[str, object] | None
    ) -> None:
        # _handle discards the session cache if the write rolls back.
        if item is not None and _marked(item):
            self.unmarked = False
        if status == "failed" and item is not None:
            failure = item.get("failure")
            if isinstance(failure, dict) and failure.get("kind") == "cancelled":
                if failure.get("attempt_counted") is not False:
                    # Let the regular read path diagnose invalid saved evidence.
                    self.progress = None
                    self.preflight = None
                    return
                status = "cancelled"
        if self.preflight is not None:
            self.preflight.replace(key, status)
        if self.progress is not None:
            if key in self.progress.allowed:
                self.progress.replace(key, status, item)
            else:
                self.progress = None

    def matches(self, info: os.stat_result) -> bool:
        # Even two different SQLite images can have identical file headers.
        # Check for replacement outside SQLite before reusing its page cache.
        previous = self.identity
        return (
            previous is not None
            and os.path.samestat(previous, info)
            and previous.st_mode == info.st_mode
            and previous.st_size == info.st_size
            and previous.st_mtime_ns == info.st_mtime_ns
            and previous.st_ctime_ns == info.st_ctime_ns
        )

    def refresh_after_write(self) -> None:
        try:
            current = self.path.stat(follow_symlinks=False)
        except OSError:
            self.close()
            return
        if self.identity is None or not os.path.samestat(self.identity, current):
            self.close()
        else:
            self.identity = current

    def close(self) -> None:
        self.progress = None
        self.data_version = None
        self.unmarked = False
        self.preflight = None
        self.identity = None
        if self.connection is not None:
            _close(self.connection)
            self.connection = None


_batch_session: ContextVar[_BatchSession | None] = ContextVar(
    "generation_batch_session", default=None
)


@contextmanager
def generation_batch_session(path: Path) -> Iterator[None]:
    """Reuse a single SQLite handle between batches, never an open transaction."""
    session = _BatchSession(path.expanduser().resolve(), get_ident())
    token = _batch_session.set(session)
    try:
        yield
    finally:
        _batch_session.reset(token)
        session.owner = None
        session.close()


def state_path(output: Path) -> Path:
    """Return the only working-state authority."""
    return output / "generation-state.sqlite3"


def require_registered_output(output: Path) -> None:
    """Refuse unregistered saved work before a caller considers fresh synthesis."""
    database = state_path(output)
    if validate_database_path(database) is not None:
        return
    try:
        contents = tuple(output.iterdir())
    except FileNotFoundError:
        return
    bookkeeping = {
        ".generation-lease.json",
        ".generation-lease.guard",
        "stdout.log",
        "stderr.log",
    }
    for entry in contents:
        info = entry.stat(follow_symlinks=False)
        if entry.name in bookkeeping and stat.S_ISREG(info.st_mode):
            continue
        if entry.name == "interrupted" and stat.S_ISDIR(info.st_mode):
            if all(
                re.fullmatch(
                    r"generation-lease-json-[0-9a-f]{12}(?:-[0-9]+)?\.json",
                    archived.name,
                )
                and stat.S_ISREG(archived.stat(follow_symlinks=False).st_mode)
                for archived in entry.iterdir()
            ):
                continue
        raise ValueError(
            "Generation SQLite state is missing for existing output; clear saved preparation data"
        )


def _path(path: Path) -> Path:
    path = path.expanduser()
    if path.parent.is_symlink():
        raise ValueError(
            f"Generation database directory is a symbolic link: {path.parent}"
        )
    return path.parent.resolve() / path.name


def validate_database_path(path: Path) -> os.stat_result | None:
    """Admit the database and SQLite sidecars without reading item evidence."""
    identity = None
    if path.parent.is_symlink():
        raise ValueError(
            f"Generation database directory is a symbolic link: {path.parent}"
        )
    for candidate in (
        path,
        *(
            path.with_name(path.name + suffix)
            for suffix in ("-journal", "-wal", "-shm")
        ),
    ):
        try:
            info = candidate.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Generation database must be a regular file: {candidate}")
        if candidate is path:
            identity = info
    return identity


def _verify(connection: sqlite3.Connection, *, snapshot: bool = False) -> None:
    if connection.execute("PRAGMA application_id").fetchone() != (
        _APPLICATION_ID,
    ) or connection.execute("PRAGMA user_version").fetchone() != (_VERSION,):
        raise ValueError("Unsupported generation database schema")
    actual = dict(
        connection.execute(
            "SELECT name, sql FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%'"
        )
    )
    if actual != _SCHEMA_OBJECTS:
        raise ValueError("Invalid generation database schema objects")
    if connection.execute("SELECT count(*) FROM run").fetchone() != (1,):
        raise ValueError("Generation database has no committed state")
    # Review identities capture the database file, so committed state must not live in a WAL.
    journal = connection.execute("PRAGMA journal_mode").fetchone()[0]
    if journal not in ({"memory", "delete"} if snapshot else {"delete"}):
        raise ValueError("Unsupported generation database journal mode")


def _connect(path: Path, *, write: bool) -> sqlite3.Connection:
    uri = path.as_uri() + ("?mode=rw" if write else "?mode=ro")
    with _sqlite_phase("sqlite-open-write" if write else "sqlite-open-read"):
        return sqlite3.connect(uri, uri=True, timeout=30, isolation_level=None)


def _close(connection: sqlite3.Connection) -> None:
    with _sqlite_phase("sqlite-close"):
        connection.close()


@contextmanager
def _handle(path: Path, *, write: bool, batch: bool) -> Iterator[sqlite3.Connection]:
    with _sqlite_phase("sqlite-check-path"):
        identity = validate_database_path(path)
    session = _batch_session.get() if batch else None
    if (
        session is None
        or session.path != path
        or session.owner != get_ident()
        or (session.connection is not None and session.connection.in_transaction)
        or identity is None
        # A restore outside SQLite may preserve the size, mtime and entire
        # SQLite header. Do not retain its page cache on unreliable filesystems.
        or not can_reuse_stat(identity)
    ):
        connection = _connect(path, write=write)
        try:
            yield connection
        finally:
            _close(connection)
        return
    if session.connection is not None and not session.matches(identity):
        session.close()
    try:
        if session.connection is None:
            session.connection = _connect(path, write=True)
            if not os.path.samestat(identity, path.stat(follow_symlinks=False)):
                raise ValueError("Generation database changed while opening")
            session.identity = identity
        yield session.connection
        if write:
            session.refresh_after_write()
    except BaseException:
        session.close()
        raise


@contextmanager
def _connection(
    path: Path, *, write: bool = False, batch: bool = False
) -> Iterator[sqlite3.Connection]:
    with measure_generation_phase("database-write" if write else "database-read"):
        path = _path(path)
        try:
            with _handle(path, write=write, batch=batch) as connection:
                with _sqlite_phase("sqlite-begin"):
                    connection.execute("PRAGMA trusted_schema=OFF")
                    if write:
                        if batch:
                            connection.execute("PRAGMA query_only=OFF")
                        connection.execute("PRAGMA synchronous=FULL")
                    else:
                        connection.execute("PRAGMA query_only=ON")
                    connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                try:
                    with _sqlite_phase("sqlite-verify"):
                        _verify(connection)
                    if batch and not write:
                        session = _session_for(connection)
                        if session is not None:
                            session.begin_read(connection)
                    yield connection
                    with _sqlite_phase("sqlite-commit"):
                        connection.commit()
                except BaseException:
                    connection.rollback()
                    raise
        except sqlite3.Error as error:
            raise ValueError(
                f"Unable to access generation database: {error}"
            ) from error


def _object(payload: object) -> dict[str, object]:
    if not isinstance(payload, str):
        raise ValueError("Generation database record is malformed")
    value = decode_json(payload)
    if not isinstance(value, dict):
        raise ValueError("Generation database record must be an object")
    return value


def _item_index(item: dict[str, object]) -> tuple[object, ...]:
    return (
        item.get("line_id"),
        item.get("text_sha256"),
        item.get("status"),
        item.get("review_status"),
        item.get("voice_character"),
        item.get("path"),
        item.get("file_sha256"),
        item.get("attempts", 0),
    )


def _validate_item_headers(
    connection: sqlite3.Connection,
    allowed_queue_ids: frozenset[str] | None,
    *,
    cancelled_ids: set[str] | None = None,
    completed_ids: set[str] | None = None,
    batch: _BatchProgress | None = None,
) -> tuple[GenerationProgressItem, ...] | None:
    progress = []
    line = "line_id" if cancelled_ids is not None else "NULL"
    for key, status, review, line_id in connection.execute(
        f"SELECT queue_id,status,review_status,{line} FROM items"
    ):
        if (
            (allowed_queue_ids is not None and key not in allowed_queue_ids)
            or status not in _REVIEWS
            or review not in _REVIEWS[status]
        ):
            raise ValueError(
                "Generation database contains unknown queue IDs or invalid item status"
            )
        if status != "failed":
            if completed_ids is not None:
                completed_ids.add(key)
            if batch is not None:
                batch.add_terminal(key, status, review)
        if cancelled_ids is not None:
            progress.append(
                GenerationProgressItem(
                    key,
                    "cancelled" if key in cancelled_ids else status,
                    line_id or None,
                )
            )
    return tuple(progress) if cancelled_ids is not None else None


class _SelectedItems(dict[str, object]):
    """Missing IDs are outside the read scope, never implicit deletions."""


def _session_for(connection: sqlite3.Connection) -> _BatchSession | None:
    session = _batch_session.get()
    return session if session is not None and session.connection is connection else None


def _marked(item: dict[str, object]) -> bool:
    return "config_rebase" in item or "terminal_conflict_resolution" in item


def _decode_item(row: tuple[object, ...]) -> dict[str, object]:
    item = _object(row[-1])
    if _item_index(item) != row[1:-1]:
        raise ValueError("Generation database item index differs from its evidence")
    return item


def _read_items(
    connection: sqlite3.Connection,
    selected_line_ids: frozenset[str] | None,
    selected_queue_ids: frozenset[str] | None,
    failures_only: bool,
) -> dict[str, object]:
    items: dict[str, object]
    queries: list[tuple[str, tuple[str, ...]]]
    if failures_only:
        items = _SelectedItems()
        queries = [
            (
                f"SELECT {_ITEM_COLUMNS} FROM items WHERE status IN ('failed','live_fallback')",
                (),
            )
        ]
    elif selected_line_ids is None and selected_queue_ids is None:
        items = {}
        queries = [(f"SELECT {_ITEM_COLUMNS} FROM items", ())]
    else:
        items = _SelectedItems()
        if selected_queue_ids is not None:
            column = "queue_id"
            queries = []
            selected = sorted(selected_queue_ids)
        else:
            # Only line-based selections need to retain attempts without line identity.
            assert selected_line_ids is not None
            column = "line_id"
            queries = [(f"SELECT {_ITEM_COLUMNS} FROM items WHERE line_id IS NULL", ())]
            selected = sorted(selected_line_ids)
        for start in range(0, len(selected), 900):
            chunk = tuple(selected[start : start + 900])
            queries.append(
                (
                    f"SELECT {_ITEM_COLUMNS} FROM items WHERE {column} IN ({','.join('?' for _ in chunk)})",
                    chunk,
                )
            )
    # A full read can be followed by recovery outside the ordinary batch stream.
    session = None if isinstance(items, _SelectedItems) else _session_for(connection)
    if session is not None:
        session.progress = None
    for query, parameters in queries:
        for row in connection.execute(query, parameters):
            item = _decode_item(row)
            items[row[0]] = item
            if session is not None and _marked(item):
                session.unmarked = False
                session = None
    if session is not None:
        session.unmarked = True
    return items


def _read_metadata(connection: sqlite3.Connection) -> dict[str, object]:
    row = connection.execute(
        "SELECT queue_sha256, metadata, controls_kind FROM run WHERE id=1"
    ).fetchone()
    if row is None:
        raise ValueError("Generation database has no committed state")
    return _decode_metadata(
        row, connection.execute("SELECT identity, payload FROM controls")
    )


def _decode_metadata(
    row: tuple[object, ...], control_rows: Iterable[tuple[str, str]]
) -> dict[str, object]:
    state = _object(row[1])
    if (
        state.get("queue_sha256") != row[0]
        or "items" in state
        or "synthesis_controls" in state
    ):
        raise ValueError("Generation database metadata differs from its indexes")
    controls = {key: decode_json(payload) for key, payload in control_rows}
    if row[2] == "object":
        state["synthesis_controls"] = controls
    elif controls:
        raise ValueError("Generation database controls differ from their metadata")
    elif row[2] == "null":
        state["synthesis_controls"] = None
    return state


def _read(
    connection: sqlite3.Connection,
    *,
    selected_line_ids: frozenset[str] | None = None,
    selected_queue_ids: frozenset[str] | None = None,
    failures_only: bool = False,
    allowed_queue_ids: frozenset[str] | None = None,
) -> dict[str, object]:
    state = _read_metadata(connection)
    _validate_item_headers(connection, allowed_queue_ids)
    if "reviewed_waveform_publication" in state:
        # A publication ledger binds recordings across the whole state.
        selected_line_ids = selected_queue_ids = None
        failures_only = False
    state["items"] = _read_items(
        connection, selected_line_ids, selected_queue_ids, failures_only
    )
    return state


def read_state(
    path: Path,
    *,
    selected_line_ids: frozenset[str] | None = None,
    selected_queue_ids: frozenset[str] | None = None,
    failures_only: bool = False,
    allowed_queue_ids: frozenset[str] | None = None,
) -> dict[str, object]:
    """Filtered reads are for inspection or item-level updates, never full writes."""
    selections = (
        selected_line_ids is not None,
        selected_queue_ids is not None,
        failures_only,
    )
    if sum(selections) > 1:
        raise ValueError("Choose only one generation state selection")
    with _connection(path, batch=True) as connection:
        return _read(
            connection,
            selected_line_ids=selected_line_ids,
            selected_queue_ids=selected_queue_ids,
            failures_only=failures_only,
            allowed_queue_ids=allowed_queue_ids,
        )


def _has_publication_markers(connection: sqlite3.Connection) -> bool:
    return (
        connection.execute(
            "SELECT 1 FROM items WHERE json_type(payload,'$.config_rebase') IS NOT NULL "
            "OR json_type(payload,'$.terminal_conflict_resolution') IS NOT NULL LIMIT 1"
        ).fetchone()
        is not None
    )


def read_generation_batch(
    path: Path,
    *,
    selected_queue_ids: frozenset[str],
    allowed_queue_ids: frozenset[str],
    include_progress: bool,
    progress_cursor: GenerationProgressCursor | None = None,
) -> GenerationBatch:
    """Keep resume evidence and the initial progress event in one read transaction."""
    with _connection(path, batch=True) as connection:
        state = _read_metadata(connection)
        session = _session_for(connection)
        # Recovery can modify a different item. Both authoring extensions bind
        # the complete state, even when only an unselected item carries one.
        if (
            state.get("active") is not None
            or "reviewed_waveform_publication" in state
            or (
                (session is None or not session.unmarked)
                and _has_publication_markers(connection)
            )
        ):
            _validate_item_headers(connection, allowed_queue_ids)
            state["items"] = _read_items(connection, None, None, False)
            return GenerationBatch(state)

        if session is not None:
            session.unmarked = True
        cached = session.progress if session is not None else None
        reset = (
            cached is None
            or cached.allowed != allowed_queue_ids
            or (
                include_progress
                and (progress_cursor is None or cached.cursor is not progress_cursor)
            )
        )
        failures = _batch_failures(connection, session)
        if reset:
            cached = _BatchProgress(allowed_queue_ids)
            progress = _validate_item_headers(
                connection,
                allowed_queue_ids,
                cancelled_ids=failures.cancelled if include_progress else None,
                batch=cached if session is not None else None,
            )
            if session is not None:
                session.progress = cached
        else:
            assert cached is not None
            progress = (
                tuple(progress_cursor._pending.values())
                if include_progress and progress_cursor is not None
                else None
            )

        # Rotate before handing the result to the consumer. Aborted delivery
        # leaves its old cursor behind and therefore forces a fresh reset.
        cached.cursor = (
            GenerationProgressCursor()
            if session is not None and include_progress
            else None
        )
        unselected_failures = len(failures.failed) - len(
            failures.failed & selected_queue_ids
        )
        state["items"] = _read_items(connection, None, selected_queue_ids, False)
        return GenerationBatch(
            state, progress, unselected_failures, cached.cursor, reset
        )


def read_audio_paths(path: Path) -> tuple[str, ...]:
    """Read all successful paths without decoding unselected item evidence."""
    with _connection(path) as connection:
        paths = tuple(
            row[0]
            for row in connection.execute(
                "SELECT audio_path FROM items WHERE status IN ('generated','approved')"
            )
        )
        if not all(isinstance(value, str) for value in paths):
            raise ValueError("Generation database successful audio path is malformed")
        return paths


def recorded_line_ids(path: Path) -> set[str]:
    """Project saved takes for an interrupted job without reopening recordings."""
    with _connection(path) as connection:
        return {
            row[0]
            for row in connection.execute(
                "SELECT line_id FROM items WHERE status IN ('generated','approved') AND line_id IS NOT NULL"
            )
        }


def recorded_queue_ids(path: Path) -> set[str]:
    """Find recorded revisions, excluding other text versions of the same line."""
    with _connection(path) as connection:
        return {
            row[0]
            for row in connection.execute(
                "SELECT queue_id FROM items WHERE status IN ('generated','approved') AND line_id IS NOT NULL"
            )
        }


def _progress_header(connection: sqlite3.Connection) -> tuple[str, object]:
    row = connection.execute(
        "SELECT queue_sha256, json_extract(metadata, '$.queue_sha256'), "
        "json_extract(metadata, '$.active'), json_type(metadata, '$.items'), "
        "json_type(metadata, '$.synthesis_controls'), json_extract(metadata, '$.schema'), "
        "json_type(metadata, '$.schema_version'), json_extract(metadata, '$.schema_version') "
        "FROM run WHERE id=1"
    ).fetchone()
    if row is None or row[0] != row[1] or row[3] is not None or row[4] is not None:
        raise ValueError("Generation database queue identity changed")
    if row[5:] != (STATE_SCHEMA, "integer", STATE_VERSION):
        raise ValueError("Unsupported generation working-state schema")
    return row[0], None if row[2] is None else _object(row[2])


def _check_progress_status(status: str, review: str | None) -> None:
    if status not in _REVIEWS or review not in _REVIEWS[status]:
        raise ValueError("Generation database item status is malformed")


def read_progress_queue_sha256(path: Path) -> str:
    """Check saved progress before starting a renderer, without building a UI snapshot."""
    with _connection(path, batch=True) as connection:
        queue_sha256, _active = _progress_header(connection)
        session = _session_for(connection)
        if session is not None and session.preflight is not None:
            return queue_sha256
        for status, review in connection.execute(
            "SELECT DISTINCT status, review_status FROM items"
        ):
            _check_progress_status(status, review)
        if session is None:
            _progress_failures(connection)
        else:
            _batch_failures(connection, session)
        return queue_sha256


def read_completed_queue_ids(
    path: Path, *, queue_sha256: str, allowed_queue_ids: frozenset[str]
) -> set[str]:
    """Check renderer preflight and project finished work for disk planning."""
    with _connection(path) as connection:
        if _progress_header(connection)[0] != queue_sha256:
            raise ValueError("Generation state belongs to another queue")
        completed: set[str] = set()
        _validate_item_headers(connection, allowed_queue_ids, completed_ids=completed)
        _progress_failures(connection)
        return completed


def read_progress(path: Path, *, for_recovery: bool = False) -> GenerationProgress:
    """Read counts and either recovery IDs or UI line identities in one transaction."""
    with _connection(path, batch=True) as connection:
        queue_sha256, active = _progress_header(connection)
        session = _session_for(connection)
        cached = session.progress if session is not None else None
        if cached is None:
            counts, pending_review = _progress_counts(connection)
        else:
            counts = {status: len(keys) for status, keys in cached.terminal.items()}
            pending_review = len(cached.pending_review)
        if session is None:
            # One-off UI and subprocess reads need no retained per-ID index.
            ids: set[str] | None = set() if for_recovery else None
            cancelled = _progress_failures(connection, ids)
            failed = counts.get("failed", 0) - cancelled
            recovery_ids = frozenset(ids) if ids is not None else None
        else:
            failures = _batch_failures(connection, session)
            cancelled = len(failures.cancelled)
            failed = len(failures.failed)
            recovery_ids = failures.recovery_ids if for_recovery else None
        return GenerationProgress(
            queue_sha256=queue_sha256,
            generated=counts.get("generated", 0) + counts.get("approved", 0),
            failed=failed,
            other_terminal=counts.get("live_fallback", 0) + counts.get("omitted", 0),
            active=active,
            ready_lines=() if for_recovery else _ready_lines(connection),
            pending_review=pending_review,
            cancelled=cancelled,
            live_fallbacks=counts.get("live_fallback", 0),
            recovery_queue_ids=recovery_ids,
        )


def _ready_lines(connection: sqlite3.Connection) -> tuple[tuple[str, str], ...]:
    return tuple(
        (line_id, text_sha256)
        for line_id, text_sha256 in connection.execute(
            "SELECT line_id, text_sha256 FROM items WHERE status IN ('generated','approved','omitted') "
            "AND line_id IS NOT NULL AND text_sha256 IS NOT NULL ORDER BY line_id, text_sha256"
        )
    )


def _progress_counts(connection: sqlite3.Connection) -> tuple[dict[str, int], int]:
    counts: dict[str, int] = {}
    pending_review = 0
    for status, review, count in connection.execute(
        "SELECT status, review_status, count(*) FROM items GROUP BY status, review_status"
    ):
        _check_progress_status(status, review)
        counts[status] = counts.get(status, 0) + count
        pending_review += count if review == "pending_review" else 0
    return counts, pending_review


def _progress_failures(
    connection: sqlite3.Connection, queue_ids: set[str] | None = None
) -> int:
    cancelled = 0
    for queue_id, is_cancelled in _failed_queue_items(connection):
        cancelled += is_cancelled
        if queue_ids is not None:
            queue_ids.add(queue_id)
    return cancelled


def _batch_failures(
    connection: sqlite3.Connection, session: _BatchSession | None
) -> _BatchFailures:
    if session is not None and session.preflight is not None:
        return session.preflight
    failures = _BatchFailures()
    for key, cancelled in _failed_queue_items(connection):
        (failures.cancelled if cancelled else failures.failed).add(key)
    if session is not None:
        # The enclosing transaction also checks status/review pairs. Any error
        # closes the handle and discards both the preflight and the totals.
        session.preflight = failures
    return failures


def _failed_queue_items(connection: sqlite3.Connection) -> Iterator[tuple[str, bool]]:
    for queue_id, kind, status, review, failure, marker in connection.execute(
        "SELECT queue_id, json_type(payload), json_extract(payload, '$.status'), "
        "json_extract(payload, '$.review_status'), json_extract(payload, '$.failure.kind'), "
        "json_type(payload, '$.failure.attempt_counted') "
        "FROM items WHERE status='failed'"
    ):
        if kind != "object" or status != "failed" or review is not None:
            raise ValueError(
                "Generation database failure differs from its progress index"
            )
        if failure == "cancelled" and marker != "false":
            raise ValueError(
                "Invalid cancellation attempt count; clear saved preparation data"
            )
        yield queue_id, failure == "cancelled"


@contextmanager
def _snapshot_connection(payload: bytes) -> Iterator[sqlite3.Connection]:
    if len(payload) < 100 or not payload.startswith(b"SQLite format 3\x00"):
        raise ValueError("Invalid generation database snapshot header")
    try:
        with (
            measure_generation_phase("database-snapshot-read"),
            closing(sqlite3.connect(":memory:")) as connection,
        ):
            connection.deserialize(payload)
            connection.execute("PRAGMA trusted_schema=OFF")
            connection.execute("PRAGMA query_only=ON")
            _verify(connection, snapshot=True)
            yield connection
    except sqlite3.Error as error:
        raise ValueError(
            f"Unable to read generation database snapshot: {error}"
        ) from error


def read_snapshot(
    payload: bytes,
    *,
    selected_queue_ids: frozenset[str] | None = None,
    allowed_queue_ids: frozenset[str] | None = None,
) -> dict[str, object]:
    """Decode an immutable byte snapshot used by review authority checks."""
    with _snapshot_connection(payload) as connection:
        return _read(
            connection,
            selected_queue_ids=selected_queue_ids,
            allowed_queue_ids=allowed_queue_ids,
        )


def snapshot_file(path: Path) -> bytes:
    """Hold a shared SQLite lock while capturing exact committed file bytes."""
    path = _path(path)
    with _connection(path):
        return read_regular_bytes(path)


def snapshot_sha256(path: Path) -> str:
    """Stream committed file bytes under the same read lock as snapshot_file."""
    path = _path(path)
    try:
        with _connection(path):
            return sha256_file(path)
    except ValueError:
        # SQLite reports a missing file as CANTOPEN. Keep the checksum I/O error.
        path.stat()
        raise


def _encode(value: object) -> str:
    try:
        return json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
    except (TypeError, OverflowError, RecursionError) as error:
        raise ValueError(f"Generation database value is not JSON: {error}") from error


def _encode_metadata(state: dict[str, object]) -> str:
    return _encode(
        {
            key: value
            for key, value in state.items()
            if key not in {"items", "synthesis_controls"}
        }
    )


def _write(
    connection: sqlite3.Connection,
    state: dict[str, object],
    changed_items: tuple[str, ...] | None,
    *,
    controls_unchanged: bool = False,
) -> None:
    items = state.get("items")
    controls = state.get("synthesis_controls")
    controls_kind = (
        "object"
        if isinstance(controls, dict)
        else ("null" if "synthesis_controls" in state else "absent")
    )
    queue = state.get("queue_sha256")
    if (
        not isinstance(items, dict)
        or (controls is not None and not isinstance(controls, dict))
        or not isinstance(queue, str)
    ):
        raise ValueError(
            "Generation database requires items, controls and queue identity"
        )
    controls = {} if controls is None else controls
    encoded = _encode_metadata(state)
    existing = connection.execute(
        "SELECT queue_sha256,controls_kind FROM run WHERE id=1"
    ).fetchone()
    if existing is not None and existing[0] != queue:
        raise ValueError("Generation database belongs to another queue")
    if controls_unchanged and (existing is None or existing[1] != controls_kind):
        raise ValueError("Generation database controls kind changed")
    connection.execute(
        "INSERT INTO run VALUES(1,?,?,1,?) ON CONFLICT(id) DO UPDATE SET metadata=excluded.metadata,revision=run.revision+1,controls_kind=excluded.controls_kind",
        (queue, encoded, controls_kind),
    )
    _write_items(connection, items, changed_items)
    if not controls_unchanged:
        _write_controls(connection, controls)


def _write_items(
    connection: sqlite3.Connection,
    items: dict[str, object],
    changed_items: tuple[str, ...] | None,
) -> None:
    session = _session_for(connection)
    if session is not None and changed_items is None:
        session.progress = None
        session.preflight = None
    selected = tuple(items) if changed_items is None else changed_items
    for key in selected:
        if not isinstance(key, str):
            raise ValueError("Generation database item key is malformed")
        if key not in items:
            deleted = connection.execute("DELETE FROM items WHERE queue_id=?", (key,))
            if session is not None and deleted.rowcount:
                session.record_change(key, None, None)
            continue
        item = items[key]
        if (
            not isinstance(item, dict)
            or type(item.get("attempts", 0)) is not int
            or item.get("attempts", 0) < 0
        ):
            raise ValueError("Generation database item is malformed")
        index = _item_index(item)
        if (
            not isinstance(index[2], str)
            or index[2] not in _REVIEWS
            or (index[3] is not None and not isinstance(index[3], str))
            or index[3] not in _REVIEWS[index[2]]
        ):
            raise ValueError("Generation database item status is malformed")
        values = (key, *index, _encode(item))
        written = connection.execute(
            "INSERT INTO items VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(queue_id) DO UPDATE SET line_id=excluded.line_id,text_sha256=excluded.text_sha256,status=excluded.status,review_status=excluded.review_status,voice_character=excluded.voice_character,audio_path=excluded.audio_path,audio_sha256=excluded.audio_sha256,attempts=excluded.attempts,payload=excluded.payload WHERE items.payload<>excluded.payload",
            values,
        )
        if session is not None and written.rowcount:
            session.record_change(key, index[2], item)
    if changed_items is None:
        for (key,) in connection.execute("SELECT queue_id FROM items").fetchall():
            if key not in items:
                connection.execute("DELETE FROM items WHERE queue_id=?", (key,))


def _write_controls(
    connection: sqlite3.Connection, controls: dict[str, object]
) -> None:
    for key, value in controls.items():
        if not isinstance(key, str):
            raise ValueError("Generation database control identity is malformed")
        connection.execute(
            "INSERT INTO controls VALUES(?,?) ON CONFLICT(identity) DO UPDATE SET payload=excluded.payload WHERE controls.payload<>excluded.payload",
            (key, _encode(value)),
        )
    for (key,) in connection.execute("SELECT identity FROM controls").fetchall():
        if key not in controls:
            connection.execute("DELETE FROM controls WHERE identity=?", (key,))


@measure_generation_phase("database-initialize")
def _initialize(path: Path, state: dict[str, object]) -> bool:
    """Publish only a committed complete state, never an empty schema."""
    validate_database_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, suffix=".sqlite3", delete=False
        ) as stream:
            temporary = Path(stream.name)
        try:
            with closing(
                sqlite3.connect(temporary, isolation_level=None)
            ) as connection:
                connection.execute("PRAGMA trusted_schema=OFF")
                connection.execute("PRAGMA synchronous=FULL")
                connection.execute("BEGIN IMMEDIATE")
                try:
                    for statement in _SCHEMA_OBJECTS.values():
                        connection.execute(statement)
                    connection.execute(f"PRAGMA application_id={_APPLICATION_ID}")
                    connection.execute(f"PRAGMA user_version={_VERSION}")
                    _write(connection, state, None)
                    connection.commit()
                except BaseException:
                    connection.rollback()
                    raise
                _verify(connection)
                _read(connection)
        except sqlite3.Error as error:
            raise ValueError(
                f"Unable to initialize generation database: {error}"
            ) from error
        _sync_regular_file(temporary)
        validate_database_path(path)
        try:
            os.link(temporary, path)
        except FileExistsError:
            return False
        _sync_directory(path.parent)
        return True
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_state(
    path: Path,
    state: dict[str, object],
    *,
    changed_items: tuple[str, ...] | None = None,
    controls_unchanged: bool = False,
) -> None:
    """Save state; skip controls only when the caller guarantees they are unchanged."""
    if isinstance(state.get("items"), _SelectedItems):
        if changed_items is None:
            raise ValueError("Selected generation state requires item-level writes")
    elif not path.expanduser().exists(follow_symlinks=False) and _initialize(
        _path(path), state
    ):
        return
    with _connection(path, write=True, batch=True) as connection:
        _write(connection, state, changed_items, controls_unchanged=controls_unchanged)


def _review_digest(connection: sqlite3.Connection, path: Path) -> str:
    # A second descriptor for this file could release SQLite's POSIX locks on
    # close. _verify rejects WAL, so serialized pages represent the whole file.
    payload = connection.serialize()
    if len(payload) != path.stat().st_size:
        raise ValueError("Review authority changed during the transaction")
    return hashlib.sha256(payload).hexdigest()


def _review_rows(
    connection: sqlite3.Connection,
    path: Path,
    queue_ids: frozenset[str],
    state_sha256: str,
    queue_sha256: str,
) -> dict[str, object]:
    if _review_digest(connection, path) != state_sha256:
        raise ValueError(
            "Review authority changed after the item was displayed; refresh before deciding"
        )
    if _progress_header(connection)[0] != queue_sha256:
        raise ValueError("Generation state items or queue identity changed")
    return _read_items(connection, None, queue_ids, False)


def _finish_review(
    connection: sqlite3.Connection,
    path: Path,
    identity: os.stat_result,
    changes: dict[str, object],
) -> None:
    if not os.path.samestat(identity, path.stat(follow_symlinks=False)):
        raise ValueError("Review authority changed during the transaction")
    if changes:
        _write_items(connection, changes, tuple(changes))
        connection.execute("UPDATE run SET revision=revision+1 WHERE id=1")


def read_review_rows(
    path: Path,
    queue_ids: frozenset[str],
    *,
    state_sha256: str,
    queue_sha256: str,
) -> dict[str, object]:
    """Admit a saved plan against its exact database, reading only its targets."""
    with _connection(path) as connection:
        return _review_rows(connection, path, queue_ids, state_sha256, queue_sha256)


def review_item(
    path: Path,
    queue_id: str,
    *,
    state_sha256: str,
    queue_sha256: str,
    update: Callable[[dict[str, object]], dict[str, object]] | None = None,
) -> dict[str, object]:
    """Read or update one previously displayed row in a digest-bound transaction.

    A decision takes the write lock before checking the snapshot. The caller
    verifies the recording and lease before returning the replacement row.
    """
    identity = path.stat(follow_symlinks=False)
    with _connection(path, write=update is not None) as connection:
        items = _review_rows(
            connection, path, frozenset((queue_id,)), state_sha256, queue_sha256
        )
        item = items.get(queue_id)
        if not isinstance(item, dict):
            raise ValueError(f"Generated queue item does not exist: {queue_id}")
        if update is not None:
            item = update(item)
        _finish_review(
            connection, path, identity, {queue_id: item} if update is not None else {}
        )
        return item


@dataclass
class ExpectedItemWrite:
    """Expected raw SQLite records for the independent post-commit check."""

    run: tuple[object, ...]
    controls: dict[str, str]
    rows: dict[str, tuple[object, ...]]

    @classmethod
    def _capture(
        cls, connection: sqlite3.Connection, *, writing: bool
    ) -> ExpectedItemWrite:
        # Keep payloads opaque. A selected-row readback alone would miss a
        # concurrent edit to another recording or its synthesis controls.
        run = connection.execute(
            "SELECT queue_sha256, metadata, controls_kind, revision + ? FROM run WHERE id=1",
            (int(writing),),
        ).fetchone()
        if run is None:
            raise ValueError("Generation database has no committed state")
        controls = dict(connection.execute("SELECT identity, payload FROM controls"))
        rows = {
            row[0]: row
            for row in connection.execute(f"SELECT {_ITEM_COLUMNS} FROM items")
        }
        return cls(run, controls, rows)

    def _with_changes(self, changes: dict[str, dict[str, object]]) -> ExpectedItemWrite:
        updates = {
            key: (key, *_item_index(item), _encode(item))
            for key, item in changes.items()
        }
        return ExpectedItemWrite(self.run, self.controls, self.rows | updates)

    def read_related_snapshot(
        self, payload: bytes, seed_items: dict[str, dict[str, object]]
    ) -> dict[str, object]:
        """Borrow unchanged rows from the private seed for a read-only transfer."""
        with _snapshot_connection(payload) as connection:
            state = _read_metadata(connection)
            items = {}
            for row in connection.execute(f"SELECT {_ITEM_COLUMNS} FROM items"):
                key = row[0]
                # Compare both the indexes and the original JSON. Decoded values
                # alone cannot distinguish e.g. a boolean from an integer.
                if self.rows.get(key) == row:
                    items[key] = seed_items[key]
                else:
                    _check_progress_status(row[3], row[4])
                    items[key] = _decode_item(row)
            state["items"] = items
            return state

    def verify_staged(
        self, path: Path, changes: dict[str, dict[str, object]]
    ) -> dict[str, dict[str, object]]:
        """Check every committed record, decoding only the replacements."""
        with _connection(path) as connection:
            actual = self._capture(connection, writing=False)
        if actual != self._with_changes(changes):
            raise ValueError(
                "Staged generation state differs from the expected item update"
            )
        return {key: _decode_item(actual.rows[key]) for key in changes}

    def verify(self, path: Path) -> str:
        """Bind the receipt digest to the same committed state we compared."""
        with _connection(path) as connection:
            if self != self._capture(connection, writing=False):
                raise ValueError("Cohort state changed after review commit")
            return _review_digest(connection, path)


def read_state_for_item_update(
    path: Path,
) -> tuple[dict[str, object], ExpectedItemWrite]:
    """Decode the seed from the same raw rows used to verify a partial write."""
    with _connection(path) as connection:
        _validate_item_headers(connection, None)
        expected = ExpectedItemWrite._capture(connection, writing=True)
    state = _decode_metadata(expected.run, expected.controls.items())
    # write_state normalizes run metadata even when only items change.
    expected.run = (expected.run[0], _encode_metadata(state), *expected.run[2:])
    state["items"] = {key: _decode_item(row) for key, row in expected.rows.items()}
    return state, expected


def review_cohort(
    path: Path,
    queue_ids: frozenset[str],
    *,
    state_sha256: str,
    queue_sha256: str,
    update: Callable[[dict[str, object]], dict[str, dict[str, object]]],
) -> tuple[dict[str, dict[str, object]], ExpectedItemWrite]:
    """Decide only displayed rows while holding a single SQLite write lock."""
    identity = path.stat(follow_symlinks=False)
    with _connection(path, write=True) as connection:
        items = _review_rows(connection, path, queue_ids, state_sha256, queue_sha256)
        expected = ExpectedItemWrite._capture(connection, writing=True)
        changes = update(items)
        if not changes or not changes.keys() <= queue_ids:
            raise ValueError("Cohort changes must belong to the displayed selection")
        expected = expected._with_changes(changes)
        _finish_review(connection, path, identity, dict(changes))
        return changes, expected


def replace_items_if_current(
    path: Path,
    queue_sha256: str,
    changes: dict[str, tuple[str, dict[str, object]]],
    *,
    expected_controls: dict[str, object],
    new_controls: dict[str, object] | None = None,
) -> None:
    """Commit reviewed rows and their provenance only if every source is current."""
    with _connection(path, write=True) as connection:
        run = connection.execute(
            "SELECT queue_sha256,metadata FROM run WHERE id=1"
        ).fetchone()
        if (
            run is None
            or run[0] != queue_sha256
            or _object(run[1]).get("active") is not None
        ):
            raise ValueError("Preparation result changed; refresh before deciding")
        replacements: dict[str, object] = {}
        for queue_id, (expected_digest, replacement) in changes.items():
            item = connection.execute(
                "SELECT payload FROM items WHERE queue_id=?", (queue_id,)
            ).fetchone()
            # Use the review digest: Python treats true, 1 and 1.0 as equal.
            if (
                item is None
                or canonical_document_sha256(_object(item[0])) != expected_digest
            ):
                raise ValueError("Preparation result changed; refresh before deciding")
            replacements[queue_id] = replacement
        for key, controls in (expected_controls | (new_controls or {})).items():
            current = connection.execute(
                "SELECT payload FROM controls WHERE identity=?", (key,)
            ).fetchone()
            if current is None and key not in expected_controls:
                connection.execute(
                    "INSERT INTO controls VALUES(?, ?)", (key, _encode(controls))
                )
            elif (
                current is None
                or expected_controls.get(key, controls) != controls
                or decode_json(current[0]) != controls
            ):
                raise ValueError("Recording voice controls changed")
        _write_items(connection, replacements, tuple(replacements))
        connection.execute("UPDATE run SET revision=revision+1 WHERE id=1")


def active_attempt(path: Path) -> object:
    with _connection(path) as connection:
        row = connection.execute(
            "SELECT queue_sha256,metadata FROM run WHERE id=1"
        ).fetchone()
        if row is None:
            raise ValueError("Generation database has no committed state")
        state = _object(row[1])
        if state.get("queue_sha256") != row[0]:
            raise ValueError("Generation database queue identity changed")
        if (
            state.get("schema"),
            type(state.get("schema_version")),
            state.get("schema_version"),
        ) != (STATE_SCHEMA, int, STATE_VERSION):
            raise ValueError("Unsupported generation working-state schema")
        return state.get("active")
