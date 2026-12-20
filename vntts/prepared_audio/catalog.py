"""Indexed local preparation jobs and ordered story selections."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

from vntts.advisory_lock import exclusive_advisory_lock
from vntts.audio.store import (
    SharedAudioStore,
    _sync_directory,
    _sync_regular_file,
)

_APPLICATION_ID = 0x564E5043
_VERSION = 5
_JOB_FIELDS = (
    "job_id",
    "created_at",
    "updated_at",
    "status",
    "provider_id",
    "game",
    "game_version",
    "game_id",
    "story_index",
    "story_index_sha256",
    "source_story_index",
    "source_story_index_sha256",
    "catalog_story_index_sha256",
)
_ESTIMATE_FIELDS = (
    "selected_lines",
    "original_audio_lines",
    "generation_lines",
    "speaker_count",
    "estimated_generation_minutes",
    "estimated_disk_bytes",
    "generation_text_characters",
    "rough_audio_seconds",
)
_PLAN_FIELDS = (
    "job_id",
    "created_at",
    "story_index_sha256",
    "voice_manifest",
    "voice_manifest_sha256",
    "synthesis_backend",
    "synthesis_model",
    "synthesis_language",
    "synthesis_profile",
    "pocket_voice_cloning",
    "xtts_terms_accepted",
    "synthesis_controls_sha256",
)
_SCHEMA: tuple[str, ...] = (
    "CREATE TABLE jobs (job_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, "
    "updated_at TEXT NOT NULL, status TEXT NOT NULL, provider_id TEXT NOT NULL, "
    "game TEXT NOT NULL, game_version TEXT, game_id TEXT, story_index TEXT NOT NULL, "
    "story_index_sha256 TEXT NOT NULL, source_story_index TEXT, "
    "source_story_index_sha256 TEXT, catalog_story_index_sha256 TEXT NOT NULL, "
    + ", ".join(
        f"{name} INTEGER NOT NULL CHECK ({name} >= 0)" for name in _ESTIMATE_FIELDS
    )
    + ") STRICT",
    "CREATE INDEX jobs_content ON jobs(catalog_story_index_sha256, updated_at)",
    "CREATE TABLE job_stories (job_id TEXT NOT NULL REFERENCES jobs(job_id) "
    "ON DELETE CASCADE, ordinal INTEGER NOT NULL, story_id TEXT NOT NULL, "
    "PRIMARY KEY(job_id, ordinal)) STRICT",
    "CREATE TABLE job_lines (job_id TEXT NOT NULL REFERENCES jobs(job_id) "
    "ON DELETE CASCADE, ordinal INTEGER NOT NULL, line_id TEXT NOT NULL, "
    "PRIMARY KEY(job_id, ordinal)) STRICT",
    "CREATE TABLE content_selections (catalog_story_index_sha256 TEXT PRIMARY KEY) STRICT",
    "CREATE TABLE content_selection_stories (catalog_story_index_sha256 TEXT NOT NULL "
    "REFERENCES content_selections(catalog_story_index_sha256) ON DELETE CASCADE, "
    "ordinal INTEGER NOT NULL, story_id TEXT NOT NULL, "
    "PRIMARY KEY(catalog_story_index_sha256, ordinal)) STRICT",
    "CREATE TABLE voice_plans (job_id TEXT PRIMARY KEY, schema_version INTEGER NOT NULL, "
    "created_at TEXT NOT NULL, story_index_sha256 TEXT NOT NULL, voice_manifest TEXT, "
    "voice_manifest_sha256 TEXT, synthesis_backend TEXT NOT NULL, synthesis_model TEXT, "
    "synthesis_language TEXT, synthesis_profile TEXT NOT NULL, "
    "pocket_voice_cloning INTEGER NOT NULL CHECK (pocket_voice_cloning IN (0, 1)), "
    "xtts_terms_accepted INTEGER NOT NULL CHECK (xtts_terms_accepted IN (0, 1)), "
    "synthesis_controls_sha256 TEXT NOT NULL) STRICT",
    "CREATE INDEX voice_plans_controls ON voice_plans(synthesis_controls_sha256)",
    "CREATE TABLE voice_groups (job_id TEXT NOT NULL REFERENCES voice_plans(job_id) "
    "ON DELETE CASCADE, ordinal INTEGER NOT NULL, group_id TEXT NOT NULL, "
    "character TEXT NOT NULL, source_id TEXT NOT NULL, control_sha256 TEXT NOT NULL, "
    "route TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(job_id, ordinal)) STRICT",
    "CREATE INDEX voice_groups_identity ON voice_groups(group_id, control_sha256)",
    "CREATE TABLE voice_plan_suggestions (job_id TEXT NOT NULL REFERENCES voice_plans(job_id) "
    "ON DELETE CASCADE, ordinal INTEGER NOT NULL, payload TEXT NOT NULL, "
    "PRIMARY KEY(job_id, ordinal)) STRICT",
    "CREATE TABLE voice_decisions (decision_key TEXT PRIMARY KEY, group_id TEXT NOT NULL, "
    "decision_context_sha256 TEXT NOT NULL, source_id TEXT NOT NULL, decided_at TEXT NOT NULL, "
    "UNIQUE(group_id, decision_context_sha256)) STRICT",
    "CREATE TABLE generation_inputs (identity TEXT PRIMARY KEY, job_id TEXT NOT NULL, "
    "directory TEXT NOT NULL UNIQUE, catalog_story_index_sha256 TEXT NOT NULL, "
    "queue_sha256 TEXT NOT NULL, payload TEXT NOT NULL) STRICT",
    "CREATE INDEX generation_inputs_job ON generation_inputs(job_id)",
    "CREATE INDEX generation_inputs_content ON generation_inputs(catalog_story_index_sha256)",
)
_PENDING_SCHEMA = (
    "CREATE TABLE input_publications (directory TEXT PRIMARY KEY REFERENCES "
    "generation_inputs(directory) ON DELETE CASCADE, staging TEXT NOT NULL) STRICT"
)
_SCHEMA_V3 = (*_SCHEMA, _PENDING_SCHEMA)
_STORY_SOURCES_SCHEMA = "CREATE TABLE story_sources (path TEXT PRIMARY KEY) STRICT"
_SCHEMA_V4 = (*_SCHEMA_V3, _STORY_SOURCES_SCHEMA)
_AUDIO_SCHEMA = (
    "CREATE TABLE story_audio_sources (id INTEGER PRIMARY KEY, checksum TEXT NOT NULL, "
    "source TEXT NOT NULL, job_id TEXT REFERENCES jobs(job_id) ON DELETE CASCADE, "
    "UNIQUE(checksum, source)) STRICT",
    "CREATE INDEX story_audio_jobs ON story_audio_sources(job_id)",
    "CREATE TABLE story_audio (source_id INTEGER NOT NULL REFERENCES "
    "story_audio_sources(id) ON DELETE CASCADE, story_id TEXT NOT NULL, "
    "original INTEGER NOT NULL, generated INTEGER NOT NULL, live INTEGER NOT NULL, "
    "omitted INTEGER NOT NULL, non_spoken INTEGER NOT NULL, missing INTEGER NOT NULL, "
    "prepared_narrator INTEGER NOT NULL, PRIMARY KEY(source_id, story_id)) STRICT",
)
_SCHEMA = (*_SCHEMA_V4, *_AUDIO_SCHEMA)


class StoryJob(NamedTuple):
    job_id: str
    status: str
    selected_story_ids: tuple[str, ...]
    game_id: str | None


type StoryAudioRow = tuple[str, int, int, int, int, int, int, bool]


class PreparationCatalogError(ValueError):
    """The local catalog is unsafe, unsupported, or invalid."""


def _verify_catalog(connection: sqlite3.Connection) -> None:
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    application = connection.execute("PRAGMA application_id").fetchone()[0]
    objects = connection.execute(
        "SELECT name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
    ).fetchall()
    if application != _APPLICATION_ID:
        raise PreparationCatalogError("Not a VNTTS preparation catalog")
    if version not in (3, 4, _VERSION):
        raise PreparationCatalogError(
            f"Unsupported preparation catalog schema {version} (expected {_VERSION}). "
            "Existing recordings have not been changed. Open it with a compatible "
            "version, or back up the complete preparation directory, including "
            "generated audio, before starting with an empty directory."
        )
    schema = {3: _SCHEMA_V3, 4: _SCHEMA_V4, _VERSION: _SCHEMA}[version]
    if {row["sql"] for row in objects} != set(schema):
        raise PreparationCatalogError("Preparation catalog schema changed")


class PreparationCatalog:
    def __init__(
        self,
        root: Path,
        *,
        filename: str = "preparation.sqlite3",
        owned_root: bool = False,
    ) -> None:
        self.path = root / filename
        self.owned_root = owned_root

    @property
    def required_marker(self) -> Path:
        return self.path.with_name(self.path.name + ".required")

    @property
    def initialization_lock(self) -> Path:
        return self.path.with_name(f".{self.path.name}.guard")

    def _check_missing_catalog(self) -> None:
        if not self.owned_root or self.path.exists() or not self.path.parent.is_dir():
            return
        if self.required_marker.exists():
            raise PreparationCatalogError(
                "Previously initialized preparation catalog is missing; restore "
                "preparation.sqlite3 from its verified backup. Back up the complete "
                "preparation directory before starting with an empty directory."
            )
        entries = [
            path
            for path in self.path.parent.iterdir()
            if path != self.initialization_lock
            and not path.name.startswith(".preparation-")
        ]
        if not entries:
            return
        previews = self.path.parent / "audio-store"
        if (
            entries == [previews]
            and previews.is_dir()
            and not previews.is_symlink()
            and not previews.is_junction()
            and SharedAudioStore(previews).contains_only_preview_audio()
        ):
            return
        raise PreparationCatalogError(
            "Preparation catalog is missing from an existing jobs directory; "
            "restore its catalog or back up the complete preparation directory, "
            "including generated audio, before starting with an empty directory."
        )

    def _initialize(self) -> None:
        temporary = None
        try:
            with NamedTemporaryFile(
                dir=self.path.parent,
                prefix=".preparation-",
                suffix=".sqlite3",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
            with closing(sqlite3.connect(temporary)) as connection:
                connection.execute("PRAGMA synchronous = FULL")
                connection.execute("BEGIN IMMEDIATE")
                for statement in _SCHEMA:
                    connection.execute(statement)
                connection.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
                connection.execute(f"PRAGMA user_version = {_VERSION}")
                connection.commit()
            _sync_regular_file(temporary)
            try:
                os.link(temporary, self.path)
            except FileExistsError:
                pass
            with self.required_marker.open("a", encoding="utf-8") as stream:
                stream.flush()
                os.fsync(stream.fileno())
            _sync_directory(self.path.parent)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _ensure_initialized(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            return
        if self.owned_root:
            with exclusive_advisory_lock(self.initialization_lock, blocking=True):
                if not self.path.exists():
                    self._check_missing_catalog()
                    self._initialize()
        else:
            self._initialize()

    @contextmanager
    def _connection(
        self, *, write: bool = False, cleanup: bool = False
    ) -> Iterator[sqlite3.Connection | None]:
        connection = None
        try:
            for path in (
                self.path.parent,
                self.path,
                self.required_marker,
                self.path.with_name(self.path.name + "-journal"),
                self.path.with_name(self.path.name + "-wal"),
                self.path.with_name(self.path.name + "-shm"),
            ):
                if path.is_symlink() or path.is_junction():
                    raise PreparationCatalogError(
                        "Preparation catalog must not be a link"
                    )
                if (
                    cleanup
                    and path != self.path.parent
                    and path.exists()
                    and path.stat().st_nlink != 1
                ):
                    raise PreparationCatalogError(
                        "Preparation catalog must not have other hard links"
                    )
            existed = self.path.exists()
            if not existed and not write:
                self._check_missing_catalog()
                existed = self.path.exists()
            if not write and not existed:
                yield None
                return
            if write and not cleanup:
                self._ensure_initialized()
            mode = "rw" if write else "ro"
            connection = sqlite3.connect(
                self.path.absolute().as_uri() + f"?mode={mode}", uri=True, timeout=30
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            _verify_catalog(connection)
            if write:
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version == 3:
                    connection.execute(_STORY_SOURCES_SCHEMA)
                if version < _VERSION:
                    for statement in _AUDIO_SCHEMA:
                        connection.execute(statement)
                    connection.execute(f"PRAGMA user_version = {_VERSION}")
            yield connection
            if write:
                connection.commit()
        except PreparationCatalogError as error:
            raise PreparationCatalogError(f"{error}\nCatalog: {self.path}") from error
        except (sqlite3.Error, OSError) as error:
            raise PreparationCatalogError(
                f"Unable to use preparation catalog {self.path}: {error}"
            ) from error
        finally:
            if connection is not None:
                connection.close()

    def initialize(self) -> None:
        with self._connection(write=True):
            pass

    def load_job(self, job_id: str) -> dict[str, object] | None:
        with self._connection() as connection:
            if connection is None:
                return None
            row = connection.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return None if row is None else self._job_document(connection, row)

    def jobs(self, checksum: str | None = None) -> tuple[dict[str, object], ...]:
        with self._connection() as connection:
            if connection is None:
                return ()
            rows = connection.execute(
                "SELECT * FROM jobs"
                + (" WHERE catalog_story_index_sha256 = ?" if checksum else "")
                + " ORDER BY updated_at, job_id",
                () if checksum is None else (checksum,),
            ).fetchall()
            return tuple(self._job_document(connection, row) for row in rows)

    def audio_storage_jobs(self) -> list[tuple[str, str, str, tuple[str, ...]]]:
        """Resolve managed output names without loading jobs' line lists."""
        with self._connection() as connection:
            if connection is None:
                return []
            inputs: dict[str, list[str]] = {}
            for job_id, identity in connection.execute(
                "SELECT job_id, identity FROM generation_inputs"
            ):
                inputs.setdefault(job_id, []).append(identity)
            return [
                (
                    job_id,
                    f"{game} {version or ''}".strip(),
                    updated[:10],
                    tuple(inputs.get(job_id, ())),
                )
                for job_id, game, version, updated in connection.execute(
                    "SELECT job_id, game, game_version, updated_at FROM jobs ORDER BY updated_at DESC"
                )
            ]

    def audio_cleanup_committed(self, job_ids: set[str]) -> bool:
        """Check the batch commit under the startup lock, recovering a hot journal."""
        with self._connection(write=True, cleanup=True) as db:
            assert db is not None
            cleared = db.execute("SELECT job_id FROM jobs WHERE status='cleared'")
            return job_ids.issubset(row[0] for row in cleared)

    def mark_audio_cleared(self, job_ids: set[str]) -> None:
        """Retain the selected chapters, original inputs and saved cast."""
        if job_ids:
            with self._connection(write=True, cleanup=True) as connection:
                assert connection is not None
                connection.executemany(
                    "DELETE FROM story_audio_sources WHERE job_id=?",
                    ((key,) for key in job_ids),
                )
                cleared = connection.executemany(
                    "UPDATE jobs SET status='cleared' WHERE job_id=?",
                    ((key,) for key in job_ids),
                )
                if cleared.rowcount != len(job_ids):
                    raise PreparationCatalogError(
                        "Story selection changed during cleanup"
                    )

    def story_jobs(self, checksum: str) -> tuple[StoryJob, ...]:
        """Only the job header and selected episodes are needed to open Stories."""
        with self._connection() as db:
            if db is None:
                return ()
            rows = db.execute(
                "SELECT j.job_id, j.status, s.story_id, j.game_id FROM jobs j "
                "JOIN job_stories s ON s.job_id=j.job_id "
                "WHERE j.catalog_story_index_sha256=? ORDER BY j.updated_at, j.job_id, s.ordinal",
                (checksum,),
            )
            return tuple(
                StoryJob(job_id, status, tuple(row[2] for row in items), game_id)
                for (job_id, status, game_id), items in groupby(
                    rows, key=lambda row: (row[0], row[1], row[3])
                )
            )

    def story_audio(self, checksum: str) -> list[sqlite3.Row]:
        """Include empty sources so an already indexed job is never scanned on selection."""
        with self._connection() as db:
            if db is None or db.execute("PRAGMA user_version").fetchone()[0] < 5:
                return []
            return db.execute(
                "SELECT s.source, s.job_id, a.* FROM story_audio_sources s "
                "LEFT JOIN story_audio a ON a.source_id=s.id "
                "WHERE s.checksum=? ORDER BY s.id",
                (checksum,),
            ).fetchall()

    def save_story_audio(
        self,
        checksum: str,
        source: str,
        job_id: str | None,
        rows: Sequence[StoryAudioRow],
        *,
        published: bool = False,
    ) -> None:
        with self._connection(write=True) as db:
            assert db is not None
            if (
                job_id is not None
                and not db.execute(
                    "SELECT 1 FROM jobs WHERE job_id=? AND catalog_story_index_sha256=? "
                    "AND status != 'cleared'",
                    (job_id, checksum),
                ).fetchone()
            ):
                return
            if published:
                db.execute(
                    "DELETE FROM story_audio_sources WHERE job_id=? AND source=?",
                    (job_id, job_id),
                )
                db.execute(
                    "INSERT INTO story_audio_sources(checksum, source, job_id) VALUES (?,?,?)",
                    (checksum, job_id, job_id),
                )
            db.execute(
                "DELETE FROM story_audio_sources WHERE checksum=? AND source=?",
                (checksum, source),
            )
            source_id = db.execute(
                "INSERT INTO story_audio_sources(checksum,source,job_id) VALUES (?,?,?)",
                (checksum, source, job_id),
            ).lastrowid
            db.executemany(
                "INSERT INTO story_audio VALUES (?,?,?,?,?,?,?,?,?)",
                ((source_id, *row) for row in rows),
            )

    def update_reviewed_audio(
        self,
        checksum: str,
        source: str,
        job_id: str,
        rows: Sequence[StoryAudioRow],
        *,
        previous_live: dict[str, int] | None = None,
    ) -> None:
        # Approvals only reduce the live count. A full recheck can also find
        # a damaged recording, but must not overwrite a concurrent approval.
        observed = previous_live or {}
        with self._connection(write=True) as db:
            assert db is not None
            db.executemany(
                "UPDATE story_audio SET generated=?, live=?, prepared_narrator=? "
                "WHERE source_id=(SELECT id FROM story_audio_sources "
                "WHERE checksum=? AND source=? AND job_id=?) AND story_id=? "
                "AND (live>? OR (live=? AND live<?))",
                (
                    (
                        generated,
                        live,
                        narrator,
                        checksum,
                        source,
                        job_id,
                        key,
                        live,
                        observed.get(key),
                        live,
                    )
                    for key, _, generated, live, _, _, _, narrator in rows
                ),
            )

    def invalidate_job_progress(self, job_id: str) -> None:
        """A running job can add recordings. Immutable published packs stay available."""
        with self._connection(write=True) as db:
            assert db is not None
            db.execute(
                "DELETE FROM story_audio_sources WHERE job_id=? AND source=?",
                (job_id, job_id),
            )

    def playback_jobs(self) -> tuple[dict[str, object], ...]:
        """Read discovery identities without materializing every selected line."""
        with self._connection() as connection:
            if connection is None:
                return ()
            return tuple(
                dict(row)
                for row in connection.execute(
                    "SELECT job_id, game, game_id, catalog_story_index_sha256, "
                    "story_index, source_story_index "
                    "FROM jobs ORDER BY job_id"
                )
            )

    @staticmethod
    def _job_document(
        connection: sqlite3.Connection, row: sqlite3.Row
    ) -> dict[str, object]:
        if row["catalog_story_index_sha256"] != (
            row["source_story_index_sha256"] or row["story_index_sha256"]
        ):
            raise PreparationCatalogError(
                "Preparation catalog content identity changed"
            )
        document = {
            name: row[name]
            for name in _JOB_FIELDS
            if name != "catalog_story_index_sha256" and row[name] is not None
        }
        document["game_version"] = row["game_version"]
        document["estimate"] = {name: row[name] for name in _ESTIMATE_FIELDS}
        for table, field, output in (
            ("job_stories", "story_id", "selected_story_ids"),
            ("job_lines", "line_id", "selected_line_ids"),
        ):
            document[output] = [
                value[0]
                for value in connection.execute(
                    f"SELECT {field} FROM {table} WHERE job_id = ? ORDER BY ordinal",
                    (row["job_id"],),
                )
            ]
        return document

    def save_job(self, document: Mapping[str, object], *, replace: bool = True) -> None:
        fields = (*_JOB_FIELDS, *_ESTIMATE_FIELDS)
        estimate = document["estimate"]
        assert isinstance(estimate, Mapping)
        values = [document.get(name) for name in _JOB_FIELDS[:-1]]
        values.append(
            document.get("source_story_index_sha256") or document["story_index_sha256"]
        )
        values.extend(estimate[name] for name in _ESTIMATE_FIELDS)
        with self._connection(write=True) as connection:
            assert connection is not None
            cursor = connection.execute(
                f"INSERT INTO jobs ({', '.join(fields)}) VALUES ({', '.join('?' for _ in fields)}) "
                + (
                    "ON CONFLICT(job_id) DO UPDATE SET "
                    + ", ".join(
                        f"{name} = excluded.{name}"
                        for name in fields
                        if name != "job_id"
                    )
                    if replace
                    else "ON CONFLICT(job_id) DO NOTHING"
                ),
                values,
            )
            if not cursor.rowcount:
                return
            if not replace:
                # A freshly created job has no legacy packs to migrate.
                connection.execute(
                    "INSERT INTO story_audio_sources(checksum, source, job_id) "
                    "SELECT catalog_story_index_sha256, job_id, job_id FROM jobs WHERE job_id=?",
                    (document["job_id"],),
                )
            for table, field, source in (
                ("job_stories", "story_id", "selected_story_ids"),
                ("job_lines", "line_id", "selected_line_ids"),
            ):
                selected = document[source]
                if not isinstance(selected, (tuple, list)):
                    raise PreparationCatalogError(
                        "Preparation selections must be ordered lists"
                    )
                connection.execute(
                    f"DELETE FROM {table} WHERE job_id = ?", (document["job_id"],)
                )
                connection.executemany(
                    f"INSERT INTO {table} (job_id, ordinal, {field}) VALUES (?, ?, ?)",
                    (
                        (document["job_id"], ordinal, value)
                        for ordinal, value in enumerate(selected)
                    ),
                )

    def selection(self, checksum: str) -> tuple[str, ...] | None:
        with self._connection() as connection:
            if (
                connection is None
                or connection.execute(
                    "SELECT 1 FROM content_selections WHERE catalog_story_index_sha256 = ?",
                    (checksum,),
                ).fetchone()
                is None
            ):
                return None
            return tuple(
                row[0]
                for row in connection.execute(
                    "SELECT story_id FROM content_selection_stories "
                    "WHERE catalog_story_index_sha256 = ? ORDER BY ordinal",
                    (checksum,),
                )
            )

    def save_selection(self, checksum: str, stories: Sequence[str]) -> None:
        with self._connection(write=True) as connection:
            assert connection is not None
            connection.execute(
                "INSERT INTO content_selections VALUES (?) ON CONFLICT DO NOTHING",
                (checksum,),
            )
            connection.execute(
                "DELETE FROM content_selection_stories WHERE catalog_story_index_sha256 = ?",
                (checksum,),
            )
            connection.executemany(
                "INSERT INTO content_selection_stories VALUES (?, ?, ?)",
                ((checksum, ordinal, story) for ordinal, story in enumerate(stories)),
            )

    def story_sources(self) -> tuple[str, ...]:
        with self._connection() as connection:
            if (
                connection is None
                or connection.execute("PRAGMA user_version").fetchone()[0] == 3
            ):
                return ()
            return tuple(
                row[0]
                for row in connection.execute(
                    "SELECT path FROM story_sources ORDER BY path"
                )
            )

    def remember_story_source(self, path: str) -> None:
        with self._connection(write=True) as connection:
            assert connection is not None
            connection.execute(
                "INSERT INTO story_sources VALUES (?) ON CONFLICT DO NOTHING", (path,)
            )

    def save_plan(
        self,
        document: Mapping[str, object],
        schema_version: int,
    ) -> None:
        groups = document.get("groups")
        suggestions = document.get("person_link_suggestions", [])
        if not isinstance(groups, list) or not isinstance(suggestions, list):
            raise PreparationCatalogError(
                "Voice plan groups and suggestions must be lists"
            )
        values = [document.get(name) for name in _PLAN_FIELDS]
        for field in ("pocket_voice_cloning", "xtts_terms_accepted"):
            value = document.get(field, False)
            if type(value) is not bool:
                raise PreparationCatalogError(
                    "Voice plan cloning and terms flags must be boolean"
                )
            values[_PLAN_FIELDS.index(field)] = int(value)
        fields = (*_PLAN_FIELDS, "schema_version")
        with self._connection(write=True) as connection:
            assert connection is not None
            connection.execute(
                f"INSERT INTO voice_plans ({', '.join(fields)}) "
                f"VALUES ({', '.join('?' for _ in fields)}) "
                "ON CONFLICT(job_id) DO UPDATE SET "
                + ", ".join(
                    f"{name} = excluded.{name}" for name in fields if name != "job_id"
                ),
                (*values, schema_version),
            )
            connection.execute(
                "DELETE FROM voice_groups WHERE job_id = ?", (document["job_id"],)
            )
            for ordinal, group in enumerate(groups):
                if not isinstance(group, dict):
                    raise PreparationCatalogError("Voice plan group must be an object")
                connection.execute(
                    "INSERT INTO voice_groups VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        document["job_id"],
                        ordinal,
                        group.get("group_id"),
                        group.get("character"),
                        group.get("source_id"),
                        group.get("control_sha256"),
                        group.get("route"),
                        json.dumps(
                            group, ensure_ascii=False, allow_nan=False, sort_keys=True
                        ),
                    ),
                )
            connection.execute(
                "DELETE FROM voice_plan_suggestions WHERE job_id = ?",
                (document["job_id"],),
            )
            connection.executemany(
                "INSERT INTO voice_plan_suggestions VALUES (?, ?, ?)",
                (
                    (
                        document["job_id"],
                        ordinal,
                        json.dumps(value, ensure_ascii=False, allow_nan=False),
                    )
                    for ordinal, value in enumerate(suggestions)
                ),
            )

    def plan_settings(self, job_id: str) -> sqlite3.Row | None:
        """Read the saved synthesis settings without expanding the cast or other jobs."""
        with self._connection() as connection:
            if connection is None:
                return None
            row: sqlite3.Row | None = connection.execute(
                "SELECT * FROM voice_plans WHERE job_id = ?", (job_id,)
            ).fetchone()
            return row

    def plan_documents(self) -> tuple[dict[str, object], ...]:
        with self._connection() as connection:
            if connection is None:
                return ()
            documents = []
            for row in connection.execute("SELECT * FROM voice_plans ORDER BY job_id"):
                document: dict[str, object] = {name: row[name] for name in _PLAN_FIELDS}
                document["schema_version"] = row["schema_version"]
                for field in ("pocket_voice_cloning", "xtts_terms_accepted"):
                    document[field] = bool(document[field])
                for table, field in (
                    ("voice_groups", "groups"),
                    ("voice_plan_suggestions", "person_link_suggestions"),
                ):
                    document[field] = [
                        self._payload(value[0])
                        for value in connection.execute(
                            f"SELECT payload FROM {table} WHERE job_id = ? ORDER BY ordinal",
                            (row["job_id"],),
                        )
                    ]
                documents.append(document)
            return tuple(documents)

    @staticmethod
    def _payload(value: str) -> dict[str, object]:
        try:
            payload = json.loads(value)
        except json.JSONDecodeError as error:
            raise PreparationCatalogError(
                "Voice preparation payload is invalid JSON"
            ) from error
        if not isinstance(payload, dict) or any(
            not isinstance(key, str) for key in payload
        ):
            raise PreparationCatalogError("Voice preparation payload must be an object")
        return payload

    def has_plan(self, job_id: str) -> bool:
        with self._connection() as connection:
            return (
                connection is not None
                and connection.execute(
                    "SELECT 1 FROM voice_plans WHERE job_id = ?", (job_id,)
                ).fetchone()
                is not None
            )

    def decision(self, decision_key: str) -> str | None:
        with self._connection() as connection:
            if connection is None:
                return None
            row = connection.execute(
                "SELECT source_id FROM voice_decisions WHERE decision_key = ?",
                (decision_key,),
            ).fetchone()
            return None if row is None else str(row[0])

    def save_decisions(self, decisions: Mapping[str, Mapping[str, object]]) -> None:
        with self._connection(write=True) as connection:
            assert connection is not None
            connection.executemany(
                "INSERT INTO voice_decisions VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(decision_key) DO UPDATE SET source_id = excluded.source_id, "
                "decided_at = excluded.decided_at",
                (
                    (
                        key,
                        value["group_id"],
                        value["decision_context_sha256"],
                        value["source_id"],
                        value["decided_at"],
                    )
                    for key, value in decisions.items()
                ),
            )

    def save_input(
        self,
        job_id: str,
        document: Mapping[str, object],
        directory: Path,
        *,
        staging: Path | None = None,
    ) -> None:
        if document.get("job_id", job_id) != job_id:
            raise PreparationCatalogError("Generation input belongs to a different job")
        payload = json.dumps(
            document, ensure_ascii=False, allow_nan=False, sort_keys=True
        )
        with self._connection(write=True) as connection:
            assert connection is not None
            job = connection.execute(
                "SELECT catalog_story_index_sha256 FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            content_hash = (
                job[0]
                if job is not None
                else document.get("catalog_story_index_sha256")
                or document.get("source_story_index_sha256")
            )
            values = (
                document.get("identity"),
                job_id,
                str(directory.expanduser().resolve()),
                content_hash,
                document.get("queue_sha256"),
                payload,
            )
            connection.execute(
                "INSERT INTO generation_inputs VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT DO NOTHING",
                values,
            )
            existing = connection.execute(
                "SELECT * FROM generation_inputs WHERE identity = ?", (values[0],)
            ).fetchone()
            if existing is None or tuple(existing) != values:
                raise PreparationCatalogError(
                    "Saved generation input identity conflicts with its catalog"
                )
            if staging is not None:
                connection.execute(
                    "INSERT INTO input_publications VALUES (?, ?) "
                    "ON CONFLICT(directory) DO NOTHING",
                    (values[2], str(staging.expanduser().resolve())),
                )
            else:
                connection.execute(
                    "DELETE FROM input_publications WHERE directory = ?", (values[2],)
                )

    def input_staging(self, directory: Path) -> Path | None:
        with self._connection() as connection:
            if connection is None:
                return None
            row = connection.execute(
                "SELECT staging FROM input_publications WHERE directory = ?",
                (str(directory.expanduser().resolve()),),
            ).fetchone()
            return None if row is None else Path(row[0])

    def discard_unpublished_input(self, directory: Path) -> None:
        with self._connection(write=True) as connection:
            assert connection is not None
            connection.execute(
                "DELETE FROM generation_inputs WHERE directory = ? AND directory IN "
                "(SELECT directory FROM input_publications)",
                (str(directory.expanduser().resolve()),),
            )

    def input_document(self, directory: Path) -> dict[str, object] | None:
        with self._connection() as connection:
            if connection is None:
                return None
            row = connection.execute(
                "SELECT identity, job_id, queue_sha256, payload FROM generation_inputs WHERE directory = ?",
                (str(directory.expanduser().resolve()),),
            ).fetchone()
            if row is None:
                return None
            document = self._payload(row["payload"])
            if (
                document.get("identity") != row["identity"]
                or document.get("queue_sha256") != row["queue_sha256"]
                or document.get("job_id", row["job_id"]) != row["job_id"]
            ):
                raise PreparationCatalogError(
                    "Saved generation input catalog identity changed"
                )
            return document

    def story_voice_inputs(
        self,
        job_ids: Collection[str],
        controls: str | None,
    ) -> Iterator[tuple[dict[str, object], list[dict[str, str]]]]:
        """Read compact cast identities without opening past queues or voice manifests."""
        if not job_ids:
            return
        with self._connection() as db:
            if db is None:
                return
            rows = db.execute(
                "SELECT job_id, identity, payload FROM generation_inputs "
                "WHERE job_id IN (SELECT value FROM json_each(?)) ORDER BY job_id",
                (json.dumps(tuple(job_ids)),),
            )
            for job_id, inputs in groupby(rows, key=lambda row: row["job_id"]):
                legacy_groups = None
                for row in inputs:
                    document = self._payload(row["payload"])
                    if (
                        (
                            controls is not None
                            and document.get("voice_plan_controls_sha256") != controls
                        )
                        or document.get("identity") != row["identity"]
                        or document.get("job_id") != job_id
                    ):
                        continue
                    groups = document.get("voice_groups")
                    if groups is None:
                        # Old inputs only have the latest plan. The caller must
                        # prove its groups against the original input identity.
                        if legacy_groups is None:
                            legacy_groups = [
                                dict(group)
                                for group in db.execute(
                                    "SELECT group_id, control_sha256, route, source_id "
                                    "FROM voice_groups WHERE job_id = ? ORDER BY ordinal",
                                    (job_id,),
                                )
                            ]
                        groups = legacy_groups
                    if isinstance(groups, list):
                        yield document, groups

    def input_directories(
        self,
        content_hash: str | None = None,
        *,
        line_ids: Collection[str] | None = None,
    ) -> tuple[Path, ...]:
        if line_ids is not None and not line_ids:
            return ()
        with self._connection() as connection:
            if connection is None:
                return ()
            conditions = []
            parameters = []
            if content_hash is not None:
                conditions.append("catalog_story_index_sha256 = ?")
                parameters.append(content_hash)
            if line_ids is not None:
                # Inputs without a saved job have no catalog line membership.
                conditions.append(
                    "(EXISTS (SELECT 1 FROM job_lines "
                    "WHERE job_lines.job_id = generation_inputs.job_id "
                    "AND line_id IN (SELECT value FROM json_each(?))) "
                    "OR NOT EXISTS (SELECT 1 FROM jobs "
                    "WHERE jobs.job_id = generation_inputs.job_id))"
                )
                parameters.append(json.dumps(tuple(line_ids)))
            return tuple(
                Path(row[0])
                for row in connection.execute(
                    "SELECT directory FROM generation_inputs"
                    + (" WHERE " + " AND ".join(conditions) if conditions else "")
                    + " ORDER BY directory",
                    parameters,
                )
            )
