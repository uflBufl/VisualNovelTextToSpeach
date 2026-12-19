"""Write-ahead undo for one desktop setup action, including abrupt process exit."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TypeVar

from vntts.authoring.advisory_lock import exclusive_advisory_lock
from vntts.ocr.regions import get_dialog_region_file
from vntts.profiles import GameProfileStore, get_profiles_path, profiles_schema_version
from vntts.settings import pending_setup_path, settings_schema_version
from vntts.versioned_json import (
    StaleDocumentError,
    file_revision,
    read_versioned_json,
    read_versioned_json_snapshot,
    write_json_if_unchanged,
    write_versioned_json,
)
from vntts.voice_library import VoiceBindingDraft, VoiceLibrary

MISSING = object()
_Result = TypeVar("_Result")


def capture_snapshot(
    path: Path, *, profiles: bool = False
) -> tuple[dict[str, object], bytes | None]:
    try:
        return read_versioned_json_snapshot(
            path,
            schema_version=profiles_schema_version
            if profiles
            else settings_schema_version,
            document_name="Game profiles" if profiles else "Setup configuration",
            allow_older=True,
            allow_unversioned=True,
        )
    except FileNotFoundError:
        return {}, None


def area_history_path() -> Path:
    path = get_dialog_region_file()
    return path.with_name(f"{path.stem}.targets.json")


def game_content_history_path(settings_path: Path) -> Path:
    return settings_path.with_name(f"{settings_path.stem}.game-content.json")


def _capture_fields(
    document: dict[str, object], profile_id: str | None
) -> dict[str, object]:
    if profile_id is None:
        return document
    profiles = document.get("profiles", [])
    if isinstance(profiles, list):
        for profile in profiles:
            if isinstance(profile, dict) and profile.get("id") == profile_id:
                return profile
    return {}


@dataclass
class _Change:
    path: Path
    profile_id: str | None
    before: dict[str, object]
    expected: dict[str, object]
    missing_before: bool = False

    @property
    def keys(self) -> set[str]:
        return self.before.keys() | self.expected.keys()

    def restore(self, *, profiles: bool) -> None:
        document, revision = capture_snapshot(self.path, profiles=profiles)
        if (
            self.profile_id is not None
            and document.get("schema_version") != profiles_schema_version
        ):
            return
        current = _capture_fields(document, self.profile_id)
        if any(
            current.get(key, MISSING) != self.expected.get(key, MISSING)
            for key in self.keys
        ):
            return
        for key in self.keys:
            previous = self.before.get(key, MISSING)
            if previous is MISSING:
                current.pop(key, None)
            else:
                current[key] = previous
        if not document and self.missing_before:
            lock_path = self.path.with_name(f"{self.path.name}.lock")
            with exclusive_advisory_lock(lock_path, blocking=True):
                if file_revision(self.path) != revision:
                    raise StaleDocumentError(
                        "Setup configuration changed during rollback"
                    )
                self.path.unlink(missing_ok=True)
            return
        write_json_if_unchanged(
            self.path, document, revision=revision, document_name="Setup configuration"
        )


def _target(path: Path) -> str:
    # Never follow a filename supplied by the recovery document.
    return sha256(bytes(path.expanduser().absolute())).hexdigest()


class SetupCommit:
    """Undo incomplete setup writes. A voice edit commits with its final index replacement."""

    def __init__(
        self,
        settings: Path,
        store: GameProfileStore | None = None,
        *,
        voice: tuple[VoiceLibrary, VoiceBindingDraft] | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.profiles = store.path if store is not None else get_profiles_path()
        self.path = pending_setup_path(settings)
        self.lock = exclusive_advisory_lock(
            self.path.with_suffix(".lock"), blocking=True
        )
        self.changes: list[_Change] = []
        self.voice = voice

    def _prepare(self, voice: dict[str, object] | None = None) -> None:
        fields: dict[str, object] = {
            "changes": [
                {
                    "target": _target(change.path),
                    "profile": change.profile_id,
                    "before": change.before,
                    "expected": change.expected,
                    "missing": change.missing_before,
                }
                for change in self.changes
            ]
        }
        if voice is not None:
            fields["voice"] = voice
        write_versioned_json(self.path, 1, fields)

    def commit(self) -> None:
        if self.voice is None:
            self.finish()
            return
        library, draft = self.voice
        prepared = False

        def prepare() -> None:
            nonlocal prepared
            # Publication is the final step. On restart only inspect the affected
            # roles. Never write an old choice over a subsequent library edit.
            self._prepare({"target": _target(library.path), "roles": draft.revisions()})
            prepared = True

        try:
            library.publish_draft(draft, prepare)
        except OSError:
            # A failure after the atomic replacement must agree with restart.
            if not prepared or not library.matches_revisions(draft.revisions()):
                raise
        try:
            self.finish()
        except OSError:
            logging.getLogger(__name__).warning(
                "Voice saved. Will retry setup journal cleanup on startup.",
                exc_info=True,
            )

    def write(
        self,
        path: Path,
        profile_id: str | None,
        expected: Mapping[str, object],
        write: Callable[[], _Result],
        *,
        snapshot: tuple[dict[str, object], bytes | None] | None = None,
    ) -> _Result:
        before, revision = snapshot or capture_snapshot(
            path, profiles=profile_id is not None
        )
        first = len(self.changes)
        if profile_id is not None:
            assert self.store is not None
            if revision != self.store._revision:
                raise StaleDocumentError(
                    "Game profiles changed on disk; reopen before saving"
                )
            # A profile write also migrates the enclosing document. Reverse the
            # field edit under the new schema first, then undo the migration
            # only if no other profile edits have been made since publication.
            normalized = self.store.document()
            if normalized != before:
                self.changes.append(
                    _Change(path, None, before, normalized, revision is None)
                )
                before = normalized
        previous = _capture_fields(before, profile_id)
        keys = {k for k, v in expected.items() if previous.get(k, MISSING) != v}
        if profile_id is None:
            keys.update(previous.keys() - expected.keys())
        if keys:
            self.changes.append(
                _Change(
                    path,
                    profile_id,
                    {k: previous[k] for k in keys if k in previous},
                    {k: expected[k] for k in keys if k in expected},
                    revision is None,
                )
            )
        if len(self.changes) == first:
            return write()
        # A settings-only save already has a single atomic replacement.
        journal = path != self.settings or first > 0 or self.voice is not None
        if journal:
            self._prepare()
        try:
            return write()
        except StaleDocumentError as error:
            if not error.publication_started:
                # A peer can have written identical values before we acquired the CAS lock.
                del self.changes[first:]
                if journal:
                    self._prepare()
            raise

    def finish(self) -> None:
        self.path.unlink(missing_ok=True)

    def restore(self) -> None:
        failures = []
        for change in reversed(self.changes):
            try:
                change.restore(profiles=change.path == self.profiles)
            except (OSError, ValueError) as error:
                failures.append(str(error))
        if self.store is not None and any(
            change.path == self.profiles for change in self.changes
        ):
            self.store.reload()
        if failures:
            raise OSError("Setup rollback failed: " + "; ".join(failures))
        self.finish()

    def recover(self, library: VoiceLibrary | None = None) -> None:
        if not self.path.exists():
            return
        payload = read_versioned_json(
            self.path, schema_version=1, document_name="Pending setup"
        )
        paths = {
            _target(path): path
            for path in (
                self.settings,
                self.profiles,
                get_dialog_region_file(),
                area_history_path(),
                game_content_history_path(self.settings),
            )
        }
        changes = payload.get("changes")
        if not isinstance(changes, list):
            raise ValueError("Invalid pending setup")
        for entry in changes:
            if not isinstance(entry, dict):
                raise ValueError("Invalid pending setup entry")
            path = paths.get(str(entry.get("target")))
            profile = entry.get("profile")
            before, expected = entry.get("before"), entry.get("expected")
            if (
                path is None
                or (profile is not None and path != self.profiles)
                or (profile is not None and not isinstance(profile, str))
                or not isinstance(before, dict)
                or not isinstance(expected, dict)
            ):
                raise ValueError("Unknown or invalid pending setup target")
            self.changes.append(
                _Change(path, profile, before, expected, entry.get("missing") is True)
            )
        if "voice" in payload:
            if library is None:
                from vntts.voices import application_voice_library

                library = application_voice_library()
            voice = payload["voice"]
            if not isinstance(voice, dict) or voice.get("target") != _target(
                library.path
            ):
                raise ValueError("Pending voice belongs to another library")
            roles = voice.get("roles")
            if not isinstance(roles, dict) or not roles:
                raise ValueError("Invalid pending voice selection")
            if library.matches_revisions(roles):
                self.changes.clear()
        self.restore()
        self.changes.clear()


def recover_setup(settings: Path, store: GameProfileStore | None = None) -> None:
    commit = SetupCommit(settings, store)
    with commit.lock:
        commit.recover()
