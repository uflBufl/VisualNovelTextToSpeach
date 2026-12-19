"""One application-owned, authoritative inventory of voice references."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import stat
import wave
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache, partial
from itertools import chain
from pathlib import Path
from threading import Lock, RLock
from typing import Literal, TypedDict, TypeGuard, TypeVar

from durable_file import atomic_write_text
from vntts_artifacts.atomic_io import atomic_output_path
from vntts_artifacts.voice_manifest import normalize_character_name

from vntts.advisory_lock import exclusive_advisory_lock
from vntts.cleanup import cleanup_on_exit
from vntts.content_revision import SourceSignature, reusable_file_signature
from vntts.document_identity import is_lowercase_sha256
from vntts.json_types import decode_json
from vntts.path_safety import (
    copy_regular_file,
    open_regular_candidate,
    open_regular_text,
    read_regular_bytes,
)

VOICE_LIBRARY_VERSION = 4
_VOICE_LIBRARY_VERSIONS = frozenset({1, 2, 3, VOICE_LIBRARY_VERSION})
VoiceRoute = Literal["voice", "narrator", "live-fallback"]
_ROUTES = {"voice", "narrator", "live-fallback"}
_CROSS_STAT_IDENTITY_RELIABLE = os.name != "nt"
_THREAD_LOCKS_GUARD = Lock()
_THREAD_LOCKS: dict[Path, RLock] = {}
supported_audio_extensions = {".flac", ".mp3", ".ogg", ".wav"}


class _ProvenanceDocument(TypedDict):
    method: Literal["automatic", "manual"]
    evidence: object
    algorithm: str | None
    timestamp: str


class _AlternativeItemDocument(TypedDict):
    sha256: str
    discovery: _ProvenanceDocument


class _VoiceGroupDocument(TypedDict):
    role: str
    variant_key: str | None


class _AlternativeGroupDocument(_VoiceGroupDocument):
    items: list[_AlternativeItemDocument]


class _BindingDocument(_VoiceGroupDocument):
    route: VoiceRoute
    source_sha256s: list[str]
    source_id: str | None
    provenance: _ProvenanceDocument


class _VoiceLibraryDocument(TypedDict):
    version: int
    alternatives: dict[str, _AlternativeGroupDocument]
    bindings: dict[str, _BindingDocument]
    archived_bindings: list[_BindingDocument]
    person_aliases: dict[str, str]
    person_link_migrations: dict[str, list[dict[str, object]]]
    person_link_restores: dict[str, int | None]


_VoiceGroup = TypeVar("_VoiceGroup", bound=_VoiceGroupDocument)


@dataclass(frozen=True)
class _IndexRead:
    payload: str | None
    signature: SourceSignature | None
    document: _VoiceLibraryDocument


# Published entries are immutable. Writers replace only the records they edit.
_INDEX_READS: OrderedDict[Path, _IndexRead] = OrderedDict()
_INDEX_READS_LOCK = RLock()
_INDEX_READS_LIMIT = 4
_INDEX_READS_TEXT_LIMIT = 8 * 1024 * 1024


def _thread_lock(path: Path) -> RLock:
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(path)
        if lock is None:
            lock = RLock()
            _THREAD_LOCKS[path] = lock
        return lock


class VoiceLibraryError(ValueError):
    pass


@dataclass(frozen=True)
class VoiceAlternative:
    role: str
    variant_key: str | None
    sha256: str
    path: Path
    discovery: dict[str, object]


@dataclass(frozen=True)
class VoiceBinding:
    role: str
    variant_key: str | None
    route: VoiceRoute
    source_sha256s: tuple[str, ...]
    source_id: str | None
    provenance: dict[str, object]

    @property
    def source_sha256(self) -> str | None:
        """Compatibility convenience for bindings with one WAV reference."""
        return self.source_sha256s[0] if len(self.source_sha256s) == 1 else None


def voice_binding_matches_references(
    binding: VoiceBinding, checksums: tuple[str, ...]
) -> bool:
    """Match owned WAVs or the verified original audio they were converted from."""
    return checksums in (
        binding.source_sha256s,
        voice_binding_original_references(binding),
    )


def voice_binding_original_references(binding: VoiceBinding) -> tuple[str, ...] | None:
    evidence = binding.provenance.get("evidence")
    original = (
        evidence.get("source_reference_sha256s") if isinstance(evidence, dict) else None
    )
    if (
        bool(binding.source_sha256s)
        and isinstance(original, list)
        and len(original) == len(binding.source_sha256s)
        and all(is_lowercase_sha256(checksum) for checksum in original)
    ):
        return tuple(original)
    return None


def voice_binding_original_source_id(binding: VoiceBinding) -> str | None:
    evidence = binding.provenance.get("evidence")
    source_id = evidence.get("source_id") if isinstance(evidence, dict) else None
    return source_id if isinstance(source_id, str) else None


@dataclass(frozen=True)
class VoiceSelection:
    role: str
    route: VoiceRoute
    variant_key: str | None = None
    source_sha256s: tuple[str, ...] = ()
    source_id: str | None = None
    method: Literal["automatic", "manual"] = "manual"
    evidence: object | None = None
    algorithm: str | None = None
    timestamp: str | None = None
    only_if_unbound: bool = False
    expected_binding: VoiceBinding | None = None


@dataclass(frozen=True)
class VoiceDiscovery:
    role: str
    reference: str | Path
    variant_key: str | None = None
    method: Literal["automatic", "manual"] = "automatic"
    evidence: object | None = None
    algorithm: str | None = None
    timestamp: str | None = None
    bind_if_missing: bool = False
    expected_sha256: str | None = None
    managed_reference: bool = False


@dataclass
class VoiceBindingRollback:
    """One guarded rollback of bindings changed by a failed outer operation."""

    _before: dict[str, _BindingDocument | None] = field(default_factory=dict)
    _expected: dict[str, _BindingDocument | None] = field(default_factory=dict)


def _binding_revision(binding: _BindingDocument | None) -> str:
    return hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()


class VoiceBindingDraft(VoiceBindingRollback):
    """Keep the editor's selection private until its settings can commit."""

    def __bool__(self) -> bool:
        return bool(self._before)

    def revisions(self) -> dict[str, str]:
        return {key: _binding_revision(value) for key, value in self._expected.items()}


class VoiceLibrary:
    """Durable voice choices at a caller-selected fixed directory or JSON path."""

    def __init__(self, path: str | Path) -> None:
        requested = Path(path).expanduser().absolute()
        if requested.suffix:
            self.root = requested.parent.resolve(strict=False)
            self.path = self.root / requested.name
        else:
            self.root = requested.resolve(strict=False)
            self.path = self.root / "voice-library.json"
        self.blobs_path = self.root / "voice-blobs"

    def discover(
        self,
        role: str,
        reference: str | Path,
        *,
        variant_key: str | None = None,
        method: Literal["automatic", "manual"] = "automatic",
        evidence: object | None = None,
        algorithm: str | None = None,
        timestamp: str | None = None,
        bind_if_missing: bool = False,
        rollback: VoiceBindingRollback | None = None,
    ) -> VoiceAlternative:
        """Store an audio alternative as WAV; optionally bind an unchosen role."""
        return self.discover_many(
            (
                VoiceDiscovery(
                    role,
                    reference,
                    variant_key,
                    method,
                    evidence,
                    algorithm,
                    timestamp,
                    bind_if_missing,
                ),
            ),
            rollback=rollback,
        )[0]

    def discover_many(
        self,
        discoveries: Iterable[VoiceDiscovery],
        *,
        rollback: VoiceBindingRollback | None = None,
    ) -> tuple[VoiceAlternative, ...]:
        """Admit alternatives with one fresh index read and one atomic publication."""
        prepared = ((value, self._discovery_payload(value)) for value in discoveries)
        first = next(prepared, None)
        if first is None:
            return ()
        created_blobs: list[Path] = []
        with self._edit(rollback, created_blobs) as document:
            return tuple(
                self._discover_in_document(document, discovery, payload, created_blobs)
                for discovery, payload in chain((first,), prepared)
            )

    def select_discovered(
        self,
        discoveries: Iterable[VoiceDiscovery],
        selection_for: Callable[[tuple[str, ...]], VoiceSelection],
        *,
        rollback: VoiceBindingRollback | None = None,
    ) -> VoiceBinding:
        """Publish the new references and their selection in the same revision."""
        created_blobs: list[Path] = []
        with self._edit(rollback, created_blobs) as document:
            checksums = []
            verified = set()
            for discovery in discoveries:
                payload = self._discovery_payload(discovery)
                recorded = self._discover_in_document(
                    document, discovery, payload, created_blobs
                )
                checksums.append(recorded.sha256)
                # Managed links skip _store_blob and still need selection checks.
                if payload is not None:
                    verified.add(recorded.sha256)
            return self._select_in_document(
                document, selection_for(tuple(checksums)), verified=verified
            )

    @staticmethod
    def _discovery_payload(discovery: VoiceDiscovery) -> bytes | None:
        role, reference = discovery.role, discovery.reference
        try:
            if discovery.managed_reference:
                if not is_lowercase_sha256(discovery.expected_sha256):
                    raise VoiceLibraryError(
                        "Managed voice reference requires a SHA-256"
                    )
                if Path(reference).suffix.casefold() == ".wav":
                    return None
            return _read_reference(reference, expected_sha256=discovery.expected_sha256)
        except VoiceLibraryError as error:
            recovery = (
                " Select a WAV file or convert this audio to WAV."
                if Path(reference).suffix.casefold() != ".wav"
                else " Check that the file is a readable WAV reference."
            )
            raise VoiceLibraryError(
                f"Unable to use voice reference for {role!r} from {reference}: "
                f"{error}.{recovery}"
            ) from error

    def _discover_in_document(
        self,
        document: _VoiceLibraryDocument,
        discovery: VoiceDiscovery,
        payload: bytes | None,
        created_blobs: list[Path],
    ) -> VoiceAlternative:
        role = discovery.role
        variant_key, method = discovery.variant_key, discovery.method
        evidence, algorithm = discovery.evidence, discovery.algorithm
        timestamp, bind_if_missing = discovery.timestamp, discovery.bind_if_missing
        checksum = (
            discovery.expected_sha256
            if payload is None
            else hashlib.sha256(payload).hexdigest()
        )
        assert checksum is not None
        identity, display_role, display_variant = self._role_identity(
            role, variant_key, document
        )
        _remember_linked_variant(document, role, variant_key)
        binding_identity, binding_role, _ = self._binding_identity(
            role, variant_key, document
        )
        binding_added = bind_if_missing and binding_identity not in document["bindings"]
        group = document["alternatives"].get(identity)
        existing = (
            next((item for item in group["items"] if item["sha256"] == checksum), None)
            if group is not None
            else None
        )
        provenance = _provenance(method, evidence, algorithm, timestamp)
        blob_path = self._blob_path(checksum)
        blob_preexisting = blob_path.exists()
        try:
            if payload is None and not self._link_managed_blob(
                checksum, Path(discovery.reference).expanduser()
            ):
                payload = _read_reference(discovery.reference, expected_sha256=checksum)
            if payload is not None:
                self._store_blob(checksum, payload)
            if not blob_preexisting:
                created_blobs.append(blob_path)
            if existing is None:
                existing = {"sha256": checksum, "discovery": provenance}
                _append_alternatives(
                    document, identity, display_role, display_variant, [existing]
                )
            if binding_added:
                _copy_selected_alternatives(
                    document, binding_identity, binding_role, (checksum,)
                )
                document["bindings"][binding_identity] = _binding_document(
                    binding_role,
                    None,
                    "voice",
                    (checksum,),
                    None,
                    provenance,
                )
        except Exception:
            if not blob_preexisting:
                self._discard_unpublished_blobs((blob_path,))
            raise
        return VoiceAlternative(
            display_role,
            display_variant,
            checksum,
            blob_path,
            deepcopy(dict(existing["discovery"])),
        )

    def select(
        self,
        role: str,
        *,
        route: VoiceRoute,
        variant_key: str | None = None,
        source_sha256: str | None = None,
        source_sha256s: Iterable[str] | None = None,
        source_id: str | None = None,
        method: Literal["automatic", "manual"] = "manual",
        evidence: object | None = None,
        algorithm: str | None = None,
        timestamp: str | None = None,
        only_if_unbound: bool = False,
        expected_binding: VoiceBinding | None = None,
        rollback: VoiceBindingRollback | None = None,
    ) -> VoiceBinding:
        """Atomically replace one choice, or leave it intact when requested."""
        if source_sha256 is not None and source_sha256s is not None:
            raise VoiceLibraryError("Provide source_sha256 or source_sha256s, not both")
        selected_checksums = (
            (source_sha256,)
            if source_sha256 is not None
            else tuple(source_sha256s or ())
        )
        return self.select_many(
            (
                VoiceSelection(
                    role=role,
                    route=route,
                    variant_key=variant_key,
                    source_sha256s=selected_checksums,
                    source_id=source_id,
                    method=method,
                    evidence=evidence,
                    algorithm=algorithm,
                    timestamp=timestamp,
                    only_if_unbound=only_if_unbound,
                    expected_binding=expected_binding,
                ),
            ),
            rollback=rollback,
        )[0]

    def select_many(
        self,
        selections: Iterable[VoiceSelection],
        *,
        rollback: VoiceBindingRollback | None = None,
    ) -> tuple[VoiceBinding, ...]:
        """Validate and persist a group of choices in one atomic write."""
        selections = tuple(selections)
        if not selections:
            return ()
        with self._edit(rollback) as document:
            return tuple(
                self._select_in_document(document, item) for item in selections
            )

    def _select_in_document(
        self,
        document: _VoiceLibraryDocument,
        selection: VoiceSelection,
        *,
        verified: set[str] | None = None,
    ) -> VoiceBinding:
        checksums = _selected_checksums(selection.source_sha256s)
        identity, display_role, display_variant = self._binding_identity(
            selection.role, selection.variant_key, document
        )
        current = document["bindings"].get(identity)
        if selection.expected_binding is not None and not _binding_matches(
            current, selection.expected_binding
        ):
            raise VoiceLibraryError("Voice binding changed. Rebuild the voice plan.")
        if selection.only_if_unbound and current is not None:
            return _to_binding(current)
        binding = _binding_document(
            display_role,
            display_variant,
            selection.route,
            checksums,
            selection.source_id,
            _provenance(
                selection.method,
                selection.evidence,
                selection.algorithm,
                selection.timestamp,
            ),
        )
        _copy_selected_alternatives(document, identity, display_role, checksums)
        for checksum in checksums:
            if verified is None or checksum not in verified:
                self._validate_blob(checksum)
        document["bindings"][identity] = binding
        return _to_binding(binding)

    def binding_rollback(self) -> VoiceBindingRollback:
        """Create a token for rolling back later writes without erasing a peer."""
        return VoiceBindingRollback()

    def rollback_bindings(self, rollback: VoiceBindingRollback) -> bool:
        """Restore only roles still holding this operation's last write."""
        return self._replace_bindings(rollback._expected, rollback._before)

    def matches_revisions(self, revisions: dict[str, str]) -> bool:
        bindings = self._read_document()["bindings"]
        return all(
            _binding_revision(bindings.get(key)) == value
            for key, value in revisions.items()
        )

    def publish_draft(
        self, draft: VoiceBindingDraft, before_write: Callable[[], None]
    ) -> None:
        """Check the original roles under the library lock before journaling."""
        self._replace_bindings(draft._before, draft._expected, before_write)

    def _replace_bindings(
        self,
        original: dict[str, _BindingDocument | None],
        replacement: dict[str, _BindingDocument | None],
        before_write: Callable[[], None] | None = None,
    ) -> bool:
        if not original:
            return True
        with self._edit() as document:
            matched = True
            for identity, expected in original.items():
                if (
                    self._binding_identity(identity.removesuffix(":"), None, document)[
                        0
                    ]
                    != identity
                ):
                    matched = False
                    continue
                if not _binding_matches(document["bindings"].get(identity), expected):
                    matched = False
                    continue
                updated = replacement[identity]
                if updated is None:
                    document["bindings"].pop(identity, None)
                else:
                    _validate_binding(
                        identity, updated, document["alternatives"].get(identity, {})
                    )
                    document["bindings"][identity] = deepcopy(updated)
            if before_write is not None:
                if not matched:
                    raise VoiceLibraryError(
                        "Saved voice changed. Reopen the voice editor."
                    )
                before_write()
        return matched

    def binding(
        self, role: str, *, variant_key: str | None = None
    ) -> VoiceBinding | None:
        document = self._read_document()
        identity, _role, _variant = self._binding_identity(role, variant_key, document)
        raw = document["bindings"].get(identity)
        return _to_binding(raw) if raw is not None else None

    def bindings(self) -> tuple[VoiceBinding, ...]:
        return tuple(
            _to_binding(item)
            for _identity, item in sorted(self._read_document()["bindings"].items())
        )

    def archived_bindings(self, role: str | None = None) -> tuple[VoiceBinding, ...]:
        """Return inert historical choices, optionally for one canonical family."""
        document = self._read_document()
        identity = (
            self._binding_identity(role, None, document)[0]
            if role is not None
            else None
        )
        return tuple(
            _to_binding(item)
            for item in document["archived_bindings"]
            if identity is None
            or self._binding_identity(item["role"], item["variant_key"], document)[0]
            == identity
        )

    def reference_paths(self, binding: VoiceBinding) -> tuple[Path, ...]:
        """Validate recorded local WAVs from an active or archived choice."""
        document = self._read_document()
        recorded = {
            item["sha256"]
            for group in document["alternatives"].values()
            for item in group["items"]
        }
        if any(checksum not in recorded for checksum in binding.source_sha256s):
            raise VoiceLibraryError("Voice reference is not recorded in this library")
        return tuple(
            self._validate_blob(checksum) for checksum in binding.source_sha256s
        )

    def clear(
        self,
        role: str,
        *,
        variant_key: str | None = None,
        expected_binding: VoiceBinding | None = None,
        rollback: VoiceBindingRollback | None = None,
    ) -> bool:
        """Remove one explicit decision while keeping its alternatives."""
        with self._edit(rollback) as document:
            identity, _role, _variant = self._binding_identity(
                role, variant_key, document
            )
            current = document["bindings"].get(identity)
            if expected_binding is not None and not _binding_matches(
                current, expected_binding
            ):
                raise VoiceLibraryError(
                    "Voice binding changed. Rebuild the voice plan."
                )
            if identity not in document["bindings"]:
                if isinstance(rollback, VoiceBindingDraft):
                    rollback._before[identity] = rollback._expected[identity] = None
                return False
            document["bindings"].pop(identity)
        return True

    @contextmanager
    def _edit(
        self,
        rollback: VoiceBindingRollback | None = None,
        created_blobs: list[Path] | None = None,
    ) -> Iterator[_VoiceLibraryDocument]:
        """Borrow validated records. Only the maps and changed entries are private."""
        with self._write_transaction():
            before = self._read_document()
            document = before.copy()
            document["bindings"] = before["bindings"].copy()
            document["alternatives"] = before["alternatives"].copy()
            document["person_link_migrations"] = before["person_link_migrations"].copy()
            document["person_aliases"] = before["person_aliases"].copy()
            document["person_link_restores"] = before["person_link_restores"].copy()
            document["archived_bindings"] = before["archived_bindings"].copy()
            try:
                yield document
                # Replaced bindings may contain distinct JSON types that compare
                # equal in Python, e.g. true and 1 in provenance.
                changed = [
                    key
                    for key in before["bindings"].keys() | document["bindings"].keys()
                    if before["bindings"].get(key) is not document["bindings"].get(key)
                ]
                selected = document["bindings"]
                if isinstance(rollback, VoiceBindingDraft):
                    # Reference files and alternatives may be reused independently.
                    # The selected role is part of the outer settings commit.
                    document["bindings"] = before["bindings"]
                    if document != before:
                        self._write(document)
                elif changed or document != before:
                    self._write(document)
            except Exception:
                if created_blobs:
                    self._discard_unpublished_blobs(created_blobs)
                raise
            if rollback is not None:
                for key in changed:
                    old = before["bindings"].get(key)
                    new = selected.get(key)
                    if key not in rollback._before or not _binding_matches(
                        old, rollback._expected[key]
                    ):
                        rollback._before[key] = deepcopy(old)
                    rollback._expected[key] = deepcopy(new)

    @contextmanager
    def _write_transaction(self) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True)
        lock_path = self.root / ".voice-library.lock"
        if lock_path.is_symlink():
            raise VoiceLibraryError("Voice library lock must not be a symlink")
        with _thread_lock(lock_path):
            with exclusive_advisory_lock(lock_path, blocking=True):
                yield

    def _alternative_group(
        self, role: str, *, variant_key: str | None = None
    ) -> _AlternativeGroupDocument | None:
        document = self._read_document()
        identity, _role, _variant = self._role_identity(role, variant_key, document)
        group = document["alternatives"].get(identity)
        if group is None and variant_key is not None:
            raw_identity, _raw_role, _raw_variant = _role_identity(role, variant_key)
            group = document["alternatives"].get(raw_identity)
        return group

    def alternatives(
        self, role: str, *, variant_key: str | None = None
    ) -> tuple[VoiceAlternative, ...]:
        group = self._alternative_group(role, variant_key=variant_key)
        if group is None:
            return ()
        return tuple(
            VoiceAlternative(
                group["role"],
                group["variant_key"],
                item["sha256"],
                self._blob_path(item["sha256"]),
                deepcopy(dict(item["discovery"])),
            )
            for item in group["items"]
        )

    def resolve_source_paths(
        self, role: str, *, variant_key: str | None = None
    ) -> tuple[Path, ...]:
        """Return selected local WAVs in their binding order."""
        binding = self.binding(role, variant_key=variant_key)
        if binding is None:
            return ()
        return tuple(
            self._validate_blob(checksum) for checksum in binding.source_sha256s
        )

    def resolve_source_path(
        self, role: str, *, variant_key: str | None = None
    ) -> Path | None:
        """Return a selected local WAV only when the binding has exactly one."""
        paths = self.resolve_source_paths(role, variant_key=variant_key)
        return paths[0] if len(paths) == 1 else None

    def validate(self) -> None:
        """Check every recorded blob and every binding reference."""
        document = self._read_document()
        checksums = dict.fromkeys(
            item["sha256"]
            for group in document["alternatives"].values()
            for item in group["items"]
        )
        for checksum in checksums:
            self._validate_blob(checksum)

    def link_person(self, canonical_role: str, alias: str) -> None:
        """Share one active choice, preserving the alias choice for unlinking."""
        canonical_identity, canonical_display, _ = _role_identity(canonical_role, None)
        alias_identity, _alias_display, _ = _role_identity(alias, None)
        canonical_key = canonical_identity.removesuffix(":")
        alias_key = alias_identity.removesuffix(":")
        if canonical_key == alias_key:
            raise VoiceLibraryError("Person alias must differ from its canonical role")
        with self._edit() as document:
            existing = document["person_aliases"].get(alias_key)
            if existing == canonical_display:
                return
            if existing is not None:
                raise VoiceLibraryError(
                    "Person alias is already linked to another role"
                )
            if canonical_key in document["person_aliases"]:
                raise VoiceLibraryError("Canonical role must not itself be an alias")
            previous = document["bindings"].get(alias_identity)
            migrations = _person_link_migrations(alias, document)
            _move_linked_voice_data(
                document,
                canonical_display,
                migrations,
                linking=True,
            )
            document["person_aliases"][alias_key] = canonical_display
            document["person_link_migrations"][alias_key] = migrations
            _canonicalize_bindings(document)
            if previous is not None:
                previous = {
                    **previous,
                    "role": canonical_display,
                    "variant_key": _linked_variant_key(alias_key, None),
                }
            document["person_link_restores"][alias_key] = (
                document["archived_bindings"].index(previous)
                if previous is not None
                else None
            )
            _validate_document(document)

    def unlink_person(self, alias: str) -> bool:
        """Remove one explicit story-name alias without changing voice data."""
        identity, display, _ = _role_identity(alias, None)
        with self._edit() as document:
            alias_key = identity.removesuffix(":")
            canonical = document["person_aliases"].get(alias_key)
            if canonical is None:
                return False
            restore_index = document["person_link_restores"][alias_key]
            migrations = [
                {**migration, "role": display}
                if migration.get("role") == alias_key
                else migration
                for migration in document["person_link_migrations"].get(alias_key, ())
            ]
            _move_linked_voice_data(
                document,
                canonical,
                migrations,
                linking=False,
            )
            del document["person_aliases"][alias_key]
            document["person_link_migrations"].pop(alias_key, None)
            document["person_link_restores"].pop(alias_key, None)
            if restore_index is not None:
                document["bindings"][identity] = document["archived_bindings"][
                    restore_index
                ]
            _validate_document(document)
        return True

    def canonical_role(self, role: str) -> str:
        """Return the explicitly linked person name, otherwise the supplied role."""
        document = self._read_document()
        _identity, display_role, _variant = _role_identity(role, None)
        return document["person_aliases"].get(
            normalize_character_name(display_role), display_role
        )

    def person_aliases(self) -> dict[str, str]:
        """Return a copy of explicit story-name links for live voice routing."""
        return dict(self._read_document()["person_aliases"])

    def linked_variant_key(self, role: str) -> str | None:
        """Return the archived pre-link slot for a linked story name."""
        _identity, display_role, _variant = _role_identity(role, None)
        canonical = self.canonical_role(display_role)
        if normalize_character_name(canonical) == normalize_character_name(
            display_role
        ):
            return None
        return f"story-name:{normalize_character_name(display_role)}"

    def copy_to(self, path: str | Path) -> VoiceLibrary:
        """Copy the complete library to a new, unused directory."""
        target = VoiceLibrary(path)
        if target.root.exists():
            raise VoiceLibraryError("Voice library copy destination already exists")
        if self.path.exists():
            with self._write_transaction():
                self.validate()
                shutil.copytree(
                    self.root,
                    target.root,
                    copy_function=partial(copy_regular_file, preserve_metadata=True),
                    # Windows byte-range locks prevent reading the held guard.
                    ignore=lambda directory, _names: (
                        (".voice-library.lock",) if Path(directory) == self.root else ()
                    ),
                )
                if self.path.name != target.path.name:
                    (target.root / self.path.name).replace(target.path)
        return target

    def _read_document(self) -> _VoiceLibraryDocument:
        """Borrow a read-only document. Changes go through _edit."""
        return self._index_read().document

    def _index_signature(self) -> SourceSignature | None:
        signature = reusable_file_signature(self.path)
        if signature is None and self.path.is_symlink():
            raise VoiceLibraryError("Voice library index must not be a symlink")
        return signature

    def _read_index(self) -> tuple[str | None, SourceSignature | None]:
        try:
            with open_regular_text(self.path, encoding="utf-8") as source:
                opened = os.fstat(source.fileno())
                payload = source.read()
                finished = os.fstat(source.fileno())
            signature = self._index_signature()
            # Only skip future reads when the text came from this exact revision.
            if signature is not None and not all(
                signature
                == (
                    info.st_dev,
                    info.st_ino,
                    info.st_mode,
                    info.st_size,
                    info.st_mtime_ns,
                    info.st_ctime_ns,
                )
                for info in (opened, finished)
            ):
                signature = None
            return payload, signature
        except FileNotFoundError:
            return None, None
        except (OSError, UnicodeError) as error:
            raise VoiceLibraryError(f"Unable to read voice library: {error}") from error

    def _index_read(self, retained: _IndexRead | None = None) -> _IndexRead:
        # Serialize cache admission across instances, including the first decode.
        with _INDEX_READS_LOCK:
            try:
                signature = self._index_signature()
            except FileNotFoundError:
                signature = None
            except OSError as error:
                raise VoiceLibraryError(
                    f"Unable to read voice library: {error}"
                ) from error
            previous = _INDEX_READS.get(self.path)
            if (
                previous is not None
                and signature is not None
                and previous.signature == signature
            ):
                _INDEX_READS.move_to_end(self.path)
                return previous
            if (
                retained is not None
                and signature is not None
                and retained.signature == signature
            ):
                return retained
            payload, signature = self._read_index()
            if previous is not None and previous.payload == payload:
                document = previous.document
            elif retained is not None and retained.payload == payload:
                document = retained.document
            else:
                document = self._decode_index(payload)
            current = _IndexRead(payload, signature, document)
            self._cache_index(current)
            return current

    def _cache_index(self, current: _IndexRead) -> None:
        """Admit a read projection under _INDEX_READS_LOCK."""
        _INDEX_READS.pop(self.path, None)
        if len(current.payload or "") <= _INDEX_READS_TEXT_LIMIT:
            _INDEX_READS[self.path] = current
            while (
                len(_INDEX_READS) > _INDEX_READS_LIMIT
                or sum(len(value.payload or "") for value in _INDEX_READS.values())
                > _INDEX_READS_TEXT_LIMIT
            ):
                _INDEX_READS.popitem(last=False)

    def read_snapshot(
        self, previous: VoiceLibraryReadSnapshot | None = None
    ) -> VoiceLibraryReadSnapshot:
        """Reuse a validated read projection while the live index is unchanged."""
        if previous is not None and previous.path != self.path:
            previous = None
        current = self._index_read(previous._index if previous else None)
        if previous is not None and previous._index.payload == current.payload:
            return previous
        return VoiceLibraryReadSnapshot(self, current)

    def _decode_index(self, payload: str | None) -> _VoiceLibraryDocument:
        if payload is None:
            return {
                "version": VOICE_LIBRARY_VERSION,
                "alternatives": {},
                "bindings": {},
                "archived_bindings": [],
                "person_aliases": {},
                "person_link_migrations": {},
                "person_link_restores": {},
            }
        try:
            document = decode_json(payload)
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise VoiceLibraryError(f"Unable to read voice library: {error}") from error
        if _validate_document(document):
            if document["version"] != VOICE_LIBRARY_VERSION:
                upgraded: _VoiceLibraryDocument = {
                    **document,
                    "version": VOICE_LIBRARY_VERSION,
                    "person_aliases": document.get("person_aliases", {}),
                    "person_link_migrations": document.get(
                        "person_link_migrations", _legacy_link_migrations(document)
                    ),
                    "archived_bindings": document.get("archived_bindings", []),
                    "person_link_restores": document.get("person_link_restores", {}),
                }
                previous = {
                    alias: deepcopy(
                        upgraded["bindings"].get(
                            _role_identity(canonical, _linked_variant_key(alias, None))[
                                0
                            ]
                        )
                    )
                    for alias, canonical in upgraded["person_aliases"].items()
                }
                _canonicalize_bindings(upgraded)
                for alias, binding in previous.items():
                    upgraded["person_link_restores"].setdefault(
                        alias,
                        upgraded["archived_bindings"].index(binding)
                        if binding is not None
                        else None,
                    )
                _validate_document(upgraded)
                return upgraded
            return document
        raise VoiceLibraryError("Unsupported voice library document")

    def _binding_identity(
        self, role: object, variant_key: object, document: _VoiceLibraryDocument
    ) -> tuple[str, str, str | None]:
        _identity, display_role, _variant = _role_identity(role, variant_key)
        canonical = document["person_aliases"].get(
            normalize_character_name(display_role), display_role
        )
        return _role_identity(canonical, None)

    def _role_identity(
        self,
        role: object,
        variant_key: object,
        document: _VoiceLibraryDocument,
    ) -> tuple[str, str, str | None]:
        _identity, display_role, _variant = _role_identity(role, None)
        alias_key = normalize_character_name(display_role)
        canonical = document["person_aliases"].get(alias_key)
        if canonical is not None:
            if variant_key in {None, _linked_variant_key(alias_key, None)}:
                return _role_identity(canonical, None)
            raw_identity, raw_role, display_variant = _role_identity(role, variant_key)
            if raw_identity in document["alternatives"]:
                return raw_identity, raw_role, display_variant
            return _role_identity(
                canonical, _linked_variant_key(alias_key, display_variant)
            )
        return _role_identity(display_role, variant_key)

    def _write(self, document: _VoiceLibraryDocument) -> None:
        payload = (
            json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        )
        atomic_write_text(self.path, payload)
        if len(payload) > _INDEX_READS_TEXT_LIMIT:
            return
        with _INDEX_READS_LOCK:
            try:
                # Another writer can replace the index before stat(). Only pin
                # a signature to verified text. Without one, readers compare text.
                signature = self._index_signature()
                if signature is not None:
                    saved, signature = self._read_index()
                    if saved != payload:
                        return
            except OSError, VoiceLibraryError:
                # Publication succeeded. A later reader will report any new error.
                return
            self._cache_index(_IndexRead(payload, signature, document))

    def _blob_path(self, checksum: str) -> Path:
        if self.blobs_path.is_symlink():
            raise VoiceLibraryError("Voice blob directory must not be a symlink")
        return self.blobs_path / f"{checksum}.wav"

    def _store_blob(self, checksum: str, payload: bytes) -> Path:
        destination = self._blob_path(checksum)
        if destination.exists():
            return self._validate_blob(checksum)
        self.blobs_path.mkdir(parents=True, exist_ok=True)
        with atomic_output_path(destination) as staged:
            staged.write_bytes(payload)
        return self._validate_blob(checksum)

    def _link_managed_blob(self, checksum: str, reference: Path) -> bool:
        """Reuse a WAV already admitted by the app's managed importer."""
        try:
            before = reference.stat(follow_symlinks=False)
            if reference.is_junction() or not stat.S_ISREG(before.st_mode):
                raise VoiceLibraryError(
                    "Managed voice reference must be a regular file"
                )
            destination = self._blob_path(checksum)
            if destination.exists() or destination.is_symlink():
                current = destination.stat(follow_symlinks=False)
                if destination.is_junction() or not stat.S_ISREG(current.st_mode):
                    raise VoiceLibraryError("Voice blob is missing or unsafe")
                return True
            self.blobs_path.mkdir(parents=True, exist_ok=True)
            try:
                os.link(reference, destination, follow_symlinks=False)
            except OSError:
                return False
            linked = destination.stat(follow_symlinks=False)
            if (
                not stat.S_ISREG(linked.st_mode)
                or _file_identity(before) != _file_identity(linked)
                or _file_identity(before)
                != _file_identity(reference.stat(follow_symlinks=False))
            ):
                raise VoiceLibraryError("Managed voice reference changed while linked")
            return True
        except OSError as error:
            raise VoiceLibraryError("Unable to link managed voice reference") from error

    def _discard_unpublished_blobs(self, paths: Iterable[Path]) -> None:
        try:
            published = self._read_document()
            recorded = {
                item["sha256"]
                for group in published["alternatives"].values()
                for item in group["items"]
            }
            for path in paths:
                if path.stem not in recorded:
                    path.unlink(missing_ok=True)
        except OSError:
            pass
        except VoiceLibraryError:
            pass

    def _validate_blob(self, checksum: str) -> Path:
        if not is_lowercase_sha256(checksum):
            raise VoiceLibraryError("Voice blob checksum must be lowercase SHA-256")
        path = self._blob_path(checksum)
        if path.is_symlink() or not path.is_file():
            raise VoiceLibraryError(f"Voice blob is missing or unsafe: {checksum}")
        _read_blob_duration(path, checksum)
        return path


def _read_blob_duration(path: Path, checksum: str) -> float | None:
    payload = read_regular_bytes(path)
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise VoiceLibraryError(f"Voice blob checksum failed: {checksum}")
    try:
        with wave.open(io.BytesIO(payload), "rb") as audio:
            rate = audio.getframerate()
            return audio.getnframes() / rate if rate else None
    except (OSError, EOFError, wave.Error) as error:
        raise VoiceLibraryError(f"Voice blob is not a WAV file: {checksum}") from error


@lru_cache(maxsize=512)
def _snapshot_blob_duration(
    path: Path, checksum: str, signature: SourceSignature
) -> float | None:
    duration = _read_blob_duration(path, checksum)
    if reusable_file_signature(path) != signature:
        raise VoiceLibraryError("Voice blob changed during validation")
    return duration


class VoiceLibraryReadSnapshot(VoiceLibrary):
    """One read projection; mutations always go through the live library."""

    def __init__(self, library: VoiceLibrary, index: _IndexRead) -> None:
        self.root, self.path, self.blobs_path = (
            library.root,
            library.path,
            library.blobs_path,
        )
        self._index = index
        self.validated_references: dict[
            Path, tuple[SourceSignature, str, float | None]
        ] = {}
        self._recorded = {
            item["sha256"]
            for group in index.document["alternatives"].values()
            for item in group["items"]
        }

    def _read_document(self) -> _VoiceLibraryDocument:
        return self._index.document

    def has_same_routing(self, other: VoiceLibraryReadSnapshot) -> bool:
        return (
            self._index.document["bindings"],
            self._index.document["archived_bindings"],
            self._index.document["person_aliases"],
        ) == (
            other._index.document["bindings"],
            other._index.document["archived_bindings"],
            other._index.document["person_aliases"],
        )

    @contextmanager
    def _write_transaction(self) -> Iterator[None]:
        raise VoiceLibraryError("Voice library snapshot is read-only")
        yield

    def reference_paths(self, binding: VoiceBinding) -> tuple[Path, ...]:
        if any(checksum not in self._recorded for checksum in binding.source_sha256s):
            raise VoiceLibraryError("Voice reference is not recorded in this library")
        paths = []
        for checksum in binding.source_sha256s:
            path = self._blob_path(checksum)
            try:
                signature = reusable_file_signature(path)
            except FileNotFoundError:
                signature = None
            if signature is None:
                self._validate_blob(checksum)
            else:
                duration = _snapshot_blob_duration(path, checksum, signature)
                self.validated_references[path] = signature, checksum, duration
            paths.append(path)
        return tuple(paths)

    def has_recorded_reference(self, checksum: str) -> bool:
        """Skip rediscovery of stored alternatives. Selection verifies their bytes."""
        if checksum not in self._recorded:
            return False
        try:
            mode = self._blob_path(checksum).lstat().st_mode
        except FileNotFoundError:
            return False
        if not stat.S_ISREG(mode):
            raise VoiceLibraryError(f"Voice blob is missing or unsafe: {checksum}")
        return True

    def recorded_checksums(
        self, role: str, *, variant_key: str | None = None
    ) -> set[str]:
        group = self._alternative_group(role, variant_key=variant_key)
        return {item["sha256"] for item in group["items"]} if group else set()


def _role_identity(role: object, variant_key: object) -> tuple[str, str, str | None]:
    if not isinstance(role, str) or not (display_role := role.strip()):
        raise VoiceLibraryError("Voice role is required")
    normalized_role = normalize_character_name(display_role)
    if not normalized_role:
        raise VoiceLibraryError("Voice role must contain letters or numbers")
    if variant_key is not None and (
        not isinstance(variant_key, str) or not variant_key.strip()
    ):
        raise VoiceLibraryError("Voice variant key must be non-empty text")
    display_variant = variant_key.strip() if variant_key is not None else None
    normalized_variant = normalize_character_name(display_variant or "")
    if display_variant is not None and not normalized_variant:
        raise VoiceLibraryError("Voice variant key must contain letters or numbers")
    return f"{normalized_role}:{normalized_variant}", display_role, display_variant


def _family_alternatives(
    document: _VoiceLibraryDocument, role: str
) -> Iterator[_AlternativeGroupDocument]:
    canonical = normalize_character_name(role)
    for group in document["alternatives"].values():
        group_role = document["person_aliases"].get(
            normalize_character_name(group["role"]), group["role"]
        )
        if normalize_character_name(group_role) == canonical:
            yield group


def _append_alternatives(
    document: _VoiceLibraryDocument,
    identity: str,
    role: str,
    variant: str | None,
    additions: list[_AlternativeItemDocument],
) -> None:
    group = document["alternatives"].get(identity)
    if group is None:
        group = {"role": role, "variant_key": variant, "items": []}
    document["alternatives"][identity] = {
        **group,
        "items": sorted(
            chain(group["items"], additions), key=lambda item: item["sha256"]
        ),
    }


def _copy_selected_alternatives(
    document: _VoiceLibraryDocument, target: str, role: str, checksums: tuple[str, ...]
) -> None:
    if not checksums:
        return
    missing = set(checksums)
    current = document["alternatives"].get(target)
    if current is not None:
        missing.difference_update(item["sha256"] for item in current["items"])
        if not missing:
            return
    additions = []
    for group in _family_alternatives(document, role):
        if group is current:
            continue
        for item in group["items"]:
            if item["sha256"] in missing:
                additions.append(item)
                missing.remove(item["sha256"])
                if not missing:
                    _append_alternatives(document, target, role, None, additions)
                    return
    raise VoiceLibraryError("Selected voice is not an alternative for this role")


def _timestamp_order(value: str) -> tuple[bool, str]:
    try:
        timestamp = datetime.fromisoformat(value)
        if timestamp.tzinfo is not None:
            return True, timestamp.astimezone(UTC).isoformat()
    except ValueError, OverflowError:
        pass
    return False, value


def _canonicalize_bindings(document: _VoiceLibraryDocument) -> None:
    archived_slots = {
        _role_identity(
            document["person_aliases"][alias], migration["linked_variant_key"]
        )[0]
        for alias, migrations in document["person_link_migrations"].items()
        for migration in migrations
    }
    candidates: dict[str, list[tuple[str, _BindingDocument]]] = {}
    for identity, binding in sorted(document["bindings"].items()):
        canonical = document["person_aliases"].get(
            normalize_character_name(binding["role"]), binding["role"]
        )
        target, _role, _variant = _role_identity(canonical, None)
        if identity != target and binding not in document["archived_bindings"]:
            document["archived_bindings"].append(binding)
        # Linked story-name slots are archives, even if the canonical role is unbound.
        if identity in archived_slots:
            continue
        candidates.setdefault(target, []).append((identity, binding))
    active: dict[str, _BindingDocument] = {}
    for target, choices in candidates.items():
        _source, chosen = max(
            choices,
            key=lambda item: (
                item[0] == target,
                item[1]["provenance"]["method"] == "manual",
                _timestamp_order(item[1]["provenance"]["timestamp"]),
                item[0],
            ),
        )
        canonical = document["person_aliases"].get(
            normalize_character_name(chosen["role"]), chosen["role"]
        )
        _copy_selected_alternatives(
            document, target, canonical, tuple(chosen["source_sha256s"])
        )
        active[target] = {**chosen, "role": canonical, "variant_key": None}
    document["bindings"] = active


def _remember_linked_variant(
    document: _VoiceLibraryDocument, role: str, variant_key: str | None
) -> None:
    alias_key = normalize_character_name(role)
    if alias_key in document["person_aliases"] and variant_key is not None:
        linked_key = _linked_variant_key(alias_key, variant_key)
        migrations = document["person_link_migrations"][alias_key]
        if not any(item["linked_variant_key"] == linked_key for item in migrations):
            document["person_link_migrations"][alias_key] = [
                *migrations,
                {
                    "role": role,
                    "variant_key": variant_key,
                    "linked_variant_key": linked_key,
                },
            ]


def _person_link_migrations(
    alias: str, document: _VoiceLibraryDocument
) -> list[dict[str, object]]:
    alias_key = normalize_character_name(alias)
    variants: dict[tuple[str, str | None], dict[str, object]] = {}
    for values in (
        document["alternatives"].values(),
        document["bindings"].values(),
        document["archived_bindings"],
    ):
        for value in values:
            role = value["role"]
            variant_key = value["variant_key"]
            if normalize_character_name(role) != alias_key:
                continue
            variants[(role, variant_key)] = {
                "role": role,
                "variant_key": variant_key,
                "linked_variant_key": _linked_variant_key(alias_key, variant_key),
            }
    variants.setdefault(
        (alias, None),
        {
            "role": alias,
            "variant_key": None,
            "linked_variant_key": _linked_variant_key(alias_key, None),
        },
    )
    return list(variants.values())


def _legacy_link_migrations(document: object) -> dict[str, list[dict[str, object]]]:
    if not isinstance(document, dict):
        return {}
    aliases = document.get("person_aliases", {})
    if not isinstance(aliases, dict):
        return {}
    return {
        alias: [
            {
                "role": alias,
                "variant_key": None,
                "linked_variant_key": _linked_variant_key(alias, None),
            }
        ]
        for alias in aliases
        if isinstance(alias, str)
    }


def _linked_variant_key(alias: str, variant_key: str | None) -> str:
    suffix = "" if variant_key is None else f":{normalize_character_name(variant_key)}"
    return f"story-name:{normalize_character_name(alias)}{suffix}"


def _move_linked_voice_data(
    document: _VoiceLibraryDocument,
    canonical_role: str,
    migrations: Iterable[dict[str, object]],
    *,
    linking: bool,
) -> None:
    moves: list[tuple[str, str, str, str | None]] = []
    for migration in migrations:
        role = migration.get("role")
        variant_key = migration.get("variant_key")
        linked_variant_key = migration.get("linked_variant_key")
        if (
            not isinstance(role, str)
            or variant_key is not None
            and not isinstance(variant_key, str)
            or not isinstance(linked_variant_key, str)
        ):
            raise VoiceLibraryError("Voice library person link migration is invalid")
        source_identity, _source_role, _source_variant = _role_identity(
            role, variant_key
        )
        target_identity, _target_role, _target_variant = _role_identity(
            canonical_role, linked_variant_key
        )
        if linking:
            moves.append(
                (source_identity, target_identity, canonical_role, linked_variant_key)
            )
        else:
            moves.append((target_identity, source_identity, role, variant_key))
    _move_voice_groups(document["alternatives"], moves)
    _move_voice_groups(document["bindings"], moves)
    for index, archived in enumerate(document["archived_bindings"]):
        identity, _role, _variant = _role_identity(
            archived["role"], archived["variant_key"]
        )
        for source, _target, role, variant_key in moves:
            if identity == source:
                document["archived_bindings"][index] = {
                    **archived,
                    "role": role,
                    "variant_key": variant_key,
                }
                break


def _move_voice_groups(
    groups: dict[str, _VoiceGroup],
    moves: Iterable[tuple[str, str, str, str | None]],
) -> None:
    for source, target, role, variant_key in moves:
        if source not in groups:
            continue
        if target in groups:
            raise VoiceLibraryError("Person link would merge existing voice data")
        value = copy(groups.pop(source))
        value["role"] = role
        value["variant_key"] = variant_key
        groups[target] = value


def _read_reference(
    reference: str | Path, *, expected_sha256: str | None = None
) -> bytes:
    path = Path(reference).expanduser()
    if path.suffix.casefold() not in supported_audio_extensions:
        raise VoiceLibraryError(f"Unsupported voice reference format: {path.suffix}")
    if path.is_symlink():
        raise VoiceLibraryError("Voice reference must not be a symlink")
    try:
        before = path.stat(follow_symlinks=False)
        descriptor = open_regular_candidate(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0),
        )
    except OSError as error:
        raise VoiceLibraryError(f"Unable to open voice reference: {path}") from error
    with cleanup_on_exit(
        lambda: os.close(descriptor), description="Voice reference descriptor cleanup"
    ):
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode):
            raise VoiceLibraryError("Voice reference must be a regular file")
        payload = b"".join(iter(lambda: os.read(descriptor, 1024 * 1024), b""))
        finished = os.fstat(descriptor)
        current = path.stat(follow_symlinks=False)
        if _file_identity(opened) != _file_identity(finished):
            raise VoiceLibraryError("Voice reference descriptor changed while read")
        if _file_identity(before) != _file_identity(current):
            raise VoiceLibraryError("Voice reference path changed while read")
        if _CROSS_STAT_IDENTITY_RELIABLE and _file_identity(opened) != _file_identity(
            before
        ):
            raise VoiceLibraryError("Voice reference path and descriptor disagree")
        if len(payload) != opened.st_size:
            raise VoiceLibraryError("Voice reference read was incomplete")
    if (
        expected_sha256 is not None
        and hashlib.sha256(payload).hexdigest() != expected_sha256
    ):
        raise VoiceLibraryError(
            "Selected voice reference changed. Reopen the voice editor."
        )
    if path.suffix.casefold() != ".wav":
        import numpy as np
        import soundfile as sf

        try:
            samples, sample_rate = sf.read(
                io.BytesIO(payload), dtype="float32", always_2d=True
            )
        except (RuntimeError, TypeError, ValueError) as error:
            raise VoiceLibraryError("Voice reference could not be decoded") from error
        if samples.size == 0 or sample_rate <= 0 or not np.isfinite(samples).all():
            raise VoiceLibraryError("Voice reference contains invalid audio")
        output = io.BytesIO()
        sf.write(
            output,
            samples.mean(axis=1, dtype=np.float64),
            sample_rate,
            format="WAV",
            subtype="PCM_16",
        )
        return output.getvalue()
    try:
        with wave.open(io.BytesIO(payload), "rb"):
            pass
    except (EOFError, wave.Error) as error:
        raise VoiceLibraryError("Voice reference is not a WAV file") from error
    return payload


def _file_identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def _provenance(
    method: object, evidence: object | None, algorithm: object, timestamp: object
) -> _ProvenanceDocument:
    if not _is_provenance_method(method):
        raise VoiceLibraryError("Voice provenance method must be automatic or manual")
    if algorithm is not None and (
        not isinstance(algorithm, str) or not algorithm.strip()
    ):
        raise VoiceLibraryError("Voice algorithm must be non-empty text")
    if timestamp is not None and (
        not isinstance(timestamp, str) or not timestamp.strip()
    ):
        raise VoiceLibraryError("Voice timestamp must be non-empty text")
    try:
        safe_evidence: object = json.loads(json.dumps(evidence))
    except (TypeError, ValueError) as error:
        raise VoiceLibraryError("Voice evidence must be JSON data") from error
    return {
        "method": method,
        "evidence": safe_evidence,
        "algorithm": algorithm.strip() if algorithm else None,
        "timestamp": timestamp or datetime.now(UTC).isoformat(),
    }


def _binding_document(
    role: str,
    variant_key: str | None,
    route: VoiceRoute,
    source_sha256s: tuple[str, ...],
    source_id: str | None,
    provenance: _ProvenanceDocument,
) -> _BindingDocument:
    _validate_route_source(route, source_sha256s, source_id)
    return {
        "role": role,
        "variant_key": variant_key,
        "route": route,
        "source_sha256s": list(source_sha256s),
        "source_id": source_id,
        "provenance": provenance,
    }


def _validate_route_source(
    route: object,
    source_sha256s: tuple[str, ...],
    source_id: object,
) -> None:
    if not _is_voice_route(route):
        raise VoiceLibraryError("Voice route must be voice, narrator, or live-fallback")
    if route == "voice":
        if bool(source_sha256s) == (source_id is not None):
            raise VoiceLibraryError("Voice route requires exactly one source")
        if source_id is not None and (
            not isinstance(source_id, str) or not source_id.strip()
        ):
            raise VoiceLibraryError("External voice source ID must be non-empty text")
    elif source_sha256s or source_id is not None:
        raise VoiceLibraryError(f"{route} route cannot have a voice source")


def _is_voice_route(value: object) -> TypeGuard[VoiceRoute]:
    return isinstance(value, str) and value in _ROUTES


def _is_provenance_method(
    value: object,
) -> TypeGuard[Literal["automatic", "manual"]]:
    return isinstance(value, str) and value in {"automatic", "manual"}


def _to_binding(raw: _BindingDocument) -> VoiceBinding:
    return VoiceBinding(
        raw["role"],
        raw["variant_key"],
        raw["route"],
        tuple(raw["source_sha256s"]),
        raw["source_id"],
        deepcopy(dict(raw["provenance"])),
    )


def _binding_matches(
    current: _BindingDocument | None, expected: _BindingDocument | VoiceBinding | None
) -> bool:
    """Guard edits and undo against a peer changing even the JSON type of evidence."""
    if current is None or expected is None:
        return current is expected
    if isinstance(expected, VoiceBinding):
        if _to_binding(current) != expected:
            return False
        provenance: object = expected.provenance
    else:
        if current != expected:
            return False
        provenance = expected["provenance"]
    return json.dumps(current["provenance"], sort_keys=True) == json.dumps(
        provenance, sort_keys=True
    )


def _selected_checksums(source_sha256s: Iterable[str]) -> tuple[str, ...]:
    values = tuple(source_sha256s)
    if any(not is_lowercase_sha256(value) for value in values):
        raise VoiceLibraryError("Voice source checksum must be lowercase SHA-256")
    if len(set(values)) != len(values):
        raise VoiceLibraryError("Voice source checksums must be unique")
    return values


def _validate_document(document: object) -> TypeGuard[_VoiceLibraryDocument]:
    if (
        not isinstance(document, dict)
        or type(document.get("version")) is not int
        or document.get("version") not in _VOICE_LIBRARY_VERSIONS
    ):
        raise VoiceLibraryError("Unsupported voice library document")
    alternatives = document.get("alternatives")
    bindings = document.get("bindings")
    if not isinstance(alternatives, dict) or not isinstance(bindings, dict):
        raise VoiceLibraryError("Voice library requires alternatives and bindings")
    aliases = _validate_person_aliases(document)
    _validate_person_link_migrations(document, aliases)
    for identity, group in alternatives.items():
        _validate_alternative_group(identity, group)
    for identity, binding in bindings.items():
        _validate_binding(identity, binding, alternatives.get(identity, {}))
        if document["version"] == VOICE_LIBRARY_VERSION and (
            binding["variant_key"] is not None
            or normalize_character_name(binding["role"]) in aliases
        ):
            raise VoiceLibraryError("Active voice bindings must use canonical roles")
    archives = _validate_archived_bindings(document, alternatives)
    _validate_person_link_restores(document, aliases, archives)
    return True


def _validate_archived_bindings(
    document: dict[object, object], alternatives: dict[object, object]
) -> list[dict[str, object]]:
    archives = document.get("archived_bindings", [])
    if not isinstance(archives, list) or (
        document["version"] == VOICE_LIBRARY_VERSION
        and "archived_bindings" not in document
    ):
        raise VoiceLibraryError("Voice library archived bindings are invalid")
    for archived in archives:
        if not isinstance(archived, dict):
            raise VoiceLibraryError("Voice library archived binding is invalid")
        identity, _role, _variant = _role_identity(
            archived.get("role"), archived.get("variant_key")
        )
        _validate_binding(identity, archived, alternatives.get(identity, {}))
    return archives


def _validate_person_link_restores(
    document: dict[object, object],
    aliases: dict[object, object],
    archives: list[dict[str, object]],
) -> None:
    restores = document.get("person_link_restores")
    if restores is not None or document["version"] == VOICE_LIBRARY_VERSION:
        if not isinstance(restores, dict) or set(restores) != set(aliases):
            raise VoiceLibraryError("Voice library person link restores are invalid")
        for alias, index in restores.items():
            if index is None:
                continue
            if type(index) is not int or not 0 <= index < len(archives):
                raise VoiceLibraryError("Voice library person link restore is invalid")
            binding = archives[index]
            expected, _role, _variant = _role_identity(
                aliases[alias], _linked_variant_key(alias, None)
            )
            if _role_identity(binding["role"], binding["variant_key"])[0] != expected:
                raise VoiceLibraryError("Voice library person link restore is invalid")


def _validate_person_aliases(document: dict[object, object]) -> dict[object, object]:
    aliases = document.get("person_aliases", {})
    if (
        document["version"] in (3, VOICE_LIBRARY_VERSION)
        and "person_aliases" not in document
    ) or not isinstance(aliases, dict):
        raise VoiceLibraryError("Voice library person aliases are invalid")
    for alias, canonical in aliases.items():
        if (
            not isinstance(alias, str)
            or not alias
            or normalize_character_name(alias) != alias
            or not isinstance(canonical, str)
            or not canonical.strip()
            or not normalize_character_name(canonical)
            or normalize_character_name(canonical) == alias
        ):
            raise VoiceLibraryError("Voice library person alias is invalid")
    if any(
        normalize_character_name(canonical) in aliases for canonical in aliases.values()
    ):
        raise VoiceLibraryError("Voice library person aliases must not form a chain")
    return aliases


def _validate_person_link_migrations(
    document: dict[object, object], aliases: dict[object, object]
) -> None:
    if "person_link_migrations" in document or document["version"] in (
        3,
        VOICE_LIBRARY_VERSION,
    ):
        migrations = document.get("person_link_migrations")
        if not isinstance(migrations, dict) or set(migrations) != set(aliases):
            raise VoiceLibraryError("Voice library person link migrations are invalid")
        for alias, values in migrations.items():
            if not isinstance(values, list) or not values:
                raise VoiceLibraryError(
                    "Voice library person link migration is invalid"
                )
            for value in values:
                if not isinstance(value, dict) or set(value) != {
                    "role",
                    "variant_key",
                    "linked_variant_key",
                }:
                    raise VoiceLibraryError(
                        "Voice library person link migration is invalid"
                    )
                role = value["role"]
                variant_key = value["variant_key"]
                linked_variant_key = value["linked_variant_key"]
                if (
                    not isinstance(role, str)
                    or normalize_character_name(role) != alias
                    or variant_key is not None
                    and not isinstance(variant_key, str)
                    or linked_variant_key != _linked_variant_key(alias, variant_key)
                ):
                    raise VoiceLibraryError(
                        "Voice library person link migration is invalid"
                    )
                _role_identity(role, variant_key)


def _validate_alternative_group(identity: object, group: object) -> None:
    if (
        not isinstance(group, dict)
        or not {"role", "variant_key", "items"} <= group.keys()
        or not isinstance(group.get("items"), list)
    ):
        raise VoiceLibraryError("Invalid voice alternative inventory")
    expected, _role, _variant = _role_identity(
        group.get("role"), group.get("variant_key")
    )
    if identity != expected:
        raise VoiceLibraryError("Voice alternative role identity is invalid")
    checksums = [
        item.get("sha256") for item in group["items"] if isinstance(item, dict)
    ]
    if len(checksums) != len(group["items"]):
        raise VoiceLibraryError("Voice alternatives must have unique checksums")
    if any(not is_lowercase_sha256(checksum) for checksum in checksums):
        raise VoiceLibraryError("Voice alternative checksum is invalid")
    if len(set(checksums)) != len(checksums):
        raise VoiceLibraryError("Voice alternatives must have unique checksums")
    for item in group["items"]:
        _validate_provenance(item.get("discovery"))


def _validate_binding(identity: object, binding: object, group: object) -> None:
    if (
        not isinstance(binding, dict)
        or not {
            "role",
            "variant_key",
            "route",
            "source_sha256s",
            "source_id",
            "provenance",
        }
        <= binding.keys()
    ):
        raise VoiceLibraryError("Invalid voice binding")
    expected, _role, _variant = _role_identity(
        binding.get("role"), binding.get("variant_key")
    )
    if identity != expected:
        raise VoiceLibraryError("Voice binding role identity is invalid")
    raw_checksums = binding.get("source_sha256s")
    if (
        not isinstance(raw_checksums, list)
        or any(not is_lowercase_sha256(checksum) for checksum in raw_checksums)
        or len(set(raw_checksums)) != len(raw_checksums)
    ):
        raise VoiceLibraryError("Voice binding checksums are invalid")
    _validate_route_source(
        binding.get("route"),
        tuple(raw_checksums),
        binding.get("source_id"),
    )
    if not isinstance(group, dict):
        raise VoiceLibraryError("Invalid voice alternative inventory")
    items = group.get("items", [])
    if not isinstance(items, list):
        raise VoiceLibraryError("Invalid voice alternative inventory")
    available = {item["sha256"] for item in items if isinstance(item, dict)}
    if any(checksum not in available for checksum in raw_checksums):
        raise VoiceLibraryError(
            "Voice binding source is not an alternative for its role"
        )
    _validate_provenance(binding.get("provenance"))


def _validate_provenance(value: object) -> TypeGuard[_ProvenanceDocument]:
    if not isinstance(value, dict) or set(value) != {
        "method",
        "evidence",
        "algorithm",
        "timestamp",
    }:
        raise VoiceLibraryError("Voice provenance is invalid")
    timestamp = value.get("timestamp")
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise VoiceLibraryError("Voice provenance timestamp is invalid")
    _provenance(
        value.get("method"),
        value.get("evidence"),
        value.get("algorithm"),
        timestamp,
    )
    return True


__all__ = [
    "VOICE_LIBRARY_VERSION",
    "VoiceAlternative",
    "VoiceBinding",
    "VoiceBindingDraft",
    "VoiceBindingRollback",
    "VoiceLibrary",
    "VoiceLibraryError",
    "VoiceSelection",
    "voice_binding_matches_references",
    "voice_binding_original_references",
    "voice_binding_original_source_id",
]
