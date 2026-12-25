"""Conservative cleanup for extractor-owned voice-candidate directories."""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from stat import S_ISDIR
from threading import Lock, RLock

from vntts.advisory_lock import AdvisoryLockBusyError, exclusive_advisory_lock
from vntts.directory_publication import (
    AtomicPublicationError,
    rename_directory_no_replace,
)
from vntts.json_types import decode_json
from vntts.path_safety import open_regular_binary

_JOB_ID = re.compile(r"[0-9a-f]{24}")
_PACK_ID = re.compile(r"pack-[0-9a-f]{24}")
_MAX_JOBS = 512
_MAX_PACKS_PER_JOB = 64
_MAX_REFERENCE_DOCUMENT_BYTES = 4 * 1024 * 1024
_MAX_CANDIDATE_TREE_ENTRIES = 4 * 1024
_MAX_DELETIONS = 8
_ACTIVE_CLAIM = re.compile(r"\.active-[0-9]+\.guard")
_RETIRED_CANDIDATE = re.compile(r"\.retired-[0-9a-f]{24}-([0-9a-f]+)-([0-9a-f]+)")
_GC_GUARD = ".voice-candidate-gc.guard"

# Kept module-visible so tests can release process-lifetime claims before a
# temporary directory is removed.
_candidate_claims = ExitStack()
_claimed_paths: set[Path] = set()
_claims_lock = RLock()
_root_guard_lock = Lock()


class _VoiceCandidateCacheGuard:
    def __init__(self, root: Path) -> None:
        self.root = root

    def claim(self, manifest_path: str | Path) -> None:
        _claim_candidate(self.root, manifest_path)


@contextmanager
def voice_candidate_cache_guard(
    candidate_root: str | Path, *, blocking: bool = True
) -> Iterator[_VoiceCandidateCacheGuard]:
    """Serialize candidate extraction/claiming with cache collection."""
    root = Path(candidate_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    if _unsafe(root):
        raise ValueError("Voice candidate root must not be a symlink")
    root = root.resolve(strict=True)
    with (
        _thread_root_lock(root, blocking=blocking),
        exclusive_advisory_lock(root / _GC_GUARD, blocking=blocking),
    ):
        yield _VoiceCandidateCacheGuard(root)


def claim_voice_candidate_cache(
    candidate_root: str | Path, manifest_path: str | Path
) -> None:
    """Keep an extracted candidate cache alive until this process exits."""
    with voice_candidate_cache_guard(candidate_root) as guard:
        guard.claim(manifest_path)


def prune_obsolete_voice_candidate_caches(
    candidate_root: str | Path,
    job_root: str | Path,
    *,
    protected_paths: Iterable[str | Path] = (),
) -> tuple[Path, ...]:
    """Delete at most eight unreferenced extractor cache directories.

    A read error, malformed reference, symlink, or unexpected cache layout makes
    this a no-op.  ``protected_paths`` covers manifests still held in memory.
    """
    try:
        root = Path(candidate_root).expanduser()
        jobs = Path(job_root).expanduser()
        if _unsafe(root) or not root.is_dir() or _unsafe(jobs):
            return ()
        with voice_candidate_cache_guard(root, blocking=False) as guard:
            root = guard.root
            candidates = _candidate_directories(root)
            if not candidates:
                return ()
            signatures = {directory: _signature(directory) for directory in candidates}
            if any(signature is None for signature in signatures.values()):
                return ()
            if not all(_safe_candidate_tree(directory) for directory in candidates):
                return ()
            referenced = _candidate_references(root, jobs, candidates, protected_paths)
            if referenced is None or any(
                _signature(directory) != signatures[directory]
                for directory in candidates
            ):
                return ()

            removed: list[Path] = []
            for directory in candidates:
                if directory.name in referenced or len(removed) == _MAX_DELETIONS:
                    continue
                if not _remove_candidate(directory, signatures[directory]):
                    return tuple(removed)
                removed.append(directory)
            return tuple(removed)
    except AdvisoryLockBusyError, OSError, ValueError, RuntimeError:
        return ()


def _candidate_references(
    root: Path,
    jobs: Path,
    candidates: tuple[Path, ...],
    protected_paths: Iterable[str | Path],
) -> set[str] | None:
    referenced = _protected_candidates(root, protected_paths)
    active = _active_candidate_claims(candidates)
    if active is None:
        return None
    references = _references_in_jobs(root, jobs)
    if references is None:
        return None
    return referenced | active | references


def _remove_candidate(directory: Path, signature: tuple[int, int, int] | None) -> bool:
    if signature is None or _signature(directory) != signature:
        return False
    try:
        if _JOB_ID.fullmatch(directory.name):
            device, inode, _mtime = signature
            if not inode:
                return False
            retired = directory.with_name(
                f".retired-{directory.name}-{device:x}-{inode:x}"
            )
            # A partial rmtree can remove the manifest before reaching a locked file.
            # Retire the verified directory before deleting any of its contents.
            rename_directory_no_replace(directory, retired)
            if _signature(retired) != signature:
                rename_directory_no_replace(retired, directory)
                return False
            directory = retired
        elif not _matches_retired_identity(directory, signature):
            return False
        shutil.rmtree(directory)
    except AtomicPublicationError, OSError:
        return False
    return True


def _claim_candidate(root: Path, manifest_path: str | Path) -> None:
    manifest = Path(manifest_path).expanduser()
    if _unsafe(manifest) or _unsafe(manifest.parent):
        raise ValueError("Voice candidate manifest must not be a symlink")
    manifest = manifest.resolve(strict=True)
    try:
        relative = manifest.relative_to(root)
    except ValueError as error:
        raise ValueError(
            "Voice candidate manifest is outside its cache root"
        ) from error
    if (
        len(relative.parts) != 2
        or relative.name != "manifest.json"
        or _unsafe(manifest)
        or _unsafe(manifest.parent)
        or not manifest.is_file()
    ):
        raise ValueError("Voice candidate manifest has an unexpected layout")
    claim = manifest.parent / f".active-{os.getpid()}.guard"
    if _unsafe(claim):
        raise ValueError("Voice candidate claim must not be a symlink")
    with _claims_lock:
        if claim in _claimed_paths:
            return
        _candidate_claims.enter_context(exclusive_advisory_lock(claim, blocking=True))
        _claimed_paths.add(claim)
        _candidate_claims.callback(_claimed_paths.discard, claim)


def _active_candidate_claims(candidates: Iterable[Path]) -> set[str] | None:
    active: set[str] = set()
    for directory in candidates:
        try:
            claims = tuple(
                path
                for path in directory.iterdir()
                if _ACTIVE_CLAIM.fullmatch(path.name)
            )
        except OSError:
            return None
        for claim in claims:
            if _unsafe(claim) or not claim.is_file():
                return None
            try:
                with exclusive_advisory_lock(claim, blocking=False):
                    pass
            except AdvisoryLockBusyError:
                active.add(directory.name)
            except OSError:
                return None
    return active


@contextmanager
def _thread_root_lock(root: Path, *, blocking: bool) -> Iterator[None]:
    if not _root_guard_lock.acquire(blocking=blocking):
        raise AdvisoryLockBusyError(str(root))
    try:
        yield
    finally:
        _root_guard_lock.release()


def _candidate_directories(root: Path) -> tuple[Path, ...] | None:
    candidates: list[Path] = []
    for path in root.iterdir():
        if _unsafe(path):
            return None
        if _RETIRED_CANDIDATE.fullmatch(path.name):
            if _matches_retired_identity(path, _signature(path)):
                candidates.append(path)
            continue
        # Narrator preview caches use a different identity and may be open in
        # another voice picker; only the story-candidate cache is reclaimable.
        if not path.is_dir() or not _JOB_ID.fullmatch(path.name):
            continue
        manifest = path / "manifest.json"
        if _unsafe(manifest) or not manifest.is_file():
            return None
        candidates.append(path)
    return tuple(
        sorted(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name))
    )


def _protected_candidates(root: Path, paths: Iterable[str | Path]) -> set[str]:
    protected: set[str] = set()
    for value in paths:
        path = Path(value).expanduser()
        for base in (root, None):
            candidate = _candidate_for_path(root, path, base=base)
            if candidate is not None:
                protected.add(candidate)
    return protected


def _bounded_directory_entries(directory: Path, limit: int) -> tuple[Path, ...] | None:
    found: list[Path] = []
    with os.scandir(directory) as entries:
        for entry in entries:
            if len(found) == limit:
                return None
            found.append(Path(entry.path))
    return tuple(found)


def _references_in_jobs(root: Path, jobs: Path) -> set[str] | None:
    if not jobs.exists():
        return set()
    if not jobs.is_dir():
        return None
    directories = _bounded_directory_entries(jobs, _MAX_JOBS)
    if directories is None:
        return None
    references = _references_in_catalog(root, jobs)
    if references is None:
        return None
    for directory in directories:
        if _unsafe(directory):
            return None
        if not directory.is_dir() or not _JOB_ID.fullmatch(directory.name):
            continue
        found = _references_in_job(root, directory)
        if found is None:
            return None
        references.update(found)
    return references


def _references_in_catalog(root: Path, jobs: Path) -> set[str] | None:
    from vntts.prepared_audio.catalog import PreparationCatalog

    references: set[str] = set()
    try:
        plans = PreparationCatalog(jobs, owned_root=True).plan_documents()
        for document in plans:
            job_id = document.get("job_id")
            if not isinstance(job_id, str) or _JOB_ID.fullmatch(job_id) is None:
                return None
            for value in _strings(document):
                candidate = _candidate_for_path(
                    root, Path(value).expanduser(), base=jobs / job_id
                )
                if candidate is not None:
                    references.add(candidate)
    except OSError, ValueError:
        return None
    return references


def _references_in_job(root: Path, directory: Path) -> set[str] | None:
    references: set[str] = set()
    for path in _pack_manifests(directory):
        if path is None or _unsafe(path):
            return None
        if not path.exists():
            continue
        found = _references_in_document(root, path)
        if found is None:
            return None
        references.update(found)
    return references


def _pack_manifests(job_directory: Path) -> Iterator[Path | None]:
    packs = job_directory / "game-packs"
    if _unsafe(packs):
        yield None
        return
    if not packs.exists():
        return
    if not packs.is_dir():
        yield None
        return
    directories = _bounded_directory_entries(packs, _MAX_PACKS_PER_JOB)
    if directories is None:
        yield None
        return
    for directory in directories:
        if (
            _unsafe(directory)
            or not directory.is_dir()
            or not _PACK_ID.fullmatch(directory.name)
        ):
            yield None
            return
        yield directory / "game-pack.json"


def _references_in_document(root: Path, path: Path) -> set[str] | None:
    if _unsafe(path) or not path.is_file():
        return None
    try:
        with open_regular_binary(path) as source:
            raw = source.read(_MAX_REFERENCE_DOCUMENT_BYTES + 1)
        if len(raw) > _MAX_REFERENCE_DOCUMENT_BYTES:
            return None
        payload = raw.decode("utf-8")
        document = decode_json(payload)
    except OSError, UnicodeError, json.JSONDecodeError:
        return None
    references: set[str] = set()
    for value in _strings(document):
        candidate = _candidate_for_path(
            root, Path(value).expanduser(), base=path.parent
        )
        if candidate is not None:
            references.add(candidate)
    return references


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _candidate_for_path(
    root: Path, path: Path, *, base: Path | None = None
) -> str | None:
    if "\x00" in str(path):
        raise ValueError("Candidate reference path contains a null byte")
    if not path.is_absolute() and base is not None:
        path = base / path
    resolved = path.resolve(strict=False)
    try:
        relative = resolved.relative_to(root)
    except ValueError:
        return None
    return relative.parts[0] if relative.parts else None


def _safe_candidate_tree(directory: Path) -> bool:
    pending = [directory]
    entries = 0
    while pending:
        current = pending.pop()
        if _unsafe(current):
            return False
        paths = _bounded_directory_entries(
            current, _MAX_CANDIDATE_TREE_ENTRIES - entries
        )
        if paths is None:
            return False
        entries += len(paths)
        for path in paths:
            if _unsafe(path):
                return False
            if S_ISDIR(path.stat(follow_symlinks=False).st_mode):
                pending.append(path)
    return True


def _signature(path: Path) -> tuple[int, int, int] | None:
    try:
        if _unsafe(path):
            return None
        status = path.stat(follow_symlinks=False)
    except OSError:
        return None
    if not S_ISDIR(status.st_mode):
        return None
    return status.st_dev, status.st_ino, status.st_mtime_ns


def _matches_retired_identity(
    path: Path, signature: tuple[int, int, int] | None
) -> bool:
    retired = _RETIRED_CANDIDATE.fullmatch(path.name)
    if retired is None or signature is None:
        return False
    device, inode = (int(part, 16) for part in retired.groups())
    return bool(inode) and signature[:2] == (device, inode)


def _unsafe(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


atexit.register(_candidate_claims.close)


__all__ = [
    "claim_voice_candidate_cache",
    "prune_obsolete_voice_candidate_caches",
    "voice_candidate_cache_guard",
]
