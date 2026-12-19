"""On-demand accounting and restart-time cleanup of managed Stories audio."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from vntts.application_directories import (
    data_folder_control_directory,
    get_local_data_directory,
)
from vntts.audio.store import SharedAudioStore
from vntts.data_folder import _read_record, _write_record, data_folder_move_needed
from vntts.path_safety import open_regular_text, read_regular_bytes
from vntts.pregeneration.jobs.catalog import PreparationCatalog

_REQUEST = "audio-cleanup.json"
_ROLLBACK = "audio-cleanup-rollback.json"
_JOBS = Path("pregeneration/jobs")
_OBJECTS = _JOBS / "audio-store" / "objects"
_RETIRED = Path(".retired-audio")
_CACHES = {
    "retired": (
        "Unfinished cleanup",
        "Files left after an interrupted cleanup",
        _RETIRED,
    ),
    "live": ("Live speech cache", "Speech from Reading", Path("audio-cache")),
    "previews": (
        "Voice previews",
        "Generated samples for auditions",
        Path("pregeneration/voice-auditions"),
    ),
    "synthesis": (
        "Generation cache",
        "Reusable speech data",
        _JOBS / "synthesis-cache",
    ),
}


def format_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    value = float(size)
    for unit in ("KiB", "MiB", "GiB"):
        value /= 1024
        if value < 1024:
            return f"{value:.1f} {unit}"
    return f"{value / 1024:.1f} TiB"


@dataclass(frozen=True)
class StorageItem:
    key: str
    title: str
    detail: str
    contents: tuple[str, ...]
    size: int
    paths: tuple[Path, ...]
    fingerprint: str


@dataclass(frozen=True)
class StorageReport:
    items: tuple[StorageItem, ...]
    categories: dict[str, int]
    # One physical file can have paths in several jobs and the shared WAV store.
    releasable: dict[frozenset[str], int]
    objects: dict[frozenset[str], set[str]]
    skipped: int

    def reclaimable(self, selected: set[str]) -> int:
        return sum(
            size for owners, size in self.releasable.items() if owners <= selected
        )

    def selection(self, selected: set[str]) -> dict[str, str]:
        return {row.key: row.fingerprint for row in self.items if row.key in selected}


@dataclass
class _Group:
    title: str
    detail: str
    paths: list[Path] = field(default_factory=list)
    # Inputs are visited before packs, so the selected story comes before
    # earlier stories carried over from a previous pack.
    chapters: dict[str, None] = field(default_factory=dict)
    titles: dict[str, None] = field(default_factory=dict)
    size: int = 0
    blocked: bool = False
    digest: hashlib._Hash = field(default_factory=hashlib.sha256)

    def observe(self, path: Path, info: os.stat_result) -> None:
        self.digest.update(
            repr(
                (
                    str(path),
                    info.st_dev,
                    info.st_ino,
                    info.st_size,
                    info.st_mtime_ns,
                    info.st_ctime_ns,
                    info.st_nlink,
                )
            ).encode()
        )

    def read_chapters(self, path: Path) -> None:
        # Use the actual packaged index. Incremental packs may include earlier
        # stories that are absent from this job's original selection.
        with open_regular_text(path, encoding="utf-8") as stream:
            metadata = json.loads(stream.readline())
            names = {
                c["collection_id"]: c["title"] for c in metadata.get("collections", ())
            }
            found = False
            for raw in stream:
                row = json.loads(raw)
                if row.get("record_type") != "line":
                    continue
                found = True
                name = names.get(row.get("collection_id")) or self.title
                self.titles[name] = None
                episode = row.get("episode_title") or f"Chapter {row['chapter']}"
                self.chapters[f"{name} · {episode}"] = None
        if not found:
            raise ValueError("Empty story index")


def _safe_directory(root: Path, relative: Path) -> bool:
    path = root
    for part in relative.parts:
        path /= part
        if (
            path.is_symlink()
            or path.is_junction()
            or not path.is_dir()
            or path.is_mount()
        ):
            return False
    return True


def _groups(root: Path) -> dict[str, _Group]:
    groups = {}
    for key, (title, detail, path) in _CACHES.items():
        if _safe_directory(root, path):
            groups[key] = _Group(title, detail, [path])
    if not _safe_directory(root, _JOBS):
        return groups
    catalog = PreparationCatalog(root / _JOBS)
    for key, game, version_date, inputs in catalog.audio_storage_jobs():
        folder = _JOBS / key
        if not re.fullmatch("[0-9a-f]{24}", key) or not _safe_directory(root, folder):
            continue
        group = _Group(game, f"{game} · {version_date}")
        try:
            for identity in sorted(inputs):
                if not re.fullmatch("[0-9a-f]{64}", identity):
                    raise ValueError("Invalid input identity")
                output = folder / f"generation-output-{identity[:16]}"
                if (root / output).exists(follow_symlinks=False):
                    source = folder / f"generation-input-{identity[:16]}"
                    if not _safe_directory(root, source) or not _safe_directory(
                        root, output
                    ):
                        raise ValueError("Linked story data")
                    index = root / source / "story-index.jsonl"
                    if index.is_symlink():
                        raise ValueError("Linked story index")
                    group.observe(index.relative_to(root), index.lstat())
                    group.read_chapters(index)
                    group.paths.append(output)
            packs = folder / "game-packs"
            if (root / packs).exists(follow_symlinks=False):
                if not _safe_directory(root, packs):
                    raise ValueError("Linked story packs")
                for pack in sorted((root / packs).iterdir()):
                    if not re.fullmatch("pack-[0-9a-f]{24}", pack.name):
                        continue
                    relative = pack.relative_to(root)
                    if not _safe_directory(root, relative / "story"):
                        raise ValueError("Invalid story pack")
                    manifest = pack / "game-pack.json"
                    index = pack / "story" / "story-index.jsonl"
                    if manifest.is_symlink() or index.is_symlink():
                        raise ValueError("Linked story pack")
                    info = json.loads(read_regular_bytes(manifest))[
                        "vntts.self-service"
                    ]
                    if (
                        info["job_id"] != key
                        or info["generation_input_identity"] not in inputs
                        or not re.fullmatch("[0-9a-f]{64}", info["identity"])
                        or pack.name != f"pack-{info['identity'][:24]}"
                    ):
                        raise ValueError("Unregistered story pack")
                    group.read_chapters(index)
                    group.paths.append(relative)
        except OSError, ValueError, KeyError, TypeError, AttributeError:
            group.blocked = True
        if group.paths or group.blocked:
            groups[key] = group
    return groups


@dataclass
class _Links:
    size: int
    count: int
    owners: set[str] = field(default_factory=set)
    seen: int = 0
    digest: str | None = None
    protected: bool = False
    category: str = ""


def _category(path: Path) -> str:
    return {
        "models": "Models",
        "moss-runtime": "Speech runtime",
        "game-content": "Imported game data",
        "voice-library": "Voices",
        "voice-packs": "Voices",
        "reading-diagnostics": "Diagnostics",
        "ocr-diagnostics": "Diagnostics",
        "pregeneration": "Story data",
    }.get(path.parts[0], "Other data")


def _raise(error: OSError) -> None:
    raise error


def inspect_storage(root: Path) -> StorageReport:
    if not root.exists():
        return StorageReport((), {}, {}, {}, 0)
    groups = _groups(root)
    targets = {path: key for key, group in groups.items() for path in group.paths}
    linked: dict[tuple[int, int], _Links] = {}
    sizes: Counter[str] = Counter()
    releasable: Counter[frozenset[str]] = Counter()
    objects: dict[frozenset[str], set[str]] = {}
    owners: dict[Path, str] = {}
    for directory, folders, files in root.walk(on_error=_raise, follow_symlinks=False):
        relative = directory.relative_to(root)
        key = targets.get(relative, owners.get(relative.parent))
        if key:
            owners[relative] = key
            groups[key].observe(relative, directory.lstat())
        folders.sort()
        for name in folders[:]:
            if (directory / name).is_junction() or (directory / name).is_mount():
                folders.remove(name)
                if key:
                    groups[key].blocked = True
        for name in sorted(files):
            path = relative / name
            info = (directory / name).lstat()
            if key:
                if not stat.S_ISREG(info.st_mode) or name == ".generation-lease.json":
                    groups[key].blocked = True
                groups[key].observe(path, info)
            if not stat.S_ISREG(info.st_mode):
                continue
            if info.st_nlink > 1 and info.st_ino:
                inode = info.st_dev, info.st_ino
                links = linked.setdefault(inode, _Links(info.st_size, info.st_nlink))
                links.seen += 1
                if not links.category:
                    links.category = _category(path)
                if key:
                    links.owners.add(key)
                elif path.parent == _OBJECTS and re.fullmatch(
                    r"[a-f0-9]{64}\.wav", name
                ):
                    if links.digest:
                        links.protected = True
                    links.digest = path.stem
                else:
                    links.protected = True
                continue
            if key:
                groups[key].size += info.st_size
                if info.st_nlink == 1:
                    releasable[frozenset({key})] += info.st_size
            sizes[
                "Audio caches"
                if key in _CACHES
                else "Story audio"
                if key
                else _category(path)
            ] += info.st_size
    for links in linked.values():
        if links.owners - _CACHES.keys():
            sizes["Story audio"] += links.size
        elif links.owners:
            sizes["Audio caches"] += links.size
        else:
            sizes[links.category] += links.size
        for key in links.owners:
            groups[key].size += links.size
        if links.protected or not links.owners or links.count != links.seen:
            continue
        scope = frozenset(links.owners)
        releasable[scope] += links.size
        if links.digest:
            objects.setdefault(scope, set()).add(links.digest)
    items = []
    for key, group in groups.items():
        if group.blocked or not group.size:
            continue
        title = group.title
        if group.titles:
            title = next(iter(group.titles))
            if len(group.titles) > 1:
                title += f" + {len(group.titles) - 1} more"
        items.append(
            StorageItem(
                key,
                title,
                group.detail,
                tuple(group.chapters),
                group.size,
                tuple(group.paths),
                group.digest.hexdigest(),
            )
        )
    return StorageReport(
        tuple(sorted(items, key=lambda row: -row.size)),
        dict(sizes),
        dict(releasable),
        objects,
        sum(group.blocked for group in groups.values()),
    )


def cleanup_recovery_pending() -> bool:
    return (data_folder_control_directory() / _ROLLBACK).exists(follow_symlinks=False)


def cleanup_pending() -> bool:
    return (
        cleanup_recovery_pending()
        or (data_folder_control_directory() / _REQUEST).is_file()
    )


def scheduled_cleanup() -> dict[str, str]:
    return _read_record(_REQUEST)


def cancel_cleanup() -> None:
    (data_folder_control_directory() / _REQUEST).unlink(missing_ok=True)


def schedule_cleanup(report: StorageReport, selected: set[str]) -> None:
    request = report.selection(selected)
    if not request or request.keys() != selected:
        raise ValueError("Select saved audio to remove.")
    if data_folder_move_needed():
        raise ValueError(
            "Finish or undo the data folder move before scheduling cleanup."
        )
    if cleanup_pending():
        raise ValueError("Undo the scheduled cleanup before making a new selection.")
    _write_record(_REQUEST, request)


def _restore_staged(staged: dict[Path, Path]) -> None:
    for source, target in reversed(staged.items()):
        # A newer recording may already occupy the original path. Leave the old
        # copy under "Unfinished cleanup" rather than replacing the new one.
        if source.exists(follow_symlinks=False):
            continue
        target.rename(source)
    (data_folder_control_directory() / _ROLLBACK).unlink()


def _recover_cleanup(root: Path) -> None:
    """Undo uncommitted moves only. A journal never authorizes deletion."""
    record = _read_record(_ROLLBACK)
    if not record or not _safe_directory(root, _RETIRED):
        raise ValueError("Cannot recover the interrupted audio cleanup.")
    caches = {
        path.as_posix() for key, (_, _, path) in _CACHES.items() if key != "retired"
    }
    jobs = set()
    staged = {}
    for name, value in record.items():
        if name not in caches:
            match = re.fullmatch(
                r"pregeneration/jobs/([a-f0-9]{24})/"
                r"(?:generation-output-[a-f0-9]{16}|game-packs/pack-[a-f0-9]{24})",
                name,
            )
            if not match:
                raise ValueError("Invalid audio cleanup source.")
            jobs.add(match[1])
        token, _, identity = value.partition(":")
        if not re.fullmatch("[a-f0-9]{32}", token):
            raise ValueError("Invalid audio cleanup destination.")
        source, target = root / name, root / _RETIRED / token
        if not _safe_directory(root, source.parent.relative_to(root)):
            raise ValueError("Audio cleanup source directory changed.")
        try:
            info = target.lstat()
        except FileNotFoundError:
            # The move never ran or a previous recovery already reversed it.
            if not _safe_directory(root, Path(name)):
                raise ValueError(
                    "Both original and retired audio are unavailable."
                ) from None
            continue
        if (
            not _safe_directory(root, _RETIRED / token)
            or identity != f"{info.st_dev}:{info.st_ino}"
        ):
            raise ValueError("Retired audio directory changed during cleanup.")
        staged[source] = target
    if (
        jobs
        and len(staged) == len(record)
        and PreparationCatalog(root / _JOBS).audio_cleanup_committed(jobs)
    ):
        # Already committed. The remaining files are visible for explicit retry.
        (data_folder_control_directory() / _ROLLBACK).unlink()
        return
    _restore_staged(staged)


def apply_pending_cleanup() -> None:
    """Run once under the desktop storage lock, before any audio consumers start."""
    if cleanup_recovery_pending():
        _recover_cleanup(get_local_data_directory())
        return
    if not cleanup_pending():
        return
    try:
        request = scheduled_cleanup()
    finally:
        cancel_cleanup()
    root = get_local_data_directory()
    report = inspect_storage(root)
    selected = set(request)
    if not selected or report.selection(selected) != request:
        raise ValueError(
            "Saved audio changed since you scheduled cleanup. Nothing was removed. "
            "Review your selection in Manage storage."
        )
    # Rebuild every target from the current catalog. No path in the request
    # can direct a deletion. Retire whole sets before releasing any recordings.
    # Keep interrupted removals visible for an explicit retry. The staging
    # area is on the data volume, including after a data-folder move.
    retired = root / _RETIRED
    retired.mkdir(exist_ok=True)
    if not _safe_directory(root, _RETIRED):
        raise ValueError("The audio cleanup folder is unavailable.")
    moves = {
        relative: uuid4().hex
        for item in report.items
        if item.key in selected and item.key != "retired"
        for relative in item.paths
    }
    record = {}
    for relative, token in moves.items():
        if not _safe_directory(root, relative):
            raise ValueError("Saved audio moved during cleanup.")
        info = (root / relative).lstat()
        record[relative.as_posix()] = f"{token}:{info.st_dev}:{info.st_ino}"
    if record:
        _write_record(_ROLLBACK, record)
    staged: dict[Path, Path] = {}
    try:
        for relative, token in moves.items():
            source, target = root / relative, retired / token
            if not _safe_directory(root, relative):
                raise ValueError("Saved audio moved during cleanup.")
            source.rename(target)
            staged[source] = target
        PreparationCatalog(root / _JOBS).mark_audio_cleared(selected - _CACHES.keys())
    except Exception:
        if record:
            _restore_staged(staged)
        raise
    if record:
        (data_folder_control_directory() / _ROLLBACK).unlink()
    if "retired" in selected:
        shutil.rmtree(retired)
    else:
        for target in staged.values():
            shutil.rmtree(target)
    objects = frozenset(
        digest
        for owners, digests in report.objects.items()
        if owners <= selected
        for digest in digests
    )
    if objects and _safe_directory(root, _OBJECTS):
        SharedAudioStore(root / _OBJECTS.parent).discard_unlinked(objects)
