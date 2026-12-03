"""Move app-owned storage before desktop services open their files."""

import json
import logging
import os
import shutil
import stat
import sys
from collections.abc import Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from uuid import uuid4

from durable_file import atomic_write_bytes

from vntts.application_directories import (
    data_folder_control_directory,
    default_data_directory,
    get_local_data_directory,
)
from vntts.authoring.advisory_lock import exclusive_advisory_lock
from vntts.path_safety import copy_regular_file, read_regular_bytes

logger = logging.getLogger(__name__)


def desktop_storage_lock() -> AbstractContextManager[None]:
    return exclusive_advisory_lock(data_folder_control_directory() / "desktop.lock")


def relocation_crash_log() -> Path:
    return data_folder_control_directory() / "fatal-crashes.log"


def _read_record(name: str) -> dict[str, str]:
    try:
        value: object = json.loads(
            read_regular_bytes(data_folder_control_directory() / name)
        )
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict) or any(
        not isinstance(key, str) or not isinstance(item, str)
        for key, item in value.items()
    ):
        raise ValueError("Invalid data folder request.")
    return value


def _write_record(name: str, record: dict[str, str]) -> None:
    atomic_write_bytes(
        data_folder_control_directory() / name, json.dumps(record).encode()
    )


def get_pending_data_folder_move() -> Path | None:
    value = _read_record("pending.json").get("destination")
    return Path(value) if value else None


def cancel_data_folder_move() -> None:
    (data_folder_control_directory() / "pending.json").unlink(missing_ok=True)


def data_folder_move_needed() -> bool:
    return (
        get_pending_data_folder_move() is not None
        or (data_folder_control_directory() / "move.json").is_file()
    )


def data_folder_available() -> bool:
    default = default_data_directory()
    return not _is_redirect(default) or default.is_dir()


def _require_empty_folder(destination: Path, source: Path) -> None:
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("Choose a folder outside the current data folder.")
    control = data_folder_control_directory().resolve()
    if destination.is_relative_to(control) or control.is_relative_to(destination):
        raise ValueError("Choose a different folder.")
    if not destination.is_dir() or next(destination.iterdir(), None) is not None:
        raise ValueError("Choose an existing empty folder.")


def request_data_folder_move(destination: Path) -> None:
    destination = destination.resolve(strict=True)
    _require_empty_folder(destination, get_local_data_directory())
    _write_record("pending.json", {"destination": str(destination)})


def _entries(root: Path) -> Iterator[tuple[Path, os.stat_result]]:
    for directory, folders, files in root.walk(on_error=_raise, follow_symlinks=False):
        for name in folders[:]:
            if (directory / name).is_junction():
                folders.remove(name)
                files.append(name)
        for name in files:
            path = directory / name
            yield path, path.lstat()


def _raise(error: OSError) -> None:
    raise error


def data_folder_size(root: Path) -> int:
    seen: set[tuple[int, int]] = set()
    size = 0
    for _path, info in _entries(root):
        if not stat.S_ISREG(info.st_mode):
            continue
        key = (info.st_dev, info.st_ino)
        if info.st_ino and key in seen:
            continue
        if info.st_nlink > 1:
            seen.add(key)
        size += info.st_size
    return size


def _copy_folder(source: Path, staging: Path) -> None:
    links: dict[tuple[int, int], Path] = {}

    def copy_file(src: str, dst: str) -> str:
        info = os.stat(src)
        key = (info.st_dev, info.st_ino)
        if info.st_nlink > 1 and info.st_ino:
            if key in links:
                os.link(links[key], dst)
                return dst
            links[key] = Path(dst)
        copy_regular_file(src, dst, preserve_metadata=True)
        return dst

    def ignore(directory: str, names: list[str]) -> list[str]:
        # Copying a junction would traverse another storage owner.
        for name in names:
            if (Path(directory) / name).is_junction():
                raise OSError("The data folder contains a directory junction.")
        return []

    shutil.copytree(
        source, staging, symlinks=True, copy_function=copy_file, ignore=ignore
    )


def _is_redirect(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _make_redirect(path: Path, target: Path) -> None:
    if sys.platform == "win32":
        from _winapi import CreateJunction

        CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


def _unlink_redirect(path: Path) -> None:
    if path.is_junction():
        path.rmdir()
    elif path.is_symlink():
        path.unlink()


def _remember_previous_folder(source: Path) -> None:
    history = data_folder_control_directory() / "previous-folders.json"
    try:
        roots: list[str] = json.loads(read_regular_bytes(history))
    except FileNotFoundError:
        roots = []
    if str(source) not in roots:
        atomic_write_bytes(history, json.dumps([str(source), *roots]).encode())


def _finish_interrupted_move() -> None:
    record = _read_record("move.json")
    if not record:
        return
    anchor = default_data_directory()
    source = Path(record["source"])
    destination = Path(record["destination"])
    backup = Path(record["backup"])
    previous_anchor = Path(record["previous_anchor"])
    next_anchor = Path(record["next_anchor"])
    redirect = Path(record["redirect"])
    staging = Path(record["staging"])

    committed = _is_redirect(anchor) and anchor.resolve() == destination
    if committed:
        _remember_previous_folder(source)
        cancel_data_folder_move()
        if backup.exists():
            shutil.rmtree(backup)
    else:
        if backup.exists():
            _unlink_redirect(source)
            backup.rename(source)
        if _is_redirect(previous_anchor):
            previous_anchor.rename(anchor)
        # A published copy may have acquired user files before recovery.
        (destination / record["marker"]).unlink(missing_ok=True)
    for alias in (previous_anchor, next_anchor, redirect):
        _unlink_redirect(alias)
    if staging.exists():
        shutil.rmtree(staging)
    if committed:
        (destination / record["marker"]).unlink(missing_ok=True)
    (data_folder_control_directory() / "move.json").unlink()


def apply_pending_data_folder_move() -> None:
    """Apply a scheduled move while holding the desktop storage lock."""
    _finish_interrupted_move()
    destination = get_pending_data_folder_move()
    if destination is None:
        return
    default = default_data_directory()
    anchor = default.parent.resolve() / default.name
    source = get_local_data_directory()
    if _is_redirect(anchor) and not anchor.is_dir():
        raise OSError("Reconnect the drive containing the current data folder.")
    _require_empty_folder(destination, source)
    source.mkdir(parents=True, exist_ok=True)
    if data_folder_size(source) > shutil.disk_usage(destination).free:
        raise OSError("The selected folder has insufficient free space.")
    token = f".vntts-move-{uuid4().hex}"
    backup = source.with_name(token + "-backup")
    previous_anchor = anchor.with_name(token + "-previous")
    next_anchor = anchor.with_name(token + "-next")
    redirect = source.with_name(token + "-redirect")
    staging = destination.with_name(token + "-copy")
    _write_record(
        "move.json",
        {
            "source": str(source),
            "destination": str(destination),
            "backup": str(backup),
            "previous_anchor": str(previous_anchor),
            "next_anchor": str(next_anchor),
            "redirect": str(redirect),
            "staging": str(staging),
            "marker": token,
        },
    )
    try:
        _make_redirect(next_anchor, destination)
        if source != anchor:
            _make_redirect(redirect, anchor)
        _copy_folder(source, staging)
        (staging / token).touch(exist_ok=False)
        _require_empty_folder(destination, source)
        if sys.platform == "win32":
            destination.rmdir()
        staging.rename(destination)
        source.rename(backup)
        if source != anchor:
            redirect.rename(source)
            anchor.rename(previous_anchor)
        next_anchor.rename(anchor)
    except OSError, ValueError:
        _finish_interrupted_move()
        raise
    try:
        _finish_interrupted_move()
    except OSError:
        logger.exception("Unable to remove the previous data folder after the move")
