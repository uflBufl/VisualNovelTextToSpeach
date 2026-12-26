"""Compare first and repeat file operations on Windows storage."""

import argparse
import json
import os
import stat
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from time import perf_counter

from vntts.document_identity import sha256_file
from vntts.path_safety import copy_regular_file


def _source_stat(path: Path, option: str) -> os.stat_result:
    message = f"{option} must point to an accessible regular file"
    try:
        info = path.stat()
    except OSError:
        raise ValueError(message) from None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(message)
    return info


def _temp_root() -> Path:
    root = Path(gettempdir()).resolve(strict=True)
    if sys.platform == "win32":
        import ctypes

        drive_type = ctypes.WinDLL("kernel32").GetDriveTypeW
        drive_type.argtypes = [ctypes.c_wchar_p]
        drive_type.restype = ctypes.c_uint
        if drive_type(root.anchor) not in {2, 3, 6}:  # Removable, fixed, or RAM disk.
            raise ValueError("Set TEMP to a directory on a local writable drive")
    return root


def _seconds(operation: Callable[[], object]) -> float:
    start = perf_counter()
    operation()
    return perf_counter() - start


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure first and repeat SHA-256 reads and copies to local temp.",
        epilog=(
            "Choose separate, unchanged files on the same local volume or network "
            "share. Cache state is unverified. Use a local system temporary directory."
        ),
    )
    parser.add_argument(
        "--storage",
        choices=("local", "network"),
        required=True,
        help="label for the source storage",
    )
    parser.add_argument("--read", type=Path, required=True, metavar="FILE")
    parser.add_argument("--copy", type=Path, required=True, metavar="FILE")
    args = parser.parse_args(argv)

    try:
        read_info = _source_stat(args.read, "--read")
        copy_info = _source_stat(args.copy, "--copy")
        if os.path.samestat(read_info, copy_info):
            raise ValueError("--read and --copy must point to different files")
        if read_info.st_dev != copy_info.st_dev:
            raise ValueError("--read and --copy must use the same volume or share")

        with TemporaryDirectory(prefix="vntts-storage-", dir=_temp_root()) as temp:
            read = partial(sha256_file, args.read)
            report = {
                "storage": args.storage,
                "read": {
                    "bytes": read_info.st_size,
                    "first_seconds": _seconds(read),
                    "repeat_seconds": _seconds(read),
                },
                "copy": {
                    "bytes": copy_info.st_size,
                    "first_seconds": _seconds(
                        partial(copy_regular_file, args.copy, Path(temp) / "first")
                    ),
                    "repeat_seconds": _seconds(
                        partial(copy_regular_file, args.copy, Path(temp) / "repeat")
                    ),
                },
            }
    except ValueError as error:
        parser.error(str(error))
    except OSError as error:
        code = getattr(error, "winerror", None) or error.errno
        parser.error(f"Storage check failed (OS error {code}). Check inputs and TEMP.")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
