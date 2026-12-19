"""Shared atomic publication primitives for authoritative authoring outputs."""

from __future__ import annotations

import ctypes
import errno
import os
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from vntts.cleanup import temporary_directory
from vntts.path_safety import PathChecks
from vntts.path_safety import no_replace_destination as no_replace_destination

if TYPE_CHECKING:
    from vntts.authoring.generation_lease import GenerationLease


class AtomicPublicationError(RuntimeError):
    """Raised when the platform cannot provide no-replace publication."""


@contextmanager
def publication_errors(error_type: type[Exception]) -> Iterator[None]:
    """Translate publication failures without changing staging or cleanup."""
    try:
        yield
    except (OSError, AtomicPublicationError) as error:
        raise error_type(str(error)) from error


@contextmanager
def staged_directory(parent: str | Path, *, prefix: str) -> Iterator[Path]:
    """Yield a temporary publication directory and always clean leftovers."""
    with temporary_directory(
        prefix=prefix, dir=parent, description="Publication staging cleanup"
    ) as directory:
        yield Path(directory).resolve()


@contextmanager
def generation_publication_leases(
    sources: Iterable[tuple[str | Path, str]],
    *,
    process_checker: Callable[[object], bool],
) -> Iterator[tuple[GenerationLease, ...]]:
    """Hold generation leases for a stable, deadlock-free source set."""
    from vntts.authoring.generation_lease import GenerationLease

    normalized = sorted(
        {(Path(output).resolve(), queue_sha256) for output, queue_sha256 in sources},
        key=lambda item: str(item[0]),
    )
    with ExitStack() as stack:
        leases = tuple(
            stack.enter_context(
                GenerationLease(
                    output,
                    queue_sha256,
                    process_checker=process_checker,
                )
            )
            for output, queue_sha256 in normalized
        )
        yield leases


def publish_single_base_successor(
    staging: Path,
    destination: Path,
    base_directory: Path,
    queue_sha256: str,
    snapshots: Iterable[tuple[Path, str]],
    *,
    label: str,
    publish_label: str,
    error_type: type[Exception],
) -> None:
    """Publish one immutable successor while its source authority is stable."""
    from vntts.authoring.generation_lease import BulkGenerationError, process_is_alive
    from vntts.document_identity import file_sha256

    # The caller can reach the workspace through an alias (e.g. a system
    # temporary directory). Only paths inside the workspace must be canonical.
    canonical_base = base_directory.resolve()
    paths = PathChecks()
    output = base_directory / "generated-audio"
    try:
        with generation_publication_leases(
            ((output, queue_sha256),), process_checker=process_is_alive
        ) as leases:
            if any(output.rglob("*.partial.wav")):
                raise error_type(f"{label} base became active")
            for path, digest in snapshots:
                expected = canonical_base / path.relative_to(base_directory)
                if (
                    not paths.is_canonical_file(path, expected=expected)
                    or file_sha256(path, error_type=OSError) != digest
                ):
                    raise error_type(f"{label} authority changed before publication")
            leases[0].assert_owned()
            try:
                rename_directory_no_replace(staging, destination)
            except (AtomicPublicationError, OSError) as error:
                raise error_type(
                    f"Unable to publish {publish_label} workspace: {error}"
                ) from error
            leases[0].mark_committed()
    except BulkGenerationError as error:
        raise error_type(str(error)) from error


def rename_directory_no_replace(source: str | Path, destination: str | Path) -> None:
    """Atomically rename a staged directory without replacing a destination."""
    source = Path(source)
    destination = Path(destination)
    source_bytes = os.fsencode(source)
    destination_bytes = os.fsencode(destination)
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        renamex_np = libc.renamex_np
        renamex_np.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        renamex_np.restype = ctypes.c_int
        result = renamex_np(source_bytes, destination_bytes, 0x00000004)
    elif sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is None:
            raise AtomicPublicationError(
                "Atomic no-replace directory publication is unavailable on this Linux runtime"
            )
        renameat2.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        renameat2.restype = ctypes.c_int
        result = renameat2(-100, source_bytes, -100, destination_bytes, 1)
    elif os.name == "nt":
        try:
            os.rename(source, destination)
        except FileExistsError as error:
            raise AtomicPublicationError(
                f"Publication destination already exists: {destination}"
            ) from error
        return
    else:
        raise AtomicPublicationError(
            f"Atomic no-replace directory publication is unsupported on {sys.platform}"
        )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number in {errno.EEXIST, errno.ENOTEMPTY}:
        raise AtomicPublicationError(
            f"Publication destination already exists: {destination}"
        )
    if error_number in {errno.ENOSYS, errno.ENOTSUP}:
        raise AtomicPublicationError(
            "Atomic no-replace directory publication is unavailable on this filesystem"
        )
    raise OSError(error_number, os.strerror(error_number), str(destination))


__all__ = [
    "AtomicPublicationError",
    "generation_publication_leases",
    "no_replace_destination",
    "publication_errors",
    "publish_single_base_successor",
    "rename_directory_no_replace",
    "staged_directory",
]
