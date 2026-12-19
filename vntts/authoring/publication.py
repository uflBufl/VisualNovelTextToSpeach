"""Shared atomic publication primitives for authoritative authoring outputs."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from vntts.directory_publication import (
    AtomicPublicationError,
    rename_directory_no_replace,
)
from vntts.path_safety import PathChecks

if TYPE_CHECKING:
    from vntts.authoring.generation_lease import GenerationLease


@contextmanager
def publication_errors(error_type: type[Exception]) -> Iterator[None]:
    """Translate publication failures without changing staging or cleanup."""
    try:
        yield
    except (OSError, AtomicPublicationError) as error:
        raise error_type(str(error)) from error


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
    from vntts.authoring.generation_lease import BulkGenerationError
    from vntts.document_identity import file_sha256
    from vntts.process_status import process_is_alive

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


__all__ = [
    "generation_publication_leases",
    "publication_errors",
    "publish_single_base_successor",
]
