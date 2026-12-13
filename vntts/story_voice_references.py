"""Share immutable reference WAVs while keeping Stories' manifest paths stable."""

from __future__ import annotations

import argparse
import logging
import os
import re
import stat
from collections import defaultdict
from collections.abc import Iterable, Iterator, Set
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from vntts.application_directories import get_local_data_directory
from vntts.audio_store import link_shared_audio
from vntts.document_identity import is_lowercase_sha256, sha256_file


def _redirected(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _shared_path(jobs: Path, checksum: str) -> Path:
    objects = jobs / "voice-reference-objects"
    if _redirected(objects):
        raise OSError(
            f"Voice reference store redirects to another directory: {objects}"
        )
    return objects / f"{checksum}.wav"


def _verify(path: Path, checksum: str) -> None:
    if _redirected(path) or sha256_file(path) != checksum:
        raise OSError(f"Unexpected voice reference content: {path}")


def catalog_reference_exists(jobs: Path, path: Path, checksum: str) -> bool:
    """Reuse the shared object, or verify a detached copy before admitting it."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"Unexpected voice reference file: {path}")
    if path.suffix.casefold() == ".wav":
        try:
            if os.path.samestat(info, _shared_path(jobs, checksum).lstat()):
                return True
        except OSError:
            pass
    _verify(path, checksum)
    return True


def _publish(source: Path, shared: Path, checksum: str) -> None:
    shared.parent.mkdir(exist_ok=True)
    try:
        os.link(source, shared)
    except FileExistsError:
        _verify(shared, checksum)


def stage_voice_reference(
    jobs: Path, target: Path, payload: bytes, checksum: str
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.casefold() == ".wav":
        try:
            shared = _shared_path(jobs, checksum)
            _verify(shared, checksum)
            os.link(shared, target)
            return
        except OSError:
            # The catalog can still be published on a volume without hard links.
            pass
    target.write_bytes(payload)


def stage_managed_voice_reference(
    jobs: Path, target: Path, source: Path, checksum: str
) -> bool:
    """Stage an admitted app-owned WAV without reading its contents."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        shared = _shared_path(jobs, checksum)
        if not _redirected(shared):
            os.link(shared, target)
            return True
    except OSError:
        pass
    try:
        if not _redirected(source):
            os.link(source, target)
            return True
    except OSError:
        pass
    return False


def _references(directory: Path) -> Iterator[Path]:
    if not directory.is_dir() or _redirected(directory):
        return
    for path in directory.iterdir():
        if (
            path.suffix.casefold() == ".wav"
            and is_lowercase_sha256(path.stem)
            and path.is_file()
            and not _redirected(path)
        ):
            yield path


def publish_voice_references(
    jobs: Path, references: Iterable[Path], *, managed: Set[str] = frozenset()
) -> None:
    # Register only newly admitted WAVs after manifest publication.
    logger = logging.getLogger(__name__)
    for reference in references:
        if reference.suffix.casefold() != ".wav":
            continue
        try:
            checksum = reference.stem
            shared = _shared_path(jobs, checksum)
            if (
                shared.exists()
                and not _redirected(shared)
                and shared.samefile(reference)
            ):
                continue
            if reference.name in managed:
                shared.parent.mkdir(exist_ok=True)
                with suppress(FileExistsError):
                    os.link(reference, shared)
                continue
            _verify(reference, checksum)
            _publish(reference, shared, checksum)
            link_shared_audio(shared, reference, checksum)
        except OSError:
            logger.debug("Could not share voice reference %s", reference, exc_info=True)


@dataclass(frozen=True)
class ReferenceConsolidation:
    links: int
    mismatched: int
    failed: int


def consolidate_voice_references(
    jobs: Path, *, apply: bool = False
) -> ReferenceConsolidation:
    groups: dict[str, list[Path]] = defaultdict(list)
    for job in jobs.iterdir() if jobs.is_dir() else ():
        if (
            not re.fullmatch(r"[0-9a-f]{24}", job.name)
            or _redirected(job)
            or not job.is_dir()
        ):
            continue
        for catalog in job.glob("voice-catalog*"):
            if (
                re.fullmatch(r"voice-catalog(?:-[0-9a-f]{16})?", catalog.name)
                and not _redirected(catalog)
                and any(
                    manifest.is_file() and not _redirected(manifest)
                    for manifest in catalog.glob("manifest*.json")
                )
            ):
                for reference in _references(catalog / "references"):
                    groups[reference.stem].append(reference)

    links = mismatched = failed = 0
    for checksum, references in groups.items():
        try:
            shared = _shared_path(jobs, checksum)
            shared_exists = shared.exists() or _redirected(shared)
            if shared_exists:
                _verify(shared, checksum)
        except OSError:
            failed += len(references)
            continue
        if not shared_exists and len(references) < 2:
            continue
        verified = []
        for reference in references:
            try:
                _verify(reference, checksum)
            except OSError:
                mismatched += 1
            else:
                verified.append(reference)
        if not shared_exists and len(verified) < 2:
            continue
        source = shared if shared_exists else verified[0]
        if apply and not shared_exists:
            try:
                if all(source.samefile(reference) for reference in verified[1:]):
                    continue
                _verify(source, checksum)
                _publish(source, shared, checksum)
                source = shared
            except OSError:
                failed += len(verified)
                continue
        for reference in verified:
            try:
                if source.samefile(reference):
                    continue
                if apply:
                    link_shared_audio(shared, reference, checksum)
                links += 1
            except OSError:
                failed += 1
    return ReferenceConsolidation(links, mismatched, failed)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Consolidate identical Stories voice references"
    )
    parser.add_argument(
        "--jobs", type=Path, help="override the app's Stories jobs folder"
    )
    parser.add_argument(
        "--apply", action="store_true", help="relink verified copies in place"
    )
    args = parser.parse_args()
    jobs = args.jobs or get_local_data_directory() / "pregeneration" / "jobs"
    if not jobs.is_dir():
        parser.error(f"Stories jobs folder does not exist: {jobs}")
    result = consolidate_voice_references(jobs.resolve(), apply=args.apply)
    action = "Relinked" if args.apply else "Would relink"
    print(
        f"{action} {result.links} WAV paths. Skipped {result.mismatched} failed verifications and {result.failed} link errors."
    )
    return int(bool(result.failed))


if __name__ == "__main__":
    raise SystemExit(main())
