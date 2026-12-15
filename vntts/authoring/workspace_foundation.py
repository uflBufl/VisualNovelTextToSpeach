"""Leaf filesystem and value primitives for authoring workspaces."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, MutableSequence
from pathlib import Path

from vntts.document_identity import is_lowercase_sha256, is_sha256, sha256_file
from vntts.json_types import decode_json
from vntts.path_safety import (
    contained_path,
    contained_regular_file,
    read_regular_bytes,
    read_regular_text,
    safe_relative_path,
)


def read_regular_file(
    path: str | Path,
    label: str,
    *,
    error_type: type[Exception] = ValueError,
) -> bytes:
    """Read one non-symlink regular file with stable authoring error messages."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise error_type(f"{label.capitalize()} is missing or unsafe")
    try:
        return read_regular_bytes(path)
    except OSError as error:
        raise error_type(f"Unable to read {label}: {error}") from error


def load_json_object(
    path: str | Path,
    description: str,
    *,
    error_type: type[Exception] = ValueError,
    object_label: str | None = None,
) -> dict[str, object]:
    """Load one JSON object from a filesystem path."""
    try:
        value = decode_json(read_regular_text(Path(path), encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise error_type(f"Unable to read {description} {path}: {error}") from error
    if not isinstance(value, dict):
        raise error_type(f"{object_label or description.title()} must be a JSON object")
    return value


def load_json_object_snapshot(
    path: str | Path,
    description: str,
    *,
    error_type: type[Exception] = ValueError,
) -> tuple[dict[str, object], str, bytes]:
    """Read and decode one JSON object while retaining exact payload identity."""
    try:
        payload = read_regular_bytes(Path(path))
    except OSError as error:
        raise error_type(f"Unable to read {description} {path}: {error}") from error
    digest = hashlib.sha256(payload).hexdigest()
    try:
        value = decode_json(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise error_type(f"Unable to read {description} {path}: {error}") from error
    if not isinstance(value, dict):
        raise error_type(f"{description.title()} must be a JSON object")
    return value, digest, payload


def load_generation_state_proof(
    path: str | Path,
    description: str,
    *,
    error_type: type[Exception] = ValueError,
) -> dict[str, object]:
    """Read an explicit captured state proof, including published JSON contracts."""
    from vntts import generation_database

    payload = read_regular_file(path, description, error_type=error_type)
    try:
        value = (
            decode_json(payload.decode("utf-8"))
            if Path(path).suffix == ".json"
            else generation_database.read_snapshot(payload)
        )
    except (UnicodeError, ValueError) as error:
        raise error_type(f"Unable to read {description}: {error}") from error
    if not isinstance(value, dict):
        raise error_type(f"{description.title()} must be an object")
    return value


def require_sha256(
    value: object, label: str, *, error_type: type[Exception] = ValueError
) -> str:
    """Return one full hexadecimal SHA-256 value or fail with a typed error."""
    if not isinstance(value, str) or len(value) != 64:
        raise error_type(f"{label} must be a full SHA-256")
    if not is_sha256(value):
        raise error_type(f"{label} must be hexadecimal")
    return value


def copy_workspace_tree_snapshot(
    source: str | Path,
    target: str | Path,
    snapshots: MutableSequence[tuple[Path, str]],
    *,
    error_type: type[Exception] = ValueError,
) -> None:
    """Copy one symlink-free immutable input tree and retain source hashes."""
    source = Path(source)
    target = Path(target)
    if source.is_symlink() or not source.is_dir():
        raise error_type("Outcome merge immutable input tree is invalid")
    target.mkdir(parents=True)
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise error_type("Outcome merge immutable input tree contains a symlink")
        if path.is_dir():
            continue
        relative = path.relative_to(source)
        if target.name == "generated-audio" and relative == Path("manifest.json"):
            continue
        payload = read_regular_file(
            path,
            "outcome merge immutable input",
            error_type=error_type,
        )
        digest = hashlib.sha256(payload).hexdigest()
        destination = contained_path(
            target,
            relative,
            "Outcome merge immutable input",
            error_type=error_type,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        snapshots.append((path, digest))


class StagedWavs:
    """Track ownership of generated files within one private output tree."""

    def __init__(
        self,
        output: str | Path,
        snapshots: MutableSequence[tuple[Path, str]],
        *,
        error_type: type[Exception],
    ) -> None:
        self.output = Path(output)
        self.snapshots = snapshots
        self.error_type = error_type
        self._owners: dict[Path, tuple[str, set[str]]] = {}
        self._copied: set[tuple[Path, str]] = set()
        self._seeded: set[Path] = set()

    def _claim(self, relative: Path, queue_id: str, digest: str, label: str) -> bool:
        """Return whether this path needs writing. Only the store's digest paths are shared."""
        previous = self._owners.get(relative)
        if previous is not None:
            saved_digest, owners = previous
            if saved_digest == digest and (
                queue_id in owners
                or (
                    is_lowercase_sha256(digest)
                    and relative.as_posix() == f"audio/{digest}.wav"
                )
            ):
                owners.add(queue_id)
                return False
            if owners != {queue_id}:
                other = next(owner for owner in owners if owner != queue_id)
                raise self.error_type(f"{label} path collides with {other!r}")
        self._owners[relative] = (digest, {queue_id})
        return True

    def seed(self, items: Mapping[str, Mapping[str, object]]) -> None:
        """Register recordings already present in the target seed."""
        for queue_id, result in items.items():
            if not isinstance(result.get("path"), str):
                continue
            relative = safe_relative_path(
                result["path"], "Seed WAV", error_type=self.error_type
            )
            digest = require_sha256(
                result.get("file_sha256"),
                "Seed WAV SHA-256",
                error_type=self.error_type,
            )
            self._claim(relative, queue_id, digest, "Seed WAV")
            self._seeded.add(relative)

    def copy(
        self,
        source_output: Path,
        queue_id: str,
        result: Mapping[str, object],
        *,
        label: str,
    ) -> str:
        relative = safe_relative_path(
            result.get("path"), f"{label} for {queue_id!r}", error_type=self.error_type
        )
        digest = require_sha256(
            result.get("file_sha256"),
            f"{label} SHA-256 for {queue_id!r}",
            error_type=self.error_type,
        )
        write = self._claim(relative, queue_id, digest, label)
        source = contained_path(
            source_output, relative, label, error_type=self.error_type
        )
        # Different workspaces can supply the same content-addressed WAV.
        # Each distinct source must still match its own publication snapshot.
        if not write and (source, digest) in self._copied:
            return digest
        payload = read_regular_file(source, label, error_type=self.error_type)
        if hashlib.sha256(payload).hexdigest() != digest:
            raise self.error_type(f"{label} changed for {queue_id!r}")
        if write:
            self._write(relative, payload, label)
        elif relative in self._seeded:
            target = contained_regular_file(
                self.output, relative, label, error_type=self.error_type
            )
            if sha256_file(target) != digest:
                raise self.error_type(
                    f"Carry-forward seed WAV differs for {queue_id!r}"
                )
        self._seeded.discard(relative)
        self.snapshots.append((source, digest))
        self._copied.add((source, digest))
        return digest

    def write_verified(
        self, queue_id: str, relative: Path, payload: bytes, digest: str, *, label: str
    ) -> None:
        """Write an already verified recording once per destination."""
        if self._claim(relative, queue_id, digest, label):
            self._write(relative, payload, label)

    def replace(
        self,
        queue_id: str,
        previous: object,
        relative: Path,
        payload: bytes,
        digest: str,
        *,
        label: str,
    ) -> None:
        """Overlay an already verified recording, retaining other lines' audio."""
        self.write_verified(queue_id, relative, payload, digest, label=label)
        if not isinstance(previous, dict) or not previous.get("path"):
            return
        old = safe_relative_path(previous["path"], label, error_type=self.error_type)
        if old == relative:
            return
        owners = self._owners[old][1]
        owners.remove(queue_id)
        if not owners:
            del self._owners[old]
            contained_path(self.output, old, label, error_type=self.error_type).unlink()

    def _write(self, relative: Path, payload: bytes, label: str) -> None:
        target = contained_path(
            self.output, relative, label, error_type=self.error_type
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)


def copy_generation_wavs(
    base_directory: str | Path,
    output: str | Path,
    state: Mapping[str, object],
    snapshots: MutableSequence[tuple[Path, str]],
    target_label: str,
    error_type: type[Exception] = ValueError,
) -> StagedWavs:
    """Copy checksum-bound generated WAVs into an immutable successor."""
    items = state.get("items")
    if not isinstance(items, Mapping):
        raise error_type("Base generation state items are invalid")
    staged = StagedWavs(output, snapshots, error_type=error_type)
    source = Path(base_directory) / "generated-audio"
    for queue_id, result in items.items():
        if isinstance(result, dict) and isinstance(result.get("path"), str):
            staged.copy(source, queue_id, result, label=target_label)
    return staged


def stage_single_base_successor(
    staging: Path,
    base_directory: Path,
    queue_path: Path,
    state: Mapping[str, object],
    snapshots: MutableSequence[tuple[Path, str]],
    *,
    input_name: str,
    label: str,
    wav_label: str,
    error_type: type[Exception],
) -> Path:
    """Snapshot the common immutable inputs of one-base successors."""
    for tree_name in ("provenance", "inputs"):
        copy_workspace_tree_snapshot(
            base_directory / tree_name,
            staging / tree_name,
            snapshots,
            error_type=error_type,
        )
    inputs = staging / "inputs" / input_name
    inputs.mkdir(parents=True)
    for filename, source, description in (
        (
            "base-workspace.json",
            base_directory / "workspace.json",
            f"{label} base workspace",
        ),
        (
            "base-generation-state.sqlite3",
            base_directory / "generated-audio/generation-state.sqlite3",
            f"{label} base state",
        ),
    ):
        (inputs / filename).write_bytes(
            read_regular_file(source, description, error_type=error_type)
        )
    (staging / "queue.jsonl").write_bytes(
        read_regular_file(queue_path, f"{label} queue", error_type=error_type)
    )
    output = staging / "generated-audio"
    output.mkdir()
    copy_generation_wavs(
        base_directory,
        output,
        state,
        snapshots,
        target_label=wav_label,
        error_type=error_type,
    )
    return output


__all__ = [
    "StagedWavs",
    "contained_path",
    "contained_regular_file",
    "copy_generation_wavs",
    "copy_workspace_tree_snapshot",
    "load_json_object",
    "load_json_object_snapshot",
    "read_regular_file",
    "require_sha256",
    "safe_relative_path",
    "stage_single_base_successor",
]
