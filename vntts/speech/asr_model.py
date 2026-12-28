"""Pinned offline speech recognition models and integrity checks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from vntts.document_identity import canonical_document_sha256
from vntts.settings import get_local_data_directory
from vntts.speech.managed_model_installation import (
    ManagedModelFiles,
    ManagedModelStatus,
    install_managed_model,
    managed_model_status,
    model_installation,
)

MANAGED_ASR_SCHEMA = "vntts.managed-authoring-asr-model"
MANAGED_ASR_VERSION = 1

PathInput: TypeAlias = str | Path
JsonDocument: TypeAlias = dict[str, object]


class ManagedAsrModelError(RuntimeError):
    """The pinned ASR model is missing, corrupt, or unavailable."""


@dataclass(frozen=True)
class ManagedAsrModel:
    """One immutable speech model descriptor."""

    model_id: str
    repository: str
    revision: str
    tree_sha256: str
    files: tuple[str, ...]
    snapshot_license: str
    snapshot_license_url: str
    upstream_license: str
    upstream_license_url: str
    upstream_name: str


ModelFetcher: TypeAlias = Callable[[ManagedAsrModel, str], PathInput]


PARAKEET_V3 = ManagedAsrModel(
    model_id="parakeet-tdt-0.6b-v3-onnx-int8",
    repository="istupakov/parakeet-tdt-0.6b-v3-onnx",
    revision="14bad591109f9512ad41f964d38c55b3c5d4a67e",
    tree_sha256="f77fc382aa2e52eb79cfcf0b5bf913f4d23d8b09aa96b36b17e25a4efcf798f6",
    files=(
        "config.json",
        "decoder_joint-model.int8.onnx",
        "encoder-model.int8.onnx",
        "vocab.txt",
    ),
    snapshot_license="CC-BY-4.0",
    snapshot_license_url="https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx",
    upstream_license="CC-BY-4.0",
    upstream_license_url="https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3",
    upstream_name="NVIDIA Parakeet",
)


def managed_asr_root(root: PathInput | None = None) -> Path:
    """Return the device-local authoring model root."""
    if root is not None:
        return Path(root).expanduser().resolve()
    return (get_local_data_directory() / "authoring" / "models" / "asr").resolve()


def managed_asr_installation(
    model: ManagedAsrModel = PARAKEET_V3, *, root: PathInput | None = None
) -> Path:
    """Return the immutable installation directory for ``model``."""
    return model_installation(managed_asr_root(root), _files(model))


def _files(model: ManagedAsrModel) -> ManagedModelFiles:
    return ManagedModelFiles(
        model.model_id,
        model.repository,
        model.revision,
        model.files,
        tree_sha256=model.tree_sha256,
    )


def _metadata(model: ManagedAsrModel) -> JsonDocument:
    body = {
        "schema": MANAGED_ASR_SCHEMA,
        "schema_version": MANAGED_ASR_VERSION,
        "model_id": model.model_id,
        "repository": model.repository,
        "revision": model.revision,
        "tree_sha256": model.tree_sha256,
        "files": list(model.files),
        "licenses": [
            {
                "scope": "hugging-face-snapshot",
                "spdx": model.snapshot_license,
                "url": model.snapshot_license_url,
            },
            {
                "scope": "upstream-" + model.upstream_name.lower().replace(" ", "-"),
                "spdx": model.upstream_license,
                "url": model.upstream_license_url,
            },
        ],
    }
    return {**body, "installation_id": canonical_document_sha256(body)}


def _notice(model: ManagedAsrModel) -> str:
    return (
        f"{model.repository} at revision {model.revision}\n"
        f"Snapshot license: {model.snapshot_license} ({model.snapshot_license_url})\n"
        f"Upstream {model.upstream_name} license: {model.upstream_license} "
        f"({model.upstream_license_url})\n"
        "This model is an optional offline authoring dependency. Published game "
        "packs and live playback do not download or load it.\n"
    )


def managed_asr_status(
    model: ManagedAsrModel = PARAKEET_V3, *, root: PathInput | None = None
) -> ManagedModelStatus:
    """Return a deterministic, read-only status document."""
    installation = managed_asr_installation(model, root=root)
    metadata = _metadata(model)
    status = managed_model_status(
        installation,
        _files(model),
        metadata=metadata,
        notice=_notice(model),
        error_type=ManagedAsrModelError,
    )
    status["licenses"] = metadata["licenses"]
    return status


def resolve_managed_asr_model(
    model: ManagedAsrModel = PARAKEET_V3, *, root: PathInput | None = None
) -> Path:
    """Resolve an already installed model or fail with actionable guidance."""
    status = managed_asr_status(model, root=root)
    if status["status"] != "installed":
        detail = f": {status['reason']}" if status["reason"] else ""
        raise ManagedAsrModelError(
            f"Managed ASR model {model.model_id} is {status['status']}{detail}. "
            "Run 'vntts-pregenerate asr-model-install'."
        )
    return Path(status["model_directory"])


def _download_file(model: ManagedAsrModel, filename: str) -> Path:
    try:
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(
                repo_id=model.repository,
                filename=filename,
                revision=model.revision,
            )
        )
    except Exception as error:
        raise ManagedAsrModelError(
            f"Unable to download pinned ASR file {filename!r}: {error}"
        ) from error


def install_managed_asr_model(
    model: ManagedAsrModel = PARAKEET_V3,
    *,
    root: PathInput | None = None,
    source: PathInput | None = None,
    fetch_file: ModelFetcher | None = None,
) -> ManagedModelStatus:
    """Atomically import or download and verify one pinned model snapshot."""
    installation = managed_asr_installation(model, root=root)
    fetch = _download_file if fetch_file is None else fetch_file
    metadata = _metadata(model)
    result = install_managed_model(
        installation,
        _files(model),
        metadata=metadata,
        notice=_notice(model),
        source=source,
        fetch_file=lambda filename: fetch(model, filename),
        error_type=ManagedAsrModelError,
        model_label="ASR model",
    )
    result["licenses"] = metadata["licenses"]
    return result


__all__ = [
    "MANAGED_ASR_SCHEMA",
    "MANAGED_ASR_VERSION",
    "PARAKEET_V3",
    "ManagedAsrModel",
    "ManagedAsrModelError",
    "install_managed_asr_model",
    "managed_asr_installation",
    "managed_asr_root",
    "managed_asr_status",
    "resolve_managed_asr_model",
]
