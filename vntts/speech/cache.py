"""Content identities and cache keys for speech waveforms and voice artifacts."""

from __future__ import annotations

import re
from functools import lru_cache
from hashlib import blake2b
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypeAlias

from vntts.document_identity import file_sha256

if TYPE_CHECKING:
    from vntts.content_revision import SourceSignature

PathInput: TypeAlias = str | Path


def _hash_file_identity(path: Path, size: int) -> str:
    return f"sha256:{file_sha256(path, error_type=OSError)}:{size}"


@lru_cache(maxsize=1024)
def _file_content_identity(path: Path, signature: SourceSignature) -> str:
    return _hash_file_identity(path, signature[3])


def resolved_file_identity(path: Path) -> str:
    """Identify a regular file whose path has already been resolved."""
    from vntts.content_revision import reusable_file_signature

    signature = reusable_file_signature(path)
    if signature is None:
        return _hash_file_identity(path, path.stat().st_size)
    return _file_content_identity(path, signature)


def _source_identity(source: object) -> str:
    source_path = Path(str(source)).expanduser()
    try:
        if source_path.is_file():
            return resolved_file_identity(source_path.resolve())
        stat = source_path.stat()
        return f"{source_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    except OSError:
        return str(source)


class CacheKeyBuilder(Protocol):
    def key(
        self,
        *,
        backend: str,
        model: str,
        voice: str,
        text: str,
        settings: dict[str, object],
    ) -> str: ...


class SpeechCacheKeyFactory:
    """Own persistent generated-audio identities for one loaded backend model."""

    def __init__(
        self,
        cache: CacheKeyBuilder,
        *,
        backend: str,
        model: object,
        sample_rate: int,
        model_identity: str | None = None,
    ) -> None:
        self.cache = cache
        self.backend = backend
        self.model = model_identity or (
            f"{model.__class__.__module__}.{model.__class__.__qualname__}"
        )
        self.sample_rate = sample_rate

    def key(
        self,
        *,
        voice_key: str,
        source_identity: str,
        text: str,
        speed: float,
        **settings: object,
    ) -> str:
        return self.cache.key(
            backend=self.backend,
            model=self.model,
            voice=f"{voice_key}:{source_identity}",
            text=text,
            settings={
                "sample_rate": self.sample_rate,
                "speed": speed,
                **settings,
            },
        )


def voice_artifact_cache_path(
    directory: PathInput,
    *,
    voice_key: str,
    source_identity: str,
    model_identity: str,
    suffix: str,
) -> Path:
    """Return a stable cache path for model state derived from one voice source."""
    digest = blake2b(
        f"{model_identity}:{source_identity}".encode(),
        digest_size=12,
    ).hexdigest()
    safe_key = re.sub(r"[^a-z0-9]+", "-", str(voice_key).casefold()).strip("-")
    return Path(directory) / f"{safe_key or 'voice'}-{digest}{suffix}"
