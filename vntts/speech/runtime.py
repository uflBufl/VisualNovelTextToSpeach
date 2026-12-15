"""Shared cache identity and settings for speech backends."""

from __future__ import annotations

import os
import re
import sys
from functools import lru_cache
from hashlib import blake2b
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypeAlias

from vntts.cleanup import attempt_cleanup
from vntts.document_identity import file_sha256
from vntts.path_safety import contained_path
from vntts.runtime_paths import resolve_speech_runtime_root
from vntts.speech.errors import TTSConfigurationError

if TYPE_CHECKING:
    from vntts.content_revision import SourceSignature
    from vntts.runtime_ownership import RuntimeUse

PathInput: TypeAlias = str | Path
_managed_runtime_uses: dict[str, RuntimeUse] = {}


def clear_voice_memory_caches(backend: object) -> None:
    """Invalidate local voice state without stopping an active speech worker."""
    for name in ("audio_cache", "voice_states", "prompt_audio_codes", "conditionals"):
        clear = getattr(getattr(backend, name, None), "clear", None)
        if callable(clear):
            clear()


def shutdown_speech_backend(
    backend: object, *, primary_error: BaseException | None = None
) -> None:
    """Release a backend without replacing an earlier operation failure."""

    def release() -> None:
        shutdown = getattr(backend, "shutdown", None)
        if callable(shutdown):
            shutdown()
        else:
            stop = getattr(backend, "stop", None)
            if callable(stop):
                stop()

    attempt_cleanup(
        release,
        description="Speech backend shutdown",
        primary_error=primary_error,
    )


def activate_backend_runtime(
    runtime_directory: PathInput | None,
    *,
    environment_variable: str,
    backend_directory: str,
    missing_message: str,
) -> Path:
    """Expose one standalone backend environment to the current interpreter."""
    configured = runtime_directory or os.environ.get(environment_variable, "")
    runtime_directory, bundle_root = resolve_speech_runtime_root(
        backend_directory, configured
    )
    if sys.platform == "win32":
        site_packages = runtime_directory / "Lib" / "site-packages"
    else:
        site_packages = (
            runtime_directory
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages"
        )
    if not site_packages.is_dir():
        if bundle_root is not None:
            raise TTSConfigurationError(
                f"{backend_directory} runtime is missing from the application "
                "package. Reinstall the application from a complete release package."
            )
        raise TTSConfigurationError(missing_message)
    if bundle_root is not None:
        contained_path(
            bundle_root,
            site_packages,
            f"{backend_directory} bundled site-packages",
            error_type=TTSConfigurationError,
        )
    site_packages_text = str(site_packages)
    if bundle_root is None and site_packages_text not in _managed_runtime_uses:
        from vntts.runtime_ownership import claim_runtime

        use = claim_runtime(backend_directory, runtime_directory)
        if use is not None:
            # sys.path can load these modules lazily for the rest of this process.
            _managed_runtime_uses[site_packages_text] = use
    if site_packages_text not in sys.path:
        sys.path.insert(0, site_packages_text)
    return site_packages


def _hash_file_identity(path: Path, size: int) -> str:
    return f"sha256:{file_sha256(path, error_type=OSError)}:{size}"


@lru_cache(maxsize=1024)
def _file_content_identity(path: Path, signature: SourceSignature) -> str:
    return _hash_file_identity(path, signature[3])


def _source_identity(source: object) -> str:
    source_path = Path(str(source)).expanduser()
    try:
        if source_path.is_file():
            from vntts.content_revision import reusable_file_signature

            resolved = source_path.resolve()
            signature = reusable_file_signature(resolved)
            if signature is None:
                return _hash_file_identity(resolved, resolved.stat().st_size)
            return _file_content_identity(resolved, signature)
        stat = source_path.stat()
        return f"{source_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    except OSError:
        return str(source)


def voice_source_identity(voice_key: str, source: object) -> str:
    return f"{voice_key}:{_source_identity(source)}"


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
        source: object,
        text: str,
        speed: float,
        source_identity: str | None = None,
        **settings: object,
    ) -> str:
        return self.cache.key(
            backend=self.backend,
            model=self.model,
            voice=(
                voice_source_identity(voice_key, source)
                if source_identity is None
                else f"{voice_key}:{source_identity}"
            ),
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
    source: object,
    model_identity: str,
    suffix: str,
    source_identity: str | None = None,
) -> Path:
    """Return a stable cache path for model state derived from one voice source."""
    if source_identity is None:
        source_identity = _source_identity(source)
    digest = blake2b(
        f"{model_identity}:{source_identity}".encode(),
        digest_size=12,
    ).hexdigest()
    safe_key = re.sub(r"[^a-z0-9]+", "-", str(voice_key).casefold()).strip("-")
    return Path(directory) / f"{safe_key or 'voice'}-{digest}{suffix}"
