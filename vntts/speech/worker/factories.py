"""Select speech implementations and reuse workers across sessions."""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypeGuard, cast

from vntts.speech.backends.fish.model import (
    fish_gguf_requested,
    fish_runtime_source,
)
from vntts.speech.backends.qwen.model import QWEN_CUDA_MODEL, QWEN_MODEL
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.profiles import validate_volume
from vntts.speech.runtime.preparation import Cancellation
from vntts.speech.worker.client import (
    IsolatedSpeechBackend,
    StartupProgress,
    _ProcessControls,
)
from vntts.speech.worker.protocol import _serialize_registry
from vntts.voices import CharacterVoiceRegistry

if TYPE_CHECKING:
    from vntts.speech.backends.fish.gguf_backend import FishGgufVoiceRouterBackend
    from vntts.speech.backends.moss.cpp_backend import MossCppVoiceRouterBackend


class _RetainedBackend(Protocol):
    @property
    def process(self) -> _ProcessControls | None: ...

    registry: CharacterVoiceRegistry
    narrator_reference: str | Path | None
    startup_cancellation: Cancellation
    startup_progress: StartupProgress

    def shutdown(self) -> None: ...

    def set_volume(self, volume: object) -> None: ...


def _is_cancellation(value: object) -> TypeGuard[Cancellation]:
    return value is None or callable(value) or callable(getattr(value, "is_set", None))


def _is_startup_progress(value: object) -> TypeGuard[StartupProgress]:
    return value is None or callable(value)


@dataclass
class FishWorkerHandoff:
    """Own a detached preview until Stories accepts it or starts a replacement."""

    worker: IsolatedSpeechBackend | FishGgufVoiceRouterBackend | None

    def claim(
        self,
        registry: CharacterVoiceRegistry,
        cache_root: Path,
        options: Mapping[str, object],
    ) -> IsolatedSpeechBackend | FishGgufVoiceRouterBackend | None:
        worker = self.worker
        if worker is not None and worker.prepare_fish_story(
            registry, cache_root, options
        ):
            self.worker = None
            return worker
        self.close()
        return None

    def close(self) -> None:
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.shutdown()


class _RetainedWorkerLease:
    def __init__(self, backend: _RetainedBackend) -> None:
        self._backend = backend

    def shutdown(self) -> None:
        return None

    def __getattr__(self, name: str) -> object:
        return getattr(self._backend, name)


_isolated_backend_constructor: Callable[..., IsolatedSpeechBackend] = (
    IsolatedSpeechBackend
)


def _retained_isolated_factory(
    backend: str,
) -> Callable[..., _RetainedBackend]:
    def create(registry: CharacterVoiceRegistry, **options: object) -> _RetainedBackend:
        if backend == "fish-s2-pro":
            return create_fish_worker_backend(registry, **options)
        return _isolated_backend_constructor(backend, registry, **options)

    return create


class RetainedWorkerRuntime:
    """Keep one unchanged isolated worker alive across controller restarts."""

    supports_startup_cancellation = True
    supports_startup_progress = True
    supports_deferred_startup = True

    def __init__(
        self,
        backend: str,
        *,
        backend_factory: Callable[..., _RetainedBackend] | None = None,
    ) -> None:
        self.backend = backend
        self.backend_factory: Callable[..., _RetainedBackend] = (
            backend_factory or _retained_isolated_factory(backend)
        )
        self._lock = threading.Lock()
        self._instance: _RetainedBackend | None = None
        self._identity: str | None = None

    def __call__(
        self, registry: CharacterVoiceRegistry, **options: object
    ) -> _RetainedWorkerLease:
        validate_volume(options.get("volume", 1.0))
        narrator_reference = options.get("narrator_reference")
        if narrator_reference is not None and not isinstance(
            narrator_reference, (str, Path)
        ):
            raise TTSConfigurationError(
                "Speech worker narrator_reference must be text or a path"
            )
        startup_cancellation = options.get("startup_cancellation")
        if not _is_cancellation(startup_cancellation):
            raise TTSConfigurationError(
                "Speech worker startup cancellation must be callable or Event-like"
            )
        startup_progress = options.get("startup_progress")
        if not _is_startup_progress(startup_progress):
            raise TTSConfigurationError("Speech worker startup progress is invalid")
        identity = self._configuration_identity(registry, options)
        with self._lock:
            instance = self._instance
            process = None if instance is None else instance.process
            dead = instance is not None and (
                (
                    process is None
                    and getattr(instance, "deferred_startup", False) is not True
                    and getattr(instance, "starts_on_demand", False) is not True
                )
                or (process is not None and process.poll() is not None)
                or getattr(instance, "_closed", False) is True
                or (
                    getattr(instance, "startup_pending", False) is True
                    and getattr(instance, "startup_cancelled", False) is True
                )
            )
            if instance is not None and (identity != self._identity or dead):
                instance.shutdown()
                instance = None
            if instance is None:
                instance = self.backend_factory(registry, **options)
                self._instance = instance
                self._identity = identity
            else:
                instance.registry = registry
                if self.backend == "fish-s2-pro" or "narrator_reference" in options:
                    instance.narrator_reference = narrator_reference
                instance.startup_cancellation = startup_cancellation
                instance.startup_progress = startup_progress
                if "volume" in options:
                    instance.set_volume(options["volume"])
        return _RetainedWorkerLease(instance)

    def shutdown(self) -> None:
        with self._lock:
            instance, self._instance = self._instance, None
            self._identity = None
        if instance is not None:
            instance.shutdown()

    def _configuration_identity(
        self, registry: CharacterVoiceRegistry, options: Mapping[str, object]
    ) -> str:
        stable_options = {
            key: _worker_option_identity(value)
            for key, value in options.items()
            if key
            not in {
                "startup_cancellation",
                "startup_progress",
                "volume",
                "defer_startup",
            }
        }
        if self.backend == "fish-s2-pro":
            # Voice changes are synchronized with the worker between requests.
            # They can invalidate prompt caches without reloading model weights.
            stable_options.pop("narrator_reference", None)
            stable_options["model_name"] = fish_runtime_source(
                cast(str | None, options.get("model_name"))
            )
            return json.dumps(stable_options, sort_keys=True, separators=(",", ":"))
        model_cache = None
        if self.backend == "pocket-tts":
            from vntts.speech.backends.pocket.model import (
                normalize_pocket_model_name,
                pocket_model_cache,
                pocket_public_model_cache,
            )

            model_name = normalize_pocket_model_name(options.get("model_name"))
            cloning_cache = pocket_model_cache(model_name)
            cache = cloning_cache or pocket_public_model_cache(model_name)
            if cache is not None:
                model_cache = (str(cache), cloning_cache is not None)
        # Recognizing a subtitle updates worker requests, not the model configuration.
        configured = _serialize_registry(registry, include_recognized=False)
        return json.dumps(
            [configured, stable_options, model_cache],
            sort_keys=True,
            separators=(",", ":"),
        )


def _worker_option_identity(value: object) -> object:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value.expanduser().resolve())
    return {"object_id": id(value)}


def create_pocket_worker_backend(
    registry: CharacterVoiceRegistry, **options: object
) -> IsolatedSpeechBackend:
    return _isolated_backend_constructor("pocket-tts", registry, **options)


def create_chatterbox_worker_backend(
    registry: CharacterVoiceRegistry, **options: object
) -> IsolatedSpeechBackend:
    return _isolated_backend_constructor("chatterbox-nano", registry, **options)


def create_moss_worker_backend(
    registry: CharacterVoiceRegistry, **options: object
) -> MossCppVoiceRouterBackend | IsolatedSpeechBackend:
    from vntts.speech.backends.moss.cpp_installation import moss_cpp_requested

    if moss_cpp_requested(options.get("model_name")):
        from vntts.speech.backends.moss.cpp_backend import MossCppVoiceRouterBackend

        return MossCppVoiceRouterBackend(registry, **options)
    return _isolated_backend_constructor("moss-tts", registry, **options)


def create_qwen_worker_backend(
    registry: CharacterVoiceRegistry, **options: object
) -> IsolatedSpeechBackend:
    options["model_name"] = QWEN_CUDA_MODEL if sys.platform == "win32" else QWEN_MODEL
    cancellation = options.get("startup_cancellation")
    if not _is_cancellation(cancellation):
        raise TTSConfigurationError(
            "Speech worker startup cancellation must be callable or Event-like"
        )
    progress = options.get("startup_progress")
    if not _is_startup_progress(progress):
        raise TTSConfigurationError("Speech worker startup progress is invalid")
    validate_volume(options.get("volume", 1.0))
    if "runtime_directory" not in options and options.get("defer_startup") is not True:
        from vntts.speech.backends.qwen.model import (
            ensure_qwen_runtime,
            resolve_qwen_runtime_paths,
        )

        if progress is not None:
            progress("Preparing Qwen3-TTS runtime...")
        paths = (
            ensure_qwen_runtime(cancellation=cancellation, progress=progress)
            if options.get("allow_download", True)
            else resolve_qwen_runtime_paths()
        )
        options["runtime_directory"] = paths[0]
    return _isolated_backend_constructor("qwen-tts", registry, **options)


def create_zonos_worker_backend(
    registry: CharacterVoiceRegistry, **options: object
) -> IsolatedSpeechBackend:
    return _isolated_backend_constructor("zonos3-mini", registry, **options)


def create_fish_worker_backend(
    registry: CharacterVoiceRegistry, **options: object
) -> IsolatedSpeechBackend | FishGgufVoiceRouterBackend:
    model_name = fish_runtime_source(cast(str | None, options.get("model_name")))
    options["model_name"] = model_name
    if fish_gguf_requested(model_name):
        from vntts.speech.backends.fish.gguf_backend import FishGgufVoiceRouterBackend

        return FishGgufVoiceRouterBackend(registry, **options)
    return _isolated_backend_constructor("fish-s2-pro", registry, **options)


def create_moss_delay_worker_backend(
    registry: CharacterVoiceRegistry, **options: object
) -> IsolatedSpeechBackend:
    return _isolated_backend_constructor("moss-tts-delay", registry, **options)


for _factory in (
    create_pocket_worker_backend,
    create_chatterbox_worker_backend,
    create_moss_worker_backend,
    create_qwen_worker_backend,
    create_fish_worker_backend,
    create_zonos_worker_backend,
    create_moss_delay_worker_backend,
):
    setattr(_factory, "supports_startup_cancellation", True)
    setattr(_factory, "supports_startup_progress", True)

for _factory in (
    create_pocket_worker_backend,
    create_chatterbox_worker_backend,
    create_qwen_worker_backend,
    create_fish_worker_backend,
    create_zonos_worker_backend,
    create_moss_delay_worker_backend,
):
    setattr(_factory, "supports_deferred_startup", True)
