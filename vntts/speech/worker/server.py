"""Run the isolated speech model and handle framed requests."""

from __future__ import annotations

import importlib
import platform
import sys
import threading
import traceback
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import Protocol, TypeAlias, TypeGuard, cast

import numpy as np

from vntts.audio.observer import playback_preparation_context
from vntts.huggingface_assets import AssetProgress
from vntts.speech.backends.fish.batch import FISH_MAX_BATCH_SIZE
from vntts.speech.errors import (
    TTSConfigurationError,
    TTSInputError,
    is_fatal_cuda_message,
)
from vntts.speech.lifecycle import clear_voice_memory_caches
from vntts.speech.synthesis import (
    SynthesisChunkStream,
    SynthesisRequest,
)
from vntts.speech.worker.bootstrap import (
    WritableBinaryStream,
    cancellable_commands,
    report_failure,
    write_frame,
)
from vntts.speech.worker.messages import FrameDocument, RegistryDocument, VoiceDocument
from vntts.speech.worker.protocol import (
    _asset_progress_document,
    _document_value,
    _read_frame,
    _ReadableBinaryStream,
    _registry_document,
    _registry_from_document,
    _required_integer,
    _required_text,
    _result_document,
    _synthesis_request_from_document,
    _worker_options,
)
from vntts.speech.worker.registry import _REQUIRED_MODULES, backend_class
from vntts.voices import CharacterVoiceRegistry


class _WorkerBackend(Protocol):
    registry: CharacterVoiceRegistry
    narrator_reference: str | Path | None
    sample_rate: int

    def render(self, request: SynthesisRequest) -> SynthesisChunkStream: ...

    def prime(self, voice: str) -> bool: ...

    def set_live_mode_active(self, active: bool) -> bool: ...


WorkerBackendFactory: TypeAlias = Callable[..., object]


def _backend_factory(value: object) -> WorkerBackendFactory:
    if not callable(value):
        raise TTSConfigurationError("Speech worker backend factory is malformed")
    return value


def _is_worker_backend(value: object) -> TypeGuard[_WorkerBackend]:
    return (
        hasattr(value, "registry")
        and hasattr(value, "narrator_reference")
        and isinstance(sample_rate := getattr(value, "sample_rate", None), int)
        and not isinstance(sample_rate, bool)
        and callable(getattr(value, "render", None))
        and callable(getattr(value, "prime", None))
        and callable(getattr(value, "set_live_mode_active", None))
    )


def _module_health(
    runtime_site: str | Path, names: Sequence[str]
) -> dict[str, dict[str, str]]:
    runtime_site = Path(runtime_site).resolve()
    modules = {}
    for name in names:
        module = importlib.import_module(name)
        module_file = getattr(module, "__file__", None)
        if not isinstance(module_file, str):
            raise TTSConfigurationError(
                f"Isolated runtime loaded {name} without an import origin"
            )
        origin = Path(module_file).resolve()
        try:
            origin.relative_to(runtime_site)
        except ValueError as error:
            raise TTSConfigurationError(
                f"Isolated runtime loaded {name} from outside its environment: {origin}"
            ) from error
        module_version = str(getattr(module, "__version__", "unknown"))
        if name == "pocket_tts":
            from vntts.speech.backends.pocket.model import verify_pocket_runtime_version

            module_version = verify_pocket_runtime_version()
        modules[name] = {"origin": str(origin), "version": module_version}
    return modules


def _backend_runtime_metadata(backend: object) -> FrameDocument:
    device = str(getattr(backend, "device", "unknown"))
    metadata: FrameDocument = {
        "device": device,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    mlx_module = getattr(backend, "_mlx", None)
    if mlx_module is not None:
        # Inspect the loaded worker's selection, not just GPU availability.
        try:
            selected = mlx_module.default_device()
            if selected.type == mlx_module.cpu:
                metadata["device"] = "cpu"
                return metadata
            if selected.type != mlx_module.gpu:
                return metadata
            metadata["device"] = "gpu"
            if mlx_module.metal.is_available():
                metadata["device"] = "metal"
        except AttributeError, OSError, RuntimeError, TypeError, ValueError:
            return metadata
        try:
            info = mlx_module.device_info(selected)
            name = info.get("device_name") if isinstance(info, dict) else None
            if isinstance(name, str) and name.strip():
                metadata["accelerator"] = {"name": name.strip()}
        except AttributeError, OSError, RuntimeError, TypeError, ValueError:
            pass
        return metadata
    torch_module = getattr(backend, "torch", None)
    if device != "cuda" or torch_module is None:
        return metadata
    accelerator: FrameDocument = {
        "runtime": str(getattr(getattr(torch_module, "version", None), "cuda", None)),
    }
    try:
        index = int(torch_module.cuda.current_device())
        properties = torch_module.cuda.get_device_properties(index)
        accelerator.update(
            {
                "device_index": index,
                "name": str(properties.name),
                "total_memory_bytes": int(properties.total_memory),
                "capability": list(torch_module.cuda.get_device_capability(index)),
            }
        )
    except AttributeError, RuntimeError, TypeError, ValueError:
        accelerator["inspection"] = "unavailable"
    metadata["accelerator"] = accelerator
    return metadata


@contextmanager
def _observe_worker_preparation(
    command: FrameDocument, output: WritableBinaryStream
) -> Generator[None, None, None]:
    if command.get("observe_preparation") is not True:
        yield
        return

    def report(phase: str) -> None:
        if phase not in {"preparing-voice", "generating-first-chunk"}:
            return
        write_frame(
            output,
            {
                "type": "preparation-phase",
                "request_id": command.get("request_id"),
                "phase": phase,
            },
        )

    token = playback_preparation_context.set(report)
    try:
        yield
    finally:
        playback_preparation_context.reset(token)


def _worker_commands(
    stream: _ReadableBinaryStream, backend: str
) -> Iterator[tuple[FrameDocument, threading.Event | None]]:
    def read_command() -> FrameDocument | None:
        frame = _read_frame(stream)
        return frame[0] if frame is not None else None

    if backend == "fish-s2-pro":
        yield from cancellable_commands(read_command)
    else:
        while (command := read_command()) is not None:
            yield command, None


def _only_learned_transcripts(
    previous: RegistryDocument, current: RegistryDocument
) -> bool:
    """Fish and Qwen key both prompts and audio by recording and transcript."""

    def compatible(old: VoiceDocument | None, new: VoiceDocument | None) -> bool:
        return old == new or (
            new is not None
            and new.get("automatic_transcript") is True
            and new["reference_transcript"] is not None
            and old == {**new, "reference_transcript": None}
        )

    before, after = previous["assignments"], current["assignments"]
    return (
        len(previous["voices"]) == len(current["voices"])
        and before.keys() == after.keys()
        and all(
            compatible(old, new)
            for old, new in zip(previous["voices"], current["voices"], strict=True)
        )
        and all(compatible(before[key], after[key]) for key in before)
    )


def worker_main(
    *,
    input_stream: _ReadableBinaryStream | None = None,
    output_stream: WritableBinaryStream | None = None,
    backend_classes: Mapping[str, object] | None = None,
    required_modules: Mapping[str, Sequence[str]] | None = None,
) -> int:
    protocol_out = output_stream or sys.stdout.buffer
    protocol_in = input_stream or sys.stdin.buffer
    required_modules = required_modules or _REQUIRED_MODULES
    checking_runtime = False
    try:
        initialized = _read_frame(protocol_in)
        if initialized is None:
            return 2
        document, _payload = initialized
        if document.get("type") not in {"initialize", "runtime_probe"}:
            raise TTSConfigurationError("Speech worker expected initialization")
        backend_name = _required_text(document, "backend")
        runtime_site = Path(_required_text(document, "runtime_site")).resolve()
        trace_fish = (
            backend_name == "fish-s2-pro" and document.get("fish_startup_trace") is True
        )

        def report_stage(stage: str) -> None:
            write_frame(protocol_out, {"type": "fish-startup", "stage": stage})

        if trace_fish:
            report_stage("launch")
        checking_runtime = True
        with redirect_stdout(sys.stderr):
            modules = _module_health(runtime_site, required_modules[backend_name])
            if trace_fish:
                report_stage("imports")
        checking_runtime = False
        if document["type"] == "runtime_probe":
            write_frame(
                protocol_out,
                {
                    "type": "runtime_health",
                    "backend": backend_name,
                    "interpreter": str(Path(sys.executable).resolve()),
                    "prefix": str(Path(sys.prefix).resolve()),
                    "runtime_site": str(runtime_site),
                    "modules": modules,
                },
            )
            return 0
        registry_document = _registry_document(document["registry"])
        registry = _registry_from_document(registry_document)
        options = _worker_options(document.get("options"))
        if trace_fish:
            options["startup_stage"] = report_stage
        asset_progress_lock = threading.Lock()
        for key, value in tuple(options.items()):
            if key.endswith("_directory") and value is not None:
                if not isinstance(value, (str, Path)):
                    raise TTSConfigurationError(
                        f"Speech worker option {key} must be a path"
                    )
                options[key] = Path(value).expanduser().resolve()
        if (
            backend_name in {"moss-tts", "qwen-tts", "zonos3-mini", "fish-s2-pro"}
            and document.get("asset_progress") is True
        ):

            def report_asset(message: str) -> None:
                with asset_progress_lock:
                    write_frame(
                        protocol_out, {"type": "asset_progress", "message": message}
                    )

            options["asset_progress"] = report_asset
        if (
            backend_name in {"qwen-tts", "zonos3-mini"}
            and document.get("model_progress") is True
        ):

            def report_model(event: AssetProgress) -> None:
                with asset_progress_lock:
                    write_frame(protocol_out, _asset_progress_document(event))

            options["model_progress"] = report_model
        with redirect_stdout(sys.stderr):
            factory = (
                backend_classes[backend_name]
                if backend_classes
                else backend_class(backend_name)
            )
            candidate = _backend_factory(factory)(registry, **options)
        if not _is_worker_backend(candidate):
            raise TTSConfigurationError("Speech worker backend is malformed")
        backend = candidate
        # A factory may return a preconfigured backend. Start it on the snapshot
        # that subsequent commands will be compared against.
        backend.registry = registry
        write_frame(
            protocol_out,
            {
                "type": "health",
                "backend": backend_name,
                "interpreter": str(Path(sys.executable).resolve()),
                "prefix": str(Path(sys.prefix).resolve()),
                "runtime_site": str(runtime_site),
                "sample_rate": backend.sample_rate,
                "modules": modules,
                **_backend_runtime_metadata(backend),
            },
        )
        for command, cancelled in _worker_commands(protocol_in, backend_name):
            command_type = command.get("type")
            if command_type == "shutdown":
                return 0
            request_id = command.get("request_id")
            try:
                narrator_reference = command.get("narrator_reference")
                if narrator_reference is not None and not isinstance(
                    narrator_reference, (str, Path)
                ):
                    raise TTSConfigurationError(
                        "Speech worker narrator_reference must be text or a path"
                    )
                # The host sends a full snapshot, including the active transcripts.
                # Compare it before decoding voices or touching the filesystem.
                incoming = command["registry"]
                next_registry = (
                    registry_document
                    if incoming == registry_document
                    else _registry_document(incoming)
                )
                invalidate_voices = False
                if next_registry != registry_document:
                    # Learning a new speaker's words during warm-up must not
                    # evict the prompts already prepared for other speakers.
                    invalidate_voices = not (
                        backend_name in {"fish-s2-pro", "qwen-tts"}
                        and _only_learned_transcripts(registry_document, next_registry)
                    )
                    backend.registry = _registry_from_document(next_registry)
                    registry_document = next_registry
                story_handoff = (
                    command_type == "fish-story-cache" and backend_name == "fish-s2-pro"
                )
                if (
                    invalidate_voices
                    or narrator_reference != backend.narrator_reference
                    or story_handoff
                ):
                    clear_voice_memory_caches(backend)
                    backend.narrator_reference = narrator_reference
                if command_type in {"render", "synthesis-key"}:
                    request = _synthesis_request_from_document(
                        command, backend_name, cancelled
                    )
                    if command_type == "synthesis-key":
                        identity = getattr(backend, "synthesis_key", None)
                        with redirect_stdout(sys.stderr):
                            value = identity(request) if callable(identity) else None
                        write_frame(
                            protocol_out,
                            {
                                "type": "synthesis-key",
                                "request_id": request_id,
                                "value": value,
                            },
                        )
                        continue
                    with (
                        redirect_stdout(sys.stderr),
                        _observe_worker_preparation(command, protocol_out),
                    ):
                        source = command.get("pocket_voice_source")
                        if source is None:
                            rendered = backend.render(request)
                        else:
                            if backend_name != "pocket-tts":
                                raise TTSConfigurationError(
                                    "Only Pocket TTS accepts a resolved voice source"
                                )
                            source_document = _document_value(
                                source, "Pocket voice source"
                            )
                            voice_key = _required_text(source_document, "voice_key")
                            reference = _required_text(source_document, "source")
                            if not voice_key or not reference:
                                raise TTSConfigurationError(
                                    "Pocket voice source is empty"
                                )
                            from vntts.speech.backends.pocket.voices import (
                                PocketVoiceSource,
                            )

                            root = (
                                _required_text(source_document, "reference_root")
                                if "reference_root" in source_document
                                else None
                            )
                            selected = PocketVoiceSource.from_prepared(
                                voice_key, reference, root
                            )
                            render = getattr(backend, "render_with_voice_source")
                            rendered = render(request, selected)
                        for chunk in rendered:
                            pcm = np.asarray(chunk.pcm, dtype=np.float32, order="C")
                            write_frame(
                                protocol_out,
                                {
                                    "type": "chunk",
                                    "request_id": request_id,
                                    "sample_rate": chunk.sample_rate,
                                    "index": chunk.index,
                                    "elapsed_ms": chunk.elapsed_ms,
                                    "shape": list(pcm.shape),
                                },
                                pcm.tobytes(order="C"),
                            )
                    write_frame(
                        protocol_out,
                        {
                            "type": "result",
                            "request_id": request_id,
                            "result": _result_document(rendered.result),
                        },
                    )
                elif command_type == "render-batch":
                    lanes = command.get("requests")
                    if (
                        backend_name != "fish-s2-pro"
                        or not isinstance(lanes, list)
                        or not 1 <= len(lanes) <= FISH_MAX_BATCH_SIZE
                    ):
                        raise TTSConfigurationError(
                            "Only Fish S2 Pro accepts batches of 1 to "
                            f"{FISH_MAX_BATCH_SIZE} requests"
                        )
                    requests = [
                        _synthesis_request_from_document(
                            _document_value(lane, "batch request"), backend_name
                        )
                        for lane in lanes
                    ]
                    with redirect_stdout(sys.stderr):
                        results = getattr(backend, "render_batch")(requests)
                    for lane, result in enumerate(results):
                        pcm = np.asarray(result.pcm, dtype=np.float32, order="C")
                        write_frame(
                            protocol_out,
                            {
                                "type": "batch-lane",
                                "request_id": request_id,
                                "lane": lane,
                                "shape": list(pcm.shape),
                                "result": _result_document(result),
                            },
                            pcm.tobytes(order="C"),
                        )
                    write_frame(
                        protocol_out, {"type": "result", "request_id": request_id}
                    )
                elif story_handoff:
                    # The preview and story use different disk stores and policies.
                    from vntts.speech.backends.fish.backend import (
                        FishTTSVoiceRouterBackend,
                    )

                    cast(FishTTSVoiceRouterBackend, backend).configure_audio_cache(
                        _required_text(command, "directory"),
                        _required_integer(command, "max_entries")
                        if command.get("max_entries") is not None
                        else None,
                    )
                    write_frame(
                        protocol_out,
                        {
                            "type": "fish-story-ready",
                            "request_id": request_id,
                            "value": True,
                        },
                    )
                elif command_type == "prime":
                    with redirect_stdout(sys.stderr):
                        primed = backend.prime(_required_text(command, "voice"))
                    write_frame(
                        protocol_out,
                        {"type": "primed", "request_id": request_id, "value": primed},
                    )
                elif command_type == "set-live-mode":
                    active = command["active"]
                    if not isinstance(active, bool):
                        raise TTSConfigurationError(
                            "Speech worker active must be boolean"
                        )
                    value = backend.set_live_mode_active(active)
                    write_frame(
                        protocol_out,
                        {"type": "live-mode", "request_id": request_id, "value": value},
                    )
                else:
                    raise TTSConfigurationError(
                        f"Unsupported speech worker command: {command_type!r}"
                    )
            except Exception as error:
                fatal = (
                    isinstance(error, RuntimeError)
                    and not isinstance(error, TTSInputError)
                    and is_fatal_cuda_message(str(error))
                )
                write_frame(
                    protocol_out,
                    {
                        "type": "fatal" if fatal else "error",
                        "request_id": request_id,
                        "error": str(error).splitlines()[0] if fatal else str(error),
                        "error_type": type(error).__name__,
                        "traceback": "".join(traceback.format_exception(error)),
                    },
                )
                if fatal:
                    return 1
        return 0
    except Exception as error:
        return report_failure(protocol_out, error, checking_runtime=checking_runtime)
