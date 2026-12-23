"""Own a speech process and stream its synthesis results to the host."""

from __future__ import annotations

import errno
import logging
import math
import queue
import subprocess
import sys
import threading
import uuid
from collections import deque
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypeGuard, cast

import numpy as np
from numpy.typing import NDArray

from vntts.application_bundle import get_bundle_root, source_root
from vntts.audio.observer import playback_preparation_context
from vntts.audio.output import (
    AudioOutput,
    StreamingAudioStream,
    playback_cancelled,
    playback_error_status,
    resolve_audio_output,
    sanitize_playback_audio,
    stream_underflowed,
)
from vntts.audio.playback import (
    PlaybackOutcome,
    PlaybackStatus,
    PreparedPlayback,
    ReplayAudioCapture,
    announcement_chunks,
    outcome_for_prepared,
)
from vntts.cleanup import attempt_cleanup, cleanup_on_exit
from vntts.huggingface_assets import AssetProgress
from vntts.model_activity import ModelActivity, begin_model_activity
from vntts.speaker_announcements import announcement_cue
from vntts.speech.backends.fish.batch import FISH_MAX_BATCH_SIZE
from vntts.speech.backends.fish.model import (
    FISH_NARRATOR,
    fish_model_bits,
    fish_model_identity,
    fish_runtime_source,
    fish_supports_scene_instructions,
)
from vntts.speech.backends.pocket.voices import (
    PocketVoiceSource,
    pocket_narrator_reference,
    resolve_pocket_voice_source,
)
from vntts.speech.backends.zonos.model import ZONOS_MODEL_IDENTITY
from vntts.speech.contracts import SpeechBackendCapabilities
from vntts.speech.errors import (
    SpeechRuntimeError,
    TTSConfigurationError,
    TTSInputError,
    TTSSynthesisError,
)
from vntts.speech.profiles import validate_speed, validate_volume
from vntts.speech.runtime import paths as runtime_paths
from vntts.speech.runtime import platform as runtime_platform
from vntts.speech.runtime.preparation import Cancellation, check_runtime_cancelled
from vntts.speech.synthesis import (
    SynthesisCachePolicy,
    SynthesisChunk,
    SynthesisChunkStream,
    SynthesisCompletion,
    SynthesisDiagnostics,
    SynthesisLimits,
    SynthesisRequest,
    SynthesisResult,
    SynthesisTiming,
)
from vntts.speech.worker.bootstrap import (
    WritableBinaryStream,
    write_frame,
)
from vntts.speech.worker.messages import (
    FrameDocument,
    RemotePreparedSpeech,
)
from vntts.speech.worker.protocol import (
    WorkerFrame,
    WorkerOptions,
    _asset_progress_value,
    _chunk_shape,
    _read_frame,
    _ReadableBinaryStream,
    _registry_snapshot,
    _RegistrySnapshot,
    _required_float,
    _required_integer,
    _required_text,
    _result_document_value,
    _result_from_document,
    _speech_instruction,
)
from vntts.speech.worker.registry import backend_class
from vntts.speech.worker.runtime import _validate_worker_runtime, _worker_bootstrap
from vntts.voices import (
    ZONOS_AUTO_SPEAKER,
    CharacterVoice,
    CharacterVoiceRegistry,
    normalize_character_name,
)

ProcessFactory: TypeAlias = Callable[..., object]
PlaybackGuard: TypeAlias = Callable[[], bool] | None
WarmupProgress: TypeAlias = Callable[[int, int, str], None]
StartupProgress: TypeAlias = Callable[[str], None] | None

if TYPE_CHECKING:
    from vntts.speech.backends.chatterbox import mlx_host
    from vntts.speech.runtime.ownership import RuntimeUse


class FatalSpeechWorkerError(TTSSynthesisError):
    """The worker cannot safely accept another synthesis request."""


class _LineReadableBinaryStream(Protocol):
    def readline(self, size: int = -1) -> bytes: ...


class _ProcessControls(Protocol):
    def poll(self) -> int | None: ...

    def wait(self, timeout: float | None = None) -> int: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...


class WorkerProcess(_ProcessControls, Protocol):
    stdin: WritableBinaryStream | None
    stdout: _ReadableBinaryStream | None
    stderr: _LineReadableBinaryStream | None


WorkerMessage: TypeAlias = tuple[WorkerProcess, FrameDocument, bytes]
WorkerRegistry: TypeAlias = tuple[WorkerProcess, _RegistrySnapshot]


def _has_process_controls(value: object) -> TypeGuard[_ProcessControls]:
    return all(
        callable(getattr(value, name, None))
        for name in ("poll", "wait", "terminate", "kill")
    )


def _is_worker_process(value: object) -> TypeGuard[WorkerProcess]:
    if not _has_process_controls(value):
        return False
    for name, methods in (
        ("stdin", ("write", "flush")),
        ("stdout", ("read",)),
        ("stderr", ("readline",)),
    ):
        if not hasattr(value, name):
            return False
        stream = getattr(value, name)
        if stream is not None and not all(
            callable(getattr(stream, method, None)) for method in methods
        ):
            return False
    return True


def _worker_timeout_seconds(value: float, name: str) -> float:
    message = f"Speech worker {name} timeout must be positive and finite"
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise TTSConfigurationError(message) from error
    if not math.isfinite(seconds) or seconds <= 0:
        raise TTSConfigurationError(message)
    return seconds


@dataclass
class _WorkerStartup:
    future: Future[None] = field(default_factory=Future)
    cancelled: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)


@dataclass
class _FishStartupTrace:
    model_bits: int
    operation_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    last_stage: float = field(default_factory=monotonic)

    def record(self, process: WorkerProcess, document: FrameDocument) -> None:
        from vntts.support import record_background_operation

        stage = document.get("stage")
        if stage not in (
            "launch",
            "imports",
            "verify-weights",
            "stage-files",
            "load-model",
            "ready",
        ):
            return
        now = monotonic()
        record_background_operation(
            f"fish-startup-{stage}",
            (now - self.last_stage) * 1000,
            "complete",
            operation_id=self.operation_id,
            worker_pid=getattr(process, "pid", None),
            fish_model_bits=self.model_bits,
        )
        self.last_stage = now


@dataclass
class _FishRenderTrace:
    process: WorkerProcess
    request_id: str
    requests: Sequence[SynthesisRequest]
    model_bits: int
    started: float = field(default_factory=monotonic)

    def record(
        self,
        document: FrameDocument,
        result: SynthesisResult | None = None,
        *,
        lane: int = 0,
    ) -> None:
        """Keep only host-owned identifiers, numeric counters and render timings."""
        from vntts.support import record_background_operation

        details: FrameDocument = {
            "operation_id": self.request_id,
            "worker_pid": getattr(self.process, "pid", None),
            "fish_model_bits": self.model_bits,
            "batch_size": len(self.requests),
        }
        if len(self.requests) == 1 or result is not None:
            details["lane"] = lane
            details["queue_id_sha256"] = self.requests[lane].queue_id_sha256
        kind = document.get("type")
        elapsed_ms = (monotonic() - self.started) * 1000
        if result is not None:
            elapsed_ms = result.timing.total_ms
            audio_ms = (
                len(result.pcm) * 1000 / result.sample_rate if result.sample_rate else 0
            )
            fresh = result.diagnostics.cache_source == "fresh-generation"
            details.update(
                first_chunk_ms=result.timing.first_chunk_ms,
                chunk_count=result.diagnostics.chunk_count,
                audio_ms=round(audio_ms, 3),
                cache_state="miss" if fresh else "hit",
            )
            if fresh and audio_ms > 0:
                details["real_time_factor"] = round(elapsed_ms / audio_ms, 5)
            operation, outcome = "fish-synthesis", result.completion.value
        elif kind == "chunk":
            operation, outcome = "fish-first-chunk", "complete"
            details["first_chunk_ready_at_ms"] = round(elapsed_ms, 3)
            elapsed_ms = _required_float(document, "elapsed_ms")
        else:
            operation, outcome = "fish-synthesis", str(kind)
            error = str(document.get("error", "")).lower()
            if "out of memory" in error or "out_of_memory" in error:
                details["reason"] = "out-of-memory"
        record_background_operation(operation, elapsed_ms, outcome, **details)


class IsolatedSpeechBackend:
    """Parent-side audio owner for a model loaded in its locked interpreter."""

    def __init__(
        self,
        backend: str,
        registry: CharacterVoiceRegistry,
        *,
        narrator_reference: str | Path | None = None,
        volume: object = 1.0,
        audio_output: AudioOutput | None = None,
        clock: Callable[[], float] = monotonic,
        runtime_directory: str | Path | None = None,
        process_factory: ProcessFactory = subprocess.Popen,
        startup_timeout: float = 1800.0,
        request_timeout: float = 120.0,
        startup_cancellation: Cancellation = None,
        startup_progress: StartupProgress = None,
        playback_latency: str | None = None,
        generation_profile: str | None = None,
        allow_download: bool = True,
        defer_startup: bool = False,
        **worker_options: object,
    ) -> None:
        self.name = backend
        self.registry = registry
        self._pocket_narrator_voice: CharacterVoice | None = None
        self.narrator_reference = (
            narrator_reference or "alba"
            if backend == "pocket-tts"
            else narrator_reference
        )
        self.narrator_speaker = {
            "pocket-tts": "Pocket TTS default",
            "chatterbox-nano": "Chatterbox default",
            "moss-tts": "MOSS reference voice",
            "qwen-tts": "Qwen reference voice",
            "fish-s2-pro": FISH_NARRATOR,
            "zonos3-mini": ZONOS_AUTO_SPEAKER,
            "moss-tts-delay": "MOSS Delay reference voice",
        }[backend]
        self._mlx_cache: mlx_host.ChatterboxAudioCache | None = None
        if backend == "chatterbox-nano" and runtime_platform.uses_chatterbox_mlx():
            from vntts.speech.backends.chatterbox import mlx_host

            self._mlx_cache = mlx_host.ChatterboxAudioCache(worker_options)
            self.capabilities = SpeechBackendCapabilities(
                voice_cloning=True, streaming=True, concurrent_prepare_and_play=True
            )
            self.model_identity = mlx_host.MODEL_IDENTITY
            self.sample_rate = mlx_host.SAMPLE_RATE
        else:
            self.capabilities = backend_class(backend).capabilities
        self.generation_profile = generation_profile or (
            "expressive"
            if backend == "moss-tts-delay"
            else "stable"
            if backend in {"moss-tts", "qwen-tts", "zonos3-mini", "fish-s2-pro"}
            else "default"
        )
        if backend == "pocket-tts":
            self.generation_profile = "default"
        elif backend in {"zonos3-mini", "fish-s2-pro"}:
            self.generation_profile = "stable"
        self.model_name = str(worker_options.get("model_name") or backend)
        if backend == "zonos3-mini":
            self.model_identity = ZONOS_MODEL_IDENTITY
        elif backend == "fish-s2-pro":
            self.model_identity = fish_model_identity(
                cast(str | None, worker_options.get("model_name"))
            )
        if backend == "pocket-tts":
            from vntts.speech.backends.pocket.model import (
                POCKET_DEFAULT_MODEL,
                normalize_pocket_model_name,
            )

            selected_model = normalize_pocket_model_name(
                worker_options.get("model_name")
            )
            self.model_name = (
                backend if selected_model == POCKET_DEFAULT_MODEL else selected_model
            )
        self.audio_output: AudioOutput | None = audio_output
        self.clock = clock
        self.process_factory = process_factory
        self.startup_timeout = _worker_timeout_seconds(startup_timeout, "startup")
        self.request_timeout = _worker_timeout_seconds(request_timeout, "request")
        self.startup_cancellation = startup_cancellation
        self.startup_progress = startup_progress
        self.playback_latency = playback_latency or (
            "high" if backend == "chatterbox-nano" else "low"
        )
        self.allow_download = allow_download
        self.worker_options: WorkerOptions = worker_options
        validate_volume(volume)
        if not isinstance(allow_download, bool):
            raise TTSConfigurationError("Speech worker allow_download must be boolean")
        if not isinstance(defer_startup, bool):
            raise TTSConfigurationError("Speech worker defer_startup must be boolean")
        self.deferred_startup = defer_startup
        self._runtime_directory = runtime_directory
        self._runtime_prepared = False
        self.project_root = source_root()
        self.bundle_root = get_bundle_root()
        self.worker_source_root = None if self.bundle_root else self.project_root
        self.worker_working_directory = self.bundle_root or self.project_root
        self._initialize_worker_state()
        self.set_volume(volume)
        self.set_speed(1.0)
        if not defer_startup:
            self._prepare_runtime(startup_cancellation)
            self._start_worker()

    def _initialize_worker_state(self) -> None:
        self.process: WorkerProcess | None = None
        self.health: FrameDocument | None = None
        self._messages: queue.Queue[WorkerMessage] = queue.Queue()
        self._send_lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._active_request: tuple[WorkerProcess, str] | None = None
        self._mlx_render_request: tuple[WorkerProcess, str] | None = None
        self._completed_render_request: tuple[WorkerProcess, str] | None = None
        self._consumed_render_request: tuple[WorkerProcess, str] | None = None
        self._playback_lock = threading.Lock()
        self._stop_requested = threading.Event()
        self._active_stream: StreamingAudioStream | None = None
        self._stderr: deque[str] = deque(maxlen=40)
        self.last_synthesis_ms: float | None = None
        self.last_first_audio_ms: float | None = None
        self.last_playback_ms: float | None = None
        self.last_playback_underrun = False
        self.last_generation_limited = False
        self.last_audio_source: str | None = None
        self._closed = False
        self._startup_lock = threading.Lock()
        self._startup: _WorkerStartup | None = None
        self._live_mode_active: bool | None = None
        self._worker_live_mode: bool | None = None
        self._worker_registry: WorkerRegistry | None = None
        self._runtime_use: RuntimeUse | None = None

    def _prepare_runtime(self, cancellation: Cancellation) -> None:
        if self._runtime_prepared:
            return
        from vntts.speech.runtime.installation import ensure_speech_runtime

        check_runtime_cancelled(cancellation)
        if self.name == "qwen-tts" and self.startup_progress is not None:
            self.startup_progress("Checking Qwen3-TTS runtime...")
        directory = self._runtime_directory
        if self.name == "qwen-tts":
            from vntts.speech.backends.qwen.model import (
                ensure_qwen_runtime,
                resolve_qwen_runtime_paths,
            )

            paths = (
                ensure_qwen_runtime(
                    runtime_directory=directory,
                    cancellation=cancellation,
                    progress=self.startup_progress,
                )
                if self.allow_download
                else resolve_qwen_runtime_paths(directory)
            )
        elif self.allow_download:
            paths = ensure_speech_runtime(
                self.name,
                runtime_directory=directory,
                cancellation=cancellation,
                progress=self.startup_progress,
            )
        else:
            # The playback worker verifies imports itself before loading weights.
            try:
                paths = runtime_paths.resolve_speech_runtime_paths(self.name, directory)
            except (OSError, TTSConfigurationError) as error:
                raise SpeechRuntimeError(str(error)) from error
        self.runtime_root, self.interpreter, self.runtime_site = paths
        self._runtime_prepared = True

    def load_in_background(
        self, *, warm_up: bool = False, progress: WarmupProgress | None = None
    ) -> Future[None]:
        return self._begin_startup(warm_up=warm_up, progress=progress).future

    def _begin_startup(
        self, *, warm_up: bool = False, progress: WarmupProgress | None = None
    ) -> _WorkerStartup:
        with self._startup_lock:
            if self._closed or self._startup_cancelled():
                raise TTSSynthesisError(
                    f"{self.name} isolated worker startup was cancelled"
                )
            startup = self._startup
            if (
                startup is not None
                and not startup.future.done()
                and not startup.cancelled.is_set()
            ):
                return startup
            previous = startup
            pending_previous = previous is not None and not previous.future.done()
            if (
                not pending_previous
                and self.health is not None
                and self.process is not None
                and self.process.poll() is None
            ):
                if startup is None:
                    startup = self._startup = _WorkerStartup()
                    startup.future.set_result(None)
                    startup.finished.set()
                return startup
            startup = self._startup = _WorkerStartup()

            def launch(_previous: Future[None] | None = None) -> None:
                try:
                    threading.Thread(
                        target=self._load_background,
                        args=(startup, warm_up, progress),
                        name=f"vntts-{self.name}-startup",
                        daemon=True,
                    ).start()
                except BaseException as error:
                    startup.future.set_exception(error)
                    startup.finished.set()

            if pending_previous:
                assert previous is not None
                previous.future.add_done_callback(launch)
            else:
                launch()
            return startup

    def _load_background(
        self, startup: _WorkerStartup, warm_up: bool, progress: WarmupProgress | None
    ) -> None:
        def cancelled() -> bool:
            return (
                self._closed or startup.cancelled.is_set() or self._startup_cancelled()
            )

        try:
            if cancelled():
                raise TTSSynthesisError(
                    f"{self.name} isolated worker startup was cancelled"
                )
            self._prepare_runtime(cancelled)
            if cancelled():
                raise TTSSynthesisError(
                    f"{self.name} isolated worker startup was cancelled"
                )
            self._start_worker(cancellation=cancelled)
        except BaseException as error:
            startup.future.set_exception(error)
            if not cancelled():
                logging.getLogger(__name__).exception(
                    "Fallback speech model failed to load"
                )
                if self.startup_progress is not None:
                    self.startup_progress(
                        "Fallback speech model failed to load; retry on demand"
                    )
        else:
            startup.future.set_result(None)
            if not cancelled() and self.startup_progress is not None:
                self.startup_progress(
                    "Fallback speech model is ready; warming voices in the background"
                    if warm_up
                    else "Fallback speech model is ready"
                )
            if warm_up:
                self._warm_background_voices(progress, cancelled)
        finally:
            startup.finished.set()

    def _warm_background_voices(
        self, progress: WarmupProgress | None, cancelled: Callable[[], bool]
    ) -> None:
        try:
            self.warm_up(progress=progress, cancellation=cancelled)
        except Exception:
            if not cancelled():
                logging.getLogger(__name__).exception("Voice warm-up was incomplete")
                if self.startup_progress is not None:
                    self.startup_progress(
                        "Voice warm-up was incomplete; voices will load on demand"
                    )

    def load(self) -> None:
        self._ensure_worker()

    def _start_worker(self, *, cancellation: Callable[[], bool] | None = None) -> None:
        from vntts.speech.runtime.ownership import claim_runtime

        if self._runtime_use is None:
            self._runtime_use = claim_runtime(self.name, self.runtime_root)
            if self._runtime_use is None and (
                self.name == "qwen-tts" and sys.platform == "darwin"
            ):
                self._runtime_use = claim_runtime("moss-tts", self.runtime_root)
        activity = (
            begin_model_activity(
                self.name,
                AssetProgress(
                    "resolving",
                    "ZONOS3-Mini model"
                    if self.name == "zonos3-mini"
                    else "Qwen3-TTS model",
                ),
            )
            if self.name in {"qwen-tts", "zonos3-mini"}
            else None
        )
        try:
            self._launch_worker(cancellation=cancellation, model_activity=activity)
            if self.deferred_startup:
                if self._closed or (cancellation is not None and cancellation()):
                    raise TTSSynthesisError(
                        f"{self.name} isolated worker startup was cancelled"
                    )
                assert self.process is not None
                self._synchronize_live_mode(self.process, cancellation=cancellation)
        except BaseException as error:
            attempt_cleanup(
                lambda: self._terminate_process(self.process),
                description="Speech worker termination",
                primary_error=error,
            )
            if self._runtime_use is not None:
                try:
                    attempt_cleanup(
                        self._runtime_use.close,
                        description="Speech runtime claim cleanup",
                        primary_error=error,
                    )
                finally:
                    self._runtime_use = None
            raise
        finally:
            if activity is not None:
                activity.close()

    def _report_loading_assets(self, environment: Mapping[str, str]) -> None:
        cache = (
            environment.get("HF_HUB_CACHE")
            or environment.get("HUGGINGFACE_HUB_CACHE")
            or str(Path(environment["HF_HOME"]) / "hub")
        )
        logging.getLogger(__name__).info(
            "Loading %s speech model assets from cache: %s", self.name, cache
        )
        if self.startup_progress is not None:
            self.startup_progress(
                "Starting Qwen3-TTS model worker..."
                if self.name == "qwen-tts"
                else "Loading speech model assets..."
            )

    def _launch_worker(
        self,
        *,
        cancellation: Callable[[], bool] | None = None,
        model_activity: ModelActivity | None = None,
    ) -> None:
        if self._closed:
            raise TTSSynthesisError(f"{self.name} isolated worker is shut down")
        from vntts.model_assets import ModelAssetManager

        self.health = None
        self._worker_live_mode = None
        command = [
            str(self.interpreter),
            "-I",
            "-B",
            "-u",
            "-c",
            _worker_bootstrap(self.name),
            "" if self.worker_source_root is None else str(self.worker_source_root),
        ]
        environment = ModelAssetManager().huggingface_environment()
        environment["PYTHONNOUSERSITE"] = "1"
        if self.name == "pocket-tts":
            from vntts.speech.backends.pocket.model import (
                configure_pocket_playback_environment,
            )

            configure_pocket_playback_environment(
                environment,
                packaged=self.bundle_root is not None,
                model_name=self.model_name,
            )
        options = self._json_worker_options()
        self._report_loading_assets(environment)
        if self._runtime_use is not None:
            self._runtime_use.begin_launch()
        startup_trace = (
            _FishStartupTrace(fish_model_bits(self.model_identity))
            if self.name == "fish-s2-pro"
            else None
        )
        process = self._create_worker_process(command, environment)
        self.process = process
        if self._runtime_use is not None:
            self._runtime_use.launched(process)
        threading.Thread(
            target=self._read_messages,
            args=(process,),
            name=f"vntts-{self.name}-worker-reader",
            daemon=True,
        ).start()
        threading.Thread(
            target=self._read_stderr,
            args=(process,),
            name=f"vntts-{self.name}-worker-stderr",
            daemon=True,
        ).start()
        initial: FrameDocument = {
            "type": "initialize",
            "backend": self.name,
            "runtime_site": str(self.runtime_site),
            "options": options,
            "asset_progress": self.name
            in {"moss-tts", "qwen-tts", "zonos3-mini", "fish-s2-pro"}
            and self.startup_progress is not None,
            "model_progress": self.name in {"qwen-tts", "zonos3-mini"},
            "fish_startup_trace": startup_trace is not None,
        }
        registry = self._send_command(process, initial)
        deadline = monotonic() + self.startup_timeout
        cancelled = cancellation or self._startup_cancelled
        while True:
            if cancelled():
                raise TTSSynthesisError(
                    f"{self.name} isolated worker startup was cancelled"
                )
            remaining = deadline - monotonic()
            if remaining <= 0:
                details = "\n".join(self._stderr)
                raise TTSConfigurationError(
                    f"{self.name} isolated worker health check timed out after "
                    f"{self.startup_timeout:g} seconds"
                    + (f": {details}" if details else "")
                )
            try:
                message, _payload = self._next_frame(
                    process, timeout=min(0.1, remaining)
                )
            except queue.Empty:
                continue
            if message.get("type") == "fish-startup" and startup_trace is not None:
                startup_trace.record(process, message)
                continue
            if message.get("type") == "asset_progress":
                if self.startup_progress is not None:
                    self.startup_progress(_required_text(message, "message"))
                continue
            if message.get("type") == "asset_transfer":
                event = _asset_progress_value(message)
                if model_activity is not None:
                    model_activity.report(event)
                continue
            break
        if message.get("type") != "health":
            details = "\n".join(self._stderr)
            reason = message.get("error") or details or str(message)
            message_text = f"{self.name} isolated worker failed health check: {reason}"
            if message.get("runtime_error") is True:
                raise SpeechRuntimeError(message_text)
            raise TTSConfigurationError(message_text)
        _validate_worker_runtime(
            message, self.name, (self.runtime_root, self.interpreter, self.runtime_site)
        )
        self.health = message
        self.sample_rate = _required_integer(message, "sample_rate")
        self._worker_registry = registry
        if startup_trace is not None:
            startup_trace.record(process, {"stage": "ready"})

    def _create_worker_process(
        self, command: list[str], environment: dict[str, str]
    ) -> WorkerProcess:
        """Validate a factory result before handing it to the startup owner."""
        if not self.allow_download:
            environment["HF_HUB_OFFLINE"] = "1"
            environment["TRANSFORMERS_OFFLINE"] = "1"
            if self.name == "pocket-tts":
                environment["VNTTS_POCKET_TTS_LOCAL_ASSETS_ONLY"] = "1"
        try:
            candidate = self.process_factory(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(self.worker_working_directory),
                env=environment,
                bufsize=0,
            )
        except Exception as error:
            runtime_use = self._runtime_use
            if runtime_use is not None:
                attempt_cleanup(
                    lambda: runtime_use.launched(None),
                    description="Speech runtime launch reset",
                    primary_error=error,
                )
            if isinstance(error, OSError) and error.errno in {
                errno.ENOENT,
                errno.EACCES,
                errno.EPERM,
                errno.ENOEXEC,
            }:
                raise SpeechRuntimeError(
                    f"Cannot start the {self.name} interpreter: {error}"
                ) from error
            raise
        if not _is_worker_process(candidate):
            configuration_error = TTSConfigurationError(
                "Speech worker process factory is malformed"
            )
            if _has_process_controls(candidate):
                try:
                    self._terminate_process(candidate)
                    if self._runtime_use is not None and candidate.poll() is not None:
                        self._runtime_use.launched(None)
                except BaseException as cleanup_error:
                    configuration_error.add_note(
                        f"Malformed speech worker cleanup failed: {cleanup_error}"
                    )
            raise configuration_error
        return candidate

    def _startup_cancelled(self) -> bool:
        cancellation = self.startup_cancellation
        if cancellation is None:
            return False
        is_set = getattr(cancellation, "is_set", None)
        if callable(is_set):
            return bool(is_set())
        if callable(cancellation):
            return bool(cancellation())
        raise TTSConfigurationError(
            "Speech worker startup cancellation must be callable or Event-like"
        )

    def _json_worker_options(self) -> WorkerOptions:
        values: WorkerOptions = {}
        if self._mlx_cache is not None:
            from vntts.speech.catalog import cached_chatterbox_model

            path = cached_chatterbox_model()
            if path is None:
                raise TTSConfigurationError(
                    "Download Chatterbox Nano in Settings > Models."
                )
            return {"model_path": str(path.resolve())}
        for key, value in self.worker_options.items():
            values[key] = str(value) if isinstance(value, Path) else value
        if self.name in {
            "moss-tts",
            "moss-tts-delay",
            "qwen-tts",
            "zonos3-mini",
            "fish-s2-pro",
        }:
            values["generation_profile"] = self.generation_profile
        if self.name == "zonos3-mini":
            # Runtime setup does not authorize downloading model weights.
            values["allow_download"] = False
        if self.name != "moss-tts-delay":
            values["runtime_directory"] = str(self.runtime_root)
        values["narrator_reference"] = (
            str(self.narrator_reference)
            if isinstance(self.narrator_reference, Path)
            else self.narrator_reference
        )
        return values

    def _read_messages(self, process: WorkerProcess) -> None:
        try:
            if process.stdout is None:
                raise TTSSynthesisError("Speech worker stdout is unavailable")
            while True:
                frame = _read_frame(process.stdout)
                if frame is None:
                    break
                document, payload = frame
                active_request = self._active_request
                self._messages.put((process, document, payload))
                if document.get("type") == "result" and active_request == (
                    process,
                    document.get("request_id"),
                ):
                    self._completed_render_request = active_request
        except Exception as error:
            self._messages.put(
                (process, {"type": "reader-error", "error": str(error)}, b"")
            )
        finally:
            self._messages.put((process, {"type": "eof"}, b""))

    def _read_stderr(self, process: WorkerProcess) -> None:
        if process.stderr is None:
            return
        for line in iter(process.stderr.readline, b""):
            self._stderr.append(line.decode("utf-8", errors="replace").rstrip())

    def _send(self, process: WorkerProcess, document: Mapping[str, object]) -> None:
        if process is not self.process or process.poll() is not None:
            raise TTSSynthesisError(f"{self.name} isolated worker is not running")
        if process.stdin is None:
            raise TTSSynthesisError(f"{self.name} isolated worker stdin is unavailable")
        with self._send_lock:
            request_id = document.get("request_id")
            if isinstance(request_id, str) and document.get("type") != "cancel":
                if self._mlx_cache is not None and document.get("type") == "render":
                    self._mlx_render_request = (process, request_id)
                self._active_request = (process, request_id)
            write_frame(process.stdin, document)

    def _send_command(
        self,
        process: WorkerProcess,
        command: FrameDocument,
        voices: tuple[str, ...] = (),
    ) -> WorkerRegistry | None:
        if self._mlx_cache is not None:
            self._send(process, command)
            return None

        confirmed = self._worker_registry
        previous = (
            confirmed[1]
            if confirmed is not None
            and confirmed[0] is process
            and command["type"] != "initialize"
            else None
        )
        snapshot = _registry_snapshot(self.registry, voices, previous)
        if snapshot is not previous and (
            previous is None or snapshot.document != previous.document
        ):
            command["registry"] = snapshot.document
        if command["type"] != "initialize":
            narrator = self.narrator_reference
            command["narrator_reference"] = (
                str(narrator) if isinstance(narrator, Path) else narrator
            )

        # A failed or abandoned command may already have changed the worker.
        # The request owner restores this only on a matching successful reply.
        self._worker_registry = None
        self._send(process, command)
        return process, snapshot

    def _next_frame(
        self, process: WorkerProcess, *, timeout: float = 0.1
    ) -> WorkerFrame:
        while True:
            try:
                owner, document, payload = self._messages.get(timeout=timeout)
            except queue.Empty as error:
                if process.poll() is not None:
                    details = "\n".join(self._stderr)
                    raise TTSSynthesisError(
                        f"{self.name} isolated worker exited unexpectedly"
                        + (f": {details}" if details else "")
                    ) from error
                raise
            if owner is process:
                return document, payload

    def _ensure_worker(
        self, *, cancellation: Callable[[], bool] | None = None
    ) -> WorkerProcess:
        report_preparation = playback_preparation_context.get()
        loading = (
            report_preparation is not None
            and self.name == "pocket-tts"
            and (
                self.process is None
                or self.process.poll() is not None
                or (self._startup is not None and not self._startup.future.done())
            )
        )
        if loading and report_preparation is not None:
            report_preparation("loading-model")
        if self.deferred_startup:
            if (
                self._closed
                or self._startup_cancelled()
                or (cancellation is not None and cancellation())
            ):
                raise TTSSynthesisError(
                    f"{self.name} isolated worker startup was cancelled"
                )
            startup = self._begin_startup()
            while True:
                if (
                    self._closed
                    or self._startup_cancelled()
                    or (cancellation is not None and cancellation())
                ):
                    raise TTSSynthesisError(
                        f"{self.name} isolated worker startup was cancelled"
                    )
                try:
                    startup.future.result(timeout=0.05)
                except FutureTimeout:
                    if not startup.future.done():
                        continue
                    startup.future.result()
                break
        if self.process is None or self.process.poll() is not None:
            self._start_worker(cancellation=cancellation)
        if self.process is None:
            raise TTSSynthesisError(f"{self.name} isolated worker is not running")
        if loading and report_preparation is not None:
            report_preparation("worker-ready")
        return self.process

    def render(self, request: SynthesisRequest) -> SynthesisChunkStream:
        if not isinstance(request, SynthesisRequest):
            raise TTSConfigurationError("Isolated backend received an invalid request")
        if self._mlx_cache is not None and not self._request_lock.locked():
            self._stop_requested.clear()
        return SynthesisChunkStream(self._render_chunks(request))

    def render_batch(
        self, requests: Sequence[SynthesisRequest]
    ) -> list[SynthesisResult]:
        """Render independent Fish lanes on the existing worker, bypassing caches."""
        if self.name != "fish-s2-pro" or not 1 <= len(requests) <= FISH_MAX_BATCH_SIZE:
            raise TTSConfigurationError(
                "Only Fish S2 Pro accepts batches of 1 to "
                f"{FISH_MAX_BATCH_SIZE} requests"
            )
        if any(not isinstance(request, SynthesisRequest) for request in requests):
            raise TTSConfigurationError("Isolated backend received an invalid request")
        with (
            self._request_lock,
            cleanup_on_exit(
                self._discard_finished_render_frames,
                description="Abandoned batch render frames",
            ),
        ):
            return self._render_batch_frames(requests)

    def _render_batch_frames(
        self, requests: Sequence[SynthesisRequest]
    ) -> list[SynthesisResult]:
        def cancelled() -> bool:
            return self._stop_requested.is_set() or all(
                request.cancellation_requested() for request in requests
            )

        if cancelled():
            return [self._cancelled_result(request, []) for request in requests]
        process = self._ensure_worker(cancellation=cancelled)
        self._synchronize_live_mode(process, cancellation=cancelled)
        request_id = uuid.uuid4().hex
        registry = self._send_command(
            process,
            {
                "type": "render-batch",
                "request_id": request_id,
                "requests": [
                    {
                        "voice": request.voice,
                        "text": request.text,
                        "seed": request.seed,
                        "generation_profile": request.generation_profile,
                        "cache_policy": SynthesisCachePolicy.BYPASS.value,
                        "instruction": request.instruction,
                    }
                    for request in requests
                ],
            },
            tuple(request.voice for request in requests),
        )
        results: dict[int, SynthesisResult] = {}
        trace = _FishRenderTrace(
            process, request_id, requests, fish_model_bits(self.model_identity)
        )
        deadline = monotonic() + self.request_timeout
        try:
            while not cancelled():
                remaining = deadline - monotonic()
                if remaining <= 0:
                    trace.record({"type": "timeout"})
                    raise TTSSynthesisError(
                        f"{self.name} isolated worker did not answer 'render-batch' "
                        f"within {self.request_timeout:g} seconds"
                    )
                try:
                    document, payload = self._next_frame(
                        process, timeout=min(0.05, remaining)
                    )
                except queue.Empty:
                    continue
                except TTSSynthesisError:
                    if cancelled():
                        break
                    trace.record({"type": "worker-exited"})
                    raise
                if document.get("request_id") not in {None, request_id}:
                    continue
                kind = document.get("type")
                if kind in {"result", "error"}:
                    self._consumed_render_request = (process, request_id)
                if kind == "batch-lane":
                    lane = _required_integer(document, "lane")
                    if not 0 <= lane < len(requests) or lane in results:
                        raise TTSConfigurationError(
                            "Speech worker batch lane is malformed"
                        )
                    pcm = (
                        np.frombuffer(payload, dtype=np.float32)
                        .copy()
                        .reshape(_chunk_shape(document))
                    )
                    results[lane] = _result_from_document(
                        _result_document_value(document["result"]), [pcm]
                    )
                    trace.record(document, results[lane], lane=lane)
                elif kind == "result":
                    if len(results) != len(requests):
                        raise TTSConfigurationError(
                            "Speech worker batch result is incomplete"
                        )
                    if document.get("request_id") == request_id:
                        self._worker_registry = registry
                    break
                elif kind in {"error", "fatal", "reader-error", "eof"}:
                    trace.record(document)
                    self._raise_worker_error(process, document, "render-batch")
            else:
                trace.record({"type": "cancelled"})
        finally:
            if self._consumed_render_request != (process, request_id):
                self._terminate_unfinished_request(process)
        ordered = [
            self._cancelled_result(request, [])
            if self._stop_requested.is_set() or request.cancellation_requested()
            else results[index]
            for index, request in enumerate(requests)
        ]
        for result in ordered:
            self._apply_result_metrics(result)
        return ordered

    def synthesis_key(self, request: SynthesisRequest) -> str | None:
        if not isinstance(request, SynthesisRequest):
            raise TTSConfigurationError("Isolated backend received an invalid request")
        if self._mlx_cache is not None:
            return self._mlx_cache.key(
                request, self._chatterbox_reference(request.voice)
            )
        value = self._request_value(
            "synthesis-key",
            voice=request.voice,
            text=request.text,
            seed=request.seed,
            generation_profile=request.generation_profile,
            cache_policy=SynthesisCachePolicy(request.cache_policy).value,
            instruction=request.instruction,
            cancellation=lambda: (
                self._stop_requested.is_set() or request.cancellation_requested()
            ),
        )
        if value is not None and (not isinstance(value, str) or not value):
            raise TTSConfigurationError("Speech worker synthesis key is malformed")
        return value

    def _chatterbox_reference(self, voice: str) -> mlx_host.VoiceReference:
        from vntts.speech.backends.chatterbox.mlx_host import voice_reference

        return voice_reference(self.registry, voice, self.narrator_reference)

    def _render_chunks(
        self,
        request: SynthesisRequest,
        *,
        voice_source: PocketVoiceSource | None = None,
    ) -> Generator[SynthesisChunk, None, SynthesisResult]:
        report_preparation = playback_preparation_context.get()
        waiting = report_preparation is not None and self._request_lock.locked()
        if waiting and report_preparation is not None:
            report_preparation("waiting-for-worker")
        with (
            self._request_lock,
            cleanup_on_exit(
                self._discard_finished_render_frames,
                description="Abandoned render frames",
            ),
        ):
            if (
                waiting
                and report_preparation is not None
                and self.process is not None
                and self.process.poll() is None
                and (self._startup is None or self._startup.future.done())
            ):
                report_preparation("worker-ready")
            if self._mlx_cache is not None:
                return (yield from self._render_chatterbox(request, self._mlx_cache))
            voice_options = {
                "pocket_voice_source": (
                    None if voice_source is None else voice_source.document()
                ),
            }
            return (yield from self._render_frames(request, voice_options))

    def _render_chatterbox(
        self, request: SynthesisRequest, cache: mlx_host.ChatterboxAudioCache
    ) -> Generator[SynthesisChunk, None, SynthesisResult]:
        if self._stop_requested.is_set() or request.cancellation_requested():
            return self._cancelled_result(request, [])
        reference = self._chatterbox_reference(request.voice)
        key = cache.key(request, reference)
        policy = SynthesisCachePolicy(request.cache_policy)
        started = self.clock()
        audio, source = cache.read(key, policy)
        if audio is not None:
            pcm = audio.reshape(-1, 1)
            elapsed_ms = (self.clock() - started) * 1000
            yield SynthesisChunk(pcm, self.sample_rate, 0, elapsed_ms)
            if self._stop_requested.is_set() or request.cancellation_requested():
                return self._cancelled_result(request, [pcm])
            result = SynthesisResult(
                pcm,
                self.sample_rate,
                SynthesisCompletion.COMPLETE,
                SynthesisLimits(None, None),
                SynthesisTiming(0.0, elapsed_ms),
                SynthesisDiagnostics(
                    self.name,
                    source,
                    request.generation_profile,
                    request.seed,
                    1,
                    len(pcm),
                ),
            )
            self._apply_result_metrics(result)
            return result
        result = yield from self._render_frames(request, reference)
        if (
            policy is not SynthesisCachePolicy.BYPASS
            and result.completion is SynthesisCompletion.COMPLETE
            and result.pcm.size
        ):
            cache.store(key, result.pcm)
        return result

    def _render_frames(
        self, request: SynthesisRequest, voice_options: Mapping[str, object]
    ) -> Generator[SynthesisChunk, None, SynthesisResult]:
        report_preparation = playback_preparation_context.get()
        process = self._ensure_worker(
            cancellation=lambda: (
                self._stop_requested.is_set() or request.cancellation_requested()
            )
        )
        self._synchronize_live_mode(
            process,
            cancellation=lambda: (
                self._stop_requested.is_set() or request.cancellation_requested()
            ),
        )
        request_id = uuid.uuid4().hex
        registry = self._send_command(
            process,
            {
                "type": "render",
                "request_id": request_id,
                **voice_options,
                **(
                    {"observe_preparation": True}
                    if report_preparation is not None
                    else {}
                ),
                "voice": request.voice,
                "text": request.text,
                "seed": request.seed,
                "generation_profile": request.generation_profile,
                "cache_policy": SynthesisCachePolicy(request.cache_policy).value,
                **(
                    {"instruction": request.instruction}
                    if request.instruction is not None
                    else {}
                ),
            },
            (request.voice,),
        )
        chunks: list[NDArray[np.float32]] = []
        trace = (
            _FishRenderTrace(
                process, request_id, (request,), fish_model_bits(self.model_identity)
            )
            if self.name == "fish-s2-pro"
            else None
        )
        deadline = monotonic() + self.request_timeout
        while True:
            if self._stop_requested.is_set() or request.cancellation_requested():
                break
            remaining = deadline - monotonic()
            if remaining <= 0:
                if trace is not None:
                    trace.record({"type": "timeout"})
                self._terminate_process(process)
                raise TTSSynthesisError(
                    f"{self.name} isolated worker did not answer 'render' "
                    f"within {self.request_timeout:g} seconds"
                )
            try:
                document, payload = self._next_frame(
                    process, timeout=min(0.05, remaining)
                )
                if (
                    document.get("type") in {"result", "error"}
                    and document.get("request_id") == request_id
                ):
                    self._consumed_render_request = (process, request_id)
            except queue.Empty:
                continue
            except TTSSynthesisError:
                if not (
                    self._stop_requested.is_set() or request.cancellation_requested()
                ):
                    if trace is not None:
                        trace.record({"type": "worker-exited"})
                    raise
                break
            if self._stop_requested.is_set() or request.cancellation_requested():
                break
            if document.get("request_id") not in {None, request_id}:
                continue
            message_type = document.get("type")
            if message_type == "preparation-phase":
                phase = document.get("phase")
                if (
                    report_preparation is not None
                    and not chunks
                    and document.get("request_id") == request_id
                    and isinstance(phase, str)
                    and phase in {"preparing-voice", "generating-first-chunk"}
                ):
                    report_preparation(phase)
            elif message_type == "chunk":
                pcm: NDArray[np.float32] = (
                    np.frombuffer(payload, dtype=np.float32)
                    .copy()
                    .reshape(_chunk_shape(document))
                )
                if (
                    not chunks
                    and report_preparation is not None
                    and (self.name == "pocket-tts" or self._mlx_cache is not None)
                ):
                    report_preparation("first-chunk-ready")
                if trace is not None and not chunks:
                    trace.record(document)
                chunks.append(pcm)
                yield SynthesisChunk(
                    pcm=pcm,
                    sample_rate=_required_integer(document, "sample_rate"),
                    index=_required_integer(document, "index"),
                    elapsed_ms=_required_float(document, "elapsed_ms"),
                )
                # Consumer backpressure, including Pause, is not worker silence.
                deadline = monotonic() + self.request_timeout
            elif message_type == "result":
                result = _result_from_document(
                    _result_document_value(document["result"]), chunks
                )
                if trace is not None:
                    trace.record(document, result)
                self._apply_result_metrics(result)
                if document.get("request_id") == request_id:
                    self._worker_registry = registry
                return result
            elif message_type in {"error", "fatal", "reader-error", "eof"}:
                if trace is not None:
                    trace.record(document)
                self._raise_worker_error(process, document, "render")
        if trace is not None:
            trace.record({"type": "cancelled"})
            if request.preview and not self._stop_requested.is_set():
                # The worker closes the stream on its inference thread. A queued
                # handoff or render runs only after that stream has unwound.
                try:
                    self._send(process, {"type": "cancel", "request_id": request_id})
                except OSError, TTSSynthesisError:
                    self._terminate_process(process)
                return self._cancelled_result(request, chunks)
        self._terminate_unfinished_request(process)
        return self._cancelled_result(request, chunks)

    def _cancelled_result(
        self, request: SynthesisRequest, chunks: Sequence[NDArray[np.float32]]
    ) -> SynthesisResult:
        pcm = (
            np.concatenate(chunks, axis=0)
            if chunks
            else np.empty((0, 1), dtype=np.float32)
        )
        return SynthesisResult(
            pcm=pcm,
            sample_rate=getattr(self, "sample_rate", 0),
            completion=SynthesisCompletion.CANCELLED,
            limits=SynthesisLimits(None, None),
            timing=SynthesisTiming(None, 0.0),
            diagnostics=SynthesisDiagnostics(
                self.name,
                "cancelled",
                request.generation_profile,
                request.seed,
                len(chunks),
                len(pcm),
            ),
        )

    def _apply_result_metrics(self, result: SynthesisResult) -> None:
        self.last_synthesis_ms = result.timing.first_chunk_ms
        self.last_audio_source = f"{self.name}:{result.diagnostics.cache_source}"
        self.last_generation_limited = result.completion is SynthesisCompletion.LIMITED

    def prepare_playback(
        self, character: str, text: str, *, instruction: str | None = None
    ) -> PreparedPlayback:
        return self._prepare_playback(
            character, text, instruction=_speech_instruction(self.name, instruction)
        )

    def prepare_speaker_announcement(self, label: str) -> PreparedPlayback:
        cue = announcement_cue(
            self.name,
            label,
            native=self.name == "fish-s2-pro"
            and not fish_supports_scene_instructions(self.model_name),
        )
        return self._prepare_playback(
            "Narrator",
            cue.text,
            instruction=cue.instruction,
            generation_profile=cue.generation_profile,
        )

    def prepare_playback_with_voice(
        self, character: str, text: str, voice: CharacterVoice
    ) -> PreparedPlayback:
        if self.name != "pocket-tts":
            raise TTSConfigurationError("Scoped voice preparation requires Pocket TTS")
        return self._prepare_playback(character, text, voice_override=voice)

    def _prepare_playback(
        self,
        character: str,
        text: str,
        *,
        voice_override: CharacterVoice | None = None,
        instruction: str | None = None,
        generation_profile: str | None = None,
    ) -> PreparedPlayback:
        voice_key = normalize_character_name(character) or "narrator"
        voice_reference_id = None
        voice_source = None
        if self.name == "pocket-tts":
            voice_source = resolve_pocket_voice_source(
                self.registry,
                self.narrator_reference or "alba",
                character,
                voice=voice_override,
                narrator_voice=self._pocket_narrator_voice,
            )
            voice_key = voice_source.voice_key
            voice_reference_id = voice_source.identifier
        payload = RemotePreparedSpeech(
            voice=character,
            voice_key=voice_key,
            text=" ".join(str(text).split()),
            generation_profile=generation_profile or self.generation_profile,
            cache_policy=SynthesisCachePolicy.USE,
            voice_reference_id=voice_reference_id,
            voice_source=voice_source,
            instruction=instruction,
        )
        return PreparedPlayback(payload, None, None, None, f"live:{self.name}")

    def prepare(self, character: str, text: str) -> RemotePreparedSpeech:
        payload = self.prepare_playback(character, text).payload
        if not isinstance(payload, RemotePreparedSpeech):
            raise TTSConfigurationError("Isolated backend produced invalid playback")
        return payload

    def synthesize(self, character: str, text: str) -> NDArray[np.float32]:
        request = SynthesisRequest(
            character, text, generation_profile=self.generation_profile
        )
        return np.asarray(self.render(request).collect().pcm)

    def speak(
        self, character: str, text: str, *, playback_guard: PlaybackGuard = None
    ) -> bool:
        return bool(
            self.play_prepared(
                self.prepare_playback(character, text), playback_guard=playback_guard
            ).successful
        )

    def play_prepared(
        self, prepared: object, *, playback_guard: PlaybackGuard = None
    ) -> PlaybackOutcome:
        if not isinstance(prepared, PreparedPlayback) or not isinstance(
            prepared.payload, RemotePreparedSpeech
        ):
            raise TTSConfigurationError("Isolated backend received invalid playback")
        with self._playback_lock:
            if playback_guard is not None and not playback_guard():
                return outcome_for_prepared(prepared, PlaybackStatus.INTERRUPTED, None)
            self._stop_requested.clear()
            started = self.clock()
            request = SynthesisRequest(
                voice=prepared.payload.voice,
                text=prepared.payload.text,
                generation_profile=prepared.payload.generation_profile,
                cancellation=lambda: (
                    self._stop_requested.is_set()
                    or (playback_guard is not None and not playback_guard())
                ),
                cache_policy=prepared.payload.cache_policy,
                instruction=prepared.payload.instruction,
            )
            rendered = (
                self.render(request)
                if prepared.payload.voice_source is None and self._mlx_cache is None
                else SynthesisChunkStream(
                    self._render_chunks(
                        request, voice_source=prepared.payload.voice_source
                    )
                )
            )
            underflowed = False
            first_audio_ms: float | None = None
            first_audio_at: float | None = None
            interrupted = False
            replay: ReplayAudioCapture | None = None
            try:
                try:
                    chunks = (
                        announcement_chunks(rendered)
                        if prepared.speaker_announcement
                        else rendered
                    )
                    first = next(chunks)
                except StopIteration:
                    result = rendered.result
                    return outcome_for_prepared(
                        prepared,
                        PlaybackStatus.INTERRUPTED,
                        (self.clock() - started) * 1000,
                        generation_limited=result.completion
                        is SynthesisCompletion.LIMITED,
                    )
                replay = ReplayAudioCapture(first.sample_rate)
                audio_output = self._resolve_audio_output()
                with audio_output.OutputStream(
                    samplerate=first.sample_rate,
                    channels=first.pcm.shape[1],
                    dtype="float32",
                    latency=self.playback_latency,
                ) as stream:
                    self._active_stream = stream
                    for chunk in chain((first,), chunks):
                        if playback_cancelled(self._stop_requested, playback_guard):
                            interrupted = True
                            self._terminate_unfinished_request(self.process)
                            break
                        underflowed = (
                            bool(stream.write(self._prepare_audio(chunk.pcm)))
                            or underflowed
                        )
                        replay.append(chunk.pcm)
                        if first_audio_at is None:
                            first_audio_at = self.clock()
                            first_audio_ms = (first_audio_at - started) * 1000
                            from vntts.audio.lifecycle import record_audio_lifecycle

                            record_audio_lifecycle(
                                "first-pcm",
                                occurred_at=first_audio_at,
                                timing_provenance="measured",
                                reason="first-pcm-write-returned",
                            )
                underflowed = underflowed or stream_underflowed(stream)
                if interrupted:
                    return outcome_for_prepared(
                        prepared,
                        PlaybackStatus.INTERRUPTED,
                        (self.clock() - started) * 1000,
                        underflowed=underflowed,
                        first_audio_ms=first_audio_ms,
                        first_audio_at=first_audio_at,
                        replay_audio=replay.finish(False),
                    )
                result = rendered.result
                completed = result.completion is not SynthesisCompletion.CANCELLED
                resolved = PreparedPlayback(
                    prepared.payload,
                    result.timing.first_chunk_ms,
                    first_audio_ms,
                    result.diagnostics.cache_source,
                    f"{self.name}:{result.diagnostics.cache_source}",
                )
                self.last_first_audio_ms = first_audio_ms
                self.last_playback_ms = (self.clock() - started) * 1000
                self.last_playback_underrun = underflowed
                return outcome_for_prepared(
                    resolved,
                    PlaybackStatus.COMPLETED
                    if completed
                    else PlaybackStatus.INTERRUPTED,
                    self.last_playback_ms,
                    underflowed=underflowed,
                    generation_limited=result.completion is SynthesisCompletion.LIMITED,
                    first_audio_ms=first_audio_ms,
                    first_audio_at=first_audio_at,
                    replay_audio=replay.finish(
                        result.completion is SynthesisCompletion.COMPLETE, result.pcm
                    ),
                )
            except Exception as error:
                cancelled = playback_cancelled(self._stop_requested, playback_guard)
                return outcome_for_prepared(
                    prepared,
                    (
                        PlaybackStatus.INTERRUPTED
                        if cancelled
                        else playback_error_status(error)
                    ),
                    (self.clock() - started) * 1000,
                    underflowed=underflowed,
                    first_audio_ms=first_audio_ms,
                    first_audio_at=first_audio_at,
                    error=None if cancelled else str(error),
                    error_type=None if cancelled else type(error),
                    replay_audio=None if replay is None else replay.finish(False),
                )
            finally:
                rendered.close()
                self._active_stream = None

    def prime(
        self, character: str, *, cancellation: Callable[[], bool] | None = None
    ) -> bool:
        options: Mapping[str, object] = (
            self._chatterbox_reference(character)
            if self._mlx_cache is not None
            else {"voice": character}
        )
        return bool(self._request_value("prime", cancellation=cancellation, **options))

    def warm_up(
        self,
        *,
        progress: WarmupProgress | None = None,
        text: str = "Voice ready.",
        cancellation: Callable[[], bool] | None = None,
    ) -> int:
        del text
        if self._mlx_cache is not None:
            if cancellation is not None and cancellation():
                return 0
            if progress is not None:
                progress(1, 1, "Narrator")
            return int(
                bool(
                    self._request_value(
                        "warm-up",
                        cancellation=cancellation,
                        **self._chatterbox_reference("Narrator"),
                    )
                )
            )
        progress = progress or (lambda _current, _total, _character: None)
        voices = sorted(
            self.registry.unique_voices(), key=lambda value: value.character.casefold()
        )
        characters = ["Narrator", *(value.character for value in voices)]
        for current, character in enumerate(characters, start=1):
            if cancellation is not None and cancellation():
                break
            progress(current, len(characters), character)
            if cancellation is None:
                self.prime(character)
            else:
                self.prime(character, cancellation=cancellation)
        return len(characters)

    def _request_value(
        self,
        command_type: str,
        *,
        cancellation: Callable[[], bool] | None = None,
        **values: object,
    ) -> object:
        with self._request_lock:
            if cancellation is not None and cancellation():
                raise TTSSynthesisError(
                    f"{self.name} isolated worker request was cancelled"
                )
            self._stop_requested.clear()
            process = self._ensure_worker(cancellation=cancellation)
            self._synchronize_live_mode(process, cancellation=cancellation)
            return self._exchange_value(
                process, command_type, cancellation=cancellation, **values
            )

    def prepare_fish_story(
        self,
        registry: CharacterVoiceRegistry,
        cache_root: Path,
        options: Mapping[str, object],
    ) -> bool:
        """Bind an idle preview process to a retained Stories run without reloading."""
        process = self.process
        if (
            self.name != "fish-s2-pro"
            or self._closed
            or self._stop_requested.is_set()
            or self.startup_pending
            or self.startup_cancelled
            or process is None
            or process.poll() is not None
            or self.model_name
            != fish_runtime_source(cast(str | None, options.get("model_name")))
            or (self.runtime_root, self.interpreter, self.runtime_site)
            != runtime_paths.resolve_speech_runtime_paths(self.name)
        ):
            return False
        # RetainedWorkerRuntime validates the per-call options before invoking
        # its factory. The preview session's cancellation is no longer relevant.
        with self._request_lock:
            self.registry = registry
            self.narrator_reference = cast(
                str | Path | None, options.get("narrator_reference")
            )
            self.startup_cancellation = cast(
                Cancellation, options.get("startup_cancellation")
            )
            self.startup_progress = cast(
                StartupProgress, options.get("startup_progress")
            )
            directory = cache_root / "audio"
            max_entries = options.get("persistent_audio_cache_max_entries")
            self.worker_options.update(
                persistent_audio_cache_directory=directory,
                persistent_audio_cache_max_entries=max_entries,
            )
            return (
                self._exchange_value(
                    process,
                    "fish-story-cache",
                    directory=str(directory),
                    max_entries=max_entries,
                    cancellation=self._startup_cancelled,
                )
                is True
            )

    def _synchronize_live_mode(
        self, process: WorkerProcess, *, cancellation: Callable[[], bool] | None = None
    ) -> None:
        while (
            self._live_mode_active is not None
            and self._worker_live_mode != self._live_mode_active
        ):
            active = self._live_mode_active
            self._exchange_value(
                process, "set-live-mode", active=active, cancellation=cancellation
            )
            self._worker_live_mode = active

    def _exchange_value(
        self,
        process: WorkerProcess,
        command_type: str,
        *,
        cancellation: Callable[[], bool] | None = None,
        **values: object,
    ) -> object:
        request_id = uuid.uuid4().hex
        command: FrameDocument = {
            "type": command_type,
            "request_id": request_id,
            **values,
        }
        registry = self._send_command(
            process, command, (str(values["voice"]),) if values.get("voice") else ()
        )
        deadline = monotonic() + self.request_timeout
        while True:
            if self._closed or (
                cancellation()
                if cancellation is not None
                else self._stop_requested.is_set()
            ):
                self._terminate_process(process)
                raise TTSSynthesisError(
                    f"{self.name} isolated worker request was cancelled"
                )
            remaining = deadline - monotonic()
            if remaining <= 0:
                self._terminate_process(process)
                raise TTSSynthesisError(
                    f"{self.name} isolated worker did not answer {command_type!r} "
                    f"within {self.request_timeout:g} seconds"
                )
            try:
                document, _payload = self._next_frame(
                    process,
                    timeout=min(0.1, remaining),
                )
            except queue.Empty:
                continue
            if document.get("request_id") != request_id and not (
                document.get("request_id") is None
                and document.get("type") in {"fatal", "reader-error", "eof"}
            ):
                continue
            if document.get("type") in {"error", "fatal", "reader-error", "eof"}:
                self._raise_worker_error(process, document, command_type)
            self._worker_registry = registry
            return document.get("value")

    def _raise_worker_error(
        self, process: WorkerProcess, document: FrameDocument, command_type: str
    ) -> None:
        fatal = document.get("type") != "error"
        error_type: type[TTSSynthesisError | TTSConfigurationError]
        if fatal:
            error_type = FatalSpeechWorkerError
        elif document.get("error_type") == "TTSConfigurationError":
            error_type = TTSConfigurationError
        elif document.get("error_type") == "TTSInputError":
            error_type = TTSInputError
        else:
            error_type = TTSSynthesisError
        error = error_type(
            document.get("error")
            or f"{self.name} isolated worker stopped during {command_type}"
        )
        remote_traceback = document.get("traceback")
        if isinstance(remote_traceback, str) and remote_traceback:
            error.add_note(f"Speech worker traceback:\n{remote_traceback}")
        if fatal:
            # A background preview can fail before any UI caller is waiting for it.
            logging.getLogger(__name__).error(
                "%s speech worker failed during %s",
                self.name,
                command_type,
                exc_info=error,
            )
            attempt_cleanup(
                lambda: self._terminate_process(process),
                description="Failed speech worker cleanup",
                primary_error=error,
            )
        raise error

    def set_volume(self, volume: object) -> None:
        self.volume = validate_volume(volume)

    def set_speed(self, speed: object) -> None:
        self.speed = validate_speed(speed)

    def set_generation_profile(self, profile: object) -> bool:
        if self.name in {"zonos3-mini", "fish-s2-pro"}:
            profile = "stable"
        profile = (
            str(profile).strip().casefold()
            if self.name
            in {"moss-tts", "moss-tts-delay", "qwen-tts", "zonos3-mini", "fish-s2-pro"}
            else "default"
        )
        changed = profile != self.generation_profile
        self.generation_profile = profile
        return changed

    def set_live_mode_active(self, active: bool) -> bool:
        # The worker applies the requested mode before its next speech operation.
        self._live_mode_active = bool(active)
        if self.deferred_startup:
            if active:
                self.load_in_background()
            else:
                self.cancel_startup()
        return bool(active)

    @property
    def startup_pending(self) -> bool:
        return self._startup is not None and not self._startup.finished.is_set()

    @property
    def startup_cancelled(self) -> bool:
        return self._startup is not None and self._startup.cancelled.is_set()

    def cancel_startup(self) -> bool:
        startup = self._startup
        if startup is None:
            return False
        startup.cancelled.set()
        return not startup.finished.is_set()

    def set_narrator_voice(
        self, voice: CharacterVoice | None, fallback: str | Path | None = None
    ) -> None:
        if self.name == "pocket-tts":
            self._pocket_narrator_voice = voice
            self.narrator_reference = pocket_narrator_reference(voice, fallback)
        else:
            self.narrator_reference = (
                voice.references[0] if voice and voice.references else fallback
            )

    def clear_runtime_cache(self) -> None:
        if self._mlx_cache is not None:
            self._mlx_cache.memory.clear()
        self._terminate_process(self.process)

    def stop(self) -> bool:
        was_active = (
            self._active_stream is not None
            or self._request_lock.locked()
            or self.startup_pending
        )
        self._stop_requested.set()
        stream = self._active_stream
        if stream is not None:
            stream.abort()
        self.cancel_startup()
        if self._request_lock.locked():
            self._terminate_unfinished_request(self.process)
        return was_active

    def _terminate_unfinished_request(self, process: WorkerProcess | None) -> None:
        if self._mlx_cache is not None:
            request = self._mlx_render_request
            if (
                request is not None
                and request[0] is process
                and process is self.process
                and request != self._consumed_render_request
            ):
                try:
                    self._send(request[0], {"type": "cancel", "request_id": request[1]})
                except OSError, TTSSynthesisError:
                    self._terminate_process(process)
            return
        # Buffered PCM can still be playing after the worker finished synthesis.
        if (
            self._active_request is not None
            and self._active_request[0] is process
            and self._completed_render_request == self._active_request
        ):
            return
        self._terminate_process(process)

    def _discard_finished_render_frames(self) -> None:
        if self._mlx_cache is not None:
            request, self._mlx_render_request = self._mlx_render_request, None
            if (
                request is not None
                and request[0] is self.process
                and request != self._consumed_render_request
            ):
                self._drain_cancelled_render(*request)
            return
        request = self._active_request
        if (
            request is None
            or request != self._completed_render_request
            or request == self._consumed_render_request
        ):
            return
        while True:
            try:
                frame = self._messages.get_nowait()
            except queue.Empty:
                return
            process, document, _payload = frame
            if (
                process is not request[0]
                or document.get("request_id") != request[1]
                or document.get("type")
                not in {
                    "chunk",
                    "batch-lane",
                    "preparation-phase",
                    "result",
                }
            ):
                self._messages.put(frame)
                return
            if document.get("type") == "result":
                self._consumed_render_request = request
                return

    def _drain_cancelled_render(self, process: WorkerProcess, request_id: str) -> None:
        # Only the render owner reads replies. Wait for the SDK iterator to close
        # on its inference thread before allowing the next command to use the model.
        try:
            self._send(process, {"type": "cancel", "request_id": request_id})
            deadline = monotonic() + min(self.request_timeout, 3.0)
            while (remaining := deadline - monotonic()) > 0:
                document, _ = self._next_frame(process, timeout=remaining)
                kind = document.get("type")
                if document.get("request_id") == request_id and kind in {
                    "result",
                    "error",
                }:
                    self._consumed_render_request = (process, request_id)
                    return
                if kind in {"fatal", "eof", "reader-error"}:
                    break
        except OSError, queue.Empty, TTSSynthesisError:
            pass
        self._terminate_process(process)

    def shutdown(self) -> None:
        self._closed = True
        self._stop_requested.set()
        if self._startup is not None:
            self._startup.cancelled.set()
        process = self.process
        if process is None:
            if self._runtime_use is not None:
                self._runtime_use.close()
                self._runtime_use = None
            return
        try:
            self._send(process, {"type": "shutdown"})
            process.wait(timeout=2.0)
        except Exception:
            self._terminate_process(process)
        finally:
            if self.process is process:
                self.process = None
                self._worker_registry = None
            if self._runtime_use is not None:
                self._runtime_use.close()
                self._runtime_use = None

    def _terminate_process(self, process: _ProcessControls | None) -> None:
        if process is None:
            return
        current_process = self.process is process
        if current_process:
            self.process = None
            self._worker_registry = None
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass  # Kill is final; do not turn shutdown into another hang.

    def _resolve_audio_output(self) -> AudioOutput:
        audio_output = resolve_audio_output(self.audio_output)
        self.audio_output = audio_output
        return audio_output

    def _prepare_audio(self, audio: object) -> NDArray[np.float32]:
        prepared = np.asarray(audio, dtype=np.float32).copy()
        sanitize_playback_audio(prepared, self.volume)
        return prepared
