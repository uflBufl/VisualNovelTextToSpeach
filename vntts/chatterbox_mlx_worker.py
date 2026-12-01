"""Python 3.12 entry point for the offline Chatterbox Nano MLX runtime.

The host resolves registry assignments and reference ownership before sending a
concrete ``chatterbox_reference``. This module imports no application runtime.
"""

from __future__ import annotations

import importlib
import json
import os
import platform
import queue
import sys
import threading
import traceback
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, redirect_stdout
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Protocol, TypeAlias, cast

from vntts.speech_worker_bootstrap import (
    FRAME_LENGTH,
    WritableBinaryStream,
    report_failure,
    write_frame,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class ReadableBinaryStream(Protocol):
    def read(self, size: int = -1) -> bytes: ...


class FrameEmitter(Protocol):
    def __call__(
        self, document: Mapping[str, object], payload: bytes = b""
    ) -> None: ...


class AudioStream(Protocol):
    def __iter__(self) -> Iterator[NDArray[np.float32]]: ...

    def close(self) -> None: ...


class NanoModel(Protocol):
    sr: int

    def prepare_conditionals(self, reference: str) -> None: ...

    def set_conditionals_from_dict(self, conditionals: object) -> None: ...

    def generate_stream(self, text: str, *, seed: int | None = None) -> AudioStream: ...


ModelFactory: TypeAlias = Callable[..., NanoModel]
ConditionalsLoader: TypeAlias = Callable[[Path], object]
FrameDocument: TypeAlias = dict[str, object]

REQUIRED_MODULES = (
    "numpy",
    "chatterbox",
    "chatterbox.tts_turbo_mlx",
    "en_core_web_sm",
    "perth.perth_net.perth_net_implicit.perth_watermarker",
    "torch",
    "torchaudio",
    "transformers",
    "tokenizers",
    "safetensors",
    "mlx.core",
)


def _read_exact(stream: ReadableBinaryStream, size: int) -> bytes | None:
    chunks: list[bytes] = []
    while size:
        part = stream.read(size)
        if not part:
            if chunks:
                raise EOFError("Speech worker frame was truncated")
            return None
        chunks.append(part)
        size -= len(part)
    return b"".join(chunks)


def read_frame(stream: ReadableBinaryStream) -> FrameDocument | None:
    prefix = _read_exact(stream, FRAME_LENGTH.size)
    if prefix is None:
        return None
    size = FRAME_LENGTH.unpack(prefix)[0]
    if not 0 < size <= 1_000_000:
        raise ValueError("Invalid speech worker header size")
    header = _read_exact(stream, size)
    if header is None:
        raise EOFError("Speech worker frame header was truncated")
    document = json.loads(header)
    if not isinstance(document, dict) or not all(
        isinstance(key, str) for key in document
    ):
        raise ValueError("Invalid speech worker header")
    size = document.pop("payload_bytes", 0)
    if (
        isinstance(size, bool)
        or not isinstance(size, int)
        or not 0 <= size <= 512_000_000
    ):
        raise ValueError("Invalid speech worker payload size")
    if size and _read_exact(stream, size) is None:
        raise EOFError("Speech worker payload was truncated")
    return cast(FrameDocument, document)


def runtime_health(runtime_site: Path) -> FrameDocument:
    modules = {}
    for name in REQUIRED_MODULES:
        module = importlib.import_module(name)
        module_file = getattr(module, "__file__", None)
        if not isinstance(module_file, str):
            raise ValueError(f"Isolated runtime loaded {name} without an import origin")
        origin = Path(module_file).resolve()
        if not origin.is_relative_to(runtime_site):
            raise ValueError(
                f"Isolated runtime loaded {name} outside its environment: {origin}"
            )
        modules[name] = {
            "origin": str(origin),
            "version": str(getattr(module, "__version__", "unknown")),
        }
    import mlx.core as mx

    if mx.default_device().type != mx.gpu or not mx.metal.is_available():
        raise RuntimeError("Chatterbox Nano MLX requires Apple Metal GPU")
    return {
        "backend": "chatterbox-nano",
        "interpreter": str(Path(sys.executable).resolve()),
        "prefix": str(Path(sys.prefix).resolve()),
        "runtime_site": str(runtime_site),
        "modules": modules,
        "device": "metal",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "distribution": "chatterbox-mlx",
        "distribution_version": version("chatterbox-mlx"),
    }


class NanoWorker:
    def __init__(
        self,
        options: Mapping[str, object],
        *,
        model_factory: ModelFactory | None = None,
        load_conditionals: ConditionalsLoader | None = None,
    ) -> None:
        model_path = options.get("model_path")
        if not isinstance(model_path, str) or not Path(model_path).is_dir():
            raise ValueError(
                "Chatterbox Nano MLX requires a local model_path directory"
            )
        self.model_path = Path(model_path).resolve()
        if model_factory is None:
            from chatterbox.tts_turbo_mlx import ChatterboxTurboMLX

            model_factory = ChatterboxTurboMLX.from_local
        if load_conditionals is None:
            import torch

            def load_conditionals(path: Path) -> object:
                return cast(
                    object, torch.load(path, map_location="cpu", weights_only=True)
                )

        self.model = model_factory(self.model_path, nano=True, dtype="float16")
        self.builtin_conditionals = load_conditionals(self.model_path / "conds.pt")
        self.active_reference: object = None
        self.sample_rate = int(self.model.sr)
        self.warmed = False

    def prime(self, reference: object) -> bool:
        if reference is None:
            identity = None
        elif isinstance(reference, str) and reference:
            path = Path(reference).expanduser().resolve(strict=True)
            if not path.is_file():
                raise ValueError("Chatterbox voice reference must be a regular file")
            stat = path.stat()
            identity = (str(path), stat.st_size, stat.st_mtime_ns)
        else:
            raise ValueError("Chatterbox voice reference must be a path or null")
        if identity == self.active_reference:
            return False
        # Conditioning can partially mutate SDK state before raising.
        self.active_reference = object()
        if identity is None:
            self.model.set_conditionals_from_dict(self.builtin_conditionals)
        else:
            self.model.prepare_conditionals(identity[0])
        self.active_reference = identity
        return True

    def render(
        self, command: FrameDocument, cancelled: threading.Event, emit: FrameEmitter
    ) -> None:
        import numpy as np

        text = command.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Chatterbox Nano received empty text")
        if command.get("generation_profile") != "default":
            raise ValueError(
                "Chatterbox Nano supports only the 'default' generation profile"
            )
        if command.get("cache_policy") not in {"use", "refresh", "bypass"}:
            raise ValueError("Unknown synthesis cache policy")
        seed = command.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("Chatterbox Nano seed must be an integer or null")
        started = monotonic()
        first_ms = None
        chunk_count = sample_count = 0
        request_id = command.get("request_id")

        def phase(name: str) -> None:
            if command.get("observe_preparation"):
                emit(
                    {
                        "type": "preparation-phase",
                        "request_id": request_id,
                        "phase": name,
                    }
                )

        if not cancelled.is_set():
            phase("preparing-voice")
            self.prime(command["chatterbox_reference"])
        if not cancelled.is_set():
            phase("generating-first-chunk")
            # Close on the inference thread, including cancellation during next().
            with closing(
                self.model.generate_stream(" ".join(text.split()), seed=seed)
            ) as stream:
                for part in stream:
                    if cancelled.is_set():
                        break
                    pcm = np.asarray(part, dtype=np.float32)
                    if pcm.ndim != 1 or not pcm.size or not np.isfinite(pcm).all():
                        raise ValueError("Chatterbox Nano returned invalid mono PCM")
                    elapsed = (monotonic() - started) * 1000
                    if first_ms is None:
                        first_ms = elapsed
                    emit(
                        {
                            "type": "chunk",
                            "request_id": request_id,
                            "sample_rate": self.sample_rate,
                            "index": chunk_count,
                            "elapsed_ms": elapsed,
                            "shape": [len(pcm), 1],
                        },
                        pcm.tobytes(order="C"),
                    )
                    chunk_count += 1
                    sample_count += len(pcm)
        emit(
            {
                "type": "result",
                "request_id": request_id,
                "result": {
                    "sample_rate": self.sample_rate,
                    "completion": "cancelled" if cancelled.is_set() else "complete",
                    "limits": {"max_tokens": None, "max_audio_seconds": None},
                    "timing": {
                        "first_chunk_ms": first_ms,
                        "total_ms": (monotonic() - started) * 1000,
                    },
                    "diagnostics": {
                        "backend": "chatterbox-nano",
                        "cache_source": "fresh-generation",
                        "generation_profile": "default",
                        "seed": seed,
                        "chunk_count": chunk_count,
                        "sample_count": sample_count,
                    },
                },
            }
        )

    def warm_up(self, command: FrameDocument) -> bool:
        if self.warmed:
            return False
        self.prime(command["chatterbox_reference"])
        with closing(self.model.generate_stream("Voice ready.")) as stream:
            for _part in stream:
                pass
        self.warmed = True
        return True


def serve(
    worker: NanoWorker, input_stream: ReadableBinaryStream, emit: FrameEmitter
) -> None:
    commands: queue.Queue[tuple[FrameDocument, threading.Event] | Exception | None] = (
        queue.Queue()
    )
    pending: dict[object, threading.Event] = {}
    lock = threading.Lock()

    def receive() -> None:
        try:
            while (command := read_frame(input_stream)) is not None:
                kind = command.get("type")
                request_id = command.get("request_id")
                with lock:
                    if kind == "cancel":
                        event = pending.get(request_id)
                        if event is not None:
                            event.set()
                        continue
                    if kind == "shutdown":
                        for event in pending.values():
                            event.set()
                    cancelled = threading.Event()
                    if kind == "render":
                        pending[request_id] = cancelled
                commands.put((command, cancelled))
                if kind == "shutdown":
                    return
        except Exception as error:
            commands.put(error)
        finally:
            commands.put(None)

    threading.Thread(
        target=receive, name="chatterbox-worker-input", daemon=True
    ).start()
    while (incoming := commands.get()) is not None:
        if isinstance(incoming, Exception):
            raise incoming
        command, cancelled = incoming
        kind, request_id = command.get("type"), command.get("request_id")
        if kind == "shutdown":
            return
        try:
            if kind == "render":
                worker.render(command, cancelled, emit)
            elif kind in {"prime", "warm-up"}:
                value = (
                    worker.prime(command["chatterbox_reference"])
                    if kind == "prime"
                    else worker.warm_up(command)
                )
                emit(
                    {
                        "type": "primed" if kind == "prime" else "warmed",
                        "request_id": request_id,
                        "value": value,
                    }
                )
            elif kind == "set-live-mode":
                if not isinstance(command.get("active"), bool):
                    raise ValueError("Speech worker active must be boolean")
                emit(
                    {
                        "type": "live-mode",
                        "request_id": request_id,
                        "value": command["active"],
                    }
                )
            else:
                raise ValueError(f"Unsupported speech worker command: {kind!r}")
        except Exception as error:
            emit(
                {
                    "type": "error",
                    "request_id": request_id,
                    "error": str(error),
                    "error_type": type(error).__name__,
                    "traceback": "".join(traceback.format_exception(error)),
                }
            )
        finally:
            with lock:
                pending.pop(request_id, None)


def main(
    *,
    input_stream: ReadableBinaryStream | None = None,
    output_stream: WritableBinaryStream | None = None,
) -> int:
    protocol_in = input_stream or sys.stdin.buffer
    protocol_out = output_stream or sys.stdout.buffer
    checking_runtime = True
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[key] = "1"
    try:
        initial = read_frame(protocol_in)
        if initial is None:
            return 2
        if (
            initial.get("type") not in {"initialize", "runtime_probe"}
            or initial.get("backend") != "chatterbox-nano"
        ):
            raise ValueError("Chatterbox Nano MLX expected initialization")
        runtime_site = initial.get("runtime_site")
        if not isinstance(runtime_site, str):
            raise ValueError("Speech worker runtime_site must be a path")
        with redirect_stdout(sys.stderr):
            health = runtime_health(Path(runtime_site).resolve())
            checking_runtime = False
            if initial["type"] == "runtime_probe":
                write_frame(protocol_out, {"type": "runtime_health", **health})
                return 0
            options = initial.get("options") or {}
            if not isinstance(options, dict) or not all(
                isinstance(key, str) for key in options
            ):
                raise ValueError("Speech worker options must be an object")
            worker = NanoWorker(options)
            write_frame(
                protocol_out,
                {"type": "health", **health, "sample_rate": worker.sample_rate},
            )
            serve(
                worker,
                protocol_in,
                lambda document, payload=b"": write_frame(
                    protocol_out, document, payload
                ),
            )
        return 0
    except Exception as error:
        return report_failure(protocol_out, error, checking_runtime=checking_runtime)


if __name__ == "__main__":
    raise SystemExit(main())
