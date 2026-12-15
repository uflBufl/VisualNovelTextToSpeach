"""Start an isolated worker and report import failures using only the standard library."""

import json
import queue
import struct
import sys
import threading
import traceback
from collections.abc import Callable, Iterator, Mapping
from typing import Protocol

FRAME_LENGTH = struct.Struct(">I")


class WritableBinaryStream(Protocol):
    def write(self, data: bytes) -> object: ...

    def flush(self) -> object: ...


def write_frame(
    stream: WritableBinaryStream, document: Mapping[str, object], payload: bytes = b""
) -> None:
    header = json.dumps(
        {**document, "payload_bytes": len(payload)},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    stream.write(FRAME_LENGTH.pack(len(header)))
    stream.write(header)
    if payload:
        stream.write(payload)
    stream.flush()


def cancellable_commands(
    read_command: Callable[[], dict[str, object] | None],
) -> Iterator[tuple[dict[str, object], threading.Event]]:
    """Read cancellation while the model thread is busy, keeping inference serial."""
    commands: queue.Queue[
        tuple[dict[str, object], threading.Event] | Exception | None
    ] = queue.Queue()
    pending: dict[object, threading.Event] = {}
    lock = threading.Lock()

    def receive() -> None:
        try:
            while (command := read_command()) is not None:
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

    threading.Thread(target=receive, name="speech-worker-input", daemon=True).start()
    while (incoming := commands.get()) is not None:
        if isinstance(incoming, Exception):
            raise incoming
        command, cancelled = incoming
        request_id = command.get("request_id")
        try:
            yield command, cancelled
        finally:
            with lock:
                pending.pop(request_id, None)


def report_failure(
    stream: WritableBinaryStream, error: Exception, *, checking_runtime: bool
) -> int:
    # A native loader can try a system library after the packaged one fails.
    details = "".join(traceback.format_exception(error, limit=0)).strip()
    print(f"Speech worker failed: {details}", file=sys.stderr)
    try:
        write_frame(
            stream,
            {
                "type": "fatal",
                "error": str(error),
                "error_type": type(error).__name__,
                "runtime_error": checking_runtime,
            },
        )
    except OSError:
        pass
    return 1


def main() -> int:
    try:
        from vntts.speech.worker.server import worker_main
    except Exception as error:
        return report_failure(sys.stdout.buffer, error, checking_runtime=True)
    return worker_main()
