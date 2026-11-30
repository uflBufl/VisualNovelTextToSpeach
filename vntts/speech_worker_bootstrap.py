"""Start an isolated worker and report import failures using only the standard library."""

import json
import struct
import sys
import traceback
from collections.abc import Mapping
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
        from vntts.speech_worker import worker_main
    except Exception as error:
        return report_failure(sys.stdout.buffer, error, checking_runtime=True)
    return worker_main()
