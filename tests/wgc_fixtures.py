"""Synthetic process-loopback packets for the Windows capture checks."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 48_000
PACKET_FRAMES = RATE // 100
QPC_TICKS_PER_SECOND = 10_000_000
QPC_START = 123_456_789_000
QPC_GAP = 143_001


def write_process_audio(
    directory: Path, pcm: np.ndarray, *, gap_frame: int | None = None
) -> None:
    sf.write(
        directory / "process.caf",
        pcm,
        RATE,
        format="CAF",
        subtype="FLOAT",
        endian="LITTLE",
    )
    with (directory / "audio.jsonl").open("w", encoding="utf-8") as journal:
        for frame in range(0, len(pcm), PACKET_FRAMES):
            qpc = QPC_START + round(frame * QPC_TICKS_PER_SECOND / RATE)
            if gap_frame is not None and frame >= gap_frame:
                qpc += QPC_GAP
            packet = {
                "kind": "audio",
                "frame_count": PACKET_FRAMES,
                "file_frame_start": frame,
                "sample_time": 0,
                "qpc_100ns": qpc,
                "monotonic_s": qpc / QPC_TICKS_PER_SECOND,
                "flags": int(frame == 0),
            }
            journal.write(json.dumps(packet) + "\n")

    metadata = {
        "status": "captured_unqualified",
        "native_status": "succeeded",
        "errors": [],
        "target": {"pid": 42, "creation_time": 87},
        "microphone": False,
        "global_fallback": False,
        "stop_reason": "requested_stop",
        "mechanism": "WASAPI ActivateAudioInterfaceAsync process loopback",
        "scope": "selected_process_tree",
        "sample_rate": RATE,
        "sample_format": "float32_le",
        "channels": pcm.shape[1],
        "frames": len(pcm),
        "peak": float(np.max(np.abs(np.nan_to_num(pcm)))),
    }
    (directory / "session.json").write_text(json.dumps(metadata), encoding="utf-8")
