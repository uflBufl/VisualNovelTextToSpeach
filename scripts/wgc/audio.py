"""Locate the Windows capture fixture's audio markers on the WASAPI clock."""

from collections.abc import Iterator
from pathlib import Path
from time import monotonic

import numpy as np
import soundfile as sf

from vntts.diagnostic_caf import MAX_CAPTURE_SECONDS
from vntts.path_safety import open_regular_binary
from vntts.reading_diagnostics_analysis import (
    _CLOCK_RESIDUAL_MS,
    _capture_clock,
    _journal,
    _json,
)

PULSE_HZ = 1000
PULSE_SECONDS = 0.15
_WINDOW_SECONDS = 0.005
_MIN_SIGNAL = 0.003
_DURATION_TOLERANCE_SECONDS = 0.02
_MIN_TONE_ENERGY_FRACTION = 0.85
_QPC_TICKS_PER_SECOND = 10_000_000


def _activity(audio: sf.SoundFile, window: int) -> np.ndarray:
    active = np.zeros((audio.frames + window - 1) // window, dtype=bool)
    frames_read = 0
    for pcm in audio.blocks(blocksize=200 * window, dtype="float32", always_2d=True):
        if not np.isfinite(pcm).all():
            raise ValueError("Process CAF contains nonfinite samples")
        position = frames_read // window
        frames_read += len(pcm)
        pcm = np.pad(pcm, ((0, -len(pcm) % window), (0, 0)))
        blocks = pcm.reshape(-1, window, audio.channels)
        energy = np.mean(np.square(blocks, dtype=np.float64), axis=1)
        active[position : position + len(energy)] = np.any(
            energy >= _MIN_SIGNAL**2, axis=1
        )
    if frames_read != audio.frames:
        raise ValueError("Process CAF contains incomplete PCM")
    return active


def _pulse_frames(audio: sf.SoundFile) -> Iterator[tuple[int, int]]:
    rate = audio.samplerate
    window = round(rate * _WINDOW_SECONDS)
    active = _activity(audio, window)
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
    for start, stop in edges.reshape(-1, 2):
        duration = (stop - start) * window / rate
        if (
            start == 0
            or stop == len(active)
            or abs(duration - PULSE_SECONDS) > _DURATION_TOLERANCE_SECONDS
        ):
            continue

        # Include the quiet boundary windows in the onset search, and use only
        # the interior to identify the frequency independently of the pulse ramp.
        first_frame = int((start - 1) * window)
        audio.seek(first_frame)
        pcm = audio.read(
            int((stop - start + 2) * window), dtype="float32", always_2d=True
        )
        interior = pcm[2 * window : (stop - start) * window]
        phase = np.arange(len(interior)) * (2 * np.pi * PULSE_HZ / rate)
        tone_energy = 2 * np.abs(np.exp(-1j * phase) @ interior) ** 2
        total_energy = len(interior) * np.sum(np.square(interior), axis=0)
        channels = (tone_energy >= _MIN_TONE_ENERGY_FRACTION * total_energy) & (
            total_energy >= (len(interior) * _MIN_SIGNAL) ** 2
        )
        if channels.any():
            audible = np.flatnonzero(
                np.any(np.abs(pcm[:, channels]) >= _MIN_SIGNAL, axis=1)
            )
            yield first_frame + int(audible[0]), first_frame + int(audible[-1]) + 1


def _pulse_onsets(
    directory: Path, pulses: list[tuple[int, int]], rate: float, started: float
) -> list[float]:
    if not pulses:
        return []

    # A virtual WASAPI device can report sample_time=0 for every packet.
    # Physical CAF offsets locate the packet. Its QPC timestamp locates the pulse.
    pending = iter(pulses)
    pulse = next(pending)
    onsets = []
    previous_end = None
    for packet in _journal(directory / "audio.jsonl", started=started):
        if packet.get("kind") != "audio":
            continue
        first = packet["file_frame_start"]
        last = first + packet["frame_count"]
        qpc = packet["qpc_100ns"] / _QPC_TICKS_PER_SECOND
        discontinuity = previous_end is not None and (
            abs(qpc - previous_end) * 1000 > _CLOCK_RESIDUAL_MS
        )
        previous_end = qpc + packet["frame_count"] / rate
        while pulse[0] < last:
            onset, end = pulse
            if onset >= first:
                onsets.append(qpc + (onset - first) / rate)
            elif discontinuity:
                raise ValueError("A WASAPI clock gap crosses a fixture audio pulse")
            if end > last:
                break
            following = next(pending, None)
            if following is None:
                return onsets
            pulse = following
    raise ValueError("A fixture audio pulse is outside the WASAPI packet timeline")


def pulse_times(directory: Path) -> list[float]:
    """Return the QPC seconds of audible onsets of isolated 1 kHz fixture pulses."""
    started = monotonic()
    metadata = _json(directory / "session.json")
    if (
        metadata.get("status") != "captured_unqualified"
        or metadata.get("native_status") != "succeeded"
        or metadata.get("errors") != []
        or metadata.get("mechanism")
        != "WASAPI ActivateAudioInterfaceAsync process loopback"
        or metadata.get("scope") != "selected_process_tree"
        or metadata.get("sample_format") != "float32_le"
        or metadata.get("sample_rate") != 48_000
        or metadata.get("channels") != 2
    ):
        raise ValueError("Expected a completed Windows WASAPI process recording")

    path = directory / "process.caf"
    clock = _capture_clock(
        directory,
        started=started,
        audio_path=path,
        capture_metadata=(metadata, metadata["sample_rate"]),
    )
    with open_regular_binary(path) as source, sf.SoundFile(source) as audio:
        if (
            audio.format != "CAF"
            or audio.subtype != "FLOAT"
            or audio.frames > MAX_CAPTURE_SECONDS * audio.samplerate
        ):
            raise ValueError("Expected a bounded float32 process CAF")
        pulses = list(_pulse_frames(audio))
    return _pulse_onsets(directory, pulses, clock.rate, started)
