"""Find the Rust worker and PortAudio without initializing playback."""

from __future__ import annotations

import ctypes.util
import importlib.util
import os
import struct
import sys
from pathlib import Path

from vntts.application_bundle import get_bundle_root

AUDIO_WORKER_BUILD_COMMAND = "uv run --no-project python scripts/build.py"


class AudioRuntimeUnavailable(RuntimeError):
    """Audio installation is incomplete; browsing and preparation remain available."""

    def __init__(
        self, message: str, *, summary: str = "Audio playback is unavailable."
    ) -> None:
        super().__init__(message)
        self.summary = summary


def check_audio_runtime() -> None:
    """Check installation before expensive work, without starting native services."""
    worker_executable()
    portaudio_library()


def portaudio_library() -> str:
    """Resolve the installed public library, never sounddevice's CFFI internals."""
    explicit = os.environ.get("VNTTS_PORTAUDIO_LIBRARY")
    if explicit:
        if not Path(explicit).is_file():
            raise AudioRuntimeUnavailable(
                "PortAudio library is missing. Check VNTTS_PORTAUDIO_LIBRARY "
                "or reinstall the audio dependencies described in README.",
                summary="The configured PortAudio library was not found.",
            )
        return explicit
    bundle = get_bundle_root()
    if sys.platform == "win32" and bundle is not None:
        library = bundle / "_sounddevice_data/portaudio-binaries/libportaudio64bit.dll"
        if not library.is_file():
            raise AudioRuntimeUnavailable("The Windows bundle is missing PortAudio.")
        return str(library)
    found = ctypes.util.find_library("portaudio")
    if found:
        return found
    spec = importlib.util.find_spec("_sounddevice_data")
    if spec is not None and spec.submodule_search_locations:
        name = (
            "libportaudio.dylib"
            if sys.platform == "darwin"
            else f"libportaudio{struct.calcsize('P') * 8}bit.dll"
        )
        for location in spec.submodule_search_locations:
            candidates = list((Path(location) / "portaudio-binaries").rglob(name))
            if len(candidates) == 1:
                return str(candidates[0])
    raise AudioRuntimeUnavailable(
        "PortAudio not found. Install libportaudio2 on Debian/Ubuntu, or restore "
        "the sounddevice package on Windows/macOS (uv sync). "
        "VNTTS_PORTAUDIO_LIBRARY can select the installed library.",
        summary="PortAudio is not installed.",
    )


def worker_executable() -> Path:
    explicit = os.environ.get("VNTTS_AUDIO_WORKER")
    bundle = get_bundle_root()
    if explicit:
        path = Path(explicit).expanduser()
    elif sys.platform == "win32" and bundle is not None:
        path = bundle / "native-audio/vntts-audio-worker.exe"
        if not path.is_file():
            raise AudioRuntimeUnavailable(
                "The Windows bundle is missing the Rust audio worker."
            )
        return path
    else:
        name = (
            "vntts-audio-worker.exe"
            if sys.platform == "win32"
            else "vntts-audio-worker"
        )
        path = (
            Path(__file__).resolve().parents[2]
            / "native/audio-worker/target/release"
            / name
        )
    if not path.is_file():
        raise AudioRuntimeUnavailable(
            (
                "Configured Rust audio worker was not found. Correct "
                "VNTTS_AUDIO_WORKER to point to a built worker."
                if explicit
                else "Rust audio worker is missing. From the project directory run: "
                f"{AUDIO_WORKER_BUILD_COMMAND}."
            )
            + " VNTTS starts the worker automatically; do not launch it separately.",
            summary=(
                "The configured audio worker was not found."
                if explicit
                else "The audio component is not installed."
            ),
        )
    if sys.platform != "win32" and not os.access(path, os.X_OK):
        raise AudioRuntimeUnavailable(
            "Rust audio worker is not executable. Restore its executable permission "
            f"or rebuild from the project directory: {AUDIO_WORKER_BUILD_COMMAND}. "
            "Check VNTTS_AUDIO_WORKER if it selects a custom worker.",
            summary="The audio worker cannot be executed; check its permissions.",
        )
    return path
