"""Render reviewed speech queues through the isolated Pocket player, entirely offline."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from math import ceil
from pathlib import Path

import numpy as np
from vntts_artifacts.audio import write_pcm16_wav

from vntts.audio.playback import PlaybackStatus, PreparedPlayback, SilentPlayback
from vntts.cleanup import cleanup_on_exit, temporary_directory
from vntts.reading.audio_routing import prepare_screen_page_speech
from vntts.reading.tracking import SpeechChunk
from vntts.replay_audio import ReplayAudioOutput, ReplayPlayback
from vntts.speech.backends.pocket.model import normalize_pocket_model_name
from vntts.speech.worker.client import IsolatedSpeechBackend
from vntts.speech.worker.factories import create_pocket_worker_backend
from vntts.voices import CharacterVoiceRegistry


class _Clip(ReplayPlayback):
    path: str
    start_ms: int
    first_audio_ms: float | None
    render_ms: float | None
    cache_source: str | None


class _WaveOutput(ReplayAudioOutput):
    samples: np.ndarray

    def __init__(self, directory: Path) -> None:
        super().__init__()
        self.directory = directory

    def play(self, audio: object, sample_rate: int, *, latency: object) -> None:
        samples = np.asarray(audio, dtype="<f4")
        if samples.ndim == 2 and samples.shape[1] == 1:
            samples = samples[:, 0]
        if not np.any(np.abs(samples) > 0.5 / 32767):
            raise RuntimeError("Pocket returned silent PCM")
        super().play(samples, sample_rate, latency=latency)
        self.samples = samples

    def save(self, number: int) -> tuple[str, ReplayPlayback]:
        if len(self.played) != number:
            raise RuntimeError(f"Utterance {number}: expected one PCM stream")
        path = self.directory / f"{number:06}.wav"
        pcm = self.played[-1]
        write_pcm16_wav(path, self.samples, pcm["sample_rate"])
        return path.name, pcm


class ReplaySpeech:
    def __init__(self, backend: IsolatedSpeechBackend, output: _WaveOutput) -> None:
        self.backend = backend
        self.output = output
        self.clips: list[_Clip] = []

    def prepare(self, chunk: SpeechChunk) -> PreparedPlayback:
        prepared = (
            prepare_screen_page_speech(self.backend, chunk)
            if chunk.screen_page
            else self.backend.prepare_playback(chunk.character, chunk.text)
        )
        if isinstance(prepared.payload, SilentPlayback):
            raise RuntimeError("A queued utterance has no spoken words")
        return prepared

    def play(self, prepared: object, guard: Callable[[], bool], start_ms: int) -> int:
        """Return the PCM duration on the recording clock, excluding offline render time."""
        number = len(self.clips) + 1
        result = self.backend.play_prepared(prepared, playback_guard=guard)
        if result.status is not PlaybackStatus.COMPLETED or result.error:
            raise RuntimeError(
                f"Utterance {number}: {result.error or result.status.value}"
            )
        if result.generation_limited or result.underflowed:
            raise RuntimeError(f"Utterance {number}: incomplete audio")
        path, pcm = self.output.save(number)
        self.clips.append(
            {
                **pcm,
                "path": path,
                "start_ms": start_ms,
                "first_audio_ms": result.first_audio_ms,
                "render_ms": result.playback_ms,
                "cache_source": result.cache_source,
            }
        )
        return ceil(pcm["sample_count"] * 1000 / pcm["sample_rate"])

    def report(self) -> dict[str, object]:
        return {
            "backend": self.backend.name,
            "model": normalize_pocket_model_name(self.backend.model_name),
            "narrator": self.backend.narrator_reference,
            "clips": self.clips,
        }


@contextmanager
def replay_speech(
    directory: Path, model: str, *, timeout_seconds: float
) -> Iterator[ReplaySpeech]:
    output = _WaveOutput(directory)
    with temporary_directory(prefix="replay-speech-") as cache:
        backend = create_pocket_worker_backend(
            CharacterVoiceRegistry(),
            model_name=model,
            allow_download=False,
            audio_output=output,
            startup_timeout=timeout_seconds,
            request_timeout=timeout_seconds,
            voice_state_cache_directory=Path(cache) / "voices",
            persistent_audio_cache_directory=Path(cache) / "audio",
            persistent_audio_cache_max_entries=0,
        )
        with cleanup_on_exit(backend.shutdown, description="Replay speech shutdown"):
            yield ReplaySpeech(backend, output)
