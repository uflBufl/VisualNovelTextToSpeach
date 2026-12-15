"""One cancellable Rust audio stream per foreground voice audition."""

import logging
from collections.abc import Callable
from queue import SimpleQueue
from threading import Event

import numpy as np

from vntts.audio.output import StreamingAudioStream, resolve_audio_output
from vntts.speech.synthesis import SynthesisChunk

_START_BUFFER_SECONDS = 0.15


class PreviewFeed:
    """Buffer synthesized PCM and drain it on the playback worker."""

    def __init__(self, ready: Callable[[PreviewFeed], None]) -> None:
        self._ready = ready
        self._queue: SimpleQueue[SynthesisChunk | None] = SimpleQueue()
        self._stopped = Event()
        self._received = False
        self._output: StreamingAudioStream | None = None

    def append(self, chunk: SynthesisChunk) -> None:
        if self._stopped.is_set() or not len(chunk.pcm):
            return
        self._queue.put(chunk)
        if not self._received:
            self._received = True
            self._ready(self)

    def finish(self) -> bool:
        """End a live stream, or report a cache hit with no PCM to drain."""
        if not self._received:
            return False
        self._queue.put(None)
        return True

    def stop(self) -> None:
        self._stopped.set()
        self._queue.put(None)
        output = self._output
        if output is not None:
            try:
                output.abort()
            except Exception:
                logging.getLogger(__name__).exception("Unable to abort voice preview")

    def play(self, *, progress: Callable[[str], object]) -> None:
        # Keep blocking writes and the final DAC drain off both the model
        # and Qt threads. A short utterance flushes on the end marker.
        first = self._queue.get()
        if first is None or self._stopped.is_set():
            return
        rate = first.sample_rate
        buffers = [first.pcm]
        frames = len(first.pcm)
        ended = False
        while frames < rate * _START_BUFFER_SECONDS:
            chunk = self._queue.get()
            if chunk is None:
                ended = True
                break
            buffers.append(chunk.pcm)
            frames += len(chunk.pcm)
        if self._stopped.is_set():
            return
        try:
            with resolve_audio_output(None).OutputStream(
                samplerate=rate, channels=1, dtype="float32", latency=0.1
            ) as output:
                self._output = output
                if self._stopped.is_set():
                    output.abort()
                    return
                output.write(np.concatenate(buffers).reshape(-1, 1))
                progress("playing")
                while not ended and not self._stopped.is_set():
                    chunk = self._queue.get()
                    if chunk is None:
                        break
                    output.write(chunk.pcm.reshape(-1, 1))
        except Exception:
            if not self._stopped.is_set():
                raise
        finally:
            self._output = None
