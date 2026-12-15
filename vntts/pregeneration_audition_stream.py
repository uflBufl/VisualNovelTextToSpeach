"""One cancellable Rust audio stream per foreground voice audition."""

import logging
from collections.abc import Callable
from queue import SimpleQueue
from threading import Event

import numpy as np
from PySide6.QtCore import QMetaObject, QObject, Signal

from vntts.async_ui import LatestTaskRunner
from vntts.audio.output import StreamingAudioStream, resolve_audio_output
from vntts.pregeneration_audition import PreviewChunkListener
from vntts.speech.synthesis import SynthesisChunk

_START_BUFFER_SECONDS = 0.15


class _Feed:
    def __init__(self, ready: Callable[[_Feed], None]) -> None:
        self.ready = ready
        self.queue: SimpleQueue[SynthesisChunk | None] = SimpleQueue()
        self.stopped = Event()
        self.received = False
        self.output: StreamingAudioStream | None = None

    def append(self, chunk: SynthesisChunk) -> None:
        if self.stopped.is_set() or not len(chunk.pcm):
            return
        self.queue.put(chunk)
        if not self.received:
            self.received = True
            self.ready(self)

    def stop(self) -> None:
        self.stopped.set()
        self.queue.put(None)
        output = self.output
        if output is not None:
            try:
                output.abort()
            except Exception:
                logging.getLogger(__name__).exception("Unable to abort voice preview")

    def play(self, *, progress: Callable[[str], object]) -> None:
        # Keep blocking writes and the final DAC drain off both the model
        # and Qt threads. A short utterance flushes on the end marker.
        first = self.queue.get()
        if first is None or self.stopped.is_set():
            return
        rate = first.sample_rate
        buffers = [first.pcm]
        frames = len(first.pcm)
        ended = False
        while frames < rate * _START_BUFFER_SECONDS:
            chunk = self.queue.get()
            if chunk is None:
                ended = True
                break
            buffers.append(chunk.pcm)
            frames += len(chunk.pcm)
        if self.stopped.is_set():
            return
        try:
            with resolve_audio_output(None).OutputStream(
                samplerate=rate, channels=1, dtype="float32", latency=0.1
            ) as output:
                self.output = output
                if self.stopped.is_set():
                    output.abort()
                    return
                output.write(np.concatenate(buffers).reshape(-1, 1))
                progress("playing")
                while not ended and not self.stopped.is_set():
                    chunk = self.queue.get()
                    if chunk is None:
                        break
                    output.write(chunk.pcm.reshape(-1, 1))
        except Exception:
            if not self.stopped.is_set():
                raise
        finally:
            self.output = None


class PreviewStream(QObject):
    """Report playback separately from generation and cache publication."""

    started = Signal()
    finished = Signal()
    failed = Signal(str)
    _ready = Signal(object)

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._feed: _Feed | None = None
        self._guard: Callable[[], None] | None = None
        self._cleanup: QMetaObject.Connection | None = None
        self._runner = LatestTaskRunner(self)
        self._ready.connect(self._start)
        self._runner.progressChanged.connect(self._progress)
        self._runner.finished.connect(self._finished)

    @property
    def active(self) -> bool:
        return self._feed is not None

    def listen(self, guard: Callable[[], None] | None = None) -> PreviewChunkListener:
        self.stop()
        self._guard = guard
        feed = self._feed = _Feed(self._ready.emit)
        self._cleanup = self.destroyed.connect(feed.stop)
        return feed.append

    def _start(self, feed: _Feed) -> None:
        if feed is not self._feed:
            return
        try:
            if self._guard is not None:
                self._guard()
        except Exception as error:
            self._finished(None, error)
            return
        self._runner.start_with_progress(feed.play)

    def _progress(self, message: str) -> None:
        if message:
            self.started.emit()

    def finish(self) -> bool:
        """Return whether this request supplied PCM instead of a cached clip."""
        if self._feed is None:
            return False
        if not self._feed.received:
            self.stop()
            return False
        self._feed.queue.put(None)
        return True

    def _finished(self, _result: object, error: Exception | None) -> None:
        self.stop()
        if error is not None:
            self.failed.emit(str(error))
        else:
            self.finished.emit()

    def stop(self) -> None:
        if self._feed is None:
            return
        self._runner.cancel()
        self._feed.stop()
        self._feed = None
        self._guard = None
        if self._cleanup is not None:
            QObject.disconnect(self._cleanup)
            self._cleanup = None
