"""Connect voice preview playback to Qt task and widget lifetimes."""

from collections.abc import Callable

from PySide6.QtCore import QMetaObject, QObject, Signal

from vntts.async_ui import LatestTaskRunner
from vntts.pregeneration.playback.audition import PreviewChunkListener
from vntts.pregeneration.playback.stream import PreviewFeed


class PreviewStream(QObject):
    """Report playback separately from generation and cache publication."""

    started = Signal()
    finished = Signal()
    failed = Signal(str)
    _ready = Signal(object)

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._feed: PreviewFeed | None = None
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
        feed = self._feed = PreviewFeed(self._ready.emit)
        self._cleanup = self.destroyed.connect(feed.stop)
        return feed.append

    def _start(self, feed: PreviewFeed) -> None:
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
        if not self._feed.finish():
            self.stop()
            return False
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
