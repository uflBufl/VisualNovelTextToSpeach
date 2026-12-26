"""Submit speech outside the reader lock and commit each result under it."""

from __future__ import annotations

import logging
from functools import partial
from typing import TYPE_CHECKING

from vntts.cleanup import attempt_cleanup, cleanup_on_exit

if TYPE_CHECKING:
    from collections.abc import Collection
    from concurrent.futures import Future
    from contextlib import ExitStack

    from vntts.reading.live import LiveDialogReader
    from vntts.reading.tracking import SpeechChunk


class SpeechJobs:
    """Track work on the controller's executors, including cancelled running jobs."""

    def __init__(self, reader: LiveDialogReader) -> None:
        self._reader = reader
        self._futures: dict[Future, SpeechChunk] = {}
        self._playback: Future[None] | None = None

    @property
    def active(self) -> Collection[SpeechChunk]:
        return self._futures.values()

    @property
    def playing(self) -> bool:
        return self._playback is not None

    def unfinished_locked(self) -> bool:
        return any(not future.done() for future in self._futures)

    def cancel_locked(
        self, cleanup: ExitStack, chunk: SpeechChunk | None = None
    ) -> None:
        # Future.cancel can synchronously reenter the reader. Register in reverse
        # order so the ExitStack cancels oldest work first, outside the lock.
        for future, submitted in reversed(self._futures.items()):
            if chunk is None or submitted is chunk:
                cleanup.enter_context(
                    cleanup_on_exit(
                        future.cancel, description="Queued speech cancellation"
                    )
                )

    def submit(self, chunk: SpeechChunk, prepared: object | None) -> None:
        reader = self._reader
        queue = reader.speech
        future: Future
        try:
            if prepared is None:
                future = reader.speech_executor.submit(queue.workers.prepare, chunk)
            else:
                future = reader.playback_executor.submit(
                    queue.workers.play, chunk, prepared
                )
        except Exception as error:
            with reader.state_lock:
                release = queue.complete_locked(chunk, failed=True)
            self._report_result(chunk, release, error)
            return
        with reader.state_lock:
            self._futures[future] = chunk
            if prepared is not None:
                self._playback = future
            stale = not queue.pending_locked(chunk)
            if stale:
                reader.pipeline.queue_changed_locked()
        # Clear can win during submit, or a worker can finish inline. Always
        # install the callback before trying to cancel the late submission.
        future.add_done_callback(self._finished)
        if stale:
            future.cancel()

    def _finished(self, future: Future) -> None:
        reader = self._reader
        queue = reader.speech
        cancelled = future.cancelled()
        error = None if cancelled else future.exception()
        failed = cancelled or error is not None
        result = None if failed else future.result()
        with reader.state_lock:
            chunk = self._futures.pop(future)
            playback = future is self._playback
            if playback:
                self._playback = None
                release = queue.complete_locked(chunk, failed=failed)
            else:
                release = queue.preparation_finished_locked(chunk, result)
        try:
            # Playback-end listeners must see only the remaining queue.
            if playback:
                reader.playback.finish_output(chunk)
            self._report_result(chunk, release, error)
        finally:
            queue.dispatch()
        if playback:
            reader.advance.maybe_schedule()

    def _report_result(
        self, chunk: SpeechChunk, release: bool, error: BaseException | None
    ) -> None:
        if release:
            attempt_cleanup(
                partial(self._reader.reject_chunk, chunk),
                description="Rejected speech admission release",
                primary_error=error,
            )
        if isinstance(error, Exception):
            self._reader._report_worker_error(error)
        elif error is not None:
            # Raising from a Future callback would terminate the executor thread.
            logging.getLogger(__name__).error("Speech worker stopped", exc_info=error)
