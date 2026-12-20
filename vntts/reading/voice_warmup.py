"""Prepare observed and likely next live voices without advancing the story."""

from __future__ import annotations

import logging
from functools import partial
from threading import Lock
from typing import TYPE_CHECKING

from vntts.reading.voice_lookahead import VoiceLookahead
from vntts.voices import normalize_character_name, synthesis_character

if TYPE_CHECKING:
    from vntts.controller import AppController, _ExecutorFuture


class VoiceWarmup:
    def __init__(self, app: AppController, *, lookahead_rows: int) -> None:
        self._app = app
        self._lookahead_rows = lookahead_rows
        self._lock = Lock()
        self._submitted: set[str] = set()
        self._pending: set[_ExecutorFuture] = set()

    def lookahead(self) -> VoiceLookahead:
        # A refreshed catalog can replace the matcher between observations.
        matcher = self._app.dialogue_matcher
        return VoiceLookahead(
            matcher.store, matcher.current_match, lookahead_rows=self._lookahead_rows
        )

    def observe(self, character: str, text: str, *, include_next: bool = True) -> bool:
        """Submit the speaker and at most one recommendation for a live route."""
        app = self._app
        if app.shutdown_requested.is_set() or not app.audio_routing.needs_live_voice(
            character, text
        ):
            return False
        submitted = self._submit(character)
        registry = getattr(app.voice_router, "registry", None)
        if include_next and registry is not None:
            for name in self.lookahead().recommend(character, text):
                voice = registry.resolve(name)
                if voice is not None and self._submit(voice.character):
                    return True
        return submitted

    def pending(self) -> tuple[_ExecutorFuture, ...]:
        """Cancel outside the lock because completion callbacks can run inline."""
        with self._lock:
            return tuple(self._pending)

    def _submit(self, character: str) -> bool:
        app = self._app
        prime = getattr(app.speech_backend, "prime", None)
        executor = app.speech_executor
        if not callable(prime) or executor is None:
            return False
        character = synthesis_character(character)
        key = normalize_character_name(character) or "narrator"
        registry = getattr(app.voice_router, "registry", None)
        if (
            key != "narrator"
            and registry is not None
            and registry.resolve(character) is None
        ):
            return False
        try:
            with self._lock:
                if app.shutdown_requested.is_set() or key in self._submitted:
                    return False
                future = executor.submit(prime, character)
                self._submitted.add(key)
                self._pending.add(future)
        except Exception as error:
            _report_error(character, error)
            return False
        future.add_done_callback(partial(self._finished, character))
        return True

    def _finished(self, character: str, future: _ExecutorFuture) -> None:
        with self._lock:
            self._pending.discard(future)
        if future.cancelled():
            return
        try:
            future.result()
        except Exception as error:
            _report_error(character, error)


def _report_error(character: str, error: Exception) -> None:
    logging.getLogger(__name__).warning(
        "Optional live voice warm-up failed for %s. Speech will prepare "
        "the voice if needed. %s",
        character,
        error,
        exc_info=error,
    )
