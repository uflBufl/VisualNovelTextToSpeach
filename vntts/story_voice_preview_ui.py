"""Cancellable playback of a planned voice without leaving the story summary."""

import logging
from collections.abc import Sequence
from hashlib import sha256
from threading import Event
from typing import cast

from PySide6.QtCore import QEvent, QMetaObject, QObject, QThreadPool, Signal
from PySide6.QtMultimedia import QMediaPlayer

from vntts.async_ui import LatestTaskRunner
from vntts.authoring.pcm_playback import PcmPlaybackError
from vntts.path_safety import read_regular_bytes
from vntts.playback_button import PlaybackState
from vntts.pregeneration_audition import VoiceAuditionCancelled, VoiceAuditionError
from vntts.pregeneration_audition_queue import VoiceAuditionCancellation
from vntts.pregeneration_audition_ui import (
    _PrefetchVoiceAuditionPreviewer,
    _PreviewAudio,
    _VoiceAuditionPreviewer,
)
from vntts.pregeneration_voices import VoiceGroup, VoicePlan
from vntts.qt_audio import QtPcmPlayer

logger = logging.getLogger(__name__)


class StoryVoicePreview(QObject):
    statusChanged = Signal(str)
    errorOccurred = Signal(str)
    activeChanged = Signal(bool)
    stateChanged = Signal(str)

    def __init__(
        self,
        service: _VoiceAuditionPreviewer,
        parent: QObject,
        *,
        player: QtPcmPlayer | None = None,
        thread_pool: QThreadPool | None = None,
    ) -> None:
        super().__init__(parent)
        self.service = service
        self.session: _VoiceAuditionPreviewer | None = None
        self._session_cleanup: QMetaObject.Connection | None = None
        self.player = player
        self.runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.runner.finished.connect(self._finished)
        self.preparation_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.preparation_cancellation = VoiceAuditionCancellation()
        self._preparation_cleanup: QMetaObject.Connection | None = None
        self.cancellation = VoiceAuditionCancellation()
        self.active = False
        self.state: PlaybackState = "idle"
        if self.player is not None:
            self._connect_player()

    def _connect_player(self) -> None:
        assert self.player is not None
        self.player.errorOccurred.connect(lambda _code, message: self._failed(message))
        self.player.mediaStatusChanged.connect(self._media_changed)
        self.player.playbackStateChanged.connect(self._playback_changed)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Hide:
            self.stop()
            self.cancel_preparation()
        return super().eventFilter(watched, event)

    def _preview_session(self) -> _VoiceAuditionPreviewer:
        # A click can join the same render that automatic preparation started.
        # Hiding Stories only detaches its waiters so Voices can use the result.
        if self.session is None:
            if getattr(self.service, "supports_prefetch", False) is True:
                service = cast(_PrefetchVoiceAuditionPreviewer, self.service)
                self.session = service.new_session()
                self._session_cleanup = self.destroyed.connect(self.session.close)
            else:
                self.session = self.service
        return self.session

    def prepare(
        self, requests: Sequence[tuple[VoicePlan, VoiceGroup, str, str]]
    ) -> None:
        self.cancel_preparation()
        if (
            not requests
            or getattr(self.service, "supports_prefetch", False) is not True
        ):
            return
        self.preparation_cancellation = VoiceAuditionCancellation()
        self._preparation_cleanup = self.destroyed.connect(
            self.preparation_cancellation.set
        )
        self.preparation_runner.start(
            self._prepare_requests,
            self._preview_session(),
            requests,
            self.preparation_cancellation,
        )

    @staticmethod
    def _prepare_requests(
        session: _PrefetchVoiceAuditionPreviewer,
        requests: Sequence[tuple[VoicePlan, VoiceGroup, str, str]],
        cancellation: Event,
    ) -> None:
        for plan, group, source, text in requests:
            if cancellation.is_set():
                return
            try:
                session.generate(
                    plan,
                    group,
                    source,
                    text=text,
                    cancel_event=cancellation,
                    automatic=True,
                )
            except VoiceAuditionCancelled:
                return
            except OSError, ValueError, VoiceAuditionError:
                continue

    def cancel_preparation(self, *, explicit: bool = False) -> None:
        if explicit:
            self.preparation_cancellation.stop()
        else:
            self.preparation_cancellation.set()
        self.preparation_runner.cancel()
        if self._preparation_cleanup is not None:
            QObject.disconnect(self._preparation_cleanup)
            self._preparation_cleanup = None

    def play(self, plan: VoicePlan, group: VoiceGroup, source: str, text: str) -> None:
        self.stop()
        session = self._preview_session()
        self.cancellation = VoiceAuditionCancellation()
        self.active = True
        self._set_state("preparing")
        self.activeChanged.emit(True)
        self.statusChanged.emit("Preparing selected voice preview...")
        try:
            if self.player is None:
                self.player = QtPcmPlayer(self)
                self._connect_player()
            check_available = getattr(self.player, "check_available", None)
            if callable(check_available):
                check_available()
            peek = getattr(session, "peek", None)
            ready = (
                peek(plan, group, source, text=text, revalidate=False)
                if getattr(session, "supports_prefetch", False) is True
                and callable(peek)
                else None
            )
            if ready is None and session is not self.service:
                ready = getattr(self.service, "peek")(
                    plan, group, source, text=text, revalidate=False
                )
        except (OSError, ValueError, VoiceAuditionError, PcmPlaybackError) as error:
            if not isinstance(error, VoiceAuditionCancelled):
                logger.exception("Unable to prepare selected voice preview")
            self._finished(None, error)
            return
        if ready is not None:
            self._finished(ready, None)
            return
        self.runner.start_with_progress(
            session.generate,
            plan,
            group,
            source,
            text=text,
            cancel_event=self.cancellation,
        )

    def _finished(self, preview: _PreviewAudio | None, error: Exception | None) -> None:
        if not self.active:
            return
        if error is not None:
            self._failed(f"Unable to preview this voice: {error}")
            return
        try:
            if preview is None:
                raise ValueError("Voice preview is unavailable")
            payload = read_regular_bytes(preview.path)
            if sha256(payload).hexdigest() != preview.audio_sha256:
                raise ValueError("Voice preview changed after validation")
            if self.player is None:
                self.player = QtPcmPlayer(self)
                self._connect_player()
            if self.player.play_bytes(payload, source=str(preview.path)) is None:
                self._failed("Unable to start voice preview playback.")
                return
            if self.active and self.state == "preparing":
                self.statusChanged.emit("Starting selected voice preview...")
        except (OSError, ValueError) as failure:
            logger.exception("Unable to validate or start selected voice preview")
            self._failed(f"Unable to play voice preview: {failure}")

    def _playback_changed(self, state: object) -> None:
        if self.active and state == QMediaPlayer.PlaybackState.PlayingState:
            self._set_state("playing")
            self.statusChanged.emit("Playing selected voice preview.")
        elif (
            self.state == "playing" and state == QMediaPlayer.PlaybackState.StoppedState
        ):
            self.stop()

    def _set_state(self, state: PlaybackState) -> None:
        if self.state != state:
            self.state = state
            self.stateChanged.emit(state)

    def _media_changed(self, status: object) -> None:
        if self.active and status == QMediaPlayer.MediaStatus.EndOfMedia:
            self.stop()
            self.statusChanged.emit("Voice preview finished. Play again to compare.")

    def _failed(self, message: str) -> None:
        if self.active:
            self.stop()
            self.statusChanged.emit(message)
            self.errorOccurred.emit(message)

    def stop(self, *, explicit: bool = False) -> None:
        was_active = self.active
        self.active = False
        self._set_state("idle")
        if explicit:
            self.cancel_preparation(explicit=True)
            self.cancellation.stop()
        else:
            self.cancellation.set()
        self.runner.cancel()
        if self.player is not None:
            self.player.stop()
        if was_active:
            self.activeChanged.emit(False)

    def close(self) -> None:
        self.stop()
        self.cancel_preparation()
        if self._session_cleanup is not None:
            QObject.disconnect(self._session_cleanup)
            self._session_cleanup = None
        if self.session is not None and self.session is not self.service:
            self.session.close()
        self.session = None
