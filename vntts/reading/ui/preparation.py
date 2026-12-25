"""Temporary attachment of Reading to audio being generated in Stories."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Qt, Signal

from vntts.reading.sequence.status import SequenceUnavailableReason
from vntts.settings import AppSettings, capture_target_identity

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.pregeneration.ui.dialog import OfflineAudioPreparationDialog


def preparation_audio_identity(settings: AppSettings) -> tuple[str | None, ...]:
    # The same generation can gain an optional sequence after playback starts.
    return (
        settings.game_pack,
        settings.story_index,
        settings.voice_manifest,
        settings.generated_audio_manifest,
    )


def reading_pack_identity(settings: AppSettings) -> tuple[str | None, ...]:
    return (*preparation_audio_identity(settings), settings.live_sequence_plan)


def playback_source(settings: AppSettings) -> tuple[str | None, ...]:
    return (
        settings.active_profile_id,
        *capture_target_identity(settings.capture_mode, settings.game_window_title),
        *reading_pack_identity(settings),
        settings.live_speaker_corpus,
    )


def ordinary_runtime_settings(settings: AppSettings) -> AppSettings:
    if not settings.live_sequence_plan and settings.live_sequence_mode == "audio-auto":
        return settings.updated(live_sequence_mode="off")
    return settings


def needs_live_speech(settings: AppSettings) -> bool:
    return (
        settings.read_screen_pages
        or not settings.story_index
        or settings.audio_source_policy == "live-tts-only"
    )


@dataclass(slots=True)
class _Selection:
    base: AppSettings
    settings: AppSettings
    reason: SequenceUnavailableReason | None
    preparing: bool = False
    subscription: _ProgressSubscription | None = None

    def apply_to(self, preferences: AppSettings) -> AppSettings:
        # Preference edits change routing without replacing the selected audio.
        source = self.settings
        if preferences.force_live_narrator != self.base.force_live_narrator:
            source = source.updated(force_live_narrator=preferences.force_live_narrator)
        if preferences.live_sequence_mode != self.base.live_sequence_mode:
            source = source.updated(live_sequence_mode=preferences.live_sequence_mode)
        self.settings = source
        self.base = preferences
        return preferences.updated(
            game_pack=source.game_pack,
            story_index=source.story_index,
            voice_manifest=source.voice_manifest,
            live_sequence_plan=source.live_sequence_plan,
            generated_audio_manifest=source.generated_audio_manifest,
            live_speaker_corpus=source.live_speaker_corpus,
            live_sequence_mode=source.live_sequence_mode,
            force_live_narrator=source.force_live_narrator,
        )


@dataclass(slots=True, eq=False)
class _ProgressSubscription:
    """Identify a backend's queued events and answer its off-thread status checks."""

    selection: _Selection

    def __call__(self) -> str | None:
        # Playback workers must not access the Qt panel, which may be gone.
        if self.selection.subscription is self and not self.selection.preparing:
            return (
                "Preparation is stopped; this dialogue has no prepared audio yet. "
                "Open Stories and continue preparation."
            )
        return None


class PreparationReadingSession(QObject):
    """Own the selected source independently of the current Stories panel."""

    _line = Signal(object, bool, str, str)

    def __init__(
        self,
        parent: QObject,
        controller: AppController,
        *,
        preferences: Callable[[], AppSettings],
        panel: Callable[[], OfflineAudioPreparationDialog | None],
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._preferences = preferences
        self._panel = panel
        self._selected: _Selection | None = None
        self._stopped = False
        self._line.connect(self._forward_line, Qt.ConnectionType.QueuedConnection)

    @property
    def selected(self) -> AppSettings | None:
        return self._selected.settings if self._selected else None

    @property
    def preparing(self) -> bool:
        return self._selected is not None and self._selected.preparing

    @property
    def sequence_reason(self) -> SequenceUnavailableReason | None:
        return self._selected.reason if self._selected else None

    def available_settings(self) -> AppSettings | None:
        factory = getattr(self._panel(), "runtime_playback_settings", None)
        candidate = factory() if callable(factory) else None
        return candidate if isinstance(candidate, AppSettings) else None

    def reason_for(
        self, settings: AppSettings, *, require_preparation: bool
    ) -> SequenceUnavailableReason | None:
        selected = self._selected
        if (
            not require_preparation
            and selected is not None
            and reading_pack_identity(selected.settings)
            == reading_pack_identity(settings)
        ):
            return selected.reason
        getter = getattr(self._panel(), "runtime_sequence_unavailable_reason", None)
        reason = getter() if callable(getter) else None
        return reason if isinstance(reason, SequenceUnavailableReason) else None

    def retain(
        self,
        settings: AppSettings,
        *,
        sequence_reason: SequenceUnavailableReason | None = None,
    ) -> None:
        """Commit a successful handoff. Ordinary Reading releases the attachment."""
        preferences = self._preferences()
        identity = reading_pack_identity(settings)
        if identity == reading_pack_identity(preferences):
            self.release()
            return
        selected = self._selected
        reason = sequence_reason if settings.live_sequence_plan is None else None
        if selected is None or reading_pack_identity(selected.settings) != identity:
            self.release()
            selected = _Selection(preferences, settings, reason)
            self._selected = selected
        else:
            selected.base = preferences
            selected.settings = settings
            selected.reason = reason
        self._refresh_activity(settings)

    def release(self) -> None:
        if self._selected is not None:
            self._selected.subscription = None
            self._selected = None
            self._clear_position()

    def runtime_settings(self, preferences: AppSettings | None = None) -> AppSettings:
        preferences = preferences if preferences is not None else self._preferences()
        selected = self._selected
        if selected is None:
            return ordinary_runtime_settings(preferences)
        if playback_source(preferences) != playback_source(selected.base):
            self.release()
        elif any(
            path and not Path(path).is_file()
            for path in reading_pack_identity(selected.settings)
        ):
            logging.getLogger(__name__).warning(
                "Prepared playback files are missing; retaining user preferences: %s",
                selected.settings.game_pack,
            )
            self.release()
        else:
            return selected.apply_to(preferences)
        return ordinary_runtime_settings(preferences)

    def progressive_settings(self) -> AppSettings | None:
        if self._selected is None:
            return None
        settings = self.runtime_settings()
        if self._selected is None or settings.game_pack is not None:
            return None
        return settings if settings.generated_audio_manifest else None

    def loaded_settings(self) -> AppSettings | None:
        settings = self.progressive_settings()
        loaded = getattr(self._controller, "settings", None)
        if (
            settings is None
            or not isinstance(loaded, AppSettings)
            or reading_pack_identity(loaded) != reading_pack_identity(settings)
        ):
            return None
        return settings

    def _matching_panel(
        self, settings: AppSettings | None
    ) -> OfflineAudioPreparationDialog | None:
        if settings is None:
            return None
        candidate = self.available_settings()
        if candidate is not None and preparation_audio_identity(
            candidate
        ) == preparation_audio_identity(settings):
            return self._panel()
        return None

    def _refresh_activity(self, settings: AppSettings | None) -> None:
        panel = self._matching_panel(settings)
        if self._selected is not None:
            self._selected.preparing = panel is not None and panel.has_pending_work()
        if panel is None:
            self._clear_position()

    def activity_changed(self) -> None:
        # A queued notification may come from the optional sequence finishing
        # while the foreground job is still running.
        self._refresh_activity(self.progressive_settings())

    def panel_closed(self) -> None:
        if self._selected is not None:
            self._selected.preparing = False
        self._clear_position()

    def _clear_position(self) -> None:
        clear = getattr(self._panel(), "clear_reading_position", None)
        if callable(clear):
            clear()

    def stop(self) -> None:
        self._stopped = True
        if self._selected is not None:
            self._selected.subscription = None
        self._clear_position()

    def resume(self) -> None:
        if self._stopped:
            self._stopped = False
            self.bind()

    def bind(self) -> None:
        """Connect the loaded backend to this session, never to a particular panel."""
        if self.loaded_settings() is None:
            return
        selected = self._selected
        assert selected is not None
        backend = getattr(self._controller, "speech_backend", None)
        if backend is None:
            return
        setter = getattr(self._controller, "set_sequence_unavailable_reason", None)
        if callable(setter):
            setter(selected.reason)
        if self._stopped:
            return
        # Reapplying the same settings to a running backend must not drop
        # observations already queued by that backend.
        current = selected.subscription
        if (
            current is not None
            and getattr(backend, "progress_wait_description", None) is current
        ):
            return
        subscription = _ProgressSubscription(selected)
        selected.subscription = subscription
        notify = partial(self._line.emit, subscription)
        backend.progress_wait_request = partial(notify, True)
        backend.progress_line_observed = partial(notify, False)
        backend.progress_wait_description = subscription

    def _forward_line(
        self,
        subscription: _ProgressSubscription,
        prioritize: bool,
        line_id: str,
        text_sha256: str,
    ) -> None:
        if self._selected is None or subscription is not self._selected.subscription:
            return
        panel = self._matching_panel(self.progressive_settings())
        if panel is None:
            return
        if prioritize:
            if panel.has_pending_work():
                panel.prioritize_line(line_id, text_sha256)
        else:
            panel.readingLineObserved.emit(line_id, text_sha256)
