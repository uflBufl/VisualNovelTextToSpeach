"""Unsaved settings and per-game edits for the settings editor."""

from collections.abc import Callable
from typing import TYPE_CHECKING

from vntts.settings import AppSettings, AppSettingsChanges, capture_target_identity

if TYPE_CHECKING:
    from PySide6.QtWidgets import QLineEdit

    from vntts.settings_ui.dialog import SettingsDialog

type Content = dict[str, str | None]


class ContentDrafts:
    """Restore edits on return to a game, keeping its saved pack as the baseline."""

    def __init__(
        self,
        original: AppSettings,
        values: Content,
        lookup: Callable[[str, str | None], Content] | None,
    ) -> None:
        self.target = capture_target_identity(
            original.capture_mode, original.game_window_title
        )
        self._lookup = lookup
        self._edits = {self.target: values}
        self._baselines = {self.target: values}

    @property
    def baseline(self) -> Content:
        return self._baselines[self.target]

    def switch(self, mode: str, title: str | None, current: Content) -> Content | None:
        target = capture_target_identity(mode, title)
        if target == self.target:
            return None
        self._edits[self.target] = current
        if target not in self._edits:
            saved = (
                self._lookup(mode, title)
                if self._lookup
                else AppSettings().game_content()
            )
            self._edits[target] = self._baselines[target] = saved
        self.target = target
        return self._edits[target]


def read_draft(form: SettingsDialog) -> AppSettings:
    """Leave shortcuts unchanged while a recorder may contain an incomplete chord."""

    def optional_text(widget: QLineEdit) -> str | None:
        return widget.text().strip() or None

    changes = AppSettingsChanges(
        retain_uncertain_frames=form.retain_uncertain_frames.isChecked(),
        capture_mode=form.capture_mode.currentData(),
        game_window_title=form.game_window.selected_text().strip() or None,
        ocr_minimum_confidence=form.ocr_minimum_confidence.value(),
        ocr_language=form.ocr_language.code(),
        discover_text_layouts=form.scene_enabled(),
        detect_anecdotes=form.detect_anecdotes.isChecked(),
        read_map_content=form.read_map_content.isChecked(),
        read_screen_pages=form.read_screen_pages.isChecked(),
        audio_source_policy=form.audio_source_policy.currentData(),
        tts_language=optional_text(form.tts_language),
        game_pack=optional_text(form.game_pack),
        voice_manifest=optional_text(form.voice_manifest),
        story_index=optional_text(form.story_index),
        live_sequence_plan=optional_text(form.live_sequence_plan),
        live_sequence_mode=form.live_sequence_mode.currentData(),
        live_speaker_corpus=optional_text(form.live_speaker_corpus),
        generated_audio_manifest=optional_text(form.generated_audio_manifest),
        output_volume_percent=form.output_volume.value(),
        speech_rate_percent=form.speech_rate.value(),
        auto_advance_enabled=form.auto_advance.isChecked(),
        speak_anecdote_hints=form.speak_anecdote_hints.isChecked(),
        speaker_announcement_mode=form.speaker_announcement_mode.currentData(),
        announce_speaker_changes=(
            form.speaker_announcement_mode.currentData() == "all-speakers"
        ),
        auto_advance_key=form.auto_advance_key.currentData(),
        auto_advance_delay_ms=form.auto_advance_delay.value(),
        theme_mode=form.theme_mode.currentData(),
        warm_up_voices=form.warm_up_voices.isChecked(),
        launch_at_login=form.launch_at_login.isChecked(),
        keep_running_on_close=form.keep_running_on_close.isChecked(),
        xtts_terms_accepted=form._xtts_terms_accepted(),
    )
    changes.update(form.speech_models.changes(form.tts_profile.currentText()))
    return form.original_settings.updated(**changes)


def read_settings(form: SettingsDialog) -> AppSettings:
    return read_draft(form).updated(
        read_hotkey=form.read_hotkey.hotkey(),
        live_hotkey=form.live_hotkey.hotkey(),
    )
