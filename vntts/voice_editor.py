"""One owner for a Voices edit, from the first preview through runtime apply."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QDialog

from vntts.application_lifecycle import QuitPhase
from vntts.settings import AppSettings, AppSettingsChanges, user_preferences

if TYPE_CHECKING:
    from vntts.app import TrayApplication
    from vntts.game_narrator_ui import GameNarratorDialog
    from vntts.pregeneration_ui import OfflineAudioPreparationDialog


@dataclass
class _Playback:
    play: Callable[[], None] | None
    result: int | None = None


@dataclass(eq=False)
class VoiceEditorSession:
    dialog: GameNarratorDialog
    initial: AppSettings
    preparation: OfflineAudioPreparationDialog | None
    offline: bool
    return_to_stories: bool
    resume_live: bool
    speaker: str | None
    playback: _Playback | None = None

    def preferences(self, current: AppSettings, selected: AppSettings) -> AppSettings:
        # The editor may have opened with a wizard draft or an offline engine.
        # Only commit voice fields actually edited since that snapshot.
        changes: AppSettingsChanges = {}
        if selected.tts_speaker != self.initial.tts_speaker:
            changes["tts_speaker"] = selected.tts_speaker
        if (
            not self.offline
            and selected.tts_speaker_wav != self.initial.tts_speaker_wav
        ):
            changes["tts_speaker_wav"] = selected.tts_speaker_wav
        if selected.voice_manifest != self.initial.voice_manifest:
            changes["voice_manifest"] = selected.voice_manifest
        return user_preferences(current.updated(**changes))

    def apply_to_stories(
        self, settings: AppSettings, current: OfflineAudioPreparationDialog | None
    ) -> None:
        if (
            current is self.preparation
            and current is not None
            and not current.has_pending_work()
        ):
            current.apply_narrator_settings(settings, voice_changed=True)


@dataclass(eq=False)
class _StoryRequest:
    preparation: OfflineAudioPreparationDialog
    character: str | None


class VoiceEditorController:
    def __init__(self, tray: TrayApplication) -> None:
        self.tray = tray
        self.current: VoiceEditorSession | None = None
        self._reopen: _StoryRequest | None = None

    @property
    def dialog(self) -> GameNarratorDialog | None:
        return self.current.dialog if self.current else None

    @property
    def speaker(self) -> str | None:
        return self.current.speaker if self.current else None

    def attach(
        self,
        dialog: GameNarratorDialog,
        *,
        initial: AppSettings,
        offline: bool = False,
        resume_live: bool = False,
        speaker: str | None = None,
    ) -> VoiceEditorSession:
        tray = self.tray
        self._reopen = None
        self.current = session = VoiceEditorSession(
            dialog=dialog,
            initial=initial,
            preparation=tray.pregeneration_dialog,
            offline=offline,
            return_to_stories=offline
            or tray.dashboard.sections.currentWidget() is tray.dashboard.stories_stack,
            resume_live=resume_live,
            speaker=speaker,
        )
        dialog.finished.connect(partial(self.finish, session))
        return session

    def revisit(
        self,
        *,
        character: str | None,
        resume_live: bool | None,
        recovery: bool,
        for_preparation: bool,
    ) -> None:
        tray = self.tray
        session = self.current
        assert session is not None
        editor = session.dialog
        if for_preparation and not session.offline:
            if (
                editor.can_change_context
                and session.speaker is None
                and not session.resume_live
                and session.playback is None
                and tray._onboarding_voice_wizard is None
            ):
                preparation = tray.pregeneration_dialog
                assert preparation is not None
                self._reopen = _StoryRequest(preparation, character)
                editor.reject()
                return
            editor.show_story_context_blocked()
        elif character is not None:
            if (
                for_preparation
                and character != editor.selected_role
                and not editor.can_change_context
            ):
                editor.show_story_context_blocked()
            else:
                editor.select_role(character)
                if recovery:
                    session.speaker = character
                    editor.set_recovery_context(
                        character, resume_live=bool(resume_live)
                    )
        session.resume_live |= bool(resume_live)
        tray.show_dashboard()
        tray.dashboard.show_voices()

    def _open_stories_editor(self, request: _StoryRequest) -> None:
        if self._reopen is not request:
            return
        self._reopen = None
        if (
            request.preparation is self.tray.pregeneration_dialog
            and self.current is None
        ):
            self.tray.open_voice_previews(
                character=request.character, for_preparation=True
            )

    def cancel_resume(self) -> None:
        self._reopen = None
        if self.current is not None:
            self.current.resume_live = False

    def stop_playback(self) -> bool:
        """Keep an accepted editor result until the reader has stopped."""
        self.cancel_resume()
        if self.current is None or self.current.playback is None:
            return False
        self.current.playback.play = None
        return True

    def prepare_playback(
        self, session: VoiceEditorSession, play: Callable[[], None]
    ) -> None:
        tray = self.tray
        dialog = session.dialog
        if (
            session is not self.current
            or dialog._closing is True
            or not tray.lifecycle.accepting_actions
        ):
            dialog.voice_panel.stop_playback()
            return
        if session.playback is not None:
            session.playback.play = play
            return
        if tray._live_scope_generation is not None:
            session.resume_live = True
            tray._cancel_live_scope()
            tray._apply_controller_action_state()
        if not tray._needs_modal_stop():
            play()
            return
        if tray.live_stop_runner.active:
            tray.set_status(
                "Reading is already stopping; retry the preview when ready."
            )
            dialog.voice_panel.stop_playback()
            return
        session.resume_live |= tray.controller.is_live_running is True
        session.playback = _Playback(play)
        dialog.voice_panel.set_playback_progress(
            "Pausing reading before voice playback..."
        )
        tray._stop_live_then(
            partial(self._playback_ready, session, True),
            "",
            on_failure=partial(self._playback_ready, session, False),
        )

    def _playback_ready(
        self, session: VoiceEditorSession, stopped: bool, error: Exception | None = None
    ) -> None:
        pending, session.playback = session.playback, None
        if pending is None or session is not self.current:
            return
        dialog = session.dialog
        dialog.voice_panel.set_playback_progress("")
        if not stopped:
            session.resume_live = False
        if pending.result is not None:
            dialog.voice_panel.stop_playback()
            self.finish(session, pending.result, discard=not stopped and error is None)
        elif stopped and pending.play is not None and dialog._closing is not True:
            pending.play()
        else:
            dialog.voice_panel.stop_playback()

    def _show_error(self, message: str) -> None:
        tray = self.tray
        tray.support_log.add("error", message)
        tray.dashboard.set_voice_save_error(message)
        tray.dashboard.show_voices()

    def _rollback(self, dialog: GameNarratorDialog, reason: str | None = None) -> None:
        # The dialog writes the binding before emitting Accepted. Revert only
        # that write if the enclosing settings transaction cannot commit.
        try:
            dialog.restore_initial_voice_bindings()
        except (OSError, ValueError) as error:
            message = f"Could not restore the previous voice. {error}"
            if reason:
                message = f"{reason}\n{message}"
            if self.tray.lifecycle.closing:
                self.tray.support_log.add("error", message)
            else:
                self._show_error(message)
        else:
            if reason:
                self._show_error(f"{reason}\nThe previous voice was restored.")

    def _save(self, session: VoiceEditorSession) -> bool:
        tray = self.tray
        dialog = session.dialog
        if dialog.result_settings is None:
            self._show_error("Voice selection finished without saved settings")
            return False
        candidate = session.preferences(tray.settings, dialog.result_settings)
        try:
            tray._save_settings_candidate(candidate)
        except OSError as error:
            self._rollback(dialog, f"Unable to save voices. {error}")
            return False
        tray.settings = candidate
        tray.dashboard.set_configuration(candidate)
        tray.dashboard.set_voice_save_error("")
        if not tray._sync_active_profile(report_error=self._show_error):
            session.return_to_stories = False
        session.apply_to_stories(candidate, tray.pregeneration_dialog)
        return True

    def finish(
        self, session: VoiceEditorSession, result: int, *, discard: bool = False
    ) -> None:
        if session is not self.current:
            return
        if session.playback is not None:
            if session.playback.result is None:
                session.playback.result = result
            return
        # Consume this session before any UI work can deliver another signal.
        self.current = None
        tray = self.tray
        tray._apply_controller_action_state()
        accepted = result == QDialog.DialogCode.Accepted
        if tray.lifecycle.closing or discard:
            self._reopen = None
            if accepted:
                self._rollback(session.dialog)
            tray._finish_unknown_speaker_mapping(
                session.speaker, resolved=False, resume_live=False
            )
            self._detach(session, return_to_stories=False)
            tray._advance_quit(QuitPhase.CLOSING_VOICES)
            return

        if accepted:
            self._reopen = None
        try:
            saved = accepted and self._save(session)
            if accepted and not saved:
                session.return_to_stories = False
                session.resume_live = False
            resolved = bool(
                saved
                and session.speaker
                and session.dialog.voice_library.binding(session.speaker) is not None
            )
            finish_mapping = partial(
                self.finish_mapping,
                session.speaker,
                resolved=resolved,
                resume_live=session.resume_live,
            )
            wait_for_apply = saved and bool(session.speaker or session.resume_live)
            if saved:
                tray._reload_game_narrator(
                    after_apply=finish_mapping if wait_for_apply else None
                )
        finally:
            self._detach(session, return_to_stories=session.return_to_stories)
        if not wait_for_apply and not tray._reload_prepared_pocket_model(
            after_apply=finish_mapping
        ):
            finish_mapping()
        if tray._onboarding_voice_wizard is not None:
            tray._resume_onboarding_after_voices()
        if self._reopen is not None:
            QTimer.singleShot(0, tray, partial(self._open_stories_editor, self._reopen))

    def _detach(self, session: VoiceEditorSession, *, return_to_stories: bool) -> None:
        tray = self.tray
        if tray.pregeneration_dialog is not None:
            tray.pregeneration_dialog.set_voice_editor_open(False)
            if return_to_stories and session.preparation is tray.pregeneration_dialog:
                tray.dashboard.show_stories()
        tray.dashboard.remove_narrator(session.dialog)
        session.dialog.deleteLater()

    def finish_mapping(
        self, speaker: str | None, *, resolved: bool, resume_live: bool
    ) -> None:
        tray = self.tray
        resume = tray._finish_unknown_speaker_mapping(
            speaker, resolved=resolved, resume_live=resume_live
        )
        if (
            resume
            and self.current is None
            and tray.lifecycle.accepting_actions
            and not tray.controller.is_live_running
        ):
            tray.toggle_live()
