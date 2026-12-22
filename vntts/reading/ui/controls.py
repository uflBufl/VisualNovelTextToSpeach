"""Publish one Reading state to the tray, dashboard and compact controls."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QApplication

from vntts.action_icons import set_action_icon
from vntts.audio.system import system_output_available
from vntts.reading.status import RuntimeControlState
from vntts.settings import is_live_sequence_audio_mode
from vntts.speech.presentation import narrator_voice_label
from vntts.voice_library import VoiceLibrary

if TYPE_CHECKING:
    from vntts.app import TrayApplication
    from vntts.reading.sequence.status import LiveSequenceStatus


class ReadingControls(QObject):
    def __init__(self, tray: TrayApplication) -> None:
        super().__init__(tray)
        self.tray = tray
        self.presented = RuntimeControlState()
        self.reported_live = False
        self.reported_paused = False
        self._expected_count = 0

    def _snapshot(self) -> dict[str, bool | str]:
        controller = self.tray.controller
        for owner in (controller, getattr(controller, "live_reader", None)):
            load = getattr(owner, "runtime_control_snapshot", None)
            if callable(load):
                snapshot = load()
                if isinstance(snapshot, dict):
                    return snapshot
        return {}

    def _unavailable_reason(self) -> str | None:
        tray = self.tray
        if tray.narrator_dialog is not None:
            return "Save or cancel your narrator selection in Voices before reading."
        if tray.lifecycle.shutting_down:
            return "VNTTS is shutting down."
        if tray.lifecycle.busy:
            return "Speech model and voices are loading. Controls will unlock automatically."
        if tray.reading_startup.window_hint:
            return tray.reading_startup.window_hint
        if tray.last_controller_error:
            return f"{tray.last_controller_error} Select Check readiness to recover."
        return None

    def state(self) -> RuntimeControlState:
        return self._state(self.tray.controller.poll_live_sequence_status())

    def _state(self, sequence: LiveSequenceStatus | None) -> RuntimeControlState:
        tray = self.tray
        retrying_window = tray.reading_startup.retry_settings is not None
        enabled = tray.lifecycle.controller_available
        if tray._capture_setup_pending and not tray.settings.onboarding_completed:
            enabled = False
        changed_source = enabled and not tray.reading_startup.loaded_source_matches()
        choosing_voice = tray.narrator_dialog is not None
        # A busy cursor cannot authorize an indexed read or a fallback to OCR.
        ready = (
            enabled
            and sequence is not None
            and not (changed_source or retrying_window or choosing_voice)
        )
        can_initialize = (
            (not tray.lifecycle.ready or changed_source or retrying_window)
            and tray.settings.onboarding_completed
            and tray.lifecycle.accepting_actions
            and not choosing_voice
            and (not tray.last_controller_error or retrying_window)
        )
        start = tray.lifecycle.reading_start
        autostart = (
            start is not None
            and start.start_live
            and tray.lifecycle.may_resume(start.generation)
        )
        snapshot = self._snapshot()
        live = getattr(tray.controller, "is_live_running", False)
        one_shot = getattr(tray.controller, "is_one_shot_read_running", False)
        indexed_current = (
            self.presented.indexed_current
            if sequence is None
            else isinstance(getattr(sequence, "indexed_current_event_id", None), str)
        )
        read_shortcut, live_shortcut = tray._shortcut_labels
        if (
            sys.platform == "darwin"
            and tray.hotkey_listener is not None
            and not tray.hotkey_listener.active
        ):
            read_shortcut = live_shortcut = ""
        return RuntimeControlState(
            read_shortcut=read_shortcut,
            live_shortcut=live_shortcut,
            ready=ready,
            can_initialize=can_initialize,
            indexed_current=indexed_current,
            live=live if isinstance(live, bool) else self.reported_live,
            starting=tray.live_scope.pending
            or bool(snapshot.get("starting", one_shot is True)),
            paused=bool(snapshot.get("paused", self.reported_paused)),
            speaking=bool(snapshot.get("speaking", False)),
            game_audio=bool(snapshot.get("game_audio", False)),
            speaking_character=str(snapshot.get("speaking_character") or ""),
            speaking_text=str(snapshot.get("speaking_text") or ""),
            audio_source=str(snapshot.get("audio_source") or ""),
            playback_voice=str(snapshot.get("playback_voice") or ""),
            anecdote_active=snapshot.get("anecdote_active") is True,
            document_title=str(snapshot.get("document_title") or ""),
            reading_notice=str(snapshot.get("reading_notice") or ""),
            loading_voice=tray.lifecycle.loading_voice,
            finding_current_line=tray.live_scope.pending,
            window_hint=(
                tray.reading_startup.window_hint
                if not choosing_voice and tray.lifecycle.accepting_actions
                else None
            ),
            waiting_for_game=(
                tray.live_scope.waiting_for_focus
                or (
                    live is True
                    and getattr(tray.controller, "game_focused", True) is False
                )
            ),
            queued=bool(snapshot.get("queued", False)),
            output_interrupted=bool(snapshot.get("output_interrupted", False)),
            output_available=system_output_available(),
            transition=(
                "stopping"
                if tray.live_stop_runner.active
                else "starting"
                if tray.live_scope.pending or autostart
                else None
            ),
            needs_readiness_check=bool(
                tray.last_controller_error and not retrying_window
            ),
            unavailable_reason=self._unavailable_reason(),
        )

    def present(self, state: RuntimeControlState) -> None:
        tray = self.tray
        self.presented = state
        tray.read_action.setEnabled(state.can_read)
        tray.live_action.setEnabled(state.can_toggle_live)
        tray.pause_action.setEnabled(state.can_pause)
        tray.read_action.setText(state.read_label)
        tray.pause_action.setText(state.pause_label)
        tray.live_action.setText(state.live_label)
        set_action_icon(tray.pause_action, state.pause_icon)
        set_action_icon(tray.live_action, state.live_icon)
        self._update_sequence_actions()
        tray.dashboard.set_runtime_controls(state)
        tray.compact_controller.set_runtime_controls(state)
        tray.read_action.setToolTip(tray.dashboard.read_button.toolTip())
        live_hint = (
            state.live_label if state.can_toggle_live else state.reason_for("live")
        )
        if state.can_toggle_live and state.live_shortcut:
            live_hint = f"{live_hint} ({state.live_shortcut})"
        tray.live_action.setToolTip(live_hint)
        tray.pause_action.setToolTip(tray.dashboard.pause_button.toolTip())

    def _update_sequence_actions(self) -> None:
        enabled = self.presented.can_navigate_sequence
        self.tray.sequence_resync_action.setEnabled(enabled)
        self.tray.sequence_expected_action.setEnabled(
            enabled and self._expected_count > 0
        )

    def set_sequence_status(self, status: LiveSequenceStatus) -> None:
        if getattr(status, "mode", None) not in {
            "off",
            "shadow",
            "audio-manual",
            "audio-auto",
        }:
            return
        tray = self.tray
        tray.dashboard.set_sequence_status(status)
        tray.compact_controller.set_sequence_status(status)
        manual = (
            is_live_sequence_audio_mode(status.mode) and status.state != "unavailable"
        )
        tray.sequence_resync_action.setVisible(manual)
        tray.sequence_expected_action.setVisible(manual)
        count = status.expected_candidate_count if manual else 0
        self._expected_count = count
        self._update_sequence_actions()
        tray.sequence_expected_action.setText(
            "Use expected next line"
            if count == 1
            else f"Choose among {count} expected lines..."
            if count > 1
            else "No expected next line"
        )

    def refresh_playback(self) -> RuntimeControlState:
        state = self.state()
        self.present(state)
        return state

    def read_presented(self) -> None:
        self.tray.read_once(indexed_current=self.presented.indexed_current)

    def toggle_presented(self) -> bool:
        # A click belongs to the displayed action even if the player just
        # changed state. A hotkey deliberately toggles the current state.
        if self.presented.transition == "stopping":
            return False
        if self.presented.active or self.presented.transition == "starting":
            self.tray._request_stop_reading()
            return False
        return self.tray.toggle_live(
            start_only=True,
            reveal_game=self.tray.dashboard.focus_game_on_start.isChecked(),
        )

    def toggle_pause(self) -> None:
        presented = self.presented
        state = self.state()
        if (
            QApplication.activeModalWidget() is not None
            or not presented.can_pause
            or not state.can_pause
            or presented.output_interrupted != state.output_interrupted
        ):
            return
        if presented.paused != state.paused:
            self.present(state)
            return
        if state.output_interrupted:
            self.tray.suspend_voice_auditions()
        self.tray.set_speech_paused(self.tray.controller.toggle_speech_pause())

    def stop_activity_changed(self, active: bool) -> None:
        self._update_setup()
        if active:
            # Modal actions can start a stop between two playback notifications.
            self.refresh_playback()

    def _update_setup(self) -> None:
        tray = self.tray
        tray.dashboard.prepare_reading_button.setEnabled(
            tray.lifecycle.accepting_actions
            and not tray.live_stop_runner.active
            and tray.narrator_dialog is None
        )

    def blocks_voice_changes(self) -> bool:
        preparation = self.tray.pregeneration_dialog
        return bool(
            preparation is not None
            and preparation.has_pending_work()
            and preparation.workflow.inputs_fixed is not True
        )

    def _update_launchers(self, preparing: bool) -> None:
        tray = self.tray
        dashboard = tray.dashboard
        choosing_voice = tray.narrator_dialog is not None
        can_configure = tray.lifecycle.accepting_actions and not choosing_voice
        available = can_configure and not tray.live_stop_runner.active
        voice_available = available and not self.blocks_voice_changes()
        for action in (
            tray.pregeneration_action,
            tray.diagnostics_action,
            tray.readiness_action,
            tray.profiles_action,
            tray.corrections_action,
            tray.ocr_review_action,
            tray.setup_action,
            tray.assets_action,
        ):
            action.setEnabled(can_configure and not preparing)
        tray.history_action.setEnabled(available and not preparing)
        tray.capture_settings_action.setEnabled(available and not preparing)
        tray.voice_preview_action.setEnabled(voice_available)
        tray.speaker_mapping.action.setEnabled(voice_available)
        tray.reading_calibration.sync_controls(available)
        tray.settings_action.setEnabled(available)
        self._update_setup()
        for button in dashboard.loading_blocked_buttons:
            if button is dashboard.settings_button:
                button.setEnabled(available)
            elif button is dashboard.narrator_voice_button:
                button.setEnabled(voice_available)
            else:
                button.setEnabled(can_configure and not preparing)
        dashboard.character_browser.setEnabled(voice_available)

    def suspend_modal_launchers(self) -> None:
        tray = self.tray
        for action in (
            tray.voice_preview_action,
            tray.speaker_mapping.action,
            tray.history_action,
            tray.settings_action,
            tray.capture_settings_action,
        ):
            action.setEnabled(False)
        tray.reading_calibration.sync_controls(False)
        tray.dashboard.settings_button.setEnabled(False)

    def refresh(self) -> None:
        tray = self.tray
        tray._sync_recent_dialogue_source()
        sequence = tray.controller.poll_live_sequence_status()
        state = self._state(sequence)
        preparation = tray.pregeneration_dialog
        preparing = preparation is not None and preparation.has_pending_work()
        if preparation is not None:
            preparation.setEnabled(preparing or not tray.lifecycle.busy)
        tray.dashboard.set_loading(tray.lifecycle.busy)
        self.present(state)
        tray._update_speech_runtime(state, preparing)
        self._update_launchers(preparing)
        self._update_speech_identity()
        if sequence is not None:
            self.set_sequence_status(sequence)

    def _update_speech_identity(self) -> None:
        tray = self.tray
        if tray.lifecycle.controller_available:
            resolve_voice = getattr(tray.controller, "_resolve_voice_label", None)
            if callable(resolve_voice):
                try:
                    narrator = resolve_voice("Narrator")
                except Exception:
                    narrator = None
                if isinstance(narrator, str):
                    tray.dashboard.set_speech_identity(
                        tray._runtime_settings(), narrator
                    )
        else:
            library = getattr(tray.controller, "voice_library", None)
            if isinstance(library, VoiceLibrary):
                tray.dashboard.set_speech_identity(
                    tray.settings, narrator_voice_label(tray.settings, library)
                )
