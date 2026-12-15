"""Coordinate the optional voice menu and recovery after an interrupted edit."""

from __future__ import annotations

import sys
from functools import partial
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Qt, QTimer, Slot
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMessageBox

from vntts.action_icons import set_action_icon
from vntts.dashboard_ui import configure_floating_window
from vntts.speaker_mapping import AfterMapping, SpeakerQueue

if TYPE_CHECKING:
    from vntts.app import TrayApplication


class SpeakerPrompt(QMessageBox):
    def __init__(self, speaker: str) -> None:
        # A parented macOS sheet would expose the hidden dashboard above the game.
        super().__init__()
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setWindowFlag(Qt.WindowType.Tool, True)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        if sys.platform == "darwin":
            self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)
        self.setIcon(QMessageBox.Icon.Warning)
        self.setWindowTitle("Voice needed")
        self.setText(f"{speaker} has no assigned voice.")
        self.setInformativeText(
            "Live reading is paused for voice editing. Choose and save a voice, "
            f"or resume reading with the narrator for {speaker} this session."
        )
        self.choose_button = self.addButton(
            "Choose and save voice...", QMessageBox.ButtonRole.AcceptRole
        )
        self.continue_button = self.addButton(
            "Resume with narrator", QMessageBox.ButtonRole.ActionRole
        )
        self.cancel_button = self.addButton(
            "Keep reading paused", QMessageBox.ButtonRole.RejectRole
        )
        assert self.choose_button is not None
        assert self.continue_button is not None
        assert self.cancel_button is not None
        set_action_icon(self.choose_button, "settings")
        set_action_icon(self.continue_button, "play")
        set_action_icon(self.cancel_button, "pause")
        self.setDefaultButton(self.choose_button)
        self.setEscapeButton(self.cancel_button)


class SpeakerMappingController(QObject):
    def __init__(self, tray: TrayApplication) -> None:
        super().__init__(tray)
        self.tray = tray
        self.queue = SpeakerQueue()
        self.action = QAction("Manage character voices...", self)
        self.action.triggered.connect(self.open)
        self.prompt: SpeakerPrompt | None = None
        # A choice owns both the queued show and the click awaiting Qt dispatch.
        self._choice: object | None = None

    @Slot(str)
    def offer(self, speaker: str) -> None:
        current = self.queue.current
        if self.tray.lifecycle.shutting_down or not self.queue.offer(speaker):
            return
        if current is None:
            self._update_action()
            message = (
                f"Using the narrator for {speaker}. Manage the voice later if needed."
            )
        else:
            message = f"Using the narrator for {speaker}. Manage its voice after {current} if needed."
        self.tray.set_status(message)

    def _update_action(self) -> None:
        current = self.queue.current
        self.action.setText(
            f"Manage voice for {current}..."
            if current
            else "Manage character voices..."
        )

    @Slot()
    def open(self) -> None:
        if not self.tray.lifecycle.accepting_actions:
            return
        speaker = self.queue.current
        if speaker is None:
            self.tray.open_voice_previews()
            return
        resume = (
            self._choice is not None or self.tray.controller.is_live_running is True
        )
        self.cancel_recovery()
        self._open_editor(speaker, resume)

    def _open_editor(self, speaker: str, resume: bool) -> None:
        tray = self.tray
        if not tray.lifecycle.accepting_actions or self.queue.current != speaker:
            return
        # Reading may have restarted while the stop was waiting for its UI turn.
        resume = resume or tray.controller.is_live_running is True
        if tray._needs_modal_stop():
            tray._stop_live_then(
                partial(self._open_editor, speaker, resume),
                "Stopping reading before speaker mapping...",
            )
            return
        tray.open_voice_previews(character=speaker, resume_live=resume, recovery=True)

    def finish(self, speaker: str | None, *, resolved: bool, resume_live: bool) -> None:
        if speaker is not None:
            action = self.queue.finish(
                speaker, resolved=resolved, resume_live=resume_live
            )
            if action is AfterMapping.IDLE:
                self._update_action()
                return
            self.cancel_recovery()
            # Updating the menu can synchronously trigger Stop or another edit.
            self._choice = choice = object()
            self._update_action()
            if not self._can_decide(choice):
                return
            if action is AfterMapping.ASK:
                QTimer.singleShot(0, self, partial(self._show_prompt, choice))
                return
            self._choice = None
        tray = self.tray
        if (
            resume_live
            and tray.narrator_dialog is None
            and tray.lifecycle.accepting_actions
            and not tray.controller.is_live_running
        ):
            tray.toggle_live()

    def cancel_recovery(self) -> None:
        # close() can synchronously deliver finished. Revoke the choice first.
        self._choice = None
        prompt, self.prompt = self.prompt, None
        if prompt is not None:
            prompt.close()

    def shutdown(self) -> None:
        self.cancel_recovery()
        self.queue.clear()

    def _can_decide(self, choice: object) -> bool:
        return (
            self._choice is choice
            and self.tray.lifecycle.accepting_actions
            and self.tray.narrator_dialog is None
        )

    def _show_prompt(self, choice: object) -> None:
        if not self._can_decide(choice):
            return
        speaker = self.queue.current
        assert speaker is not None
        self.prompt = prompt = SpeakerPrompt(speaker)
        prompt.finished.connect(partial(self._prompt_finished, prompt, choice, speaker))
        prompt.open()
        QTimer.singleShot(0, prompt, partial(configure_floating_window, prompt))

    def _prompt_finished(
        self, prompt: SpeakerPrompt, choice: object, speaker: str, _result: int
    ) -> None:
        prompt.deleteLater()
        if prompt is not self.prompt:
            return
        self.prompt = None
        button = prompt.clickedButton()
        if button is prompt.choose_button or button is prompt.continue_button:
            # Let the message box leave Qt's modal stack before starting reading.
            QTimer.singleShot(
                0,
                self,
                partial(self._decide, choice, speaker, button is prompt.choose_button),
            )
        else:
            self._choice = None
            self._keep_paused(speaker)

    def _decide(self, choice: object, speaker: str, edit: bool) -> None:
        if not self._can_decide(choice) or self.queue.current != speaker:
            return
        if edit:
            self.open()
            return
        self.tray.controller.allow_narrator_fallback(speaker)
        if self._can_decide(choice):
            self._choice = None
            self.finish(speaker, resolved=True, resume_live=True)

    def _keep_paused(self, speaker: str) -> None:
        tray = self.tray
        message = (
            "Live reading remains paused after voice editing. "
            f"Manage the voice for {speaker} or start reading when ready."
        )
        if tray.controller.is_live_running:
            tray._stop_live_then(
                partial(tray.set_status, message),
                f"Pausing live reading until a voice is chosen for {speaker}...",
            )
        else:
            tray.set_status(message)
