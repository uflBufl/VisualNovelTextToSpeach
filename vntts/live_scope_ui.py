"""Own an initial story lookup, from the first capture through the user's choice."""

from __future__ import annotations

from functools import partial
from threading import Event
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtWidgets import QMessageBox, QWidget

from vntts.action_icons import set_action_icon
from vntts.async_ui import LatestTaskRunner
from vntts.reading_status import FINDING_CHAPTER, WAITING_FOR_WINDOW
from vntts.support import collect_active_content_identity

if TYPE_CHECKING:
    from vntts.app import TrayApplication
    from vntts.controller import AppController
    from vntts.controller_components import PreparedLiveScope


class StoryMatchPrompt(QMessageBox):
    def __init__(
        self,
        message: str,
        parent: QWidget | None = None,
        *,
        can_read_visible_dialogue: bool = True,
    ) -> None:
        super().__init__(parent)
        self.can_read_visible_dialogue = can_read_visible_dialogue
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.setIcon(QMessageBox.Icon.Warning)
        self.setWindowTitle("Story line not matched")
        self.setText(message)
        self.setInformativeText(
            "You can start reading the dialogue visible on screen now. Prepared "
            "recordings remain available if a later line matches."
            if can_read_visible_dialogue
            else "This reading mode needs a matching story line. Keep a complete "
            "dialogue line visible and try again, or open Stories to check the selected story."
        )
        self.continue_button = self.addButton(
            "Start live reading" if can_read_visible_dialogue else "Try matching again",
            QMessageBox.ButtonRole.AcceptRole,
        )
        self.stories_button = self.addButton(
            "Open Stories...", QMessageBox.ButtonRole.ActionRole
        )
        self.cancel_button = self.addButton(
            "Stay stopped", QMessageBox.ButtonRole.RejectRole
        )
        assert self.continue_button is not None
        assert self.stories_button is not None
        assert self.cancel_button is not None
        set_action_icon(
            self.continue_button, "play" if can_read_visible_dialogue else "refresh-cw"
        )
        set_action_icon(self.stories_button, "list")
        set_action_icon(self.cancel_button, "square")
        self.setDefaultButton(self.continue_button)
        self.setEscapeButton(self.cancel_button)


class _ScopeRequest:
    """The same source and observation must survive focus waits and user decisions."""

    def __init__(self, tray: TrayApplication) -> None:
        controller = tray.controller
        self.generation = tray.session_owner.generation
        self.cancellation = Event()
        self.target = controller.capture_target
        self.settings = controller.settings
        self.serial = controller.observation_serial
        self.window = self.current_window()

    def current_window(self) -> object | None:
        if self.settings.capture_mode == "screen":
            return None
        return getattr(self.target, "last_window", None)

    def refusal(
        self, controller: AppController, *, check_observation: bool
    ) -> str | None:
        if self.cancellation.is_set() or (
            check_observation and controller.observation_serial != self.serial
        ):
            return "cancelled"
        if (
            controller.capture_target is not self.target
            or controller.settings is not self.settings
            or (self.window is not None and self.current_window() != self.window)
        ):
            return "target-changed"
        return None


class LiveScopeController(QObject):
    def __init__(self, tray: TrayApplication) -> None:
        super().__init__(tray)
        self.tray = tray
        self.request: _ScopeRequest | None = None
        self.prompt: StoryMatchPrompt | None = None
        self.runner = LatestTaskRunner(self)
        self.runner.finished.connect(self.finished)
        self.focus_timer = QTimer(self)
        self.focus_timer.setSingleShot(True)
        self.focus_timer.setInterval(200)
        self.focus_timer.timeout.connect(self.retry_when_focused)
        tray.signals.live_changed.connect(self._reading_changed)

    @property
    def pending(self) -> bool:
        return self.request is not None

    @property
    def waiting_for_focus(self) -> bool:
        return self.focus_timer.isActive()

    def start(self) -> bool:
        tray = self.tray
        if tray.controller.unresolved_live_speakers() is not None:
            return tray._toggle_controller_live()
        self.identify()
        return False

    def identify(self) -> None:
        tray = self.tray
        if self.pending:
            return
        if not callable(tray.controller.prepare_live_scope):
            message = (
                "Story identification is unavailable. Open Reading to check readiness."
            )
            tray.compact_controller.set_warning(message)
            tray.set_status(message)
            return
        self.request = request = _ScopeRequest(tray)
        tray.signals.live_changed.emit(False)
        if self.request is request:
            tray.voice_auditions.suspend()
            self._launch(request)

    def _launch(self, request: _ScopeRequest) -> None:
        if self.request is not request:
            return
        self.focus_timer.stop()
        self.tray.set_status(FINDING_CHAPTER)
        if self._can_continue(request):
            self.runner.start(
                self.tray.controller.prepare_live_scope,
                cancellation=request.cancellation,
            )
            self.tray._apply_controller_action_state()

    def cancel(self) -> None:
        request, self.request = self.request, None
        if request is None:
            return
        prompt, self.prompt = self.prompt, None
        request.cancellation.set()
        self.focus_timer.stop()
        self.runner.cancel()
        if prompt is not None:
            if prompt.isVisible():
                prompt.reject()
            prompt.deleteLater()

    def _reading_changed(self, running: bool) -> None:
        if running or self.prompt is not None:
            self.cancel()

    def _can_continue(
        self, request: _ScopeRequest, *, check_observation: bool = True
    ) -> bool:
        if self.request is not request:
            return False
        if not self.tray.lifecycle.may_continue(request.generation):
            self.cancel()
            self.tray._apply_controller_action_state()
            return False
        refusal = request.refusal(
            self.tray.controller, check_observation=check_observation
        )
        if refusal is not None:
            self.cancel()
            self._report_failure(refusal)
            return False
        return True

    def _fail(self, request: _ScopeRequest, error: Exception) -> None:
        if self.request is not request:
            return
        self.cancel()
        self.tray.show_error(f"Unable to identify the current story chapter: {error}")
        self.tray.signals.live_changed.emit(False)

    def retry_when_focused(self) -> None:
        request = self.request
        if request is None or not self._can_continue(request):
            return
        try:
            focused = (
                request.settings.capture_mode == "screen"
                or self.tray.controller._is_game_focused()
            )
        except Exception as error:
            self._fail(request, error)
            return
        # The native focus probe can refresh the selected window.
        if not self._can_continue(request):
            return
        request.window = request.current_window()
        if focused:
            self._launch(request)
        else:
            self.focus_timer.start()

    def finished(
        self, match: PreparedLiveScope | None, error: Exception | None
    ) -> None:
        request = self.request
        if request is None:
            return
        tray = self.tray
        # Uncertain OCR deliberately invalidates its observation and can only
        # display a warning. Retries and recovery still require the same serial.
        uncertain = (
            match is None
            and tray.controller.live_scope_identification_failure == "ocr-uncertain"
        )
        if not self._can_continue(request, check_observation=not uncertain):
            return
        if error is not None:
            self._fail(request, error)
            return
        if match is not None:
            try:
                accepted = match.accept()
            except Exception as accept_error:
                self._fail(request, accept_error)
                return
            if not self._can_continue(request):
                return
            if accepted:
                self._start_matched(request)
                return
        failure = tray.controller.live_scope_identification_failure
        if failure in {"focus-wait", "focus-lost"}:
            self.focus_timer.start()
            tray.set_status(WAITING_FOR_WINDOW)
            tray._apply_controller_action_state()
        elif failure == "story-line-no-match":
            self._offer_recovery(request)
        else:
            self.cancel()
            self._report_failure(failure)

    def _start_matched(self, request: _ScopeRequest) -> None:
        tray = self.tray
        available = tray.controller.unresolved_live_speakers() is not None
        if not self._can_continue(request):
            return
        self.cancel()
        if available:
            tray._toggle_controller_live()
        else:
            message = (
                "Current line not found. Keep the line visible and try Start again."
            )
            tray.compact_controller.set_warning(message)
            tray.set_status(message)
            tray.signals.live_changed.emit(False)

    def _report_failure(self, failure: object) -> None:
        tray = self.tray
        if failure == "no-dialog-text":
            message = (
                "Live reading could not start: no dialog text was recognized "
                "in the dialogue box"
            )
        elif failure == "ocr-uncertain":
            message = (
                "Live reading could not start: dialogue text or speaker name "
                "was not recognized confidently. Wait for the full dialogue "
                "or check the reading areas."
            )
        elif failure == "capture-target-unavailable":
            message = (
                "Live reading could not start: check the screen capture source in Settings"
                if tray.settings.capture_mode == "screen"
                else "Open or restore the selected game window, then press Start reading again."
            )
        elif failure == "target-changed":
            message = "Live reading cancelled: the selected capture source changed"
        elif failure == "cancelled":
            message = "Live reading start cancelled"
        else:
            message = (
                "Live reading could not start: keep a complete dialog line "
                "visible and try again"
            )
        if failure not in ("cancelled", "target-changed"):
            tray.compact_controller.set_warning(
                {
                    "no-dialog-text": "No dialogue found. Keep a full line visible and try Start again.",
                    "ocr-uncertain": "The line is hard to read. Wait for the full dialogue or check its area in Reading.",
                    "capture-target-unavailable": (
                        "Capture is unavailable. Open Reading to check the capture source."
                    ),
                }.get(
                    failure if isinstance(failure, str) else "",
                    "Current line not found. Keep the line visible and try Start again.",
                )
            )
        tray.set_status(message)
        tray.signals.live_changed.emit(False)

    def _offer_recovery(self, request: _ScopeRequest) -> None:
        tray = self.tray
        result = tray.controller.live_scope_identification_match_result
        if result:
            details = dict(tray.controller.live_scope_identification_diagnostics)
            details["match_result"] = result
            tray.support_log.add(
                "live-scope",
                f"Initial story matcher result: {result}",
                **details,
                **collect_active_content_identity(tray.settings),
            )
        request.window = request.current_window()
        tray.show_dashboard()
        tray.dashboard.show_reading()
        if not self._can_continue(request):
            return
        self.prompt = prompt = StoryMatchPrompt(
            "The visible dialogue does not match the prepared story at this point.",
            tray.dashboard,
            can_read_visible_dialogue=tray.controller.can_start_live_from_ocr(),
        )
        # Keep the choice revocable until the dialog has left Qt's modal stack.
        prompt.finished.connect(partial(self._prompt_finished, request))
        prompt.show()

    def _prompt_finished(self, request: _ScopeRequest, _result: int) -> None:
        if self.request is request:
            QTimer.singleShot(0, self, partial(self._recover, request))

    def _recover(self, request: _ScopeRequest) -> None:
        if not self._can_continue(request):
            return
        tray = self.tray
        prompt = self.prompt
        assert prompt is not None
        clicked = prompt.clickedButton()
        self.cancel()
        if clicked is prompt.continue_button:
            if prompt.can_read_visible_dialogue:
                tray._start_live_from_ocr(new_session=True)
            else:
                self.identify()
            return
        if clicked is prompt.stories_button:
            tray.dashboard.show_stories()
            tray.set_status(
                "Stories is open: select and prepare the story currently shown in "
                "the game, then return to Reading and start again."
            )
        else:
            tray.set_status(
                "Live reading remains stopped: current story line was not matched."
            )
        tray.signals.live_changed.emit(False)
