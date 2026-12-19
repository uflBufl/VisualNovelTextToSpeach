"""Browser authorization shared by Hub sign-in and gated model downloads."""

from collections.abc import Callable
from math import ceil
from threading import Event
from time import monotonic

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFontDatabase
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from vntts.action_icons import set_action_icon
from vntts.async_ui import LatestTaskRunner
from vntts.huggingface_assets import AssetProgress
from vntts.huggingface_auth import sign_in_to_hub
from vntts.speech.errors import TTSConfigurationError
from vntts.ui_text import copy_text


class _SetupSignals(QObject):
    progress = Signal(object)
    authorize = Signal(str, str, int)


def _emit(signals: _SetupSignals, signal: str, *arguments: object) -> None:
    # A cancelled worker can outlive its dialog or QApplication.
    if isValid(signals):
        try:
            getattr(signals, signal).emit(*arguments)
        except RuntimeError:
            if isValid(signals):
                raise


class HubSignInPanel(QWidget):
    """Run device sign-in with a fresh set of callbacks for each attempt."""

    terms_instructions = ""
    starting = Signal()
    settled = Signal(bool)
    progressChanged = Signal()

    def __init__(
        self, parent: QWidget, *, status: QLabel, runner: LatestTaskRunner | None = None
    ) -> None:
        super().__init__(parent)
        self.status = status
        self.activity: AssetProgress | None = None
        self.cancel_event = Event()
        self.continue_event = Event()
        self._signals: _SetupSignals | None = None
        self._url = ""
        self._browser_failed = False
        self._code_value = ""
        self._code_deadline = 0.0
        self._restart_pending = False
        self._copied_codes: set[str] = set()
        self.code = QLabel()
        code_font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        code_font.setBold(True)
        self.code.setFont(code_font)
        self.code.setTextFormat(Qt.TextFormat.PlainText)
        self.code.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self.code.setAccessibleName("Hugging Face sign-in code")
        self.code.hide()
        self.copy_button = QToolButton()
        set_action_icon(self.copy_button, "copy")
        self.copy_button.setToolTip("Copy sign-in code")
        self.copy_button.setAccessibleName("Copy sign-in code")
        self.copy_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.copy_button.clicked.connect(self._copy_code)
        self.copy_button.hide()
        self.countdown = QLabel()
        self.countdown.setAccessibleName("Sign-in code time remaining")
        self.countdown.hide()
        self._code_timer = QTimer(self)
        self._code_timer.setInterval(1000)
        self._code_timer.timeout.connect(self._update_countdown)
        self.browser_button = QPushButton("Open browser")
        self.browser_button.clicked.connect(self._open_browser)
        self.browser_button.hide()
        self.continue_button = QPushButton("Continue after accepting terms")
        self.continue_button.clicked.connect(self._continue)
        self.continue_button.hide()
        self.retry_button = QPushButton("Retry")
        self.retry_button.clicked.connect(self._retry)
        self.retry_button.hide()
        self.buttons = QHBoxLayout()
        self.buttons.addWidget(self.browser_button)
        self.buttons.addWidget(self.continue_button)
        self.buttons.addWidget(self.retry_button)
        self.buttons.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        code_row = QHBoxLayout()
        code_row.addWidget(self.code)
        code_row.addWidget(self.copy_button)
        code_row.addStretch()
        code_row.addWidget(self.countdown)
        layout.addLayout(code_row)
        layout.addLayout(self.buttons)
        self.runner = runner if runner is not None else LatestTaskRunner(self)
        self.runner.finished.connect(self._finished)

    @property
    def active(self) -> bool:
        return self.runner.active

    def start(self) -> None:
        if self.runner.active:
            return
        self._restart_pending = False
        self._copied_codes.clear()
        self.cancel_event = Event()
        self.continue_event = Event()
        self.destroyed.connect(self.cancel_event.set)
        self.starting.emit()
        self._clear_authorization()
        self._show_progress(self._initial_activity())
        self.retry_button.setEnabled(True)
        self.retry_button.setText("Retry")
        signals = _SetupSignals()
        signals.progress.connect(self._progress)
        signals.authorize.connect(self._authorize)
        self._signals = signals
        self.runner.start(
            self._worker(),
            cancel_event=self.cancel_event,
            progress=lambda activity: _emit(signals, "progress", activity),
            authorize=lambda url, code, expires_in: _emit(
                signals, "authorize", url, code, expires_in
            ),
        )

    def _worker(self) -> Callable[..., None]:
        return sign_in_to_hub

    def _initial_activity(self) -> AssetProgress:
        return AssetProgress("runtime", "Starting Hugging Face sign-in...")

    def _retry(self) -> None:
        if self._restart_pending:
            return
        self.cancel_event.set()
        self._clear_authorization()
        if self.runner.active:
            self._restart_pending = True
            self.retry_button.setEnabled(False)
            self._show_progress(
                AssetProgress("runtime", "Stopping the previous sign-in attempt...")
            )
        else:
            self.start()

    def _show_progress(self, activity: AssetProgress | None) -> None:
        self.activity = activity
        if activity is not None:
            self.status.setText(activity.asset)
        self.progressChanged.emit()

    def _progress(self, activity: AssetProgress) -> None:
        if (
            self.sender() is self._signals
            and self.runner.active
            and not self.cancel_event.is_set()
        ):
            if activity.phase == "authorization":
                if not self._code_value or self._browser_failed:
                    return
            else:
                self._clear_authorization()
            self._show_progress(activity)

    def _authorize(self, url: str, code: str, expires_in: int) -> None:
        if (
            self.sender() is not self._signals
            or not self.runner.active
            or self.cancel_event.is_set()
        ):
            return
        if not code and not self.terms_instructions:
            return
        if code and code in self._copied_codes:
            return
        self._clear_authorization()
        self._url = url
        self._code_value = code
        self.code.setText(code)
        self.code.setVisible(bool(code))
        self._show_progress(None)
        self._show_browser_instructions()
        self.continue_button.setVisible(not code)
        if code:
            self.copy_button.show()
            self.retry_button.setText("Get new code")
            self.retry_button.show()
            self._code_deadline = monotonic() + expires_in
            self._update_countdown()
            if not self._code_value:
                return
            self._code_timer.start()
            self._copied_codes.add(code)
            self._copy_code()
        self.browser_button.show()
        self._open_browser()

    def _show_browser_instructions(self) -> None:
        self.status.setText(
            "Sign in to Hugging Face in your browser."
            if self._code_value
            else self.terms_instructions
        )

    def _clear_authorization(self) -> None:
        self._code_timer.stop()
        self._url = ""
        self._browser_failed = False
        self._code_value = ""
        self.code.clear()
        self.code.hide()
        self.countdown.clear()
        self.countdown.hide()
        self.copy_button.hide()
        self.browser_button.hide()
        self.continue_button.hide()
        self.retry_button.hide()

    def _copy_code(self) -> None:
        if self._code_value:
            self._update_countdown()
        if self._code_value and not self.cancel_event.is_set():
            copy_text(self._code_value, self.copy_button)

    def _update_countdown(self) -> None:
        if not self._code_value:
            return
        remaining = max(0, ceil(self._code_deadline - monotonic()))
        if not remaining:
            self._clear_authorization()
            self.status.setText("The sign-in code expired. Get a new code to continue.")
            self.retry_button.setText("Get new code")
            self.retry_button.show()
            return
        minutes, seconds = divmod(remaining, 60)
        self.countdown.setText(f"Expires in {minutes}:{seconds:02d}")
        self.countdown.show()

    def _open_browser(self) -> None:
        if self._code_value:
            self._update_countdown()
        if not self._url:
            return
        if not QDesktopServices.openUrl(QUrl(self._url)):
            self._browser_failed = True
            self.status.setText(
                f"Unable to open your browser. Paste this address into your browser.\n{self._url}"
            )
        elif self._browser_failed:
            self._browser_failed = False
            self._show_browser_instructions()

    def _continue(self) -> None:
        self._clear_authorization()
        self.continue_event.set()
        self._show_progress(
            AssetProgress(
                "runtime", "Checking access and preparing the original model..."
            )
        )

    def _finished(self, _result: object, error: Exception | None) -> None:
        if self._restart_pending:
            self.start()
            return
        if self.cancel_event.is_set():
            self._show_progress(None)
            self.settled.emit(False)
            return
        self._show_progress(None)
        self._clear_authorization()
        self.retry_button.setText("Retry")
        self.settled.emit(self._complete(error))

    def _complete(self, error: Exception | None) -> bool:
        if error is not None:
            self.status.setText(
                str(error)
                if isinstance(error, TTSConfigurationError)
                else "Unable to start Hugging Face sign-in. Please retry."
            )
            self.retry_button.show()
        else:
            self.status.setText("Signed in to Hugging Face.")
        return error is None

    def cancel(self) -> None:
        self._restart_pending = False
        self.cancel_event.set()
        self._clear_authorization()
        self._show_progress(None)
