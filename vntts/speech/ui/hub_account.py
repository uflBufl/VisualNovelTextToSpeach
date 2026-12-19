"""Optional Hugging Face login shared by the Models catalog and Pocket setup."""

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from vntts.async_ui import LatestTaskRunner
from vntts.huggingface_auth import HubAccountStatus, hub_account_status, sign_out_of_hub
from vntts.speech.ui.hub_sign_in import HubSignInPanel


class HubSignInDialog(QDialog):
    def __init__(self, owner: QWidget, runner: LatestTaskRunner) -> None:
        super().__init__(owner)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Hugging Face sign-in")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        status = QLabel(wordWrap=True)
        status.setMinimumWidth(420)
        status.setTextFormat(Qt.TextFormat.PlainText)
        status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        layout.addWidget(status)
        self.panel = HubSignInPanel(self, status=status, runner=runner)
        layout.addWidget(self.panel)
        self.close_button = QPushButton("Cancel")
        self.close_button.clicked.connect(self.reject)
        self.panel.buttons.addWidget(self.close_button)
        runner.activeChanged.connect(self._active_changed)
        self.finished.connect(self.panel.cancel)
        owner.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            watched is self.parentWidget()
            and event.type() in (QEvent.Type.Close, QEvent.Type.Hide)
            and self.isVisible()
        ):
            self.reject()
        return super().eventFilter(watched, event)

    def _active_changed(self, active: bool) -> None:
        self.close_button.setText("Cancel" if active else "Close")


class HubAccount(QObject):
    """Keep the login exclusive until both the prompt and the worker have finished."""

    changed = Signal()

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self.dialog: HubSignInDialog | None = None
        self._runner: LatestTaskRunner | None = None

    @property
    def status(self) -> HubAccountStatus:
        return hub_account_status()

    @property
    def busy(self) -> bool:
        return self._runner is not None

    def present_existing(self) -> bool:
        if self.dialog is not None and self.dialog.isVisible():
            self.dialog.raise_()
        return self.busy

    def sign_out(self) -> None:
        sign_out_of_hub()
        self.changed.emit()

    def sign_in(self, owner: QWidget) -> None:
        if self.present_existing() or self.status != "anonymous":
            return
        # The owner can be deleted while the device authorization is stopping.
        # Its panel signals cancellation, but this runner must still report exit.
        runner = LatestTaskRunner(self)
        dialog = HubSignInDialog(owner, runner)
        self._runner = runner
        self.dialog = dialog
        runner.finished.connect(self._settled)
        dialog.finished.connect(self._closed)
        dialog.destroyed.connect(self._dialog_gone)
        dialog.show()
        if self.dialog is dialog:
            dialog.panel.start()
            self.changed.emit()

    def _closed(self) -> None:
        if self.dialog is None or self.sender() is not self.dialog:
            return
        # Deferred destruction of this prompt must not clear a later login.
        self.dialog.destroyed.disconnect(self._dialog_gone)
        self._dialog_gone()

    def _dialog_gone(self) -> None:
        self.dialog = None
        if self._runner is not None and not self._runner.active:
            self._release()

    def _settled(self) -> None:
        runner = self._runner
        if runner is None or self.sender() is not runner or runner.active:
            return
        if self.dialog is None:
            self._release()
        else:
            self.changed.emit()

    def _release(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.deleteLater()
        self.changed.emit()

    def shutdown(self) -> None:
        if self.dialog is not None:
            self.dialog.reject()
