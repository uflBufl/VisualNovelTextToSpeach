"""Install a local preset voice without leaving Reading setup."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from vntts.action_icons import set_action_icon
from vntts.model_download_ui import ModelSetup
from vntts.release_backends import SPEECH_MODEL_LABELS, speech_model_selection
from vntts.speech.catalog import speech_model_details


class ReadingModelInstall(QWidget):
    installed = Signal(str)

    def __init__(self, setup: ModelSetup, choice: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.setup = setup
        self.choice = choice
        self.installing = False
        model = SPEECH_MODEL_LABELS[choice]
        details = speech_model_details(*speech_model_selection(choice))
        self.description = QLabel(
            f"{model} requires {details.size} of model files.\n"
            "Recommended for English. Built-in voices run on the CPU without a voice sample.",
            wordWrap=True,
        )
        self.install = QPushButton(f"Install {model}")
        self.install.clicked.connect(self._install_or_cancel)
        self.other = QPushButton("Other models…")
        self.other.setAutoDefault(False)
        self.progress = QProgressBar()
        self.progress.setAccessibleName(f"Installing {model}")
        self.status = QLabel(wordWrap=True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.description)
        actions = QHBoxLayout()
        actions.addWidget(self.install)
        actions.addWidget(self.other)
        actions.addStretch()
        layout.addLayout(actions)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        self.setFocusProxy(self.install)
        self.setup.changed.connect(self.refresh)
        self.setup.models_changed.connect(self._finished)
        self.refresh()

    def _install_or_cancel(self) -> None:
        if self.installing:
            self.cancel()
        elif self.setup.can_install_inline:
            self.installing = True
            self.status.clear()
            self.setup.install_pocket(self.choice)

    def cancel(self) -> None:
        if self.installing:
            self.setup.cancel_download()

    def _finished(self) -> None:
        if not self.installing:
            return
        self.installing = False
        if self.setup.is_ready_for_use(self.choice):
            self.installed.emit(self.choice)
        else:
            self.status.setText(
                self.setup.state().detail or "Installation stopped. Try again."
            )
        self.refresh()

    def refresh(self) -> None:
        self.other.setEnabled(not self.installing)
        self.progress.setVisible(self.installing)
        if self.installing:
            state = self.setup.state()
            self.install.setText("Cancel download")
            self.install.setEnabled(bool(state.action))
            set_action_icon(self.install, "x")
            self.progress.setRange(0, 0 if state.percent is None else 100)
            self.progress.setValue(state.percent or 0)
            self.status.setText(
                " ".join(filter(None, (state.title, state.progress_amount)))
            )
        else:
            self.install.setText(f"Install {SPEECH_MODEL_LABELS[self.choice]}")
            self.install.setEnabled(self.setup.can_install_inline)
            set_action_icon(self.install, "download")
        self.status.setVisible(bool(self.status.text()))
