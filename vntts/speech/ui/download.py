"""The shared model progress dialog and its Pocket cloning controls."""

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from vntts.pocket_setup_ui import PocketCloningPanel
from vntts.speech.ui.pocket_cloning import PocketCloning
from vntts.speech.ui.progress import ModelDownloadState, cloning_state

if TYPE_CHECKING:
    from vntts.model_download_ui import ModelSetup


class ModelDownloadDialog(QDialog):
    def __init__(self, setup: ModelSetup, *, temporary: bool) -> None:
        super().__init__()
        self.preserve_transfer = False
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowModality(
            Qt.WindowModality.NonModal
            if temporary
            else Qt.WindowModality.ApplicationModal
        )
        self.setMinimumWidth(440)
        self.panel = ModelDownloadPanel(setup, self)
        layout = QVBoxLayout(self)
        layout.addWidget(self.panel)

    def promote(self) -> None:
        # Qt requires a visible window to be hidden before changing modality.
        self.hide()
        self.setWindowModality(Qt.WindowModality.ApplicationModal)

    def present(self, title: str) -> None:
        self.preserve_transfer = False
        self.setWindowTitle(title)
        self.show()
        self.raise_()

    def dismiss_request(self) -> None:
        # reject() emits finished even if the owner left before the first show().
        self.preserve_transfer = True
        self.reject()


class ModelDownloadPanel(QWidget):
    def __init__(self, setup: ModelSetup, parent: QDialog) -> None:
        super().__init__(parent)
        self.setup = setup
        self._displayed: ModelDownloadState | None = None
        self.phase_label = QLabel(wordWrap=True)
        font = self.phase_label.font()
        font.setBold(True)
        self.phase_label.setFont(font)
        self.phase_label.setTextFormat(Qt.TextFormat.PlainText)
        self.phase_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.detail = QLabel(wordWrap=True)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setMinimumWidth(0)
        self.detail.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum
        )
        self.progress = QProgressBar()
        self.progress.setAccessibleName("Model download progress")
        self.progress_caption = QLabel(wordWrap=True)
        self.progress_caption.setTextFormat(Qt.TextFormat.PlainText)
        self.progress_amount = QLabel(wordWrap=True)
        self.progress_amount.setTextFormat(Qt.TextFormat.PlainText)
        self.progress_labels = QWidget()
        labels = QHBoxLayout(self.progress_labels)
        labels.setContentsMargins(0, 0, 0, 0)
        labels.addWidget(self.progress_amount, 1)
        labels.addWidget(self.progress_caption, 1)
        self.transfer_fields = QWidget()
        self.transfer_form = QFormLayout(self.transfer_fields)
        self.transfer_form.setContentsMargins(0, 0, 0, 0)
        self.transfer_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.transfer_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.transfer_form.setHorizontalSpacing(16)
        self.transfer_form.setVerticalSpacing(4)
        self.total_size = QLabel()
        self.cached_size = QLabel()
        self.cached_size_label = QLabel("On disk")
        self.transfer_form.addRow("Model size", self.total_size)
        self.transfer_form.addRow(self.cached_size_label, self.cached_size)
        for value in (self.total_size, self.cached_size):
            caption = self.transfer_form.labelForField(value)
            assert isinstance(caption, QLabel)
            caption.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self.cloning = PocketCloningPanel(self, status=self.phase_label)
        self.cloning_session = PocketCloning(parent, self.cloning)
        self.cloning.progressChanged.connect(self.refresh)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(parent.close)
        self.close_button = buttons.button(QDialogButtonBox.StandardButton.Close)
        self.close_button.setAutoDefault(False)
        self.button = buttons.addButton("", QDialogButtonBox.ButtonRole.ActionRole)
        self.button.setAutoDefault(False)
        self.button.clicked.connect(self._activate)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.phase_label)
        layout.addWidget(self.progress)
        layout.addWidget(self.progress_labels)
        layout.addWidget(self.transfer_fields)
        layout.addWidget(self.detail)
        layout.addWidget(self.cloning)
        layout.addWidget(buttons)
        self.setup.changed.connect(self.refresh)
        self.refresh()

    def _activate(self) -> None:
        if self._displayed is not None and self._displayed.cancel_on_action:
            self.window().close()
        else:
            self.setup.action()

    def refresh(self) -> None:
        showing_cloning = self.cloning_session.engaged
        self.cloning.setVisible(showing_cloning)
        self.close_button.setText("Cancel" if self.cloning_session.running else "Close")
        if showing_cloning:
            self.detail.hide()
            activity = self.cloning.activity
            state = (
                cloning_state(activity)
                if activity is not None
                else ModelDownloadState("")
            )
            if activity is not None:
                self.phase_label.setText(state.title)
            self._refresh_progress(state)
            self.transfer_fields.hide()
            self.button.hide()
            self._displayed = None
        else:
            state = self.setup.state()
            if state == self._displayed:
                return
            self._displayed = state
            self.close_button.setVisible(not state.cancel_on_action)
            self.phase_label.setText(state.title)
            self.detail.setText(state.detail)
            self.detail.setVisible(bool(state.detail))
            self._refresh_progress(state)
            self._refresh_transfer_fields(state)
            self.button.setText(state.action)
            self.button.setVisible(bool(state.action))
            self.button.setDefault(bool(state.action) and not state.busy)
        self.updateGeometry()
        # Word-wrapped status changes can increase the dialog's required height.
        window = self.window()
        window_layout = window.layout()
        if window.isVisible() and window_layout is not None:
            window_layout.activate()
            required = window_layout.totalHeightForWidth(window.width())
            if required > window.height():
                window.resize(window.width(), required)

    def _refresh_progress(self, state: ModelDownloadState) -> None:
        self.progress_caption.setText(state.progress_caption)
        self.progress_caption.setAlignment(
            (Qt.AlignmentFlag.AlignRight if state.busy else Qt.AlignmentFlag.AlignLeft)
            | Qt.AlignmentFlag.AlignVCenter
        )
        self.progress_caption.setVisible(bool(state.progress_caption))
        self.progress_amount.setText(state.progress_amount)
        self.progress_amount.setVisible(bool(state.progress_amount))
        self.progress_labels.setVisible(
            bool(state.progress_amount or state.progress_caption)
        )
        self.progress.setAccessibleDescription(
            " ".join(filter(None, (state.progress_amount, state.progress_caption)))
        )
        self.progress.setRange(0, 0 if state.percent is None else 100)
        if state.percent is not None:
            self.progress.setValue(state.percent)
        self.progress.setTextVisible(False)
        self.progress.setVisible(state.busy)

    def _refresh_transfer_fields(self, state: ModelDownloadState) -> None:
        if state.busy:
            self.transfer_fields.hide()
            return
        total, cached = state.transfer_sizes()
        fields = ((self.total_size, total), (self.cached_size, cached))
        for label, value in fields:
            label.setText(value)
            self.transfer_form.setRowVisible(label, bool(value))
        self.transfer_fields.setVisible(any(value for _, value in fields))
