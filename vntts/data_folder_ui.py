"""Application data location and deferred relocation controls."""

from pathlib import Path

from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from vntts.application_directories import get_local_data_directory
from vntts.async_ui import LatestTaskRunner
from vntts.data_folder import (
    cancel_data_folder_move,
    data_folder_size,
    get_pending_data_folder_move,
    request_data_folder_move,
)


class DataFolderPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.path = QLineEdit(str(get_local_data_directory()))
        self.path.setReadOnly(True)
        self.path.setAccessibleName("Data folder path")
        self.path.setAccessibleDescription(
            "Current folder for models, stories, audio, voices and diagnostics"
        )
        self.occupied_space = QLabel("Occupied space: calculating...")
        self.occupied_space.setAccessibleName("Data folder occupied space")
        self.move_button = QPushButton("Move...")
        self.move_button.setAccessibleName("Move data folder")
        self.move_button.setAccessibleDescription(
            "Choose an empty folder to move all application data on next launch"
        )
        self.move_button.clicked.connect(self._choose_destination)
        self.undo_button = QPushButton("Undo move")
        self.undo_button.clicked.connect(self._undo_move)
        self.pending = QLabel()
        self.pending.setWordWrap(True)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.hide()
        self.help = QLabel(
            "Choose an empty folder. VNTTS moves your data the next time it opens."
        )
        self.help.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.move_button)
        row.addWidget(self.undo_button)
        row.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.path)
        layout.addWidget(self.occupied_space)
        layout.addWidget(self.help)
        layout.addLayout(row)
        layout.addWidget(self.pending)
        layout.addWidget(self.message)
        self.size_runner = LatestTaskRunner(self)
        self.size_runner.finished.connect(self._size_finished)
        self._refresh_pending()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.occupied_space.setText("Occupied space: calculating...")
        self.size_runner.start(data_folder_size, Path(self.path.text()))

    def _size_finished(self, size: int | None, error: Exception | None) -> None:
        if error is not None or size is None:
            self.occupied_space.setText("Occupied space: unavailable")
            self.occupied_space.setToolTip(str(error) if error else "")
            return
        value = float(size)
        unit = "B"
        for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
            if value < 1024 or unit == "TiB":
                break
            value /= 1024
        amount = str(size) if unit == "B" else f"{value:.1f}"
        self.occupied_space.setText(f"Occupied space: {amount} {unit}")
        self.occupied_space.setToolTip("")

    def _refresh_pending(self) -> None:
        destination = get_pending_data_folder_move()
        self.pending.setText(
            f"Move on next launch: {destination}" if destination is not None else ""
        )
        self.pending.setVisible(destination is not None)
        self.undo_button.setVisible(destination is not None)

    def _choose_destination(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Move application data to an empty folder",
            str(get_pending_data_folder_move() or Path(self.path.text()).parent),
        )
        if not selected:
            return
        try:
            request_data_folder_move(Path(selected))
        except (OSError, ValueError) as error:
            self.message.setText(f"Unable to schedule move: {error}")
            self.message.show()
            return
        self.message.hide()
        self._refresh_pending()

    def _undo_move(self) -> None:
        try:
            cancel_data_folder_move()
        except OSError as error:
            self.message.setText(f"Unable to cancel move: {error}")
            self.message.show()
            return
        self.message.hide()
        self._refresh_pending()
