"""Shared Qt dialog behavior."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QDialog, QMessageBox, QWidget


def confirm_export_destination(
    parent: QWidget | None, selected: Path, destination: Path
) -> bool:
    if selected == destination or not (
        destination.exists() or destination.is_symlink()
    ):
        return True
    prompt = QMessageBox(
        QMessageBox.Icon.Warning,
        "Replace existing file?",
        "",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        parent,
    )
    prompt.setTextFormat(Qt.TextFormat.PlainText)
    prompt.setText(f"Replace the existing file at {destination.absolute()}?")
    prompt.setDefaultButton(QMessageBox.StandardButton.No)
    return prompt.exec() == QMessageBox.StandardButton.Yes


class CloseGuardedDialog(QDialog):
    """Route Escape and rejection through the dialog's closeEvent safeguards."""

    def reject(self) -> None:
        self.close()

    def closeEvent(self, event: QCloseEvent) -> None:
        super().reject()
        event.accept()
