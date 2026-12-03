"""Quiet text actions for section labels and column headings."""

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QPushButton, QSizePolicy, QWidget

from vntts.action_icons import set_action_icon


class FlatButton(QPushButton):
    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(title, parent)
        self.setAutoDefault(False)
        self.setFlat(True)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setIconSize(QSize(14, 14))
        self.setStyleSheet(
            "QPushButton { background: transparent; border: 1px solid transparent;"
            " border-radius: 4px; padding: 3px 6px; }"
            "QPushButton:hover { background: rgba(128, 128, 128, 30); }"
            "QPushButton:pressed { background: rgba(128, 128, 128, 55); }"
            "QPushButton:focus { border-color: palette(highlight); }"
        )


class SectionButton(FlatButton):
    """A stable section label with a chevron indicating its expanded state."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(title, parent)
        self.setCheckable(True)
        self.setAccessibleDescription("Show or hide this section")
        self.toggled.connect(self._set_expanded)
        self._set_expanded(False)

    def checkStateSet(self) -> None:
        super().checkStateSet()
        if self.signalsBlocked():
            self._set_expanded(self.isChecked())

    def _set_expanded(self, expanded: bool) -> None:
        set_action_icon(self, "chevron-down" if expanded else "chevron-right")
