"""Section navigation for the full and compact Settings dialog."""

from collections.abc import Iterable

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QIcon, QPalette, QResizeEvent
from PySide6.QtWidgets import QComboBox, QSizePolicy, QStackedLayout, QTabBar, QWidget

from vntts.action_icons import action_icon


class SettingsNavigation(QWidget):
    section_changed = Signal(str)

    def __init__(self, sections: Iterable[tuple[str, str, str]]) -> None:
        super().__init__()
        self.tabs = QTabBar()
        self.tabs.setUsesScrollButtons(False)
        self.tabs.setElideMode(Qt.TextElideMode.ElideNone)
        self.tabs.setDrawBase(False)
        self.selector = QComboBox()
        self._icons = []
        for title, caption, icon in sections:
            self.selector.addItem(title)
            index = self.tabs.addTab(caption)
            self.tabs.setTabToolTip(index, title)
            self.tabs.setAccessibleTabName(index, title)
            self._icons.append(icon)
        self._refresh_icons()
        self._stack = QStackedLayout(self)
        self._stack.setContentsMargins(0, 0, 0, 0)
        for control in (self.tabs, self.selector):
            control.setAccessibleName("Settings section")
            control.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            self._stack.addWidget(control)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.tabs.currentChanged.connect(self.selector.setCurrentIndex)
        self.selector.currentIndexChanged.connect(self.tabs.setCurrentIndex)
        self.selector.currentTextChanged.connect(self.section_changed)
        self._fit()

    @property
    def current_section(self) -> str:
        return self.selector.currentText()

    def select(self, title: str) -> None:
        self.selector.setCurrentText(title)

    def _refresh_icons(self) -> None:
        selected = self.palette()
        selected.setColor(QPalette.ColorRole.ButtonText, selected.window().color())
        for index, name in enumerate(self._icons):
            icon = action_icon(name)
            self.selector.setItemIcon(index, icon)
            icon.addPixmap(
                action_icon(name, selected).pixmap(64),
                QIcon.Mode.Normal,
                QIcon.State.On,
            )
            self.tabs.setTabIcon(index, icon)

    def _fit(self) -> None:
        control = (
            self.tabs if self.width() >= self.tabs.sizeHint().width() else self.selector
        )
        self._stack.setCurrentWidget(control)
        self.setFocusProxy(control)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange:
            self._refresh_icons()
        if event.type() in (QEvent.Type.StyleChange, QEvent.Type.FontChange):
            self._fit()
