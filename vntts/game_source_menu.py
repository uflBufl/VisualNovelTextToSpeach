"""Stories menu for selecting or importing a game source."""

from collections import Counter

from PySide6.QtCore import QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import QLineEdit, QMenu, QWidget, QWidgetAction

from vntts.pregeneration.jobs.setup import GameContent


class GameSourceMenu(QMenu):
    source_selected = Signal(object)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter games")
        self.search.setAccessibleName("Filter games")
        self._search_action = QWidgetAction(self)
        self._search_action.setDefaultWidget(self.search)
        self.addAction(self._search_action)
        self._sources = QActionGroup(self)
        self._sources.triggered.connect(
            lambda action: self.source_selected.emit(action.data())
        )
        self._separator = self.addSeparator()
        self._search_action.setVisible(False)
        self.setToolTipsVisible(True)
        self.aboutToShow.connect(self._reset_search)
        self.search.textChanged.connect(self._filter_sources)
        self.search.returnPressed.connect(self._select_match)

    def set_sources(self, sources: tuple[GameContent, ...]) -> None:
        for action in self._sources.actions():
            self.removeAction(action)
            self._sources.removeAction(action)
            action.deleteLater()
        names = Counter(source.display_name for source in sources)
        for source in sources:
            title = source.display_name
            if names[title] > 1:
                title = f"{title} ({source.story_index})"
            action = QAction(title.replace("&", "&&"), self)
            action.setData(source)
            action.setCheckable(True)
            self._sources.addAction(action)
            self.insertAction(self._separator, action)
        self._search_action.setVisible(len(sources) > 1)
        self.search.clear()

    def select(self, source: GameContent | None) -> None:
        for action in self._sources.actions():
            if action.data() is source:
                action.setChecked(True)
                break

    def _reset_search(self) -> None:
        self.search.clear()
        if self._search_action.isVisible():
            QTimer.singleShot(0, self.search, self.search.setFocus)

    def _filter_sources(self, query: str) -> None:
        query = query.strip().casefold()
        for action in self._sources.actions():
            action.setVisible(query in action.text().replace("&&", "&").casefold())

    def _select_match(self) -> None:
        for action in self._sources.actions():
            if action.isVisible():
                self.close()
                action.trigger()
                return
