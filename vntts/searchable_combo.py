"""Filter a combo box without changing its selection until activation."""

from collections.abc import Callable, Iterable

from PySide6.QtCore import QEvent, QModelIndex, QObject, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QKeyEvent, QKeySequence, QWheelEvent
from PySide6.QtWidgets import QApplication, QComboBox, QListView, QWidget
from shiboken6 import isValid


class SearchableComboBox(QComboBox):
    popup_requested = Signal()
    selection_changed = Signal()
    search_changed = Signal()

    def __init__(
        self,
        search_placeholder: str,
        parent: QWidget | None = None,
        *,
        matching_labels: Callable[[str], Iterable[str]] | None = None,
    ) -> None:
        super().__init__(parent)
        self._search_placeholder = search_placeholder
        self._matching_labels = matching_labels
        self._query = ""
        self._searching = False
        self._manual_entry = False
        self._committed_text = ""
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.setCompleter(None)  # type: ignore[arg-type]  # Qt accepts a null completer.
        editor = self.lineEdit()
        assert editor is not None
        self._editor = editor
        self._editor.setPlaceholderText(search_placeholder)
        view = self.view()
        assert isinstance(view, QListView)
        self._list_view = view
        self._editor.installEventFilter(self)
        self._list_view.installEventFilter(self)
        self._editor.textEdited.connect(self._search)
        self.activated.connect(self._remember_selection)

    def _set_manual_entry(self, enabled: bool, *, placeholder: str) -> None:
        self._manual_entry = enabled
        self._editor.setPlaceholderText(
            placeholder if enabled else self._search_placeholder
        )
        self._query = ""
        self._searching = False
        self.search_changed.emit()

    def _item_title(self, index: int) -> str:
        return self.itemText(index)

    def _index_for_text(self, text: str) -> int:
        return self.findText(text)

    def clear(self) -> None:
        had_selection = self.currentIndex() >= 0
        self._committed_text = ""
        self._query = ""
        self._searching = False
        super().clear()
        self._set_editor_text("")
        if had_selection:
            self.selection_changed.emit()

    def setCurrentIndex(self, index: int) -> None:
        blocked = self.blockSignals(True)
        try:
            super().setCurrentIndex(index)
            self._committed_text = self._item_title(index) if index >= 0 else ""
            self._query = ""
            self._searching = False
        finally:
            self.blockSignals(blocked)
        self.selection_changed.emit()

    def setCurrentText(self, text: str) -> None:
        blocked = self.blockSignals(True)
        try:
            index = self._index_for_text(text)
            super().setCurrentIndex(index)
            self._committed_text = self._item_title(index) if index >= 0 else text
            self._editor.setText(self._committed_text)
            self._query = ""
            self._searching = False
        finally:
            self.blockSignals(blocked)
        self.selection_changed.emit()

    def showPopup(self) -> None:
        query = self._query
        searching = self._searching
        self._searching = False
        self.popup_requested.emit()
        if self._manual_entry:
            if searching:
                self._committed_text = query
                self._set_editor_text(query)
                self.search_changed.emit()
            return
        self._query = query
        self._searching = searching
        if searching:
            self._set_editor_text(query)
        super().showPopup()
        self._list_view.installEventFilter(self)
        self._list_view.window().installEventFilter(self)
        self._filter_rows()
        if not searching:
            self._editor.selectAll()

    def hidePopup(self) -> None:
        super().hidePopup()
        # Qt also closes the popup after its editor has been destroyed.
        if not isValid(self._editor) or not isValid(self._list_view):
            return
        self._query = ""
        self._searching = False
        self._set_editor_text(self._committed_text)
        self._filter_rows()
        self.search_changed.emit()

    def _remember_selection(self, index: int) -> None:
        self._committed_text = self._item_title(index)
        self._query = ""
        self._searching = False
        self._set_editor_text(self._committed_text)
        self.selection_changed.emit()

    def _set_editor_text(self, text: str) -> None:
        blocked = self.blockSignals(True)
        self._editor.setText(text)
        self.blockSignals(blocked)

    def _search(self, text: str) -> None:
        if self._manual_entry:
            self._committed_text = text
            self.search_changed.emit()
            return
        self._query = text
        self._searching = True
        self.search_changed.emit()
        if not self._list_view.isVisible():
            self.showPopup()
        else:
            self._filter_rows()

    def _filter_rows(self) -> None:
        view = self._list_view
        query = self._query.casefold()
        matches = (
            set(self._matching_labels(query))
            if query and self._matching_labels is not None
            else None
        )
        visible = []
        for row in range(self.count()):
            label = self.itemText(row)
            hidden = (
                label not in matches
                if matches is not None
                else query not in label.casefold()
            )
            view.setRowHidden(row, hidden)
            if not hidden:
                visible.append(row)
        current = view.currentIndex()
        if not current.isValid() or view.isRowHidden(current.row()):
            first = next(
                (
                    row
                    for row in visible
                    if self.model().index(row, self.modelColumn()).flags()
                    & Qt.ItemFlag.ItemIsEnabled
                ),
                -1,
            )
            view.setCurrentIndex(
                self.model().index(first, self.modelColumn())
                if first >= 0
                else QModelIndex()
            )
        if view.isVisible():
            row_height = max(view.sizeHintForRow(0), self.fontMetrics().height())
            height = row_height * max(1, min(len(visible), self.maxVisibleItems()))
            popup = view.window()
            popup.resize(popup.width(), height + 2 * view.frameWidth() + 2)

    @staticmethod
    def _is_editor_key(event: QKeyEvent) -> bool:
        return (
            event.key()
            in (
                Qt.Key.Key_Left,
                Qt.Key.Key_Right,
                Qt.Key.Key_Home,
                Qt.Key.Key_End,
                Qt.Key.Key_Backspace,
                Qt.Key.Key_Delete,
            )
            or any(
                event.matches(command)
                for command in (
                    QKeySequence.StandardKey.SelectAll,
                    QKeySequence.StandardKey.Copy,
                    QKeySequence.StandardKey.Cut,
                    QKeySequence.StandardKey.Paste,
                    QKeySequence.StandardKey.Undo,
                    QKeySequence.StandardKey.Redo,
                )
            )
            or (
                event.text().isprintable()
                and event.modifiers()
                in (
                    Qt.KeyboardModifier.NoModifier,
                    Qt.KeyboardModifier.ShiftModifier,
                )
            )
        )

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            isinstance(event, QKeyEvent)
            and event.type() == QEvent.Type.ShortcutOverride
        ):
            if (
                (
                    event.modifiers() == Qt.KeyboardModifier.NoModifier
                    and event.key()
                    in (
                        Qt.Key.Key_Up,
                        Qt.Key.Key_Down,
                        Qt.Key.Key_Return,
                        Qt.Key.Key_Enter,
                    )
                )
                or (
                    event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab)
                    and event.modifiers()
                    in (
                        Qt.KeyboardModifier.NoModifier,
                        Qt.KeyboardModifier.ShiftModifier,
                    )
                )
                or (
                    event.key() == Qt.Key.Key_Escape
                    and event.modifiers() == Qt.KeyboardModifier.NoModifier
                    and (self._list_view.isVisible() or self._searching)
                )
                or self._is_editor_key(event)
            ):
                event.accept()
                return True
            event.ignore()
            return False
        if (
            isinstance(event, QKeyEvent)
            and event.type() == QEvent.Type.KeyRelease
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
            and event.key()
            in (
                Qt.Key.Key_Return,
                Qt.Key.Key_Enter,
                Qt.Key.Key_Escape,
            )
        ):
            return True
        if isinstance(event, QKeyEvent) and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            unmodified = event.modifiers() == Qt.KeyboardModifier.NoModifier
            if key in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab) and event.modifiers() in (
                Qt.KeyboardModifier.NoModifier,
                Qt.KeyboardModifier.ShiftModifier,
            ):
                self.hidePopup()
                self.focusNextPrevChild(
                    key != Qt.Key.Key_Backtab
                    and not bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
                )
                return True
            if (
                self._manual_entry
                and unmodified
                and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            ):
                return True
            if (
                unmodified
                and key == Qt.Key.Key_Escape
                and (self._list_view.isVisible() or self._searching)
            ):
                if self._list_view.isVisible():
                    self.hidePopup()
                else:
                    self._query = ""
                    self._searching = False
                    self._set_editor_text(self._committed_text)
                return True
            if (
                watched is self._editor
                and unmodified
                and key
                in (
                    Qt.Key.Key_Down,
                    Qt.Key.Key_Up,
                    Qt.Key.Key_Return,
                    Qt.Key.Key_Enter,
                )
            ):
                if not self._list_view.isVisible():
                    self.showPopup()
                else:
                    QApplication.sendEvent(self._list_view, event)
                return True
            if (
                watched in (self._list_view, self._list_view.window())
                and unmodified
                and key
                in (
                    Qt.Key.Key_Up,
                    Qt.Key.Key_Down,
                    Qt.Key.Key_Home,
                    Qt.Key.Key_End,
                    Qt.Key.Key_Return,
                    Qt.Key.Key_Enter,
                )
            ):
                rows = [
                    row
                    for row in range(self.count())
                    if not self._list_view.isRowHidden(row)
                    and self.model().index(row, self.modelColumn()).flags()
                    & Qt.ItemFlag.ItemIsEnabled
                ]
                current = self._list_view.currentIndex().row()
                if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                    if current in rows:
                        # Notify selection listeners once, through activated.
                        with QSignalBlocker(self):
                            self.setCurrentIndex(current)
                        self.hidePopup()
                        self.activated.emit(current)
                elif rows:
                    position = rows.index(current) if current in rows else 0
                    if key == Qt.Key.Key_Home:
                        position = 0
                    elif key == Qt.Key.Key_End:
                        position = len(rows) - 1
                    else:
                        position = max(
                            0,
                            min(
                                len(rows) - 1,
                                position + (1 if key == Qt.Key.Key_Down else -1),
                            ),
                        )
                    self._list_view.setCurrentIndex(
                        self.model().index(rows[position], self.modelColumn())
                    )
                return True
            if self._is_editor_key(event):
                if watched is self._editor:
                    if (
                        not self._searching
                        and not self._manual_entry
                        and (
                            event.text().isprintable()
                            or key in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete)
                            or event.matches(QKeySequence.StandardKey.Paste)
                        )
                    ):
                        self._editor.selectAll()
                elif watched in (self._list_view, self._list_view.window()):
                    QApplication.sendEvent(self._editor, event)
                    return True
        if (
            watched is self._editor
            and event.type() == QEvent.Type.FocusOut
            and not self._list_view.isVisible()
            and not self._manual_entry
        ):
            self._query = ""
            self._searching = False
            self._set_editor_text(self._committed_text)
            self.search_changed.emit()
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if not self.eventFilter(self._editor, event):
            self._editor.event(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._list_view.isVisible():
            super().wheelEvent(event)
        else:
            event.ignore()
