"""Searchable window selection with explicit user activation."""

from collections import Counter
from collections.abc import Callable, Sequence

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QWidget

from vntts.searchable_combo import SearchableComboBox
from vntts.window_capture import WindowCaptureError, WindowInfo


class GameWindowPicker(SearchableComboBox):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Type to filter windows", parent)
        self.search_changed.connect(self.selection_changed.emit)

    def selected_text(self) -> str:
        return "" if self._searching else self.committed_text()

    def committed_text(self) -> str:
        return self._editor.text() if self._manual_entry else self._committed_text

    def selected_window(self) -> WindowInfo | None:
        if self._manual_entry or self._searching:
            return None
        window = self.currentData()
        if isinstance(window, WindowInfo) and window.title == self._committed_text:
            return window
        return None

    def set_manual_entry(self, enabled: bool) -> None:
        self._set_manual_entry(enabled, placeholder="Enter the exact window title")

    def add_windows(self, windows: Sequence[WindowInfo]) -> None:
        counts = Counter(window.title.strip().casefold() for window in windows)
        for window in windows:
            title = window.title
            if counts[title.strip().casefold()] > 1:
                title += f" (PID {window.process_id}, window {window.handle})"
            self.addItem(title, window)

    def select_window(self, window: WindowInfo) -> None:
        index = self.find_window(window)
        if index < 0:
            self.clear()
            self.add_windows([window])
            index = 0
        self.set_manual_entry(False)
        self.setCurrentIndex(index)

    def find_window(self, window: WindowInfo | str) -> int:
        matches = []
        for row in range(self.count()):
            candidate = self.itemData(row)
            if not isinstance(candidate, WindowInfo):
                continue
            if isinstance(window, WindowInfo):
                matches_identity = candidate.identity == window.identity
            else:
                matches_identity = (
                    candidate.title.strip().casefold() == window.strip().casefold()
                )
            if matches_identity:
                matches.append(row)
        return matches[0] if len(matches) == 1 else -1

    def refresh_windows(self, loader: Callable[[], Sequence[WindowInfo]]) -> str:
        selected = self.selected_window()
        title = self.selected_text().strip()
        try:
            windows = [window for window in loader() if window.title.strip()]
        except WindowCaptureError, OSError:
            windows = []
            message = "Windows could not be listed. Enter the exact window title or grant capture permission and refresh."
        else:
            message = (
                ""
                if windows
                else "No game windows found. Start the game and refresh, or enter its exact window title."
            )
        with QSignalBlocker(self):
            self.clear()
            self.add_windows(windows)
            self.set_manual_entry(not windows)
            index = self.find_window(selected or title)
            self.setCurrentIndex(index)
            if index < 0 and selected is not None:
                message = f'"{selected.title}" is unavailable. ' + (
                    message
                    if not windows
                    else "Reopen the game and refresh, or select another window."
                )
            elif index < 0 and title:
                if any(
                    window.title.strip().casefold() == title.casefold()
                    for window in windows
                ):
                    message = (
                        "Several windows have this title. Select the one you want."
                    )
                else:
                    self.setCurrentText(title)
        return message

    def _item_title(self, index: int) -> str:
        window = self.itemData(index)
        return window.title if isinstance(window, WindowInfo) else self.itemText(index)

    def _index_for_text(self, text: str) -> int:
        return self.find_window(text)
