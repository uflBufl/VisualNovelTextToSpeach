"""Keyboard-accessible chapter browsing and interruptible whole-story search."""

from collections.abc import Iterator

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from vntts.reading.sequence.cursor import LiveSequenceEvent
from vntts.reading.sequence.picker import PAGE_SIZE, StoryChoice, StoryPicker


class StoryPositionDialog(QDialog):
    def __init__(self, picker: StoryPicker, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Choose story line")
        self.resize(760, 500)
        self._picker = picker
        self._events: list[LiveSequenceEvent] = []
        self._choices: tuple[StoryChoice, ...] = ()
        self._offset = 0
        self._scan: Iterator[tuple[LiveSequenceEvent, ...]] | None = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._search_batch)

        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Choose the line on screen. Reading will continue from that position."
            )
        )
        form = QFormLayout()
        layout.addLayout(form)
        self.chapter = QComboBox()
        self.chapter.setAccessibleName("Chapter")
        self.chapter.setAccessibleDescription(
            "Browse lines in this chapter. Clear search to change chapters."
        )
        self.chapter.addItems([chapter.chapter for chapter in picker.chapters])
        form.addRow("&Chapter", self.chapter)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText("Speaker, text or event ID in any chapter")
        self.search.setAccessibleName("Search story")
        self.search.setAccessibleDescription(
            "Search all chapters. Clear to return to the selected chapter."
        )
        form.addRow("&Search story", self.search)
        self.lines = QListWidget()
        self.lines.setAccessibleName("Story lines")
        self.lines.setAccessibleDescription(
            "Choose the line currently visible in the game."
        )
        layout.addWidget(self.lines)
        footer = QHBoxLayout()
        layout.addLayout(footer)
        self.previous = QPushButton("&Previous page")
        self.next_page = QPushButton("&Next page")
        self.page_status = QLabel()
        footer.addWidget(self.previous)
        footer.addWidget(self.page_status)
        footer.addWidget(self.next_page)
        footer.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.choose = buttons.addButton(
            "Set position", QDialogButtonBox.ButtonRole.ActionRole
        )
        footer.addWidget(buttons)
        for button in (
            self.previous,
            self.next_page,
            self.choose,
            buttons.button(QDialogButtonBox.StandardButton.Cancel),
        ):
            button.setAutoDefault(False)
        self.choose.clicked.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.lines.itemDoubleClicked.connect(self.choose.click)
        for key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            confirm = QShortcut(QKeySequence(key), self.lines)
            confirm.setContext(Qt.ShortcutContext.WidgetShortcut)
            confirm.activated.connect(self.choose.click)
        self.lines.currentRowChanged.connect(self._selection_changed)
        self.previous.clicked.connect(lambda: self._move(-PAGE_SIZE))
        self.next_page.clicked.connect(lambda: self._move(PAGE_SIZE))
        self.finished.connect(self._timer.stop)

        self.chapter.setCurrentIndex(picker.initial_chapter())
        self.chapter.currentIndexChanged.connect(self._browse)
        self.search.textChanged.connect(self._browse)
        self._browse()
        self.lines.setFocus()

    def _selection_changed(self, row: int) -> None:
        self.choose.setEnabled(row >= 0)

    def selected_choice(self) -> StoryChoice | None:
        row = self.lines.currentRow()
        return self._choices[row] if row >= 0 else None

    def _browse(self) -> None:
        self._timer.stop()
        text = self.search.text().strip()
        self.chapter.setEnabled(not text)
        self._events.clear()
        self._offset = 0
        self._scan = None
        if text:
            self._scan = self._picker.search(text)
            self._timer.start(150)
        elif self.chapter.currentIndex() >= 0:
            chapter = self._picker.chapters[self.chapter.currentIndex()]
            self._events.extend(self._picker.visible_events(chapter))
            for i, event in enumerate(self._events):
                if event.event_id == self._picker.current_event_id:
                    self._offset = i // PAGE_SIZE * PAGE_SIZE
                    break
        self._render()

    def _search_batch(self) -> None:
        if self._scan is None:
            return
        batch = next(self._scan, None)
        if batch is None:
            self._scan = None
        else:
            self._events.extend(batch)
            if len(self._events) <= self._offset + PAGE_SIZE:
                self._timer.start(0)
                if not batch:
                    return
        self._render(append=True)

    def _move(self, delta: int) -> None:
        self._offset += delta
        self._timer.stop()
        if self._scan is not None and len(self._events) <= self._offset + PAGE_SIZE:
            self._timer.start(0)
        self._render()

    def _render(self, *, append: bool = False) -> None:
        if not self._picker.current():
            self._timer.stop()
            self.lines.clear()
            self.choose.setEnabled(False)
            self.previous.setEnabled(False)
            self.next_page.setEnabled(False)
            self.page_status.setText("Story changed. Reopen this window.")
            return
        end = self._offset + PAGE_SIZE
        self.previous.setEnabled(self._offset > 0)
        self.next_page.setEnabled(len(self._events) > end)
        page = self._offset // PAGE_SIZE + 1
        if self._timer.isActive():
            status = f"Page {page}, searching..."
        elif self._scan is not None:
            status = f"Page {page}"
        elif not self._events:
            status = (
                "No matching lines"
                if self.search.text().strip()
                else "No lines in this chapter"
            )
        else:
            status = f"Page {page} of {(len(self._events) - 1) // PAGE_SIZE + 1}"
        self.page_status.setText(status)
        if not append:
            self.lines.clear()
            self._choices = ()
        previous_count = len(self._choices)
        new_events = self._events[self._offset + previous_count : end]
        if new_events:
            additions = self._picker.page(new_events)
            self._choices += additions
            self.lines.addItems([choice.label for choice in additions])
        self.choose.setEnabled(bool(self._choices))
        if self._choices and not previous_count:
            row = next(
                (
                    i
                    for i, choice in enumerate(self._choices)
                    if choice.event_id == self._picker.current_event_id
                ),
                0,
            )
            self.lines.setCurrentRow(row)


def choose_story_position(picker: StoryPicker, parent: QWidget) -> bool:
    dialog = StoryPositionDialog(picker, parent)
    try:
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        choice = dialog.selected_choice()
        return choice is not None and choice.select()
    finally:
        dialog.deleteLater()
