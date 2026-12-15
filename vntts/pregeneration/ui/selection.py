"""Story selection, search and readiness controls."""

from PySide6.QtCore import QEvent, QSignalBlocker, QSize, Qt
from PySide6.QtGui import QIcon, QKeyEvent, QResizeEvent, QShowEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
)

from vntts.action_icons import action_icon


class _StorySelectionCheckbox(QCheckBox):
    def nextCheckState(self) -> None:
        self.setCheckState(
            Qt.CheckState.Unchecked
            if self.checkState() == Qt.CheckState.Checked
            else Qt.CheckState.Checked
        )


class StorySelectionHeader(QHeaderView):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.checkbox = _StorySelectionCheckbox("Story", self.viewport())
        self.checkbox.setTristate(True)
        self.checkbox.setAccessibleName("Select all shown stories")
        self.checkbox.setToolTip(
            "Select or clear every story matching the search and status filter. "
            "Hidden selections stay selected."
        )
        self.sectionResized.connect(self._position_checkbox)
        self.sectionMoved.connect(self._position_checkbox)

    def sizeHint(self) -> QSize:
        size = super().sizeHint()
        size.setHeight(max(size.height(), self.checkbox.sizeHint().height()))
        return size

    def _position_checkbox(self, *_args: object) -> None:
        self.checkbox.setGeometry(
            self.sectionViewportPosition(0) + 6,
            0,
            max(0, self.sectionSize(0) - 12),
            self.height(),
        )

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._position_checkbox()


class WrappingPanel(QWidget):
    """Reserve space for wrapped controls when embedded in the dashboard stack."""

    def minimumSizeHint(self) -> QSize:
        size = super().minimumSizeHint()
        size.setHeight(max(size.height(), self.heightForWidth(self.width())))
        return size

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self.updateGeometry()


class StorySelectionPanel(WrappingPanel):
    def __init__(self, source: QWidget, models: QWidget) -> None:
        super().__init__()
        self.source_slot = QHBoxLayout()
        self.source_slot.addWidget(source)
        self._models = models
        self.toolbar = QFormLayout()
        self.toolbar.setContentsMargins(0, 0, 0, 0)
        self.toolbar.setFormAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        self.toolbar.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint
        )
        self.toolbar.setHorizontalSpacing(24)
        self.toolbar.setLayout(0, QFormLayout.ItemRole.LabelRole, self.source_slot)
        self.toolbar.setWidget(0, QFormLayout.ItemRole.FieldRole, models)
        self.toolbar.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)

    def _fit_toolbar(self) -> None:
        required = (
            self.source_slot.sizeHint().width()
            + self.toolbar.horizontalSpacing()
            + self._models.sizeHint().width()
        )
        policy = QFormLayout.RowWrapPolicy
        wrap = policy.WrapAllRows if self.width() < required else policy.WrapLongRows
        if self.toolbar.rowWrapPolicy() != wrap:
            self.toolbar.setRowWrapPolicy(wrap)

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.LayoutRequest:
            self._fit_toolbar()
        return super().event(event)

    def resizeEvent(self, event: QResizeEvent) -> None:
        if event.size().width() != event.oldSize().width():
            self._fit_toolbar()
        super().resizeEvent(event)


class ViewedStoryTitle(QLabel):
    """Keep long story and episode names from pushing the selection out of view."""

    def __init__(self) -> None:
        super().__init__()
        self._title = ""
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setProperty("heading", True)

    def set_title(self, title: str) -> None:
        self._title = title
        self.setToolTip(title)
        self._fit_title()

    def _fit_title(self) -> None:
        self.setText(
            self.fontMetrics().elidedText(
                self._title, Qt.TextElideMode.ElideMiddle, self.contentsRect().width()
            )
        )

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit_title()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self._fit_title()


class LibrarySearch(QLineEdit):
    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape and self.text():
            self.clear()
            event.accept()
            return
        super().keyPressEvent(event)
        # Keep Return in the search field from also pressing the dialog's default button.
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event.accept()


class StoryStatusTree(QTreeWidget):
    """Shared chapter disclosure and audio status icons for Stories."""

    def __init__(self) -> None:
        super().__init__()
        self._status_icons: dict[str, QIcon] = {}
        self.setExpandsOnDoubleClick(False)
        self.itemPressed.connect(self._toggle_heading)
        self.setProperty("stories", True)
        self.setIconSize(QSize(16, 16))

    def _toggle_heading(self, item: QTreeWidgetItem, column: int) -> None:
        # Qt handles checkbox presses before emitting itemPressed for the row.
        if column == 0 and item.childCount():
            item.setExpanded(not item.isExpanded())

    def set_status_icon(self, item: QTreeWidgetItem, status: str) -> None:
        if status not in self._status_icons:
            name = {
                "ready": "circle-check",
                "in_progress": "audio-lines",
                "preparing": "clock",
                "attention": "info",
            }.get(status)
            self._status_icons[status] = (
                action_icon(name, self.palette()) if name else QIcon()
            )
        item.setData(0, Qt.ItemDataRole.UserRole + 2, status)
        item.setIcon(1, self._status_icons[status])

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange:
            self._status_icons.clear()
            with QSignalBlocker(self):
                for item in self.findItems(
                    "", Qt.MatchFlag.MatchContains | Qt.MatchFlag.MatchRecursive
                ):
                    if status := item.data(0, Qt.ItemDataRole.UserRole + 2):
                        self.set_status_icon(item, status)


class StoryTree(StoryStatusTree):
    """Address selectable rows separately from category and story headings."""

    def __init__(self) -> None:
        super().__init__()
        self._stories: list[QTreeWidgetItem] = []
        self._center_on_show = False

    def update_minimum_height(self) -> None:
        row_height = max(self.sizeHintForRow(0), self.fontMetrics().height() + 4)
        if self._stories:
            first = self.indexFromItem(self._stories[0])
            row_height = max(row_height, self.sizeHintForIndex(first).height())
        self.setMinimumHeight(
            5 * row_height
            + self.header().sizeHint().height()
            + 2 * self.frameWidth()
            + self.horizontalScrollBar().sizeHint().height()
        )

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self.update_minimum_height()

    def clear(self) -> None:
        self._center_on_show = False
        super().clear()
        self._stories.clear()

    def add_story(self, group: QTreeWidgetItem, story: QTreeWidgetItem) -> None:
        group.addChild(story)
        self._stories.append(story)

    def count(self) -> int:
        return len(self._stories)

    def item(self, row: int) -> QTreeWidgetItem:
        return self._stories[row]

    def setCurrentRow(self, row: int) -> None:
        self.setCurrentItem(self.item(row))

    def keyPressEvent(self, event: QKeyEvent) -> None:
        # A click on the audio status focuses column 1. Only column 0 is checkable.
        if event.key() == Qt.Key.Key_Space and self.currentColumn() > 0:
            self.setCurrentIndex(self.currentIndex().siblingAtColumn(0))
        super().keyPressEvent(event)

    def reveal_checked_story(self) -> None:
        for item in self._stories:
            if item.checkState(0) != Qt.CheckState.Checked or item.isHidden():
                continue
            parent = item.parent()
            while parent is not None:
                parent.setExpanded(True)
                parent = parent.parent()
            self.setCurrentItem(item)
            self._center_on_show = not self.isVisible()
            if not self._center_on_show:
                self.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)
            return

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        # Synchronous discovery can restore the chapter before the tree has a viewport.
        if self._center_on_show:
            self._center_on_show = False
            if (item := self.current_story_item()) is not None:
                self.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)

    def current_story_item(self) -> QTreeWidgetItem | None:
        item = self.currentItem()
        return (
            item
            if item is not None
            and isinstance(item.data(0, Qt.ItemDataRole.UserRole), str)
            else None
        )

    def story_descendants(self, item: QTreeWidgetItem | None) -> list[QTreeWidgetItem]:
        if item is None:
            return []
        if isinstance(item.data(0, Qt.ItemDataRole.UserRole), str):
            return [item]
        return [
            story
            for row in range(item.childCount())
            for story in self.story_descendants(item.child(row))
        ]
