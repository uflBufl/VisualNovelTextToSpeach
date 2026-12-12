"""Review the actual disk footprint and schedule cleanup of complete audio sets."""

from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, QThreadPool
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from vntts.async_ui import LatestTaskRunner
from vntts.storage import (
    StorageReport,
    cleanup_pending,
    format_size,
    inspect_storage,
    schedule_cleanup,
    scheduled_cleanup,
)
from vntts.theme import heading_label, section_divider


class StorageDialog(QDialog):
    def __init__(
        self,
        root: Path,
        parent: QWidget | None = None,
        *,
        thread_pool: QThreadPool | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Manage storage")
        self.resize(690, 570)
        self.report: StorageReport | None = None
        self.pending = cleanup_pending()
        self.total = heading_label("Checking storage...", page=True)
        self.breakdown = QWidget()
        self.breakdown.setProperty("storyDetails", True)
        self.checks: dict[str, QTableWidgetItem] = {}
        self.breakdown.hide()
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        self.notice.setTextFormat(Qt.TextFormat.PlainText)
        self.notice.hide()

        self.table = QTableWidget(0, 3)
        self.table.setProperty("stories", True)
        self.table.setProperty("readiness", True)
        self.table.setAccessibleName("Saved audio sets and caches")
        self.table.setHorizontalHeaderLabels(["Saved audio", "Source"])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(
            max(36, self.fontMetrics().height() + 16)
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        header = self.table.horizontalHeader()
        header.setDefaultAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        size_header = QTableWidgetItem("Size")
        self.table.setHorizontalHeaderItem(2, size_header)
        size_header.setTextAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.table.itemChanged.connect(self._selection_changed)
        self.table.currentCellChanged.connect(self._show_contents)
        self.table.hide()

        self.contents = QTextEdit()
        self.contents.setProperty("transcript", True)
        self.contents.setReadOnly(True)
        self.contents.setAccessibleName("Included in this set")
        self.contents.setFixedHeight(self.fontMetrics().lineSpacing() * 4 + 24)
        self.contents.hide()
        self.explanation = QLabel(
            "Each set includes all its chapters and generation progress. "
            "Recordings used elsewhere are kept."
        )
        self.explanation.setWordWrap(True)
        self.explanation.hide()
        self.estimate = heading_label()
        self.remove = QPushButton("Remove on restart...")
        self.remove.setAutoDefault(False)
        self.remove.setEnabled(False)
        self.remove.clicked.connect(self._schedule)
        close = QPushButton("Close")
        close.setDefault(True)
        close.clicked.connect(self.reject)
        actions = QHBoxLayout()
        actions.addWidget(self.estimate)
        actions.addStretch()
        actions.addWidget(close)
        actions.addWidget(self.remove)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        layout.addWidget(self.total)
        layout.addWidget(self.breakdown)
        layout.addWidget(self.notice)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.contents)
        layout.addWidget(self.explanation)
        layout.addWidget(section_divider())
        layout.addLayout(actions)
        self.remove.setVisible(not self.pending)
        self.runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.runner.finished.connect(self._loaded)
        self.runner.start(inspect_storage, root)

    def _message(self, message: str) -> None:
        self.notice.setText(message)
        self.notice.show()

    def _loaded(self, report: StorageReport | None, error: Exception | None) -> None:
        if report is None or error:
            self.total.setText("Could not check storage")
            self._message(str(error))
            return
        self.report = report
        self.total.setText(f"{format_size(sum(report.categories.values()))} used")
        usage = QGridLayout(self.breakdown)
        usage.setContentsMargins(12, 9, 12, 9)
        usage.setHorizontalSpacing(10)
        usage.setVerticalSpacing(4)
        usage.setColumnMinimumWidth(2, 16)
        usage.setColumnStretch(0, 1)
        usage.setColumnStretch(3, 1)
        categories = sorted(report.categories.items(), key=lambda pair: -pair[1])
        for i, (name, size) in enumerate(categories):
            row, side = divmod(i, 2)
            label = QLabel(name)
            label.setWordWrap(True)
            usage.addWidget(label, row, side * 3)
            amount = QLabel(format_size(size))
            amount.setProperty("roleCaption", True)
            usage.addWidget(amount, row, side * 3 + 1, Qt.AlignmentFlag.AlignRight)
        self.breakdown.setVisible(bool(categories))
        if not report.items:
            self._message(
                "No saved audio is available for cleanup."
                if report.skipped
                else "No saved audio to remove."
            )
            return
        pending: dict[str, str] = {}
        if self.pending:
            try:
                pending = scheduled_cleanup()
            except (OSError, ValueError) as exc:
                self._message(str(exc))
                return
            if report.selection(set(pending)) != pending:
                self._message(
                    "The scheduled selection has changed. Undo cleanup in Settings and review it again."
                )
            else:
                self._message(
                    "Checked audio will be removed on restart. You can undo cleanup in Settings."
                )
        elif report.skipped:
            self._message(
                "Some audio is in use or could not be verified. It is excluded from cleanup."
            )
        with QSignalBlocker(self.table):
            self.table.setRowCount(len(report.items))
            for row, item in enumerate(report.items):
                title = QTableWidgetItem(item.title)
                title.setToolTip(item.title)
                title.setCheckState(
                    Qt.CheckState.Checked
                    if item.key in pending
                    else Qt.CheckState.Unchecked
                )
                if self.pending:
                    title.setFlags(title.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
                self.checks[item.key] = title
                self.table.setItem(row, 0, title)
                source = QTableWidgetItem(item.detail)
                source.setToolTip(item.detail)
                self.table.setItem(row, 1, source)
                size_cell = QTableWidgetItem(format_size(item.size))
                size_cell.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                self.table.setItem(row, 2, size_cell)
        self.table.show()
        self.table.setCurrentCell(0, 0)
        self.explanation.setVisible(any(row.contents for row in report.items))
        self._selection_changed()

    def _show_contents(self, row: int) -> None:
        if self.report is None or row < 0:
            return
        item = self.report.items[row]
        self.contents.setPlainText(
            "\n".join(item.contents) or f"{item.title} · {item.detail}"
        )
        self.contents.setVisible(any(entry.contents for entry in self.report.items))

    def _selected(self) -> set[str]:
        return {
            key
            for key, check in self.checks.items()
            if check.checkState() == Qt.CheckState.Checked
        }

    def _selection_changed(self) -> None:
        if self.report is None:
            return
        selected = self._selected()
        amount = self.report.reclaimable(selected)
        self.estimate.setText(
            f"Estimated savings  {format_size(amount)}"
            if selected
            else "Select audio to remove"
        )
        self.remove.setEnabled(bool(selected) and not self.pending)

    def _schedule(self) -> None:
        assert self.report is not None
        selected = self._selected()
        rows = [item for item in self.report.items if item.key in selected]
        box = QMessageBox(self)
        box.setWindowTitle("Manage storage")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText("Remove the selected audio when VNTTS restarts?")
        summary = "\n".join(f"• {item.title}  ({item.detail})" for item in rows[:5])
        if len(rows) > 5:
            summary += f"\n+ {len(rows) - 5} more"
        warning = (
            "This removes audio and generation progress for every chapter in these sets. "
            "Copies in other sets stay available. "
            if any(row.contents for row in rows)
            else ""
        )
        box.setInformativeText(
            f"{summary}\n\nEstimated savings  {format_size(self.report.reclaimable(selected))}\n\n"
            f"{warning}Models, source files and voice choices will stay. "
            "You can undo this in Settings until you restart VNTTS."
        )
        box.setDetailedText(
            "\n\n".join(
                "\n".join((item.title, item.detail, *item.contents)) for item in rows
            )
        )
        confirm = box.addButton(
            "Remove on restart", QMessageBox.ButtonRole.DestructiveRole
        )
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() != confirm:
            return
        try:
            schedule_cleanup(self.report, selected)
        except (OSError, ValueError) as error:
            self._message(str(error))
            return
        self.accept()
