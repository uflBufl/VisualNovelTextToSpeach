import logging
from collections.abc import Callable
from threading import Event

from PySide6.QtCore import (
    QEvent,
    QObject,
    QSignalBlocker,
    Qt,
    QThreadPool,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QDesktopServices,
    QFont,
    QKeySequence,
    QPalette,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vntts.action_icons import set_action_icon
from vntts.async_ui import LatestTaskRunner
from vntts.calibration_help import STORY_READING_HINT, STORY_READING_LABEL
from vntts.onboarding import (
    DiagnosticResult,
    OnboardingDiagnostics,
    is_diagnostic_results,
)
from vntts.section_button import SectionButton
from vntts.settings import AppSettings
from vntts.theme import heading_label, set_style_flag
from vntts.ui_text import copy_text_button, make_text_copyable, shortcut_tooltip
from vntts.window_capture import WindowInfo


class ReadinessDialog(QDialog):
    story_area_requested = Signal()
    story_reading_changed = Signal(bool)
    reading_requested = Signal()
    settings_requested = Signal()
    permissions_requested = Signal()
    calibration_requested = Signal()
    voices_requested = Signal()
    refresh_requested = Signal()

    def _create_results_table(self) -> None:
        self.table = QTableWidget(0, 3)
        self.table.setProperty("readiness", True)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.setHorizontalHeaderLabels(["Status", "Component", "Details"])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setMinimumSectionSize(30)
        self.table.verticalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAccessibleName("Readiness results")
        self.table.setAccessibleDescription(
            "Select a check to see its exact remediation action"
        )
        header = self.table.horizontalHeader()
        header.setDefaultAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._update_remediation)

    def __init__(
        self,
        settings: AppSettings,
        diagnostics: OnboardingDiagnostics,
        parent: QWidget | None = None,
        *,
        thread_pool: QThreadPool | None = None,
        suspended: bool = False,
        selected_window: Callable[[AppSettings], WindowInfo | None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self.diagnostics = diagnostics
        self._selected_window = selected_window
        self._results: tuple[DiagnosticResult, ...] = ()
        self._requested_check: str | None = None
        self._checks_running = False
        self._suspended = suspended
        self._cancellation = Event()
        self.runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.runner.finished.connect(self._checks_finished)
        self.setWindowTitle("Check readiness")
        self.resize(760, 520)

        self.summary = heading_label(page=True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setWordWrap(True)
        self.summary.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed
        )
        self.totals = QLabel(wordWrap=True)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        self._create_results_table()
        self.selected_details = QPlainTextEdit(tabChangesFocus=True)
        self.selected_details.setReadOnly(True)
        self.selected_details.setMinimumHeight(
            self.fontMetrics().lineSpacing() * 2 + 12
        )
        self.selected_details.setMaximumHeight(90)
        self.selected_details.setAccessibleName("Full details of the selected check")
        self.selected_details.hide()
        self.details_toggle = SectionButton("Full check details")
        self.details_toggle.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self.details_toggle.toggled.connect(self.selected_details.setVisible)
        self.copy_selected = copy_text_button("Copy check", self._selected_text)
        self.copy_selected.setAccessibleName("Copy selected check")
        self.copy_all = copy_text_button("Copy report", self._report_text)
        for secondary in (self.copy_selected, self.copy_all):
            secondary.setAutoDefault(False)
        self.copy_shortcut = QShortcut(QKeySequence.StandardKey.Copy, self.table)
        self.copy_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.copy_shortcut.activated.connect(self.copy_selected.click)
        self.copy_selected.setToolTip(
            shortcut_tooltip(
                "Copy selected check (with focus in the checks table)",
                self.copy_shortcut.key(),
            )
        )

        self.next_step = QFrame()
        self.next_step.setProperty("readinessAction", True)
        remediation = QHBoxLayout(self.next_step)
        remediation.setContentsMargins(14, 12, 14, 12)
        guidance = QVBoxLayout()
        guidance.setSpacing(4)
        self.check_name = heading_label()
        self.check_name.setWordWrap(True)
        self.check_name.setTextFormat(Qt.TextFormat.PlainText)
        guidance.addWidget(self.check_name)
        self.remediation_reason = QLabel()
        self.remediation_reason.setTextFormat(Qt.TextFormat.PlainText)
        self.remediation_reason.setWordWrap(True)
        self.remediation_reason.setAccessibleName("Selected readiness action status")
        self.reason_scroll = QScrollArea()
        self.reason_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.reason_scroll.setWidgetResizable(True)
        self.reason_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.reason_scroll.setWidget(self.remediation_reason)
        self.remediation_reason.setAutoFillBackground(False)
        self.reason_scroll.viewport().setAutoFillBackground(False)
        guidance.addWidget(self.reason_scroll)
        self.story_reading = QCheckBox(STORY_READING_LABEL)
        self.story_reading.setToolTip(STORY_READING_HINT)
        self.story_reading.setChecked(settings.discover_text_layouts)
        self.story_reading.toggled.connect(self._story_reading_toggled)
        self.story_reading.hide()
        guidance.addWidget(self.story_reading)
        remediation.addLayout(guidance, 1)
        self.remediation_button = QPushButton("Fix selected issue")
        self.remediation_button.setAccessibleName("Fix selected readiness issue")
        self.remediation_button.clicked.connect(self._run_selected_remediation)
        self.remediation_button.hide()
        remediation.addWidget(self.remediation_button)
        heading = QHBoxLayout()
        status = QVBoxLayout()
        status.setSpacing(4)
        status.addWidget(self.summary)
        status.addWidget(self.totals)
        heading.addLayout(status, 1)
        self.refresh_button = QPushButton("Run checks")
        set_action_icon(self.refresh_button, "refresh-cw")
        self.refresh_button.setAccessibleName("Run readiness checks again")
        self.refresh_button.setToolTip("Run readiness checks again")
        self.refresh_button.clicked.connect(self.refresh)
        heading.addWidget(self.refresh_button)
        self.cancel_button = QPushButton("Cancel")
        set_action_icon(self.cancel_button, "x")
        self.cancel_button.setAccessibleName("Cancel readiness checks")
        self.cancel_button.setToolTip("Cancel readiness checks")
        self.cancel_button.clicked.connect(self.cancel_checks)
        self.cancel_button.setEnabled(False)
        self.cancel_button.hide()
        heading.addWidget(self.cancel_button)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        set_action_icon(buttons.button(QDialogButtonBox.StandardButton.Close), "x")
        self.reading_button = buttons.addButton(
            "Reading", QDialogButtonBox.ButtonRole.AcceptRole
        )
        set_action_icon(self.reading_button, "chevron-left")
        self.reading_button.setAccessibleName("Open Reading")
        self.reading_button.setToolTip("Open Reading")
        self.reading_button.clicked.connect(self._open_reading)
        self.reading_button.setProperty("mainAction", True)
        self.reading_button.hide()
        buttons.rejected.connect(self.close)
        controls = QHBoxLayout()
        controls.addWidget(self.copy_selected)
        controls.addWidget(self.copy_all)
        controls.addStretch()
        controls.addWidget(buttons)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        layout.addLayout(heading)
        layout.addWidget(self.progress)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.next_step)
        layout.addWidget(self.details_toggle, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.selected_details)
        layout.addLayout(controls)
        make_text_copyable(self)
        self.table.installEventFilter(self)
        self._reason_resize = QTimer(self)
        self._reason_resize.setSingleShot(True)
        self._reason_resize.timeout.connect(self._fit_reason)
        self.reason_scroll.viewport().installEventFilter(self)
        self.refresh()

    def _selected_text(self) -> str:
        result = self._selected_result()
        return (
            f"{result.status.upper()} | {result.name}\n{result.message}"
            if result
            else self.summary.text()
        )

    def _report_text(self) -> str:
        return (
            " ".join(filter(None, (self.summary.text(), self.totals.text())))
            + "\n\n"
            + "\n\n".join(
                f"{result.status.upper()} | {result.name}\n{result.message}"
                for result in self._results
            )
        )

    def update_settings(self, settings: AppSettings) -> None:
        self.settings = settings
        self.set_story_reading_enabled(settings.discover_text_layouts)
        self.refresh()

    def set_story_reading_enabled(self, enabled: bool) -> None:
        if (
            self.settings.discover_text_layouts == enabled
            and self.story_reading.isChecked() == enabled
        ):
            return
        self.settings = self.settings.updated(discover_text_layouts=enabled)
        with QSignalBlocker(self.story_reading):
            self.story_reading.setChecked(enabled)
        self._update_remediation()

    def _story_reading_toggled(self, enabled: bool) -> None:
        self.settings = self.settings.updated(discover_text_layouts=enabled)
        self._update_remediation()
        self.story_reading_changed.emit(enabled)

    def suspend_checks(self) -> None:
        self._suspended = True
        self.refresh()

    def resume_checks(self, settings: AppSettings) -> None:
        self.settings = settings
        self.set_story_reading_enabled(settings.discover_text_layouts)
        if not self._suspended:
            return
        self._suspended = False
        if self.isVisible():
            self.refresh()

    def _cancel_probe(self) -> bool:
        self._cancellation.set()
        return self.runner.cancel()

    def refresh(self) -> None:
        self._cancel_probe()
        self._results = ()
        self.table.setRowCount(0)
        if self._suspended:
            self._set_checks_running(False)
            self.refresh_button.setEnabled(False)
            self.summary.setText("Waiting for the reading engine to finish updating...")
            self._update_remediation()
            return
        self.summary.setText("Running readiness checks...")
        self._set_checks_running(True)
        self._update_remediation()
        self._cancellation = Event()
        window = self._selected_window(self.settings) if self._selected_window else None
        self.runner.start(
            self.diagnostics.run,
            self.settings,
            cancellation=self._cancellation,
            **({"selected_window": window} if window is not None else {}),
        )

    def cancel_checks(self) -> None:
        if not self._cancel_probe():
            return
        self.table.setRowCount(0)
        self._results = ()
        self._set_checks_running(False)
        self.summary.setText("Checks cancelled. No readiness result is active.")
        self._update_remediation()

    def _set_checks_running(self, running: bool) -> None:
        self._checks_running = running
        self.totals.clear()
        self.totals.hide()
        self.progress.setVisible(running)
        for widget in (self.copy_selected, self.copy_all, self.refresh_button):
            widget.setVisible(not running)
        self.refresh_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.cancel_button.setVisible(running)
        self.cancel_button.setDefault(running)
        self.reading_button.hide()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.table and event.type() == QEvent.Type.PaletteChange:
            self._update_status_colors()
        if watched is self.reason_scroll.viewport() and event.type() in (
            QEvent.Type.LayoutRequest,
            QEvent.Type.Resize,
            QEvent.Type.Show,
        ):
            # QScrollArea can still be resizing its child during this event.
            self._reason_resize.start(0)
        return super().eventFilter(watched, event)

    def _fit_reason(self) -> None:
        label = self.remediation_reason
        height = label.heightForWidth(self.reason_scroll.viewport().width())
        label.setMinimumHeight(height)
        self.reason_scroll.setFixedHeight(
            min(height, 4 * label.fontMetrics().lineSpacing())
        )

    def _update_status_colors(self) -> None:
        dark = self.table.palette().color(QPalette.ColorRole.Base).lightness() < 128
        colors = {
            "ok": QColor("#75d894" if dark else "#287a3d"),
            "warning": QColor("#edc66f" if dark else "#9a6400"),
            "error": QColor("#ff929c" if dark else "#b3261e"),
        }
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None:
                item.setForeground(colors[self._results[row].status])

    @staticmethod
    def _display_message(result: DiagnosticResult) -> str:
        message = result.message
        if message.startswith("Installed at "):
            return "Installed and ready"
        if message.startswith("Cached at "):
            return "Downloaded and ready"
        if message.startswith("Missing voice reference: "):
            return (
                "Voice recording missing: "
                + message.replace("\\", "/").rsplit("/", 1)[-1]
            )
        return message

    def _populate_results_table(self) -> None:
        self.table.setRowCount(len(self._results))
        status_font = self.table.font()
        status_font.setWeight(QFont.Weight.DemiBold)
        for row, result in enumerate(self._results):
            values = (result.status.upper(), result.name, self._display_message(result))
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 0:
                    item.setFont(status_font)
                item.setToolTip(result.message if column == 2 else value)
                self.table.setItem(row, column, item)
        self._update_status_colors()

    def _checks_finished(self, results: object, error: Exception | None) -> None:
        if self._suspended or self._cancellation.is_set():
            return
        self._set_checks_running(False)
        if error is not None or not is_diagnostic_results(results):
            self._results = ()
            self.table.setRowCount(0)
            reason = error if error is not None else "Readiness results are malformed"
            logging.getLogger(__name__).error(
                "Readiness checks failed: %s", reason, exc_info=error
            )
            self.summary.setText(f"Checks failed: {reason}")
            self._update_remediation()
            return
        priority = {"error": 0, "warning": 1, "ok": 2}
        self._results = tuple(
            sorted(results, key=lambda result: priority[result.status])
        )
        self._populate_results_table()
        errors = sum(result.status == "error" for result in results)
        warnings = sum(result.status == "warning" for result in results)
        self.summary.setText(
            "Cannot start reading" if errors else "Ready for live reading"
        )
        counts = [
            f"{count} {name}" + ("s" if count != 1 else "")
            for count, name in ((errors, "error"), (warnings, "warning"))
            if count
        ]
        self.totals.setText(" · ".join(counts))
        self.totals.setVisible(bool(counts))
        self.reading_button.setVisible(errors == 0)
        if self._results:
            self.table.selectRow(0)
            self.table.scrollToTop()
            self.table.setFocus()
        self._update_remediation()
        if self._requested_check is not None:
            self.select_check(self._requested_check)
        self.refresh_requested.emit()

    def select_check(self, name: str) -> None:
        self._requested_check = name
        for row, result in enumerate(self._results):
            if result.name == name:
                self.table.selectRow(row)
                item = self.table.item(row, 0)
                if item is not None:
                    self.table.scrollToItem(item)
                self.details_toggle.setChecked(True)
                self._requested_check = None
                break

    def _open_reading(self) -> None:
        self.reading_requested.emit()
        self.close()

    def _selected_result(self) -> DiagnosticResult | None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self._results):
            return None
        return self._results[row]

    def _show_ocr_remediation(self, result: DiagnosticResult) -> None:
        if result.remediation == "external-ocr":
            language_names = {
                "eng": "English",
                "jpn": "Japanese",
                "rus": "Russian",
                "deu": "German",
                "fra": "French",
                "spa": "Spanish",
                "kor": "Korean",
                "chi_sim": "Simplified Chinese",
                "chi_tra": "Traditional Chinese",
            }
            language_name = (
                ", ".join(
                    f"{language_names.get(code, 'selected OCR language')} ({code})"
                    for code in self.settings.ocr_language.split("+")
                    if code
                )
                or "your selected OCR language"
            )
            self.remediation_reason.setText(
                f"{self._display_message(result)}\n"
                "Install the Tesseract OCR library with language "
                f"data for {language_name}. "
                "Restart VNTTS, then run checks again."
            )
            self.remediation_button.setText("Tesseract install guide")
            set_action_icon(self.remediation_button, "circle-help")
            self.remediation_button.setAccessibleName("Open Tesseract install guide")
            self.remediation_button.setEnabled(True)
            self.remediation_button.setDefault(result.status == "error")
            self.remediation_button.show()
            return

    def _update_remediation(self) -> None:
        self.selected_details.setPlainText(self._selected_text())
        result = self._selected_result()
        has_result = (
            not self._checks_running and not self._suspended and result is not None
        )
        story_selected = (
            has_result
            and result is not None
            and (result.name == "Story area" or result.remediation == "story-area")
        )
        self.story_reading.setVisible(story_selected)
        self.story_reading.setEnabled(bool(story_selected))
        self.next_step.setVisible(
            has_result
            and result is not None
            and (story_selected or result.status != "ok")
        )
        self.check_name.setText(result.name if result is not None else "")
        set_style_flag(
            self.remediation_button,
            "mainAction",
            result is not None and result.status == "error",
        )
        if not has_result:
            self.details_toggle.setChecked(False)
        self.details_toggle.setVisible(has_result)
        self.selected_details.setVisible(has_result and self.details_toggle.isChecked())
        self.copy_selected.setEnabled(not self._checks_running and result is not None)
        self.copy_all.setEnabled(not self._checks_running and bool(self._results))
        self.remediation_button.setEnabled(False)
        self.remediation_button.setDefault(False)
        self.refresh_button.setDefault(not self._checks_running)
        self.reading_button.setDefault(not self.reading_button.isHidden())
        self.remediation_button.hide()
        self.reason_scroll.hide()
        if self._checks_running or self._suspended:
            self.remediation_reason.setText(
                "Wait for the readiness checks to finish before opening a fix."
            )
            return
        if result is None:
            self.remediation_reason.setText(
                "Select a warning or error to see whether VNTTS can open its fix."
            )
            return
        if story_selected and not self.story_reading.isChecked():
            return
        if result.status == "ok":
            self.remediation_reason.setText(
                f"{result.name} is ready; no remediation is needed."
            )
            return
        self.reason_scroll.show()
        self.reason_scroll.verticalScrollBar().setValue(0)
        if result.remediation == "external-ocr":
            self._show_ocr_remediation(result)
            return
        if result.remediation in {"external-audio-runtime", "external-capture-runtime"}:
            self.details_toggle.setChecked(True)
            self.remediation_reason.setText(
                "Follow the installation instructions in Full check details, "
                "then run checks again. "
                "VNTTS starts its native worker automatically."
            )
            return
        if result.remediation == "external-audio":
            self.remediation_reason.setText(
                f"{self._display_message(result)}\n"
                "Connect an audio output device and select it in system sound "
                "settings, then run checks again."
            )
            return
        actions = {
            "retry-capture": ("Retry capture", "refresh-cw"),
            "story-area": ("Set story area", "scan"),
            "settings": ("Open Settings", "settings"),
            "permissions": ("Open Permissions", "key-round"),
            "calibration": ("Open Calibration", "scan"),
            "voices": ("Open Voices", "audio-lines"),
        }
        remediation = result.remediation
        action = actions.get(remediation) if remediation is not None else None
        if action is None:
            self.remediation_reason.setText(
                result.message
                if result.status == "warning" and remediation is None
                else (
                    f"{self._display_message(result)}\n"
                    "No automatic fix is available. Review the full details and run checks again."
                )
            )
            return
        label, icon = action
        self.remediation_button.setText(label)
        set_action_icon(self.remediation_button, icon)
        self.remediation_button.setAccessibleName(label)
        self.remediation_button.setEnabled(True)
        self.remediation_button.setDefault(result.status == "error")
        self.remediation_button.show()
        reason = self._display_message(result)
        if result.status == "warning" and remediation != "story-area":
            reason += (
                "\nResolve the errors before reading."
                if any(item.status == "error" for item in self._results)
                else "\nReading can continue."
            )
        self.remediation_reason.setText(reason)

    def _run_selected_remediation(self) -> None:
        result = self._selected_result()
        if (
            self._checks_running
            or self._suspended
            or result is None
            or result.status == "ok"
            or (
                result.remediation == "story-area"
                and not self.story_reading.isChecked()
            )
        ):
            return
        if result.remediation == "retry-capture":
            self.refresh()
            return
        if result.remediation == "external-ocr":
            if not QDesktopServices.openUrl(
                QUrl("https://tesseract-ocr.github.io/tessdoc/Installation.html")
            ):
                self.remediation_reason.setText(
                    "Could not open the installation guide. Visit "
                    "https://tesseract-ocr.github.io/tessdoc/Installation.html "
                    "in a browser, then run checks again."
                )
            return
        signals = {
            "story-area": self.story_area_requested,
            "settings": self.settings_requested,
            "permissions": self.permissions_requested,
            "calibration": self.calibration_requested,
            "voices": self.voices_requested,
        }
        remediation = result.remediation
        signal = signals.get(remediation) if remediation is not None else None
        if signal is not None:
            if remediation not in {"story-area", "calibration"}:
                self.close()
            signal.emit()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._cancel_probe()
        super().closeEvent(event)

    def done(self, result: int) -> None:
        self._cancel_probe()
        super().done(result)
