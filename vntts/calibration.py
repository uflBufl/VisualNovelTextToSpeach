from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Sequence
from math import ceil, floor
from pathlib import Path
from threading import Event

from PIL import Image
from PySide6.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QRect,
    QSignalBlocker,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QFont,
    QHideEvent,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QResizeEvent,
    QShowEvent,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextFormat,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from vntts.action_icons import set_action_icon
from vntts.async_ui import LatestTaskRunner
from vntts.calibration_help import SelectionHelp
from vntts.diagnostics_ui import DiagnosticsDialog
from vntts.model_download_ui import ModelSetup
from vntts.ocr import (
    CaptureRegionNeedsCalibration,
    DialogRegion,
    OCRResult,
    default_dialog_region,
    get_dialog_region,
    get_dialog_region_file,
    save_dialog_region,
)
from vntts.ocr_assets import RecognitionFilesUnavailable
from vntts.ocr_worker import recognize_dialog_image_result
from vntts.qt_images import pixmap_from_pil
from vntts.theme import set_style_flag
from vntts.ui_text import shortcut_tooltip
from vntts.window_capture import (
    DisplayCaptureTarget,
    WindowCaptureError,
    WindowCaptureTarget,
    WindowGeometry,
)

ReviewerFactory = Callable[[Image.Image], QDialog]
StoryAreaRecognizer = Callable[
    [Image.Image, DialogRegion, DialogRegion, Event], OCRResult
]
CALIBRATION_OCR_TIMEOUT_SECONDS = 10.0
_active_overlay: DialogRegionOverlay | None


class CaptureWindowVisibility(QObject):
    """Hide current Qt windows and restore only surviving, still-owned controls."""

    def __init__(
        self,
        parent: QObject,
        *,
        may_restore: Callable[[QWidget], bool],
    ) -> None:
        super().__init__(parent)
        self.may_restore = may_restore
        windows = []
        for window in QApplication.topLevelWidgets():
            visible = window.isVisible()
            if isinstance(window, DiagnosticsDialog):
                visible = visible or window.concealed_for_capture
                window.cancel_refresh()
            if visible:
                windows.append(window)
        self.windows = tuple(windows)
        self.closed: set[QObject] = set()
        self.finished = Event()
        for window in self.windows:
            window.installEventFilter(self)
            window.hide()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Close:
            self.closed.add(watched)
        return False

    def restore(self) -> None:
        if self.finished.is_set():
            return
        self.finished.set()
        for window in self.windows:
            if not isValid(window):
                continue
            window.removeEventFilter(self)
            if window in self.closed or not self.may_restore(window):
                continue
            previous = window.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            window.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            try:
                window.show()
            finally:
                if isValid(window):
                    window.setAttribute(
                        Qt.WidgetAttribute.WA_ShowWithoutActivating, previous
                    )
        self.deleteLater()


def capture_calibration_preview(
    capture_target: object | None = None,
    *,
    cancel: Event | None = None,
) -> tuple[WindowGeometry | None, Image.Image]:
    if capture_target is not None and not isinstance(
        capture_target, DisplayCaptureTarget
    ):
        raise WindowCaptureError(
            "This capture source does not support native calibration. "
            "Select a game window and retry calibration."
        )
    target = capture_target or DisplayCaptureTarget()
    try:
        before = None
        if isinstance(target, WindowCaptureTarget):
            target.prepare_calibration(cancel=cancel)
            before = target.calibration_geometry()
        frame = target.capture_native(cancel=cancel)
        if (
            isinstance(target, WindowCaptureTarget)
            and before is not None
            and (
                target.calibration_geometry() != before
                or frame.desktop_bounds
                != (before.left, before.top, before.width, before.height)
            )
        ):
            raise WindowCaptureError(
                "The selected game window moved or resized during capture; retry calibration"
            )
        x, y, width, height = frame.content_rect
        background = frame.to_image().crop((x, y, x + width, y + height))
        geometry = None
        if isinstance(target, WindowCaptureTarget):
            left, top, full_width, full_height = frame.desktop_bounds
            geometry = WindowGeometry(
                left + round(x * full_width / frame.width),
                top + round(y * full_height / frame.height),
                round(width * full_width / frame.width),
                round(height * full_height / frame.height),
            )
        return geometry, background
    finally:
        target.close()


class _ReviewText(QTextEdit):
    def resizeEvent(self, event: QResizeEvent) -> None:
        # The image and progress bar can resize the viewport after OCR completes.
        # Keep the last line in sight if the reader scrolled all the way down.
        scroll = self.verticalScrollBar()
        at_end = scroll.maximum() > 0 and scroll.value() == scroll.maximum()
        super().resizeEvent(event)
        if at_end:
            scroll.setValue(scroll.maximum())


class CalibrationReviewDialog(QDialog):
    DrawAgain = 2

    def __init__(
        self,
        image: Image.Image,
        parent: QWidget | None = None,
        *,
        recognizer: Callable[[Image.Image], OCRResult] = recognize_dialog_image_result,
        thread_pool: QThreadPool | None = None,
        story_area: bool = False,
        story_preview: Callable[[Event], OCRResult] | None = None,
        model_setup: ModelSetup | None = None,
    ) -> None:
        super().__init__(parent)
        self._ocr_cancelled = Event()
        self.story_area = story_area
        self.model_setup = model_setup
        self.runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.runner.finished.connect(self._recognition_finished)
        self.setWindowTitle("Confirm dialogue capture")
        self.resize(760, 460)
        self.preview_pixmap = pixmap_from_pil(image)
        self._scaled_previews: dict[QLabel, tuple[int, int, float]] = {}
        self.capture_preview: QDialog | None = None
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.preview.setAccessibleName("Selected dialogue region preview")
        self.preview.setAccessibleDescription(
            "Frozen screenshot crop used for calibration review"
        )
        self.result_text = _ReviewText(readOnly=True, tabChangesFocus=True)
        self.result_text.setProperty("transcript", True)
        # Allow short results to fit the space left by the image above them.
        self.result_text.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored
        )
        self.result_text.setMinimumHeight(120)
        self.result_text.setAccessibleName("Calibration OCR result")
        self.result_text.setAccessibleDescription(
            "Recognized speaker, confidence and dialogue from the selected area"
        )
        self.result_text.setPlainText("Recognizing the selected dialogue region...")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setAccessibleName("Calibration OCR progress")
        self.progress.setAccessibleDescription(
            "Progress while recognizing the frozen calibration preview"
        )
        note = QLabel("Check that the full name and dialogue match the image.")
        note.setWordWrap(True)
        self.guidance_note = note
        buttons = self._create_buttons()
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(12)
        header = QHBoxLayout()
        header.addWidget(note, 1, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.enlarge_button)
        body_layout.addLayout(header)
        body_layout.addWidget(self.preview)
        body_layout.addWidget(self.result_text, 1)
        self._create_story_text_preview(body_layout)
        for widget in (self.preview, self.story_text_preview, note):
            widget.installEventFilter(self)
        body_layout.addWidget(self.progress)
        self.body_scroll = QScrollArea()
        self.body_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.body_scroll.setWidgetResizable(True)
        self.body_scroll.setWidget(body)
        self.body_scroll.viewport().setAutoFillBackground(False)
        body.setAutoFillBackground(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(16)
        layout.addWidget(self.body_scroll, 1)
        layout.addWidget(buttons)
        self.setTabOrder(self.enlarge_button, self.result_text)
        self.setTabOrder(self.result_text, self.save_button)
        self.setTabOrder(self.save_button, self.retry_button)
        self.setTabOrder(self.retry_button, self.cancel_button)
        if story_area:
            self._configure_story_preview(note, story_preview)
        else:
            self._start_recognition(image.copy(), recognizer)

    def _create_story_text_preview(self, body_layout: QVBoxLayout) -> None:
        self.story_preview_pixmap: QPixmap | None = None
        self.story_text_preview = QLabel()
        self.story_text_preview.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.story_text_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.story_text_preview.setAccessibleName("Detected story text crop")
        self.story_text_preview.setToolTip(
            "The detected story text region from the captured image. "
            "The model handles line preprocessing internally."
        )
        self.story_text_preview.hide()
        self.check_story_button = QPushButton("Check text in this image (optional)")
        self.check_story_button.clicked.connect(self._check_story_text)
        self.check_story_button.hide()
        self.story_input_label = QLabel("Detected story text crop")
        self.story_input_label.setWordWrap(True)
        self.story_input_label.hide()
        body_layout.addWidget(self.story_input_label)
        body_layout.addWidget(self.story_text_preview)
        body_layout.addWidget(
            self.check_story_button, alignment=Qt.AlignmentFlag.AlignRight
        )

    def _configure_story_preview(
        self, note: QLabel, story_preview: Callable[[Event], OCRResult] | None
    ) -> None:
        self._story_preview = story_preview
        self.setWindowTitle("Confirm story area")
        self.resize(760, 560)
        self.preview.setAccessibleName("Allowed story area preview")
        note.setText(
            "Check that the image includes the dialogue box and the places where story text appears. "
            "You can confirm the area before a caption appears."
        )
        self.result_text.setAccessibleName("Story area recognition result")
        self.result_text.clear()
        self.result_text.hide()
        self._set_save_action("Confirm story area", "Save the allowed story text area")
        self.progress.hide()
        self.save_button.setEnabled(True)
        self.check_story_button.setVisible(story_preview is not None)

    def _check_story_text(self) -> None:
        if (
            self._story_preview is None
            or self.runner.active
            or self._ocr_cancelled.is_set()
        ):
            return
        self.check_story_button.setEnabled(False)
        self.story_preview_pixmap = None
        self.story_text_preview.hide()
        self.story_input_label.hide()
        self.progress.show()
        self.result_text.show()
        self.result_text.setPlainText("Checking text in this frozen image...")
        self.runner.start(self._story_preview, self._ocr_cancelled)

    def show_enlarged_capture(self) -> None:
        if self.capture_preview is None:
            dialog = QDialog(self)
            dialog.setWindowTitle(
                "Allowed story area - full size"
                if self.story_area
                else "Captured dialogue - full size"
            )
            dialog.resize(900, 540)
            image = QLabel()
            image.setPixmap(self.preview_pixmap)
            image.setAccessibleName(
                "Full-size allowed story area image"
                if self.story_area
                else "Full-size captured dialogue image"
            )
            scroll = QScrollArea()
            scroll.setAccessibleName("Full-size capture scroll area")
            scroll.setWidget(image)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            set_action_icon(buttons.button(QDialogButtonBox.StandardButton.Close), "x")
            buttons.rejected.connect(dialog.reject)
            layout = QVBoxLayout(dialog)
            layout.setContentsMargins(16, 16, 16, 16)
            layout.addWidget(scroll)
            layout.addWidget(buttons)
            self.capture_preview = dialog
        self.capture_preview.open()

    def _create_buttons(self) -> QDialogButtonBox:
        self.enlarge_button = QPushButton("Enlarge capture")
        set_action_icon(self.enlarge_button, "expand")
        self.enlarge_button.setAutoDefault(False)
        self.enlarge_button.setAccessibleDescription(
            "View the captured image at full size with scrolling"
        )
        self.enlarge_button.clicked.connect(self.show_enlarged_capture)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Retry
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.save_button = buttons.button(QDialogButtonBox.StandardButton.Save)
        set_action_icon(self.save_button, "save")
        self.retry_button = buttons.button(QDialogButtonBox.StandardButton.Retry)
        set_action_icon(self.retry_button, "pencil")
        self.cancel_button = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        set_action_icon(self.cancel_button, "x")
        self._set_save_action(
            "Save region", "Save the current normalized dialogue region"
        )
        self.save_button.setEnabled(False)
        self.retry_button.setText("Draw again")
        self.retry_button.setAccessibleName("Draw calibration region again")
        self.retry_button.setAccessibleDescription(
            "Return to the frozen screen and replace the current selection"
        )
        self.retry_button.setShortcut(QKeySequence("Ctrl+R"))
        self.retry_button.setToolTip(
            shortcut_tooltip(
                self.retry_button.accessibleName(),
                self.retry_button.shortcut(),
            )
        )
        self.cancel_button.setAccessibleName("Cancel calibration")
        self.cancel_button.setAccessibleDescription(
            "Close calibration without saving the selected region"
        )
        self.save_button.clicked.connect(self.accept)
        self.retry_button.clicked.connect(lambda: self.done(self.DrawAgain))
        buttons.rejected.connect(self.reject)
        return buttons

    def _set_save_action(
        self, caption: str, description: str, *, retry: bool = False
    ) -> None:
        self.save_button.setText(caption)
        self.save_button.setAccessibleName(caption)
        self.save_button.setAccessibleDescription(description)
        # Changing a Qt button caption also resets its shortcut.
        self.save_button.setShortcut(QKeySequence("Ctrl+Return"))
        self.save_button.setToolTip(
            shortcut_tooltip(description, self.save_button.shortcut())
        )
        for button, primary in (
            (self.save_button, not retry),
            (self.retry_button, retry),
        ):
            set_style_flag(button, "mainAction", primary)
            button.setDefault(primary)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched in (self.preview, self.story_text_preview):
            if event.type() in (
                QEvent.Type.Resize,
                QEvent.Type.Show,
                QEvent.Type.DevicePixelRatioChange,
            ):
                QTimer.singleShot(0, self, self._scale_preview)
        elif watched is self.guidance_note and event.type() in (
            QEvent.Type.Resize,
            QEvent.Type.FontChange,
        ):
            QTimer.singleShot(0, self, self._resize_guidance_note)
        return super().eventFilter(watched, event)

    def _resize_guidance_note(self) -> None:
        # The previous minimum would clamp heightForWidth after widening.
        self.guidance_note.setMinimumHeight(0)
        self.guidance_note.setMinimumHeight(
            self.guidance_note.heightForWidth(self.guidance_note.width())
        )

    def _scale_preview(self) -> None:
        for preview, source in (
            (self.preview, self.preview_pixmap),
            (self.story_text_preview, self.story_preview_pixmap),
        ):
            if source is None or source.isNull():
                continue
            width = max(1, preview.contentsRect().width())
            ratio = preview.devicePixelRatioF()
            key = (source.cacheKey(), width, ratio)
            if self._scaled_previews.get(preview) == key:
                continue
            self._scaled_previews[preview] = key
            scaled = source.scaledToWidth(
                round(width * ratio),
                Qt.TransformationMode.SmoothTransformation,
            )
            scaled.setDevicePixelRatio(ratio)
            # Width determines image height; the scroll area absorbs tall captures.
            preview.setFixedHeight(max(1, ceil(scaled.height() / ratio)))
            preview.setPixmap(scaled)

    @staticmethod
    def _recognition_error(error: Exception) -> str:
        if isinstance(error, RecognitionFilesUnavailable):
            logging.getLogger(__name__).warning(
                "Calibration recognition files unavailable", exc_info=error
            )
            return error.recovery
        return str(error)

    def _start_recognition(
        self, image: Image.Image, recognizer: Callable[[Image.Image], OCRResult]
    ) -> None:
        if recognizer is recognize_dialog_image_result:
            self.runner.start(
                recognizer,
                image,
                timeout=CALIBRATION_OCR_TIMEOUT_SECONDS,
                cancelled=self._ocr_cancelled.is_set,
            )
        else:
            self.runner.start(recognizer, image)

    def _recognition_finished(self, result: object, error: Exception | None) -> None:
        self.progress.hide()
        if self.story_area:
            self._story_recognition_finished(result, error)
            return
        if error is not None or not isinstance(result, OCRResult):
            reason = (
                self._recognition_error(error)
                if error is not None
                else "The recognizer returned an invalid result."
            )
            self._show_result(
                "OCR preview failed",
                reason,
                "You can still save the area without recognized text.",
            )
            retry = not isinstance(error, RecognitionFilesUnavailable)
        elif not result.text.strip():
            hint = (
                RecognitionFilesUnavailable.recovery
                if result.sparse_model_needed
                else 'Choose "Draw again" and include the full line of dialogue.'
            )
            self._show_result("No dialogue recognized", hint, result.speaker_note)
            retry = not result.sparse_model_needed
        else:
            confidence = result.dialogue_confidence
            if confidence is None:
                confidence = result.confidence
            detail = f"Dialogue confidence {confidence:.1f}%"
            if result.speaker_confidence is not None:
                detail = (
                    f"Speaker confidence {result.speaker_confidence:.1f}%  ·  {detail}"
                )
            self._show_result(
                result.speaker_note or result.character or "No name recognized",
                result.text.strip(),
                detail,
            )
            self.save_button.setEnabled(True)
            return
        self._set_save_action(
            "Save without OCR",
            "Save the selected area without recognized text",
            retry=retry,
        )
        self.save_button.setEnabled(True)

    def _show_result(self, heading: str, line: str, detail: str) -> None:
        # Insert OCR output literally, keeping the whole result selectable as one text.
        self.result_text.clear()
        cursor = self.result_text.textCursor()
        title = QTextCharFormat()
        title.setFontWeight(QFont.Weight.DemiBold)
        cursor.insertText(heading, title)
        paragraph = QTextBlockFormat()
        paragraph.setTopMargin(8)
        dialogue = QTextCharFormat()
        dialogue.setProperty(QTextFormat.Property.FontSizeAdjustment, 1)
        cursor.insertBlock(paragraph)
        cursor.insertText(line, dialogue)
        if detail:
            cursor.insertBlock(paragraph)
            cursor.insertText(detail, QTextCharFormat())
        self.result_text.moveCursor(QTextCursor.MoveOperation.Start)

    def _story_recognition_finished(
        self, result: object, error: Exception | None
    ) -> None:
        self.check_story_button.setEnabled(True)
        self.result_text.show()
        if error is not None:
            message = f"Story text preview failed: {self._recognition_error(error)}"
        elif not isinstance(result, OCRResult):
            message = "Story text preview returned an invalid result."
        elif result.profile == "dialogue-active":
            message = (
                "Text is visible in the dialogue area. Reading gives it priority "
                "over other on-screen text. Story captions are used when the "
                "dialogue area is empty."
            )
        elif result.profile == "layout-pending":
            message = (
                "No single readable story phrase was selected. Multiple text blocks or "
                "low recognition confidence require waiting during Reading."
            )
        elif not result.text.strip():
            message = (
                "No central story text is visible in this image. This is normal: "
                "you can confirm the area now. Text appearing here later will be found "
                "automatically during Reading."
            )
        else:
            message = f"Story text:\n{result.text}\n\nRecognition confidence: {result.confidence:.1f}%"
            if result.processed_image is not None:
                self.story_preview_pixmap = pixmap_from_pil(result.processed_image)
                self.story_text_preview.show()
                self.story_input_label.show()
                self._scale_preview()
        self.result_text.setPlainText(message)
        self.save_button.setEnabled(True)

    def _cancel_recognition(self) -> None:
        self._ocr_cancelled.set()
        self.runner.cancel()

    def done(self, result: int) -> None:
        if self.capture_preview is not None:
            self.capture_preview.reject()
        self._cancel_recognition()
        if self.model_setup is not None:
            self.model_setup.cancel_request(self)
        super().done(result)


class DialogRegionOverlay(QWidget):
    selected = Signal(object)
    closed = Signal()
    save_failed = Signal(str)

    def __init__(
        self,
        output: str | Path | None = None,
        *,
        platform: str | None = None,
        background: Image.Image | None = None,
        reviewer: ReviewerFactory | None = None,
        save_region: Callable[[DialogRegion], None] | None = None,
        capture_region: DialogRegion | None = None,
        story_dialogue_region: DialogRegion | None = None,
        story_recognizer: StoryAreaRecognizer | None = None,
        model_setup: ModelSetup | None = None,
    ) -> None:
        super().__init__()
        platform = sys.platform if platform is None else platform
        self.origin: QPoint | None = None
        self.current: QPoint | None = None
        self.output = output or get_dialog_region_file()
        self.background = background
        self.background_pixmap = (
            pixmap_from_pil(background) if background is not None else None
        )
        self.story_dialogue_region = story_dialogue_region
        self.story_recognizer = story_recognizer
        self.model_setup = model_setup
        self.reviewer = reviewer or (
            (lambda image: CalibrationReviewDialog(image, story_area=True))
            if story_dialogue_region is not None
            else CalibrationReviewDialog
        )
        self._review: QDialog | None = None
        self._closed = False
        self.saved_region: DialogRegion | None = None
        self.save_region = save_region or self.persist
        try:
            self.capture_region = (
                DialogRegion(0, 0, 1, 1)
                if story_dialogue_region is not None
                and (capture_region is None or capture_region == story_dialogue_region)
                else capture_region or get_dialog_region()
            )
        except CaptureRegionNeedsCalibration:
            self.capture_region = default_dialog_region
        self.save_error: str | None = None
        self.setWindowTitle("Select the visual-novel dialog region")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        if platform == "darwin":
            self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Dialogue region calibration overlay")
        self.help_panel = SelectionHelp(
            self, story=story_dialogue_region is not None, macos=platform == "darwin"
        )
        self._create_bounds_editor()
        self._sync_bounds_editor()
        if story_dialogue_region is not None:
            self.setWindowTitle("Select the allowed story area")
            self.setAccessibleName("Story area calibration overlay")
            self.bounds_editor.setWindowTitle("Story area coordinates")
            self.bounds_editor.setAccessibleName("Exact story area bounds")
            for name, control in self.bounds_inputs.items():
                control.setAccessibleName(f"Story area {name.lower()} in pixels")

    def _create_bounds_editor(self) -> None:
        self.bounds_editor = QWidget(
            self, Qt.WindowType.Tool | Qt.WindowType.WindowStaysOnTopHint
        )
        self.bounds_editor.setWindowTitle("Dialogue region coordinates")
        self.bounds_editor.setAccessibleName("Exact dialogue region bounds")
        self.bounds_editor.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.bounds_editor.setAttribute(
            Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow,
            self.testAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow),
        )
        layout = QFormLayout(self.bounds_editor)
        self._bounds_rectangle: QRect | None = None
        self.bounds_inputs: dict[str, QSpinBox] = {}
        for name in ("Left", "Top", "Width", "Height"):
            control = QSpinBox()
            control.setStyleSheet("QSpinBox { min-height: 1.2em; }")
            control.setAccessibleName(f"Dialogue region {name.lower()} in pixels")
            control.setObjectName(f"calibration_bounds_{name.lower()}")
            control.valueChanged.connect(self._bounds_changed)
            self.bounds_inputs[name] = control
            layout.addRow(f"{name} (pixels)", control)
        self.bounds_error = QLabel()
        self.bounds_error.setTextFormat(Qt.TextFormat.PlainText)
        self.bounds_error.setWordWrap(True)
        self.bounds_error.setFixedWidth(300)
        self.bounds_error.setAccessibleName("Calibration error")
        self.bounds_error.hide()
        layout.addRow(self.bounds_error)
        review = QPushButton("Review region")
        set_action_icon(review, "scan")
        review.clicked.connect(self._review_bounds)
        review.setShortcut(QKeySequence("Ctrl+Return"))
        review.setToolTip(shortcut_tooltip(review.text(), review.shortcut()))
        layout.addRow(review)
        reset = QPushButton("Reset region")
        set_action_icon(reset, "refresh-cw")
        reset.clicked.connect(self._reset_selection)
        layout.addRow(reset)
        cancel = QPushButton("Cancel calibration")
        set_action_icon(cancel, "x")
        cancel.clicked.connect(self.close)
        cancel.setShortcut(QKeySequence("Esc"))
        cancel.setToolTip(shortcut_tooltip(cancel.text(), cancel.shortcut()))
        layout.addRow(cancel)

    def _sync_bounds_editor(self) -> None:
        if self.origin is None or self.current is None:
            capture = self.capture_region
            rectangle = QRect(
                round(capture.left * self.width()),
                round(capture.top * self.height()),
                max(20, round(capture.width * self.width())),
                max(20, round(capture.height * self.height())),
            ).intersected(self.rect())
        else:
            rectangle = (
                QRect(self.origin, self.current).normalized().intersected(self.rect())
            )
        if self._bounds_rectangle is not None and rectangle != self._bounds_rectangle:
            self.save_error = None
        self._bounds_rectangle = rectangle
        self._position_help()
        self.bounds_error.setText(self.save_error or "")
        self.bounds_error.setVisible(bool(self.save_error))
        values = (
            rectangle.left(),
            rectangle.top(),
            rectangle.width(),
            rectangle.height(),
        )
        ranges = (
            (0, max(0, self.width() - 20)),
            (0, max(0, self.height() - 20)),
            (20, max(20, self.width() - rectangle.left())),
            (20, max(20, self.height() - rectangle.top())),
        )
        for control, value, limits in zip(
            self.bounds_inputs.values(), values, ranges, strict=True
        ):
            with QSignalBlocker(control):
                control.setRange(*limits)
                control.setValue(value)

    def _bounds_changed(self) -> None:
        left, top, width, height = (
            control.value() for control in self.bounds_inputs.values()
        )
        rectangle = QRect(
            left, top, min(width, self.width() - left), min(height, self.height() - top)
        )
        self.origin, self.current = rectangle.topLeft(), rectangle.bottomRight()
        self._sync_bounds_editor()
        self.update()

    def _position_help(self) -> None:
        selection = (
            QRect(self.origin, self.current).normalized()
            if self.origin is not None and self.current is not None
            else QRect()
        )
        self.help_panel.position_over(self.rect(), selection, self.save_error)

    def _reset_selection(self) -> None:
        self.origin = None
        self.current = None
        self.save_error = None
        self._sync_bounds_editor()
        self.update()

    def _review_bounds(self) -> None:
        self._bounds_changed()
        assert self.origin is not None and self.current is not None
        self._review_rectangle(QRect(self.origin, self.current))

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._sync_bounds_editor()
        self.bounds_editor.show()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._sync_bounds_editor()

    def hideEvent(self, event: QHideEvent) -> None:
        self.bounds_editor.hide()
        super().hideEvent(event)

    def persist(self, region: DialogRegion) -> None:
        save_dialog_region(region, self.output)
        print(f"Saved dialog region to {self.output}")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.origin = event.position().toPoint()
            self.current = self.origin
            self._sync_bounds_editor()
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.origin is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.current = event.position().toPoint()
            self._sync_bounds_editor()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self.origin is None:
            return
        self.current = event.position().toPoint()
        rectangle = QRect(self.origin, self.current).normalized()
        if rectangle.width() < 20 or rectangle.height() < 20:
            self._reset_selection()
            return
        self._sync_bounds_editor()
        self._review_rectangle(rectangle)

    def _region_from_rectangle(self, rectangle: QRect) -> DialogRegion:
        rectangle = rectangle.normalized().intersected(self.rect())
        if rectangle.width() < 20 or rectangle.height() < 20:
            raise ValueError("Calibration region must be at least 20 by 20 pixels")
        return DialogRegion(
            rectangle.left() / self.width(),
            rectangle.top() / self.height(),
            rectangle.width() / self.width(),
            rectangle.height() / self.height(),
        )

    def _review_rectangle(self, rectangle: QRect) -> None:
        if self._closed or self._review is not None:
            return
        try:
            region = self._region_from_rectangle(rectangle)
            if self.story_dialogue_region is not None and not region.contains(
                self.story_dialogue_region
            ):
                raise ValueError(
                    "The story area must include the entire dialogue region"
                )
            if self.background is None:
                self._save_selection(region)
                return
            crop = region.crop(self.background)
            self.hide()
            review = self._create_review(crop, region)
            review.setParent(self, review.windowFlags())
            self._review = review
            review.finished.connect(
                lambda result, source=review, selected=region: self._complete_review(
                    source, selected, result
                )
            )
            review.open()
        except Exception as error:
            failed_review = self._review
            self._review = None
            if failed_review is not None:
                failed_review.reject()
            area = (
                "story area"
                if self.story_dialogue_region is not None
                else "dialogue area"
            )
            self._selection_failed(f"Unable to review the {area}: {error}")

    def _create_review(self, crop: Image.Image, region: DialogRegion) -> QDialog:
        recognize = self.story_recognizer
        dialogue = self.story_dialogue_region
        if recognize is None or dialogue is None or self.background is None:
            return self.reviewer(crop)
        frozen = self.background.copy()
        return CalibrationReviewDialog(
            crop,
            story_area=True,
            model_setup=self.model_setup,
            story_preview=lambda cancelled: recognize(
                frozen, region, dialogue, cancelled
            ),
        )

    def _complete_review(
        self, source: QDialog, region: DialogRegion, result: int
    ) -> None:
        if self._review is not source:
            return
        self._review = None
        if self._closed:
            return
        if result == QDialog.DialogCode.Accepted:
            self._save_selection(region)
            return
        if result == QDialog.DialogCode.Rejected:
            self.close()
            return
        self.show()
        self.raise_()
        self.activateWindow()
        self._reset_selection()

    def _save_selection(self, region: DialogRegion) -> None:
        if self._closed:
            return
        try:
            self.save_region(region)
        except (OSError, ValueError) as error:
            area = (
                "story area"
                if self.story_dialogue_region is not None
                else "dialogue area"
            )
            self._selection_failed(f"Unable to save the {area}: {error}")
            return
        if self._closed:
            return
        self.save_error = None
        self._sync_bounds_editor()
        self.saved_region = region
        self.selected.emit(region)
        self.close()

    def _selection_failed(self, message: str) -> None:
        if self._closed:
            return
        self._sync_bounds_editor()
        self.save_error = message
        self.bounds_error.setText(self.save_error)
        self.bounds_error.show()
        self._position_help()
        self.bounds_editor.adjustSize()
        self.save_failed.emit(message)
        self.show()
        self.raise_()
        self.activateWindow()
        self.update()

    def _set_suggested_keyboard_region(self) -> None:
        capture = self.capture_region
        if self.story_dialogue_region is not None:
            left, top = (
                floor(capture.left * self.width()),
                floor(capture.top * self.height()),
            )
            rectangle = QRect(
                left,
                top,
                max(20, ceil((capture.left + capture.width) * self.width()) - left),
                max(20, ceil((capture.top + capture.height) * self.height()) - top),
            ).intersected(self.rect())
        else:
            rectangle = QRect(
                round(capture.left * self.width()),
                round(capture.top * self.height()),
                max(20, round(capture.width * self.width())),
                max(20, round(capture.height * self.height())),
            ).intersected(self.rect())
        self.origin = rectangle.topLeft()
        self.current = rectangle.bottomRight()
        self._sync_bounds_editor()
        self.update()

    def _adjust_keyboard_region(
        self, key: Qt.Key, modifiers: Qt.KeyboardModifier
    ) -> None:
        if self.origin is None or self.current is None:
            self._set_suggested_keyboard_region()
        if self.origin is None or self.current is None:
            return
        rectangle = QRect(self.origin, self.current).normalized()
        step = 5
        if modifiers & Qt.KeyboardModifier.AltModifier:
            step = 1
        elif modifiers & Qt.KeyboardModifier.ControlModifier:
            step = 10
        horizontal = {
            Qt.Key.Key_Left: -step,
            Qt.Key.Key_Right: step,
        }.get(key, 0)
        vertical = {
            Qt.Key.Key_Up: -step,
            Qt.Key.Key_Down: step,
        }.get(key, 0)
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            if horizontal:
                rectangle.setRight(
                    max(
                        rectangle.left() + 19,
                        min(self.width() - 1, rectangle.right() + horizontal),
                    )
                )
            if vertical:
                rectangle.setBottom(
                    max(
                        rectangle.top() + 19,
                        min(self.height() - 1, rectangle.bottom() + vertical),
                    )
                )
        else:
            rectangle.translate(horizontal, vertical)
            if rectangle.left() < 0:
                rectangle.moveLeft(0)
            if rectangle.top() < 0:
                rectangle.moveTop(0)
            if rectangle.right() >= self.width():
                rectangle.moveRight(self.width() - 1)
            if rectangle.bottom() >= self.height():
                rectangle.moveBottom(self.height() - 1)
        self.origin = rectangle.topLeft()
        self.current = rectangle.bottomRight()
        self._sync_bounds_editor()
        self.update()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_F2:
            self._sync_bounds_editor()
            self.bounds_editor.show()
            self.bounds_editor.raise_()
            self.bounds_editor.activateWindow()
            self.bounds_inputs["Left"].setFocus()
            return
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            if self.origin is None or self.current is None:
                self._set_suggested_keyboard_region()
            else:
                self._review_rectangle(QRect(self.origin, self.current).normalized())
            return
        if event.key() in (
            Qt.Key.Key_Left,
            Qt.Key.Key_Right,
            Qt.Key.Key_Up,
            Qt.Key.Key_Down,
        ):
            self._adjust_keyboard_region(Qt.Key(event.key()), event.modifiers())
            return
        if event.key() == Qt.Key.Key_R:
            self._reset_selection()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._closed:
            self._closed = True
            if isinstance(self._review, QDialog):
                self._review.reject()
            self.closed.emit()
        super().closeEvent(event)

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        if self.background_pixmap is not None:
            painter.drawPixmap(self.rect(), self.background_pixmap)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 110))
        if self.origin is not None and self.current is not None:
            rectangle = QRect(self.origin, self.current).normalized()
            if self.background_pixmap is not None:
                painter.save()
                painter.setClipRect(rectangle)
                painter.drawPixmap(self.rect(), self.background_pixmap)
                painter.restore()
            else:
                painter.setCompositionMode(
                    QPainter.CompositionMode.CompositionMode_Clear
                )
                painter.fillRect(rectangle, Qt.GlobalColor.transparent)
                painter.setCompositionMode(
                    QPainter.CompositionMode.CompositionMode_SourceOver
                )
            painter.setPen(QPen(QColor(0, 220, 255), 3))
            painter.drawRect(rectangle)

        dialogue = self.story_dialogue_region
        if dialogue is not None:
            rectangle = QRect(
                round(dialogue.left * self.width()),
                round(dialogue.top * self.height()),
                round(dialogue.width * self.width()),
                round(dialogue.height * self.height()),
            )
            painter.setPen(QPen(QColor(255, 215, 0), 2, Qt.PenStyle.DashLine))
            painter.drawRect(rectangle)
            painter.drawText(
                rectangle.adjusted(6, 6, -6, -6),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
                "Dialogue area (keep inside)",
            )


def fit_calibration_preview(
    desired: QRect, available: QRect, image_size: tuple[int, int]
) -> QRect:
    """Keep the complete frozen image selectable, including offscreen game windows."""
    image_width, image_height = image_size
    width = min(desired.width(), available.width())
    height = round(width * image_height / image_width)
    if height > available.height():
        height = available.height()
        width = round(height * image_width / image_height)
    left = min(max(desired.left(), available.left()), available.right() - width + 1)
    top = min(max(desired.top(), available.top()), available.bottom() - height + 1)
    return QRect(left, top, width, height)


def show_calibration_overlay(
    geometry: WindowGeometry | None = None,
    *,
    background: Image.Image | None = None,
    save_region: Callable[[DialogRegion], None] | None = None,
    capture_region: DialogRegion | None = None,
    story_dialogue_region: DialogRegion | None = None,
    story_recognizer: StoryAreaRecognizer | None = None,
    model_setup: ModelSetup | None = None,
) -> DialogRegionOverlay:
    if background is None:
        if geometry is not None:
            raise WindowCaptureError(
                "Window calibration requires a captured native preview"
            )
        geometry, background = capture_calibration_preview()
    overlay = DialogRegionOverlay(
        background=background,
        save_region=save_region,
        capture_region=capture_region,
        story_dialogue_region=story_dialogue_region,
        story_recognizer=story_recognizer,
        model_setup=model_setup,
    )
    if geometry is None:
        overlay.showFullScreen()
    else:
        screens = QApplication.screens()
        desired = QRect(geometry.left, geometry.top, geometry.width, geometry.height)
        screen = next(
            (item for item in screens if item.geometry().contains(desired.center())),
            QApplication.primaryScreen(),
        )
        if screen is not None:
            desired = fit_calibration_preview(
                desired, screen.availableGeometry(), background.size
            )
        overlay.setGeometry(desired)
        overlay.show()
        # Lock the mapped content size. Locking before show shifts the Cocoa frame.
        overlay.setFixedSize(desired.size())
        overlay.raise_()
    overlay.activateWindow()
    overlay.setFocus(Qt.FocusReason.OtherFocusReason)
    return overlay


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if any(value in {"-h", "--help"} for value in arguments):
        print("usage: vntts-calibrate")
        return 0
    if arguments:
        print("usage: vntts-calibrate", file=sys.stderr)
        return 2
    application = QApplication.instance()
    if not isinstance(application, QApplication):
        application = QApplication(sys.argv)
    global _active_overlay
    _active_overlay = show_calibration_overlay()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
