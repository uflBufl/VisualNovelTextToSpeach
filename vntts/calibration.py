from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Sequence
from threading import Event

from PIL import Image
from PySide6.QtCore import (
    QEvent,
    QObject,
    QRect,
    QSignalBlocker,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QFont,
    QKeySequence,
    QPixmap,
    QResizeEvent,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextFormat,
)
from PySide6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedLayout,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from vntts.action_icons import set_action_icon
from vntts.async_ui import LatestTaskRunner
from vntts.capture.targets import DisplayCaptureTarget, WindowCaptureTarget
from vntts.capture.window import WindowCaptureError, WindowGeometry
from vntts.diagnostics_ui import DiagnosticsDialog
from vntts.games import DEFAULT_READING_LAYOUT, ReadingLayout
from vntts.ocr.assets import RecognitionFilesUnavailable
from vntts.ocr.regions import (
    CaptureRegionNeedsCalibration,
    DialogRegion,
    default_dialog_region,
    get_dialog_region,
    get_dialog_region_file,
    save_dialog_region,
)
from vntts.ocr.result import OCRResult, default_minimum_ocr_confidence
from vntts.ocr.worker import recognize_dialog_image_result
from vntts.qt_images import pixmap_from_pil
from vntts.reading.areas import ReadingAreas
from vntts.reading.ui.area_canvas import ReadingAreaCanvas
from vntts.theme import set_style_flag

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
            "This source cannot capture a frame for editing reading areas. "
            "Select a game window and try again."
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
                "The selected game window moved or resized during capture. Try again."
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


class _ScenePreview(QLabel):
    def __init__(self) -> None:
        super().__init__()
        self.source = QPixmap()
        self.setFixedHeight(78)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setAccessibleName("Detected scene text")
        self.hide()

    def event(self, event: QEvent) -> bool:
        if (
            event.type()
            in (
                QEvent.Type.Resize,
                QEvent.Type.Show,
                QEvent.Type.DevicePixelRatioChange,
            )
            and not self.source.isNull()
        ):
            ratio = self.devicePixelRatioF()
            pixmap = self.source.scaled(
                self.contentsRect().size() * ratio,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            pixmap.setDevicePixelRatio(ratio)
            self.setPixmap(pixmap)
        return super().event(event)


class DialogRegionOverlay(QDialog):
    """Edit a pair of nested areas without leaving the captured frame."""

    selected = Signal(object)
    closed = Signal()
    save_failed = Signal(str)

    def __init__(
        self,
        *,
        background: Image.Image,
        capture_region: DialogRegion | None = None,
        story_region: DialogRegion | None = None,
        discover_text_layouts: bool = True,
        game_layout: ReadingLayout = DEFAULT_READING_LAYOUT,
        read_screen_pages: bool = False,
        save_areas: Callable[[ReadingAreas], None] | None = None,
        recognizer: Callable[[Image.Image], OCRResult] = recognize_dialog_image_result,
        story_recognizer: StoryAreaRecognizer | None = None,
        platform: str | None = None,
        draft: bool = False,
        language: str = "eng",
        minimum_confidence: float = default_minimum_ocr_confidence,
        thread_pool: QThreadPool | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("Reading areas")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
        if (platform or sys.platform) == "darwin":
            self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)
        self.resize(820, 650)
        self._closed = False
        self.save_error: str | None = None
        self.saved_areas: ReadingAreas | None = None
        self.save_areas = save_areas
        self.background = background
        self._recognizer = recognizer
        self._story_recognizer = story_recognizer
        self._read_screen_pages = read_screen_pages
        self._language = language
        self._minimum_confidence = minimum_confidence
        self._preview_region: DialogRegion | None = None
        self._dialogue_result: tuple[object, Exception | None] | None = None
        self._checking_scene = False
        self._ocr_cancelled = Event()
        self.runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.runner.finished.connect(self._recognition_finished)
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.timeout.connect(self._preview_selection)
        self.capture_preview: QDialog | None = None

        anecdotes = game_layout.anecdote_region is not None and not read_screen_pages
        areas = ReadingAreas(
            capture_region or default_dialog_region,
            story_region,
            read_screen_pages
            or (discover_text_layouts and (story_region is not None or anecdotes)),
        )
        self.canvas = ReadingAreaCanvas(
            background,
            areas,
            suggested_scene=game_layout.anecdote_region if anecdotes else None,
        )
        self.canvas.setMinimumSize(250, 154)
        self.scene_toggle = QCheckBox(
            "Read scene text and anecdotes" if anecdotes else "Also read scene text"
        )
        self.scene_toggle.setChecked(areas.enabled)
        if read_screen_pages:
            self.scene_toggle.hide()
        self.scene_toggle.toggled.connect(self.canvas.set_scene_enabled)
        self.coordinates_button = QPushButton("Coordinates…")
        self.coordinates_button.setToolTip(self.canvas.accessibleDescription())
        self.coordinates_button.clicked.connect(self.canvas.show_coordinates)
        self.coordinates_button.setShortcut(QKeySequence("F2"))
        self.enlarge_button = QPushButton("Enlarge")
        self.enlarge_button.setAccessibleName("Enlarge selected area")
        set_action_icon(self.enlarge_button, "expand")
        self.enlarge_button.clicked.connect(self.show_enlarged_capture)
        self.header = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.scene_controls = QHBoxLayout()
        self.scene_controls.setSpacing(22)
        self.scene_controls.addWidget(self.scene_toggle)
        self.header.addLayout(self.scene_controls)
        self.tools = QHBoxLayout()
        self.tools.addStretch()
        self.tools.addWidget(self.coordinates_button)
        self.tools.addWidget(self.enlarge_button)
        self.header.addLayout(self.tools)

        # Reserve space for both hints so switching the selection never moves the frame.
        self.guidance = QStackedLayout()
        self.guidance.addWidget(
            QLabel(
                "Include the speaker’s name, all lines and the continue indicator. Leave room for longer lines.",
                wordWrap=True,
            )
        )
        self.guidance.addWidget(
            QLabel(
                "Include the full page text column and the dialogue box. Leave menus out."
                if read_screen_pages
                else "Include the dialogue box and the full anecdote text column. Leave menus out."
                if anecdotes
                else "Include the dialogue box and the scene text you want to read. Leave menus out."
                if game_layout.prefer_scene_text
                else "Include the dialogue box and leave menus out. Scene text is read when there’s no dialogue.",
                wordWrap=True,
            )
        )
        self.result_text = _ReviewText(readOnly=True, tabChangesFocus=True)
        self.result_text.setProperty("transcript", True)
        self.result_text.setAccessibleName("Recognized dialogue")
        self.result_text.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.story_text_preview = _ScenePreview()
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setAccessibleName("Checking text")
        self.progress.setFixedHeight(3)
        self.check_scene_button = QPushButton(
            "Check page text" if read_screen_pages else "Check scene text"
        )
        self.scene_controls.addWidget(self.check_scene_button)
        self.scene_controls.addStretch()
        self.check_scene_button.clicked.connect(self._check_scene)
        self.check_scene_button.setToolTip(
            "Check the visible page text in this frozen image."
            if read_screen_pages
            else "Check the latest anecdote entry or caption in this frozen image."
            if anecdotes
            else "Look for captions in this frozen image. You can save the area even if no caption is visible."
        )
        self.warning = QLabel(wordWrap=True)
        self.warning.setTextFormat(Qt.TextFormat.PlainText)
        self.warning.hide()
        body = QWidget()
        content = QVBoxLayout(body)
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(9)
        content.addLayout(self.header)
        content.addWidget(self.canvas, 1)
        content.addLayout(self.guidance)
        results = QHBoxLayout()
        results.addWidget(self.result_text, 3)
        results.addWidget(self.story_text_preview, 2)
        content.addLayout(results)
        content.addWidget(self.progress)
        for control in (self.progress, self.check_scene_button):
            policy = control.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            control.setSizePolicy(policy)
        self.body_scroll = QScrollArea()
        self.body_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.body_scroll.setWidgetResizable(True)
        self.body_scroll.setWidget(body)
        self.body_scroll.viewport().setAutoFillBackground(False)
        body.setAutoFillBackground(False)

        self.undo_button = QPushButton("Undo")
        self.undo_button.clicked.connect(self.canvas.undo)
        self.undo_button.setShortcut(QKeySequence.StandardKey.Undo)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        self.save_button = QPushButton("Use areas" if draft else "Save areas")
        self.save_button.setShortcut(QKeySequence("Ctrl+Return"))
        self.save_button.clicked.connect(self.accept)
        self.save_button.setEnabled(False)
        for button, icon in (
            (self.cancel_button, "x"),
            (self.save_button, "check" if draft else "save"),
            (self.check_scene_button, "scan"),
        ):
            set_action_icon(button, icon)
        set_style_flag(self.save_button, "mainAction", True)
        buttons = QHBoxLayout()
        buttons.addWidget(self.undo_button)
        buttons.addStretch()
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.save_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        layout.addWidget(self.body_scroll, 1)
        layout.addWidget(self.warning)
        layout.addLayout(buttons)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.canvas.activeChanged.connect(self._update_guidance)
        self.canvas.changed.connect(self._changed)
        self.canvas.editingFinished.connect(self._edited)
        self._update_guidance()
        self._update_controls()
        self._size_result()
        self.canvas.setFocus()
        self._preview_selection()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._arrange_controls()

    def _arrange_controls(self) -> None:
        width = self.contentsRect().width() - 32
        self.header.setDirection(
            QBoxLayout.Direction.TopToBottom
            if width
            < self.scene_toggle.sizeHint().width()
            + self.check_scene_button.sizeHint().width()
            + self.coordinates_button.sizeHint().width()
            + self.enlarge_button.sizeHint().width()
            + 36
            else QBoxLayout.Direction.LeftToRight
        )

    def _size_result(self) -> None:
        self.result_text.setFixedHeight(
            4 * self.result_text.fontMetrics().lineSpacing() + 32
        )

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange and hasattr(self, "result_text"):
            self._size_result()

    def _update_guidance(self) -> None:
        self.guidance.setCurrentIndex(int(self.canvas.active_scene))

    def _update_controls(self) -> None:
        self.undo_button.setEnabled(self.canvas.can_undo)
        with QSignalBlocker(self.scene_toggle):
            self.scene_toggle.setChecked(self.canvas.areas.enabled)
        self.check_scene_button.setVisible(
            self.canvas.areas.enabled and self._story_recognizer is not None
        )
        self.check_scene_button.setEnabled(
            self._preview_region is not None and not self.runner.active
        )

    def _selection(self) -> DialogRegion:
        areas = self.canvas.areas
        if self._read_screen_pages:
            assert areas.scene is not None
            return areas.scene
        return areas.dialogue

    def _changed(self) -> None:
        self.warning.hide()
        self.save_error = None
        self._debounce.stop()
        if (
            self._preview_region is not None
            and self._preview_region != self._selection()
        ):
            self._cancel_recognition()
            self.story_text_preview.hide()
            self._checking_scene = False
            self._dialogue_result = None
            self._preview_region = None
            self.save_button.setEnabled(False)
            self.save_button.setDefault(False)
            self.progress.hide()
            self.result_text.setPlainText("Adjusting reading area…")
        elif self._checking_scene and not self._read_screen_pages:
            self._cancel_recognition()
            self.story_text_preview.hide()
            self._checking_scene = False
            if self._dialogue_result:
                self._show_dialogue(*self._dialogue_result)
        self._update_controls()

    def _edited(self) -> None:
        self._update_controls()
        if self._preview_region is None:
            self._debounce.start(220)

    def _preview_selection(self) -> None:
        self._preview_region = self._selection()
        if self._read_screen_pages:
            if self._story_recognizer is None:
                self.result_text.setPlainText("Page preview unavailable.")
                self.save_button.setEnabled(True)
                return
            self._check_scene()
            return
        self._checking_scene = False
        self._ocr_cancelled = Event()
        self.result_text.setAccessibleName("Recognized dialogue")
        self.result_text.setPlainText("Recognizing dialogue…")
        self.progress.show()
        crop = self._preview_region.crop(self.background)
        if self._recognizer is recognize_dialog_image_result:
            self.runner.start(
                self._recognizer,
                crop,
                language=self._language,
                minimum_confidence=self._minimum_confidence,
                timeout=CALIBRATION_OCR_TIMEOUT_SECONDS,
                cancelled=self._ocr_cancelled.is_set,
            )
        else:
            self.runner.start(self._recognizer, crop)

    def _check_scene(self) -> None:
        areas = self.canvas.areas
        if not self._story_recognizer or not areas.enabled or not areas.scene:
            return
        self._checking_scene = True
        self._ocr_cancelled = Event()
        self.story_text_preview.hide()
        self.progress.show()
        self.result_text.setAccessibleName(
            "Page text preview" if self._read_screen_pages else "Scene text preview"
        )
        self.result_text.setPlainText(
            "Checking page text…" if self._read_screen_pages else "Checking scene text…"
        )
        self.check_scene_button.setEnabled(False)
        self.runner.start(
            self._story_recognizer,
            self.background,
            areas.scene,
            areas.dialogue,
            self._ocr_cancelled,
        )

    def _recognition_finished(self, result: object, error: Exception | None) -> None:
        self.progress.hide()
        if self._checking_scene:
            self._show_scene(result, error)
        else:
            self._dialogue_result = result, error
            self._show_dialogue(result, error)
        if self._read_screen_pages or not self._checking_scene:
            self.save_button.setEnabled(True)
            self.save_button.setDefault(
                isinstance(result, OCRResult) and bool(result.text.strip())
            )
        self._update_controls()

    @staticmethod
    def _recognition_error(error: Exception) -> str:
        if isinstance(error, RecognitionFilesUnavailable):
            logging.getLogger(__name__).warning(
                "Calibration recognition files unavailable", exc_info=error
            )
            return error.recovery
        return (
            str(error) or "The text recognition worker stopped. Try adjusting the area."
        )

    def _show_dialogue(self, result: object, error: Exception | None) -> None:
        self.progress.hide()
        self.result_text.setAccessibleName("Recognized dialogue")
        if error is not None or not isinstance(result, OCRResult):
            reason = (
                self._recognition_error(error)
                if error
                else "Invalid recognition result."
            )
            self._show_result(
                "OCR preview failed", reason, "You can still use the selected areas."
            )
        elif not result.text.strip():
            hint = (
                RecognitionFilesUnavailable.recovery
                if result.sparse_model_needed
                else "Include the full line in the dialogue box or use the area without a preview."
            )
            self._show_result("No dialogue recognized", hint, result.speaker_note)
        else:
            confidence = result.dialogue_confidence
            if confidence is None:
                confidence = result.confidence
            detail = f"Dialogue confidence {confidence:.1f}%"
            if result.speaker_confidence is not None:
                detail = (
                    f"Speaker confidence {result.speaker_confidence:.1f}%\n{detail}"
                )
            self._show_result(
                result.speaker_note or result.character or "No name recognized",
                result.text.strip(),
                detail,
            )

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

    def _show_scene(self, result: object, error: Exception | None) -> None:
        heading = "Scrolling page" if self._read_screen_pages else "Scene text"
        if error is not None:
            message = f"Scene text preview failed: {self._recognition_error(error)}"
        elif not isinstance(result, OCRResult):
            message = "Scene text preview returned an invalid result."
        elif result.profile == "dialogue-active":
            message = "Dialogue is visible and takes priority. Scene text is read when the dialogue box is empty."
        elif result.profile == "layout-pending":
            message = "No single readable phrase found. Reading waits if there are multiple text blocks or recognition confidence is low."
        elif not result.text.strip():
            message = (
                "No readable page text found. Check that the selected area includes the page."
                if self._read_screen_pages
                else "No scene text is visible in this image. You can still use this area for later captions."
            )
        else:
            self._show_result(
                f"Anecdote ({result.character})"
                if result.profile == "anecdote-ppocr"
                else heading,
                result.text.strip(),
                f"Recognition confidence {result.confidence:.1f}%",
            )
            if result.processed_image is not None:
                self.story_text_preview.source = pixmap_from_pil(result.processed_image)
                self.story_text_preview.show()
            return
        self._show_result(heading, message, "")

    def show_enlarged_capture(self) -> None:
        areas = self.canvas.areas
        scene = self.canvas.active_scene
        region = areas.scene if scene else areas.dialogue
        assert region is not None
        dialog = QDialog(self)
        dialog.setWindowTitle("Scene area" if scene else "Dialogue box")
        dialog.resize(900, 540)
        image = QLabel()
        image.setPixmap(pixmap_from_pil(region.crop(self.background)))
        image.setAccessibleName(
            "Full-size scene area" if scene else "Full-size dialogue box"
        )
        scroll = QScrollArea()
        scroll.setWidget(image)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout = QVBoxLayout(dialog)
        layout.addWidget(scroll)
        layout.addWidget(buttons)
        self.capture_preview = dialog
        dialog.finished.connect(dialog.deleteLater)
        dialog.open()

    def _cancel_recognition(self) -> None:
        self._ocr_cancelled.set()
        self.runner.cancel()

    def done(self, result: int) -> None:
        if self._closed:
            return
        if result == QDialog.DialogCode.Accepted:
            if not self.save_button.isEnabled():
                return
            areas = self.canvas.areas.fit_scene_to_dialogue()
            try:
                if self.save_areas:
                    self.save_areas(areas)
            except (OSError, ValueError) as error:
                self.save_error = f"Unable to save reading areas: {error}"
                self.warning.setText(self.save_error)
                self.warning.show()
                self.save_failed.emit(self.save_error)
                return
            self.saved_areas = areas
            self.save_error = None
        self._closed = True
        self._debounce.stop()
        self._cancel_recognition()
        if self.capture_preview is not None and isValid(self.capture_preview):
            self.capture_preview.reject()
        if self.saved_areas:
            self.selected.emit(self.saved_areas)
        super().done(result)
        self.closed.emit()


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
    save_areas: Callable[[ReadingAreas], None] | None = None,
    capture_region: DialogRegion | None = None,
    story_region: DialogRegion | None = None,
    discover_text_layouts: bool = True,
    game_layout: ReadingLayout = DEFAULT_READING_LAYOUT,
    read_screen_pages: bool = False,
    story_recognizer: StoryAreaRecognizer | None = None,
    draft: bool = False,
    recognizer: Callable[[Image.Image], OCRResult] = recognize_dialog_image_result,
    language: str = "eng",
    minimum_confidence: float = default_minimum_ocr_confidence,
) -> DialogRegionOverlay:
    if background is None:
        if geometry is not None:
            raise WindowCaptureError("A game window requires a captured preview")
        geometry, background = capture_calibration_preview()
    overlay = DialogRegionOverlay(
        background=background,
        save_areas=save_areas,
        capture_region=capture_region,
        story_region=story_region,
        discover_text_layouts=discover_text_layouts,
        game_layout=game_layout,
        read_screen_pages=read_screen_pages,
        story_recognizer=story_recognizer,
        draft=draft,
        language=language,
        minimum_confidence=minimum_confidence,
        recognizer=recognizer,
    )
    screen = QApplication.primaryScreen()
    if geometry is not None:
        desired = QRect(geometry.left, geometry.top, geometry.width, geometry.height)
        screen = QApplication.screenAt(desired.center()) or screen
    if screen is not None:
        available = screen.availableGeometry().adjusted(12, 32, -12, -12)
        center = desired.center() if geometry is not None else available.center()
        bounds = QRect(
            0, 0, min(1100, available.width()), max(1, available.height() - 220)
        )
        bounds.moveCenter(center)
        frame = fit_calibration_preview(bounds, available, background.size)
        overlay.resize(
            min(available.width(), max(760, frame.width() + 32)),
            min(available.height(), max(540, frame.height() + 220)),
        )
        size = overlay.size()
        overlay.move(
            max(
                available.left(),
                min(
                    center.x() - size.width() // 2, available.right() - size.width() + 1
                ),
            ),
            max(
                available.top(),
                min(
                    center.y() - size.height() // 2,
                    available.bottom() - size.height() + 1,
                ),
            ),
        )
    overlay.show()
    overlay.raise_()
    overlay.activateWindow()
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
    try:
        dialogue = get_dialog_region()
    except CaptureRegionNeedsCalibration:
        dialogue = default_dialog_region
    # The standalone screen tool has no game profile or application settings.
    _active_overlay = show_calibration_overlay(
        capture_region=dialogue,
        save_areas=lambda areas: save_dialog_region(
            areas.dialogue, get_dialog_region_file()
        ),
    )
    _active_overlay.scene_toggle.hide()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
