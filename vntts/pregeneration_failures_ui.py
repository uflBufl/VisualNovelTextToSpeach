"""Review recordings flagged by Stories generation."""

import logging
from collections.abc import Callable

from PySide6.QtCore import Qt, QThreadPool, Signal
from PySide6.QtGui import QHideEvent, QShowEvent
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vntts.action_icons import set_action_icon
from vntts.async_ui import LatestTaskRunner
from vntts.inline_notice import InlineNotice
from vntts.playback_button import set_playback_button_state
from vntts.pregeneration_failures import (
    PreparationFailure,
    accept_preparation_failure,
    inspect_preparation_failures,
    load_preparation_failure_audio,
)
from vntts.pregeneration_queue import PregenerationInput
from vntts.qt_audio import QtPcmPlayer
from vntts.section_button import SectionButton


class PreparationFailuresPanel(QWidget):
    recordingAccepted = Signal(str)

    def _create_failure_table(self, body: QVBoxLayout) -> None:
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(("Character", "Line", "Issue"))
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header.resizeSection(0, 105)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        header.resizeSection(2, 185)
        header.sectionResized.connect(self._update_phrase)
        self.table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.table.setAccessibleName("Generation issues")
        self.table.currentCellChanged.connect(self._selected)
        body.addWidget(self.table)

    def _create_playback_controls(self, body: QVBoxLayout) -> None:
        controls = QHBoxLayout()
        controls.addStretch()
        self.play = QPushButton("Listen")
        set_playback_button_state(self.play, "idle", label="recording")
        self.play.clicked.connect(self._play)
        controls.addWidget(self.play)
        self.use_recording = QPushButton("Use recording")
        set_action_icon(self.use_recording, "check")
        self.use_recording.clicked.connect(self._accept)
        controls.addWidget(self.use_recording)
        body.addLayout(controls)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        thread_pool: QThreadPool | None = None,
        player: QtPcmPlayer | None = None,
    ) -> None:
        super().__init__(parent)
        self.before_playback: Callable[[Callable[[], None]], None] | None = None
        self.generation_input: PregenerationInput | None = None
        self.failures: tuple[PreparationFailure, ...] = ()
        self.player = player
        self._play_request = 0
        self._playing = False
        self._preparing = False
        self._refresh_pending = False
        self._refresh_on_show = False
        self._review_allowed = False
        self._accepting: PreparationFailure | None = None
        self.inspector = LatestTaskRunner(self, thread_pool=thread_pool)
        self.inspector.finished.connect(self._inspected)
        self.loader = LatestTaskRunner(self, thread_pool=thread_pool)
        self.loader.finished.connect(self._audio_loaded)
        self.acceptor = LatestTaskRunner(self, thread_pool=thread_pool)
        self.acceptor.finished.connect(self._accepted)
        self.toggle = SectionButton("Review flagged recordings")
        self.toggle.toggled.connect(self._expanded)
        self.body = QWidget()
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        self.phrase = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.phrase.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.phrase.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.phrase.setAccessibleName("Selected line")
        self._create_failure_table(body)
        body.addWidget(self.phrase)
        self._create_playback_controls(body)
        self.notice = InlineNotice()
        body.addWidget(self.notice)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toggle, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.body)
        self.body.hide()
        self.hide()
        if self.player is not None:
            self._connect_player()
        self._selected()

    def set_review_allowed(self, allowed: bool) -> None:
        self._review_allowed = allowed
        self._update_buttons()

    def set_input(self, generation_input: PregenerationInput | None) -> None:
        if self.generation_input == generation_input:
            return
        self.stop()
        self.inspector.cancel()
        self.acceptor.cancel()
        self._accepting = None
        self._refresh_pending = False
        self._refresh_on_show = False
        self.generation_input = generation_input
        self.failures = ()
        self.table.setRowCount(0)
        self.toggle.setChecked(False)
        self.hide()

    def refresh(self) -> None:
        if self.generation_input is None:
            return
        if self.inspector.active:
            self._refresh_pending = True
            return
        self.inspector.start(inspect_preparation_failures, self.generation_input)

    def _inspected(self, result: object, error: Exception | None) -> None:
        refresh_pending = self._refresh_pending
        self._refresh_pending = False
        if error is not None:
            self.setVisible(True)
            self.toggle.setChecked(True)
            self.stop()
            self.failures = ()
            self.table.setRowCount(0)
            logging.getLogger(__name__).error(
                "Unable to load generation issues: %s", error
            )
            self.notice.show_message(
                "Unable to load generation issues.",
                QStyle.StandardPixmap.SP_MessageBoxCritical,
            )
        elif isinstance(result, tuple) and all(
            isinstance(item, PreparationFailure) for item in result
        ):
            if result != self.failures:
                selected = self._current()
                self.failures = result
                self.table.blockSignals(True)
                self.table.setRowCount(len(result))
                self.table.setFixedHeight(
                    self.table.horizontalHeader().sizeHint().height()
                    + self.table.verticalHeader().defaultSectionSize()
                    * min(len(result), 6)
                    + 2 * self.table.frameWidth()
                )
                for row, failure in enumerate(result):
                    for column, text in enumerate(
                        (failure.speaker, failure.text, failure.reason)
                    ):
                        cell = QTableWidgetItem(text)
                        if column != 1:
                            cell.setToolTip(text)
                        self.table.setItem(row, column, cell)
                row = next(
                    (
                        i
                        for i, item in enumerate(result)
                        if selected and item.queue_id == selected.queue_id
                    ),
                    0,
                )
                if result:
                    self.table.selectRow(row)
                self.table.blockSignals(False)
                if self._current() != selected:
                    self._selected()
            self.setVisible(bool(result))
        if refresh_pending:
            self.refresh()

    def _current(self) -> PreparationFailure | None:
        row = self.table.currentRow()
        return self.failures[row] if 0 <= row < len(self.failures) else None

    def _selected(self, *_arguments: object) -> None:
        self.stop()
        self._update_phrase()
        item = self._current()
        message = ""
        if item and item.audio_status != "available":
            message = "No recording available to listen to."
        self.notice.show_message(message)

    def _update_phrase(self, *_arguments: object) -> None:
        item = self._current()
        text = item.text if item else ""
        clipped = "\n" in text or self.table.fontMetrics().horizontalAdvance(text) > (
            self.table.columnWidth(1) - 12
        )
        parts = [text] if clipped else []
        if item and item.recognized_speech:
            parts.append(f"Recognized speech\n{item.recognized_speech}")
        self.phrase.setText("\n\n".join(parts))
        self.phrase.setVisible(bool(parts))

    def _accept(self) -> None:
        item = self._current()
        if (
            not self._review_allowed
            or self._accepting is not None
            or self.generation_input is None
            or item is None
            or not item.acceptance_available
        ):
            return
        self.stop()
        self.notice.show_message("")
        self._accepting = item
        self._update_buttons()
        self.acceptor.start(accept_preparation_failure, self.generation_input, item)

    def _accepted(self, _result: object, error: Exception | None) -> None:
        item, self._accepting = self._accepting, None
        self._update_buttons()
        if item is None:
            return
        if error is not None:
            logging.getLogger(__name__).error(
                "Unable to use flagged recording: %s", error
            )
            self.notice.show_message(
                "Unable to use this recording.",
                QStyle.StandardPixmap.SP_MessageBoxCritical,
            )
            return
        self.recordingAccepted.emit(item.line_id)
        self.inspector.cancel()
        self._refresh_pending = False
        self._inspected(
            tuple(row for row in self.failures if row.queue_id != item.queue_id), None
        )
        self.refresh()

    def _expanded(self, expanded: bool) -> None:
        self.body.setVisible(expanded)
        if expanded:
            self.refresh()
        else:
            self.stop()

    def _play(self) -> None:
        if self._preparing or self._playing:
            self.stop()
            return
        item = self._current()
        generation_input = self.generation_input
        if item is None or generation_input is None or item.audio_status != "available":
            return
        self.stop()
        request = self._play_request
        self._preparing = True
        self.notice.show_message("")
        self._update_buttons()

        def start() -> None:
            if (
                request != self._play_request
                or not self.isVisible()
                or not self.toggle.isChecked()
            ):
                return
            self.loader.start(load_preparation_failure_audio, generation_input, item)
            self._update_buttons()

        if self.before_playback is None:
            start()
        else:
            try:
                self.before_playback(start)
            except Exception as error:
                self._playback_error(str(error))

    def _connect_player(self) -> None:
        assert self.player is not None
        self.player.errorOccurred.connect(
            lambda _code, message: self._playback_error(message)
        )
        self.player.playbackStateChanged.connect(self._playback_changed)

    def _audio_loaded(self, payload: object, error: Exception | None) -> None:
        if error is not None or not isinstance(payload, bytes):
            self._playback_error(str(error or "Audio is unavailable"))
            return
        if self.player is None:
            self.player = QtPcmPlayer(self)
            self._connect_player()
        try:
            clip = self.player.play_bytes(payload, source="Flagged story recording")
            if clip is None and (self._preparing or self._playing):
                self._playback_error("Unable to start recording playback")
        except Exception as error:
            self._playback_error(str(error))
        self._update_buttons()

    def _playback_error(self, message: str) -> None:
        self.stop()
        logging.getLogger(__name__).error(
            "Unable to play flagged recording: %s", message
        )
        self.notice.show_message(
            "Unable to play this recording.",
            QStyle.StandardPixmap.SP_MessageBoxCritical,
        )

    def _playback_changed(self, state: object) -> None:
        if state == QMediaPlayer.PlaybackState.PlayingState and self._preparing:
            self._preparing = False
            self._playing = True
            self._update_buttons()
        elif state == QMediaPlayer.PlaybackState.StoppedState and self._playing:
            self._playing = False
            self._update_buttons()

    def _update_buttons(self) -> None:
        item = self._current()
        set_playback_button_state(
            self.play,
            "playing" if self._playing else "preparing" if self._preparing else "idle",
            label="recording",
        )
        self.play.setEnabled(
            self._accepting is None and bool(item and item.audio_status == "available")
        )
        self.use_recording.setVisible(self._review_allowed)
        self.use_recording.setEnabled(
            self._accepting is None and bool(item and item.acceptance_available)
        )
        self.use_recording.setToolTip(
            item.acceptance_reason if item else "Select a recording."
        )

    def stop(self) -> None:
        self._play_request += 1
        self.loader.cancel()
        self._playing = False
        self._preparing = False
        if self.player is not None:
            self.player.stop()
        self._update_buttons()

    def hideEvent(self, event: QHideEvent) -> None:
        self.stop()
        self._refresh_on_show |= self.inspector.cancel()
        self._refresh_pending = False
        super().hideEvent(event)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if self._refresh_on_show:
            self._refresh_on_show = False
            self.refresh()
