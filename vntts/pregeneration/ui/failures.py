"""Review recordings flagged by Stories generation."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil

from PySide6.QtCore import QSignalBlocker, QSizeF, Qt, QThreadPool, Signal
from PySide6.QtGui import QHideEvent, QShowEvent
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from vntts.action_icons import set_action_icon
from vntts.async_ui import LatestTaskRunner
from vntts.audio.ui.button import set_playback_button_state
from vntts.audio.ui.player import QtPcmPlayer
from vntts.inline_notice import InlineNotice
from vntts.pregeneration.jobs.failures import (
    PreparationFailure,
    ReviewSource,
    accept_preparation_failure,
    inspect_preparation_failures,
    load_preparation_failure_audio,
)
from vntts.pregeneration.jobs.queue import PregenerationInput
from vntts.section_button import SectionButton


@dataclass(frozen=True)
class _Inspection:
    rows: tuple[PreparationFailure, ...]
    restored: frozenset[str] = frozenset()


def _inspect_sources(
    sources: tuple[ReviewSource, ...], previous: frozenset[str]
) -> _Inspection:
    rows = tuple(
        row
        for source in sources
        if source.line_ids is None or source.line_ids
        for row in inspect_preparation_failures(
            source.generation_input, line_ids=source.line_ids
        )
    )
    # Another review can resolve a line while this window is open. A vanished
    # row alone does not prove that there is a usable replacement.
    missing = previous.difference(row.line_id for row in rows)
    restored = (
        frozenset(line for source in sources for line in source.verified_lines(missing))
        if missing
        else frozenset()
    )
    return _Inspection(rows, restored)


class PreparationFailuresPanel(QWidget):
    acceptanceChanged = Signal(bool)
    recordingAccepted = Signal(str)
    recordingsRestored = Signal(object)
    retakesRequested = Signal(object)

    def _create_failure_table(self, body: QVBoxLayout) -> None:
        self.table = QTableWidget(0, 4)
        self.table.setProperty("stories", True)
        self.table.setHorizontalHeaderLabels(
            ("Character", "Line", "Issue", "Recording")
        )
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored
        )
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header.resizeSection(0, 128)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        header.resizeSection(2, 175)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setDefaultAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.table.setMinimumHeight(
            header.sizeHint().height()
            + self.table.verticalHeader().defaultSectionSize()
            + 2 * self.table.frameWidth()
        )
        self.table.setAccessibleName("Generation issues")
        self.table.currentCellChanged.connect(self._selected)
        self.table.itemChanged.connect(self._check_changed)
        body.addWidget(self.table, 1)

    def _create_playback_controls(self, body: QVBoxLayout) -> None:
        controls = QHBoxLayout()
        self.impact = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.impact.setAccessibleName("Effect on reading")
        controls.addWidget(self.impact, 1)
        self.play = QPushButton("Listen")
        set_playback_button_state(self.play, "idle", label="recording")
        self.play.setAutoDefault(False)
        self.play.clicked.connect(self._play)
        self.impact.setMinimumHeight(self.play.sizeHint().height())
        controls.addWidget(self.play)
        self.use_recording = QPushButton("Use recording")
        set_action_icon(self.use_recording, "check")
        self.use_recording.setAutoDefault(False)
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
        self.line_location: Callable[[str], str] | None = None
        self.review_sources: tuple[ReviewSource, ...] = ()
        self.failures: tuple[PreparationFailure, ...] = ()
        self.player = player
        self._play_request = 0
        self._playing = False
        self._preparing = False
        self._refresh_pending = False
        self._refresh_on_show = False
        self._saved_fallbacks: frozenset[str] | None = None
        self._accepting: PreparationFailure | None = None
        self._checked: set[str] = set()
        self._retaking = False
        self._review_summary = ""
        self.inspector = LatestTaskRunner(self, thread_pool=thread_pool)
        self.inspector.finished.connect(self._inspected)
        self.loader = LatestTaskRunner(self, thread_pool=thread_pool)
        self.loader.finished.connect(self._audio_loaded)
        self.acceptor = LatestTaskRunner(self, thread_pool=thread_pool)
        self.acceptor.finished.connect(self._accepted)
        self.toggle = SectionButton("Review lines")
        self.toggle.toggled.connect(self._expanded)
        self.summary = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.summary.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.summary.setAccessibleName("Generation issues summary")
        self.retake = QPushButton("Regenerate line")
        self.retake.setAutoDefault(False)
        set_action_icon(self.retake, "refresh-cw")
        self.retake.setToolTip(
            "Generate fresh audio for checked lines with their saved voices. "
            "Only takes that pass the checks will replace live speech."
        )
        self.retake.clicked.connect(self._request_retakes)
        self.retake.hide()
        self.reload = QPushButton("Reload issues")
        set_action_icon(self.reload, "refresh-cw")
        self.reload.setAutoDefault(False)
        self.reload.clicked.connect(self.refresh)
        self.reload.hide()
        self.body = QWidget()
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        self._create_failure_table(body)
        self.details = QWidget()
        self.details.setProperty("storyDetails", True)
        detail = QVBoxLayout(self.details)
        detail.setContentsMargins(10, 7, 10, 7)
        self.location = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.location.setProperty("roleCaption", True)
        detail.addWidget(self.location)
        self.phrase = QTextEdit(readOnly=True, tabChangesFocus=True)
        self.phrase.setAccessibleName("Selected dialogue and recognized speech")
        self.phrase.setTabStopDistance(
            self.phrase.fontMetrics().horizontalAdvance("Recognized") + 12
        )
        self.phrase.setFrameShape(QFrame.Shape.NoFrame)
        self.phrase.viewport().setAutoFillBackground(False)
        self.phrase.document().setDocumentMargin(0)
        self.phrase.document().documentLayout().documentSizeChanged.connect(
            self._size_phrase
        )
        detail.addWidget(self.phrase)
        self._create_playback_controls(detail)
        body.addWidget(self.details)
        self.notice = InlineNotice()
        body.addWidget(self.notice)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        header.addWidget(self.toggle)
        header.addWidget(self.reload)
        header.addWidget(self.summary, 1)
        header.addWidget(self.retake)
        layout.addLayout(header)
        layout.addWidget(self.body, 1)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.body.hide()
        self.hide()
        if self.player is not None:
            self._connect_player()
        self._selected()

    def set_saved_fallbacks(self, line_ids: frozenset[str] | None) -> None:
        if self._saved_fallbacks == line_ids:
            return
        self._saved_fallbacks = line_ids
        self._checked.clear()
        if self.failures:
            self._update_review()

    def _can_use(self, item: PreparationFailure) -> bool:
        return self._can_retake(item) and item.acceptance_available

    @property
    def generation_input(self) -> PregenerationInput | None:
        return self.review_sources[0].generation_input if self.review_sources else None

    def _source_for(self, item: PreparationFailure) -> PregenerationInput:
        return next(s.generation_input for s in self.review_sources if s.includes(item))

    def set_input(self, generation_input: PregenerationInput | None) -> None:
        self.set_review_sources(
            (ReviewSource(generation_input),) if generation_input else ()
        )

    def set_review_sources(self, sources: tuple[ReviewSource, ...]) -> None:
        if self.review_sources == sources:
            return
        self.stop()
        self.inspector.cancel()
        self.acceptor.cancel()
        self._accepting = None
        self._refresh_pending = False
        self._refresh_on_show = False
        self.review_sources = sources
        self._saved_fallbacks = None
        self._checked.clear()
        self.failures = ()
        self.table.setRowCount(0)
        self.toggle.setChecked(False)
        self.notice.show_message("")
        self.hide()

    def refresh(self) -> None:
        if self.generation_input is None:
            return
        if self.inspector.active:
            self._refresh_pending = True
            return
        self.reload.setEnabled(False)
        previous = frozenset(
            row.line_id for row in self.failures if self._can_retake(row)
        )
        self.inspector.start(_inspect_sources, self.review_sources, previous)

    def _inspected(self, result: object, error: Exception | None) -> None:
        refresh_pending = self._refresh_pending
        self._refresh_pending = False
        self.reload.setEnabled(True)
        self.reload.setVisible(error is not None)
        self.toggle.setVisible(error is None)
        if error is not None:
            self.stop()
            self._checked.clear()
            self.failures = ()
            self.table.setRowCount(0)
            self.toggle.setChecked(False)
            logging.getLogger(__name__).error(
                "Unable to load generation issues: %s", error
            )
            self.summary.setText("Could not load the affected lines.")
            self.show()
        elif isinstance(result, _Inspection):
            if result.restored:
                self.recordingsRestored.emit(result.restored)
            if result.rows != self.failures:
                self._set_rows(result.rows)
            if not result.rows:
                self.toggle.setChecked(False)
            self.setVisible(bool(result.rows))
        if refresh_pending:
            self.refresh()

    def _set_rows(self, failures: tuple[PreparationFailure, ...]) -> None:
        selected = self._current()
        previous_row = self.table.currentRow()
        previous = {item.queue_id: item for item in self.failures}
        self._checked.intersection_update(
            item.queue_id for item in failures if previous.get(item.queue_id) == item
        )
        self.failures = failures
        with QSignalBlocker(self.table):
            self.table.setRowCount(len(failures))
            for row, failure in enumerate(failures):
                for column, text in enumerate(
                    (failure.speaker, failure.text, failure.reason)
                ):
                    cell = QTableWidgetItem(text)
                    if column != 1:
                        cell.setToolTip(text)
                    self.table.setItem(row, column, cell)
            if failures:
                row = next(
                    (
                        i
                        for i, item in enumerate(failures)
                        if selected and item.queue_id == selected.queue_id
                    ),
                    min(max(0, previous_row), len(failures) - 1),
                )
                self.table.selectRow(row)
        if selected != self._current():
            self.stop()
            self.notice.show_message("")
        self._update_review()

    def _update_review(self) -> None:
        count = len(self.failures)
        self.toggle.setText(f"Review {count} {'line' if count == 1 else 'lines'}")
        usable = 0
        for row, item in enumerate(self.failures):
            if self._can_use(item):
                usable += 1
                state = "Can use"
            elif item.audio_status == "available":
                state = "Listen only"
            else:
                state = "Unavailable"
            self.table.setItem(row, 3, QTableWidgetItem(state))
        live = sum(item.live_fallback for item in self.failures)
        summary = []
        if usable and live == count:
            noun = "recording" if usable == 1 else "recordings"
            summary.append(f"{usable} {noun} could replace live speech")
        elif live:
            summary.append(
                f"{live} {'line needs' if live == 1 else 'lines need'} live speech"
            )
        if count > live:
            summary.append(f"{count - live} pending")
        with QSignalBlocker(self.table):
            for row, item in enumerate(self.failures):
                cell = self.table.item(row, 0)
                assert cell is not None
                if self._can_retake(item):
                    cell.setCheckState(
                        Qt.CheckState.Checked
                        if item.queue_id in self._checked
                        else Qt.CheckState.Unchecked
                    )
                    cell.setToolTip(f"New take for {item.speaker} · {item.text}")
                else:
                    cell.setData(Qt.ItemDataRole.CheckStateRole, None)
                    cell.setToolTip(item.speaker)
        self._review_summary = " · ".join(summary)
        self._update_retake_action()
        self._update_selection()
        self._update_buttons()

    def _can_retake(self, item: PreparationFailure) -> bool:
        return (
            self._saved_fallbacks is not None
            and item.line_id in self._saved_fallbacks
            and item.live_fallback
        )

    def _check_changed(self, cell: QTableWidgetItem) -> None:
        if cell.column() != 0:
            return
        item = self.failures[cell.row()]
        if not self._can_retake(item):
            return
        if cell.checkState() == Qt.CheckState.Checked:
            self._checked.add(item.queue_id)
        else:
            self._checked.discard(item.queue_id)
        self._update_retake_action()

    def _update_retake_action(self) -> None:
        expanded = self.toggle.isChecked() and any(
            self._can_retake(row) for row in self.failures
        )
        count = len(self._checked)
        self.retake.setVisible(expanded and count > 0)
        self.retake.setText(
            "Regenerate line" if count == 1 else f"Regenerate {count} lines"
        )
        if expanded and not count:
            self.summary.setText("Check lines to generate new takes.")
        elif expanded:
            self.summary.setText("Using saved voices")
        elif self.failures:
            self.summary.setText(self._review_summary)

    def _request_retakes(self) -> None:
        if self._retaking or self._accepting is not None:
            return
        selected = tuple(row for row in self.failures if row.queue_id in self._checked)
        if selected:
            self.retakesRequested.emit(selected)

    def set_retaking(self, active: bool) -> None:
        self._retaking = active
        self.toggle.setEnabled(not active)
        if active:
            self.stop()
            self.inspector.cancel()
            self._refresh_pending = False
            self.notice.show_message("")
        self._update_buttons()

    def _current(self) -> PreparationFailure | None:
        row = self.table.currentRow()
        return self.failures[row] if 0 <= row < len(self.failures) else None

    def _selected(self, *_arguments: object) -> None:
        self.stop()
        self.notice.show_message("")
        self._update_selection()

    def _size_phrase(self, size: QSizeF) -> None:
        line = self.phrase.fontMetrics().lineSpacing()
        self.phrase.setFixedHeight(
            max(2 * line, min(ceil(size.height()), line * 4)) + 2
        )

    def _update_selection(self) -> None:
        item = self._current()
        self.details.setVisible(item is not None)
        if item is None:
            return
        chapter = self.line_location(item.line_id) if self.line_location else ""
        self.location.setText(
            " · ".join(part for part in (chapter, item.speaker, item.reason) if part)
        )
        text = item.text
        if item.recognized_speech:
            text = f"Dialogue\t{text}\nRecognized\t{item.recognized_speech}"
        if self.phrase.toPlainText() != text:
            self.phrase.setPlainText(text)
        if item.live_fallback:
            impact = "Reading requires live speech."
        else:
            impact = "Reading may wait for this line."
        if item.audio_status != "available":
            impact += " No recording is available."
        elif self._can_use(item):
            impact = "Use this take or keep live speech."
        elif self._saved_fallbacks is not None and item.acceptance_reason:
            impact += " " + item.acceptance_reason
        self.impact.setText(impact)

    def _accept(self) -> None:
        item = self._current()
        if (
            self._accepting is not None
            or self._retaking
            or self.generation_input is None
            or item is None
            or not self._can_use(item)
        ):
            return
        self.stop()
        self.notice.show_message("")
        self._accepting = item
        self._update_buttons()
        self.acceptanceChanged.emit(True)
        self.acceptor.start(accept_preparation_failure, self._source_for(item), item)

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
        else:
            self.recordingAccepted.emit(item.line_id)
            self.remove_resolved(frozenset({item.line_id}))
        self.refresh()
        self.acceptanceChanged.emit(False)

    def remove_resolved(self, line_ids: frozenset[str]) -> None:
        self.inspector.cancel()
        self._refresh_pending = False
        self._inspected(
            _Inspection(
                tuple(row for row in self.failures if row.line_id not in line_ids)
            ),
            None,
        )

    def _expanded(self, expanded: bool) -> None:
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding if expanded else QSizePolicy.Policy.Maximum,
        )
        self.body.setVisible(expanded)
        self._update_retake_action()
        if expanded:
            self.refresh()
        else:
            self.stop()

    def _play(self) -> None:
        if self._preparing or self._playing:
            self.stop()
            return
        item = self._current()
        if item is None or not self.review_sources or item.audio_status != "available":
            return
        generation_input = self._source_for(item)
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
        available = bool(item and item.audio_status == "available")
        self.play.setVisible(available)
        idle = self._accepting is None and not self._retaking
        self.play.setEnabled(idle and available)
        can_use = item is not None and self._can_use(item)
        self.use_recording.setVisible(can_use)
        self.use_recording.setEnabled(idle and can_use)
        self.table.setEnabled(idle)
        self.retake.setEnabled(idle)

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
