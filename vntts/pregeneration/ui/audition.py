"""One-at-a-time voice verification for self-service pregeneration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import IntEnum
from functools import partial
from hashlib import sha256
from html import escape
from math import ceil
from pathlib import Path
from textwrap import shorten
from threading import Event
from traceback import format_exception
from typing import Protocol, TypeAlias, cast

from PySide6.QtCore import (
    QEvent,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QRectF,
    QSignalBlocker,
    QSize,
    QSizeF,
    QSortFilterProxyModel,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QFont,
    QHelpEvent,
    QIcon,
    QKeyEvent,
    QPainter,
    QPainterPath,
    QResizeEvent,
    QStandardItem,
    QStandardItemModel,
    QTextOption,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableView,
    QTextEdit,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from vntts.action_icons import action_icon, set_action_icon
from vntts.async_ui import LatestTaskRunner
from vntts.audio.clips import PcmPlaybackError
from vntts.audio.events import voice_sample_text
from vntts.audio.ui.button import set_playback_button_state
from vntts.audio.ui.player import QtPcmPlayer as QMediaPlayer
from vntts.games.reverse1999.reference_policy import (
    UNLINKED_BANK_MEDIA,
    is_playable_main_voice_source,
)
from vntts.inline_notice import NoticeFrame
from vntts.model_download_ui import ModelSetup
from vntts.path_safety import read_regular_bytes
from vntts.pregeneration.jobs.voices import UNLINKED_BANK_LABEL, VoiceGroup, VoicePlan
from vntts.pregeneration.playback.audition import (
    COMPARISON_PREVIEW_TEXT,
    PreviewChunkListener,
    VoiceAuditionCancelled,
    VoiceAuditionError,
    VoiceAuditionPreview,
    VoiceAuditionPreviewService,
    VoiceAuditionReference,
    preview_settings,
    streams_preview,
)
from vntts.pregeneration.playback.coordinator import VoiceAuditionCancellation
from vntts.pregeneration.ui.stream import PreviewStream
from vntts.reference_quality import duration_rejection_reason
from vntts.reference_transcripts import (
    TRANSCRIPT_BACKENDS,
    ReferenceTranscriber,
    resolve_candidate_transcript,
)
from vntts.speech.voice_candidate import VoiceCandidate
from vntts.theme import set_style_flag
from vntts.voices import (
    built_in_speaker_label,
    default_voice_choice_id,
    voice_source_label,
)


class _PreviewAudio(Protocol):
    @property
    def path(self) -> Path: ...

    @property
    def audio_sha256(self) -> str: ...


CandidateEntry: TypeAlias = tuple[VoiceCandidate, str, bool]
RecordingIdentity: TypeAlias = tuple[str, tuple[str, ...], bool]
PreviewKey: TypeAlias = tuple[str, str | None]
PendingDecision: TypeAlias = tuple[VoiceGroup, str]


@dataclass(frozen=True)
class _PreviewRequest:
    plan: VoicePlan
    group: VoiceGroup
    candidate: VoiceCandidate
    text: str | None
    cancellation: VoiceAuditionCancellation
    current_voice: bool = False


class _VoiceDecisionRecorder(Protocol):
    def remember_many(self, selections: tuple[PendingDecision, ...]) -> None: ...


class _VoiceAuditionPreviewer(Protocol):
    @property
    def backend(self) -> object | None: ...

    def generate(
        self,
        plan: VoicePlan,
        group: VoiceGroup,
        candidate_source_id: str,
        *,
        text: str | None = None,
        cancel_event: Event | None = None,
        progress: Callable[[str], object] | None = None,
        on_chunk: PreviewChunkListener | None = None,
    ) -> _PreviewAudio: ...

    def reference_audio(
        self, plan: VoicePlan, group: VoiceGroup, candidate_source_id: str
    ) -> VoiceAuditionReference | None: ...

    def cancel(self) -> None: ...

    def close(self) -> None: ...


class _PrefetchVoiceAuditionPreviewer(_VoiceAuditionPreviewer, Protocol):
    def generate(
        self,
        plan: VoicePlan,
        group: VoiceGroup,
        candidate_source_id: str,
        *,
        text: str | None = None,
        cancel_event: Event | None = None,
        progress: Callable[[str], object] | None = None,
        automatic: bool = False,
        on_chunk: PreviewChunkListener | None = None,
    ) -> _PreviewAudio: ...

    def peek(
        self,
        plan: VoicePlan,
        group: VoiceGroup,
        candidate_source_id: str,
        *,
        text: str | None = None,
        revalidate: bool = True,
    ) -> _PreviewAudio | None: ...

    def new_session(self) -> _VoiceAuditionPreviewer: ...


class _PreviewPlayer(Protocol):
    def stop(self) -> None: ...

    def play_bytes(self, payload: bytes, source: str) -> object | None: ...


_preview_service_factory: Callable[[], _VoiceAuditionPreviewer] = (
    VoiceAuditionPreviewService
)


class VoiceAuditionUIError(RuntimeError):
    """The player audition card received an invalid unresolved plan."""


def preview_tooltip(message: str) -> str:
    """Keep long diagnostics in the scrollable notice, out of floating tooltips."""
    return shorten(message, width=160, placeholder="…")


class VoicePreviewNotice(NoticeFrame):
    def __init__(self, accessible_name: str, *, compact: bool = False) -> None:
        text = QTextEdit(readOnly=True, tabChangesFocus=True)
        super().__init__(text)
        self.text = text
        self._compact = compact
        self._error = False
        text.setAccessibleName(accessible_name)
        text.setFrameShape(QFrame.Shape.NoFrame)
        text.viewport().setAutoFillBackground(False)
        text.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        text.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        text.document().setDocumentMargin(0)
        text.document().documentLayout().documentSizeChanged.connect(self._fit_text)

    def set_message(self, message: str, *, error: bool) -> None:
        self._error = error
        self.set_symbol(QStyle.StandardPixmap.SP_MessageBoxCritical if error else None)
        if self.text.toPlainText() != message:
            self.text.setPlainText(message)
            self.text.verticalScrollBar().setValue(0)
        self._fit_text(self.text.document().size())

    def _fit_text(self, size: QSizeF) -> None:
        line = self.text.fontMetrics().lineSpacing()
        if not self._compact:
            # The comparison editor scrolls as a whole. Reserve enough space
            # for both previews when the user increases the font size.
            height = min(ceil(size.height()), line * 8) if self._error else line * 2
            self.text.setFixedHeight(height + 2)
            return
        # Choose voices shares the window with the list and its fixed footer.
        height = max(line, min(ceil(size.height()), line * 4))
        self.text.setMinimumHeight(min(2 * line, height) + 2)
        self.text.setMaximumHeight(height + 2)


def voice_preview_progress_label() -> QLabel:
    label = QLabel()
    label.setAccessibleName("Voice preview preparation")
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    label.setWordWrap(True)
    return label


def _read_verified_audio(path: Path, expected_sha256: str | None) -> bytes:
    payload = read_regular_bytes(path)
    if sha256(payload).hexdigest() != expected_sha256:
        raise VoiceAuditionUIError("Voice sample changed after validation")
    return payload


def _read_original(
    service: _VoiceAuditionPreviewer,
    plan: VoicePlan,
    group: VoiceGroup,
    source_id: str,
    cancel_event: Event,
) -> VoiceAuditionReference | None:
    if cancel_event.is_set():
        raise VoiceAuditionCancelled("Original reference request was cancelled")
    if plan.deferred_reference is not None:
        plan, group = plan.deferred_reference(
            plan, group, source_id, for_cloning=False, cancel_event=cancel_event
        )
        source_id = group.source_id
        if cancel_event.is_set():
            raise VoiceAuditionCancelled("Original reference request was cancelled")
    return service.reference_audio(plan, group, source_id)


def _candidate_name(candidate: VoiceCandidate) -> str:
    if candidate.source_id.startswith("preset:"):
        return built_in_speaker_label(candidate.source_id.removeprefix("preset:"))
    return (
        voice_source_label(candidate.source_character)
        or candidate.source_speaker.strip()
        or "Unknown source"
    )


def _resolve_subtitle(
    candidate: VoiceCandidate,
    read_original: Callable[[], VoiceAuditionReference | None],
    cancellation: Event,
    transcriber: ReferenceTranscriber,
) -> str | None:
    def read_audio() -> bytes | None:
        original = read_original()
        return original.payload if original is not None else None

    return resolve_candidate_transcript(
        candidate, read_audio, cancellation=cancellation, transcriber=transcriber
    ).reference_transcript


def _reference_text_parts(candidate: VoiceCandidate) -> tuple[str, str]:
    """Keep the original subtitle and only a distinct spoken transcript."""
    transcript = candidate.reference_transcript or ""
    subtitle = "\n".join(candidate.source_excerpts)
    if transcript and (
        transcript.strip() == subtitle.strip()
        or transcript in candidate.source_excerpts
    ):
        return subtitle, ""
    return subtitle, transcript


_TRANSCRIPTION_LABEL = "Transcription"


class _RecordingText(QWidget):
    """Keep the original caption separate from the words used for cloning."""

    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.heading = QLabel()
        self.body = QLabel()
        self.spoken_heading = QLabel(_TRANSCRIPTION_LABEL)
        self.spoken = QLabel()
        for heading, value in (
            (self.heading, self.body),
            (self.spoken_heading, self.spoken),
        ):
            heading.setProperty("step", True)
            heading.setBuddy(value)
            value.setWordWrap(True)
            value.setTextFormat(Qt.TextFormat.PlainText)
            value.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
                | Qt.TextInteractionFlag.TextSelectableByKeyboard
            )
            value.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            layout.addWidget(heading)
            layout.addWidget(value)
        self.set_words()

    def set_words(
        self, subtitle: str = "", transcript: str = "", *, message: str = ""
    ) -> None:
        heading = (
            "Game subtitle" if subtitle else _TRANSCRIPTION_LABEL if transcript else ""
        )
        self.heading.setText(heading)
        self.heading.setVisible(bool(heading))
        self.body.setText(subtitle or transcript or message)
        extra = transcript if subtitle else ""
        self.spoken_heading.setVisible(bool(extra))
        self.spoken.setText(extra)
        self.spoken.setVisible(bool(extra))
        self.setVisible(bool(self.body.text()))


_REFERENCE_SEARCH_ROLE = Qt.ItemDataRole.UserRole + 2
_REFERENCE_STATUS_ICON_ROLE = Qt.ItemDataRole.UserRole + 3


class ReferenceColumn(IntEnum):
    STATUS = 0
    NUMBER = 1
    SOURCE = 2
    TEXT = 3
    LENGTH = 4
    PLAY = 5
    PREVIEW = 6


_RECORDING_ACTIONS = (ReferenceColumn.PLAY, ReferenceColumn.PREVIEW)


class _RecordingFilter(QSortFilterProxyModel):
    """Keep the saved recording in the inventory but display it only in its pin."""

    pinned_row: int | None = None

    def pin(self, row: int | None) -> None:
        if self.pinned_row == row:
            return
        self.beginFilterChange()
        self.pinned_row = row
        self.endFilterChange(QSortFilterProxyModel.Direction.Rows)

    def filterAcceptsRow(
        self, source_row: int, source_parent: QModelIndex | QPersistentModelIndex
    ) -> bool:
        return source_row != self.pinned_row and super().filterAcceptsRow(
            source_row, source_parent
        )


class _RecordingTitle(QPushButton):
    """Select the saved recording without making long subtitles widen the list."""

    def __init__(self) -> None:
        super().__init__()
        self._title = ""
        self.setAutoDefault(False)
        self.setFlat(True)
        self.setProperty("recordingTitle", True)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def set_title(self, text: str) -> None:
        self._title = " ".join(text.splitlines())
        self.setAccessibleName(f"Current voice, {self._title}")
        self._fit()

    def _fit(self) -> None:
        title = self.fontMetrics().elidedText(
            self._title, Qt.TextElideMode.ElideRight, max(0, self.width() - 12)
        )
        self.setText(title.replace("&", "&&"))
        self.setToolTip(self._title if title != self._title else "")

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit()


_PREVIEW_STATUS = {
    "Queued": ("clock", "Preview queued"),
    "Preparing": ("refresh-cw", "Preparing preview"),
    "Ready": ("check", "Preview ready"),
    "Preparation failed": ("x", "Preview failed"),
}


class _RecordingTable(QTableView):
    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        # Opening the voice source controls can leave only one row visible.
        if (
            event.size().height() < event.oldSize().height()
            and self.currentIndex().isValid()
        ):
            self.scrollTo(self.currentIndex())


class _ReferenceTextDelegate(QStyledItemDelegate):
    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        # QTableView paints rectangular cells independently of its rounded frame.
        # Round only the outside ends so the selected row reads as one surface.
        if (
            index.column() not in (ReferenceColumn.PLAY, ReferenceColumn.LENGTH)
            or not option.state & QStyle.StateFlag.State_Selected
        ):
            super().paint(painter, option, index)
            return
        bounds = QRectF(option.rect)
        if index.column() == ReferenceColumn.PLAY:
            bounds.adjust(0, 0, 8, 0)
        else:
            bounds.adjust(-8, 0, 0, 0)
        path = QPainterPath()
        path.addRoundedRect(bounds, 7, 7)
        painter.save()
        # The style can prefill the row before invoking the cell delegate.
        painter.fillRect(option.rect, option.palette.base())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setClipPath(path, Qt.ClipOperation.IntersectClip)
        super().paint(painter, option, index)
        painter.restore()

    def sizeHint(
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> QSize:
        size = super().sizeHint(option, index)
        if index.column() == ReferenceColumn.LENGTH:
            # Leave room for the end of the rounded selection even after a font change.
            size.setWidth(size.width() + 12)
        return size

    def helpEvent(
        self,
        event: QHelpEvent,
        view: QAbstractItemView,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> bool:
        if (
            event.type() != QEvent.Type.ToolTip
            or index.column() in (ReferenceColumn.STATUS, *_RECORDING_ACTIONS)
            and index.data(Qt.ItemDataRole.ToolTipRole)
        ):
            return super().helpEvent(event, view, option, index)
        text_index = index.sibling(index.row(), ReferenceColumn.TEXT)
        text = text_index.data(Qt.ItemDataRole.ToolTipRole)
        cell = view.visualRect(text_index)
        size = self.sizeHint(option, text_index)
        if not text or (
            size.width() <= cell.width() and size.height() <= cell.height()
        ):
            QToolTip.hideText()
            return True

        transcript = escape(text).replace("\n", "<br>")
        QToolTip.showText(
            event.globalPos(),
            f'<table width="400" cellspacing="0"><tr><td>{transcript}</td></tr></table>',
            view.viewport(),
            view.visualRect(index),
        )
        return True


class VoiceAuditionPanel(QGroupBox):
    _queued_preview_request: _PreviewRequest | None

    completed = Signal()
    cancelled = Signal()
    saveFailed = Signal()
    activeChanged = Signal(bool)
    selectionChanged = Signal()
    beforeSave = Signal(object)

    def __init__(
        self,
        decisions: _VoiceDecisionRecorder,
        *,
        preview_service: _VoiceAuditionPreviewer | None = None,
        thread_pool: QThreadPool | None = None,
        player: _PreviewPlayer | None = None,
        model_setup: ModelSetup | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("candidate", True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.decisions = decisions
        self._owns_preview_service = preview_service is None
        self.preview_service: _VoiceAuditionPreviewer = (
            preview_service or _preview_service_factory()
        )
        self.player: _PreviewPlayer | None = player
        self.model_setup = model_setup
        self.playback_guard: Callable[[], None] | None = None
        self.can_save_selection: Callable[[], bool] | None = None
        self._save_actions_enabled = True
        self.before_playback: Callable[[Callable[[], None]], None] | None = None
        self._playback_request_serial = 0
        self._plan: VoicePlan | None = None
        self._group: VoiceGroup | None = None
        self._candidate_offset = 0
        self._candidate_entries: tuple[CandidateEntry, ...] = ()
        self._selected_reference_cache_only = False
        self._initialize_preview_state(thread_pool)
        self._sample_text: str | None = None
        self._pending_decisions: list[PendingDecision] = []
        self._save_succeeded = False
        self._cancel_requested = False
        self._terminal_emitted = False
        self._shutdown_requested = False
        self._policy_choice: tuple[str, str] | None = None
        self._playing_source: str | None = None
        self._current_voice: tuple[VoicePlan, VoiceGroup, VoiceCandidate] | None = None
        self._current_original_reference_sha256s: tuple[str, ...] | None = None
        self._current_original_reference_source_id: str | None = None
        self._current_is_fallback = False
        self._current_playback_guard: Callable[[], None] | None = None
        self._current_previews: dict[str | None, _PreviewAudio] = {}
        self._original_request: (
            tuple[VoicePlan, VoiceGroup, VoiceCandidate, bool] | None
        ) = None
        self._original_cancel = Event()

        self.candidate_voice_label = QLabel()
        self.candidate_voice_label.setTextFormat(Qt.TextFormat.PlainText)
        self.candidate_voice_label.setWordWrap(True)
        self.candidate_voice_label.setAccessibleName("New voice for comparison")
        self.candidate_voice_label.hide()
        self._initialize_selectors()

        self._build_preview()
        self.a_box = self._build_original_reference()
        self.current_voice_box = self._build_current_voice()
        self.a_use = QPushButton("Save")
        self.a_use.setProperty("mainAction", True)
        set_action_icon(self.a_use, "check")
        self.a_use.setAccessibleName("Use selected character voice")
        self.a_use.setAutoDefault(False)
        self.a_use.clicked.connect(self.use_a)
        self.retry_save_button = QPushButton("Retry saving choices")
        set_action_icon(self.retry_save_button, "refresh-cw")
        self.retry_save_button.clicked.connect(self._start_save)
        self.retry_save_button.setVisible(False)
        self.outcome_actions = QHBoxLayout()
        self._progress_hint = ""
        self._playback_progress = ""
        self._preview_progress = ""
        self.preview_progress = voice_preview_progress_label()
        self.preview_progress.hide()
        self.outcome_actions.addWidget(self.preview_progress, 1)
        self.outcome_actions.addWidget(self.retry_save_button)
        self.outcome_actions.addWidget(self.a_use)

        self.messages = QWidget()
        messages_layout = QHBoxLayout(self.messages)
        messages_layout.setContentsMargins(0, 0, 0, 0)
        self._current_notice = VoicePreviewNotice("Current voice preview status")
        self._candidate_notice = VoicePreviewNotice("Voice preview status")
        self.current_status = self._current_notice.text
        self.status = self._candidate_notice.text
        for notice in (self._current_notice, self._candidate_notice):
            messages_layout.addWidget(notice, 1, Qt.AlignmentFlag.AlignTop)
        self.current_status.textChanged.connect(self._refresh_messages)
        self.status.textChanged.connect(self._refresh_messages)
        self._refresh_messages()

        self._build_layout()
        self._text_refresh_timer = QTimer(self, singleShot=True, interval=150)
        self._text_refresh_timer.timeout.connect(self._refresh_sample_previews)
        self._connect_player()
        for runner in (self.preview_runner, self.original_runner, self.decision_runner):
            runner.activeChanged.connect(
                lambda _active: self.activeChanged.emit(self.active)
            )
        self.setVisible(False)

    def _build_layout(self) -> None:
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self.phrase_box)
        layout.addWidget(self.reference_browser)
        self.candidate_recording = self._add_recording_header(
            layout, self.candidate_voice_label
        )
        layout.addLayout(self._listen_actions(self.a_original, self.a_play))
        self.a_original.setFont(self.current_original.font())
        self.a_play.setFont(self.current_play.font())
        layout.addWidget(self.a_box)
        layout.addWidget(self.current_voice_box)
        layout.addWidget(self.messages)
        layout.addLayout(self.outcome_actions)
        self.setTitle("New voice")
        self.a_box.setContentsMargins(0, 0, 0, 0)
        for compact_layout in (layout, self.a_box.layout()):
            assert compact_layout is not None
            compact_layout.setContentsMargins(0, 0, 0, 0)
            compact_layout.setSpacing(4)
        for box in (self.phrase_box, self.current_voice_box, self):
            box.setFlat(False)
            if box is not self.phrase_box:
                box.setSizePolicy(
                    QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
                )
            # Keep the group title weight from propagating to body controls.
            for child in box.findChildren(
                QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly
            ):
                child_font = child.font()
                child_font.setBold(child_font.bold())
                child.setFont(child_font)
            title_font = box.font()
            title_font.setBold(True)
            box.setFont(title_font)
            box_layout = box.layout()
            assert box_layout is not None
            box_layout.setContentsMargins(11, 10, 11, 11)
            box_layout.setSpacing(8)
        self.a_box.setContentsMargins(0, 0, 0, 0)
        for widget in (
            self.a_play,
            self.a_original,
            self.preview_text,
            self.reference_transcript,
        ):
            widget.installEventFilter(self)
        self._size_transient_controls()

    def _build_original_reference(self) -> QWidget:
        box = QWidget()
        box.setAccessibleName("Voice sample")
        self.candidate_text = _RecordingText()
        self.a_original = QPushButton("Original")
        set_action_icon(self.a_original, "play")
        self.a_original.setAccessibleName("Play original reference")
        self.a_original.clicked.connect(self._play_original)
        candidate_layout = QVBoxLayout(box)
        candidate_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        candidate_layout.addWidget(self.candidate_text)
        self.add_reference_transcript = QPushButton("Add transcription (optional)…")
        self.add_reference_transcript.setAutoDefault(False)
        self.add_reference_transcript.clicked.connect(self._open_reference_transcript)
        candidate_layout.addWidget(
            self.add_reference_transcript, alignment=Qt.AlignmentFlag.AlignLeft
        )
        self.reference_transcript_label = QLabel(_TRANSCRIPTION_LABEL)
        self.reference_transcript_label.setProperty("step", True)
        self.reference_transcript_label.setWordWrap(True)
        self.reference_transcript = QPlainTextEdit(tabChangesFocus=True)
        self.reference_transcript_label.setBuddy(self.reference_transcript)
        self.reference_transcript.setAccessibleName(_TRANSCRIPTION_LABEL)
        self.reference_transcript.setPlaceholderText(
            "Enter the words you hear in Original"
        )
        self.reference_transcript.setWordWrapMode(
            QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere
        )
        self.reference_transcript.setToolTip("Match the words you hear in Original.")
        self.reference_transcript.textChanged.connect(self._reference_transcript_edited)
        transcript_actions = QHBoxLayout()
        transcript_actions.addWidget(self.reference_transcript_label, 1)
        self.subtitle_action = QPushButton()
        self.subtitle_action.setAutoDefault(False)
        self.subtitle_action.setProperty("transport", True)
        self.subtitle_action.clicked.connect(self._toggle_subtitle_edit)
        transcript_actions.addWidget(self.subtitle_action)
        # A row with both controls hidden must not cap the text column at zero.
        transcript_actions.addStretch()
        candidate_layout.addLayout(transcript_actions)
        candidate_layout.addWidget(self.reference_transcript)
        self.transcript_hint = QLabel()
        self.transcript_hint.setWordWrap(True)
        candidate_layout.addWidget(self.transcript_hint)
        return box

    def _build_preview(self) -> None:
        self._game_phrases: tuple[str, ...] = ()
        self.preview_text = QPlainTextEdit(tabChangesFocus=True)
        self.preview_text.setProperty("phrase", True)
        self.preview_text.setAccessibleName("Text for the generated voice preview")
        self.preview_text.setPlaceholderText("Type a phrase to hear this voice")
        self.preview_text.setWordWrapMode(
            QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere
        )
        self.preview_text.textChanged.connect(self._preview_text_edited)
        self.game_phrase_button = QPushButton("Game phrase")
        set_action_icon(self.game_phrase_button, "refresh-cw")
        self.game_phrase_button.setAutoDefault(False)
        self.game_phrase_button.setAccessibleName("Insert next game phrase")
        self.game_phrase_button.setToolTip("Insert the next game phrase for preview")
        self.game_phrase_button.clicked.connect(self._insert_game_phrase)
        self.a_play = QPushButton("Preview")
        self.a_play.setAutoDefault(False)
        set_action_icon(self.a_play, "play")
        self.a_play.setMinimumWidth(self.a_play.sizeHint().width())
        self.a_play.setAccessibleName("Play voice preview")
        self.a_play.clicked.connect(self.play_a)
        self.phrase_box = QGroupBox("Preview phrase")
        self.phrase_box.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum
        )
        phrase_layout = QVBoxLayout(self.phrase_box)
        phrase_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        phrase_row = QHBoxLayout()
        phrase_row.setSpacing(8)
        phrase_row.addWidget(self.preview_text, 1)
        self.game_phrase_button.setSizePolicy(
            QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Minimum
        )
        phrase_row.addWidget(self.game_phrase_button)
        phrase_layout.addLayout(phrase_row)

    @staticmethod
    def _listen_actions(original: QPushButton, preview: QPushButton) -> QHBoxLayout:
        row = QHBoxLayout()
        for button in (original, preview):
            button.setProperty("transport", True)
        row.addWidget(original, 1)
        row.addWidget(preview, 1)
        return row

    @staticmethod
    def _add_recording_header(layout: QVBoxLayout, name: QLabel) -> QLabel:
        identity = QHBoxLayout()
        identity.addWidget(name, 1)
        details = QLabel()
        details.setProperty("recordingDetails", True)
        details.hide()
        identity.addWidget(details)
        layout.addLayout(identity)
        return details

    def _build_current_voice(self) -> QGroupBox:
        box = QGroupBox("Current voice")
        box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        layout = QVBoxLayout(box)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.current_voice_label = QLabel()
        self.current_voice_label.setTextFormat(Qt.TextFormat.PlainText)
        self.current_voice_label.setWordWrap(True)
        self.current_text = _RecordingText()
        self.current_original = QPushButton("Original")
        set_action_icon(self.current_original, "play")
        self.current_original.setAccessibleName("Play current voice original reference")
        self.current_original.clicked.connect(
            lambda: self._play_original(current_voice=True)
        )
        self.current_play = QPushButton("Preview")
        self.current_play.setAutoDefault(False)
        set_action_icon(self.current_play, "play")
        self.current_play.setAccessibleName("Play current voice preview")
        self.current_play.clicked.connect(self.play_current)
        self.current_recording = self._add_recording_header(
            layout, self.current_voice_label
        )
        layout.addLayout(self._listen_actions(self.current_original, self.current_play))
        layout.addWidget(self.current_text)
        box.hide()
        return box

    def set_current_voice(
        self,
        plan: VoicePlan | None,
        label: str,
        *,
        recording_label: str = "Current",
        narrator_fallback: bool = False,
        playback_guard: Callable[[], None] | None = None,
        original_reference_sha256s: tuple[str, ...] | None = None,
        original_reference_source_id: str | None = None,
        error: str | None = None,
    ) -> None:
        self.candidate_voice_label.setVisible(
            bool(self._candidate_entries or self._policy_choice)
        )
        self.setTitle("New voice")
        self._cancel_preview_request()
        self._stop_player()
        self._current_voice = None
        self._current_recording_label = recording_label
        self._current_is_fallback = narrator_fallback
        self._current_original_reference_sha256s = original_reference_sha256s
        self._current_original_reference_source_id = original_reference_source_id
        self._current_previews.clear()
        self._current_playback_guard = playback_guard
        self._set_playback_status("", current_voice=True)
        self.current_voice_label.setText(label)
        self.current_voice_label.setToolTip(label)
        self.current_text.set_words(message=error or "No current voice is available.")
        if plan is not None and not error:
            if len(plan.groups) != 1:
                raise VoiceAuditionUIError(
                    "Current voice plan must contain one character"
                )
            group = plan.groups[0]
            candidates = (*group.candidate_inventory, *group.candidates)
            if group.narrator_candidate is not None:
                candidates += (group.narrator_candidate,)
            candidate = next(
                (item for item in candidates if item.source_id == group.source_id), None
            )
            if candidate is None:
                raise VoiceAuditionUIError("Current voice plan has no resolved source")
            self._current_voice = plan, group, candidate
            self.current_voice_label.setText(_candidate_name(candidate))
            if self._sample_text is None:
                self._sample_text = voice_sample_text(
                    group.sample_text, plan.synthesis_backend
                ).strip() or (
                    COMPARISON_PREVIEW_TEXT
                    if plan.synthesis_language in {None, "en", "English"}
                    else ""
                )
                with QSignalBlocker(self.preview_text):
                    self.preview_text.setPlainText(self._sample_text)
            self.current_text.set_words(
                *_reference_text_parts(candidate),
                message="Transcript unavailable. Use Original to listen to the recording."
                if candidate.reference_sha256s
                else "",
            )
        self._refresh_saved_reference()
        if self._candidate_entries:
            self._refresh_reference_state()
        self._refresh_current_actions()
        self.refresh_save_action()

    def _refresh_current_actions(self) -> None:
        enabled = bool(self._current_voice) and not (
            self._shutdown_requested
            or self._cancel_requested
            or self.decision_runner.active
        )
        self.current_play.setEnabled(enabled and bool(self._sample_text))
        has_reference = bool(
            self._current_voice and self._current_voice[2].reference_sha256s
        )
        self.current_original.setVisible(has_reference)
        self.current_original.setEnabled(enabled and has_reference)
        self.pinned_original.setVisible(has_reference)
        self.pinned_original.setEnabled(self.current_original.isEnabled())
        self.pinned_preview.setEnabled(self.current_play.isEnabled())

    def _set_playback_status(
        self, message: str, *, current_voice: bool = False, error: bool = False
    ) -> None:
        box = self.current_voice_box if current_voice else self
        box.setToolTip(preview_tooltip(message))
        box.setAccessibleDescription(message)
        if current_voice:
            self._current_notice.set_message(message if error else "", error=error)
        else:
            self._set_status(message if error else "", error=error)

    def play_current(self) -> None:
        request = self._queued_preview_request or self._preview_request
        if (
            self._playing_source == "current-preview"
            or self._pending_playback_source == "current-preview"
            or request is not None
            and request.current_voice
            and not request.cancellation.is_set()
        ):
            self.stop_playback(explicit=True)
            return
        if self._current_voice is None or not self.current_play.isEnabled():
            return
        self._request_playback(self._start_current_preview, source="current-preview")

    def _start_current_preview(self) -> None:
        assert self._current_voice is not None
        self._stop_player()
        preview = self._current_ready_preview()
        self._cancel_preview_request()
        if preview is not None:
            self._play_preview(preview, current_voice=True)
            return
        plan, group, candidate = self._current_voice
        if self.model_setup and not self.model_setup.is_ready_for_use(
            plan.synthesis_backend, model_name=plan.synthesis_model
        ):
            self.model_setup.open_catalog()
            return
        request = _PreviewRequest(
            plan, group, candidate, self._sample_text, VoiceAuditionCancellation(), True
        )
        if self.preview_runner.active:
            self._queued_preview_request = request
            self._set_playback_status(
                "Stopping the previous preview; the current voice will play next.",
                current_voice=True,
            )
            self._set_playing_source(self._playing_source)
        else:
            self._launch_preview_request(request)

    def _current_ready_preview(self) -> _PreviewAudio | None:
        if self._current_voice is None:
            return None
        if getattr(self.preview_service, "supports_prefetch", False) is True:
            plan, group, candidate = self._current_voice
            return cast(_PrefetchVoiceAuditionPreviewer, self.preview_service).peek(
                plan,
                group,
                candidate.source_id,
                text=self._sample_text,
                revalidate=False,
            )
        return self._current_previews.get(self._sample_text)

    def _set_status(self, message: str, *, error: bool = False) -> None:
        self._candidate_notice.set_message(message, error=error)

    def _refresh_messages(self) -> None:
        for status, notice in (
            (self.current_status, self._current_notice),
            (self.status, self._candidate_notice),
        ):
            visible = bool(status.toPlainText())
            status.setVisible(visible)
            notice.setVisible(visible)
        self.messages.setVisible(
            not self.current_status.isHidden() or not self.status.isHidden()
        )

    def _initialize_selectors(self) -> None:
        self.reference_browser = QWidget(self)
        self.reference_browser.setAccessibleName("Voice references")
        layout = QVBoxLayout(self.reference_browser)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.reference_search = QLineEdit()
        self.reference_search.setPlaceholderText("Search")
        self.reference_search.setAccessibleName("Search voice references")
        self.reference_search.setClearButtonEnabled(True)
        self.recording_toolbar = QHBoxLayout()
        layout.addLayout(self.recording_toolbar)
        recording_tools = self.recording_toolbar
        recording_tools.setSpacing(8)
        recording_tools.addWidget(self.reference_search, 1)
        self.sort_recordings = QPushButton()
        self.sort_recordings.setAutoDefault(False)
        self.sort_recordings.setAccessibleName("Sort recordings")
        set_action_icon(self.sort_recordings, "chevrons-up-down")
        recording_tools.addWidget(self.sort_recordings)
        self.reference_model = QStandardItemModel(0, len(ReferenceColumn), self)
        self.reference_model.setHorizontalHeaderLabels(
            ("", "Ref", "Source", "Text", "Length", "Play", "Preview")
        )
        status_header = self.reference_model.horizontalHeaderItem(
            ReferenceColumn.STATUS
        )
        status_header.setToolTip("Preview status")
        status_header.setData("Preview status", Qt.ItemDataRole.AccessibleTextRole)
        self.reference_model.horizontalHeaderItem(ReferenceColumn.TEXT).setToolTip(
            "Game subtitles show the script and can differ from the recording."
        )
        self.reference_proxy = _RecordingFilter(self)
        self.reference_proxy.setSourceModel(self.reference_model)
        self.reference_proxy.setFilterKeyColumn(ReferenceColumn.NUMBER)
        self.reference_proxy.setFilterRole(_REFERENCE_SEARCH_ROLE)
        self.reference_proxy.setFilterCaseSensitivity(
            Qt.CaseSensitivity.CaseInsensitive
        )
        self.reference_proxy.setSortRole(Qt.ItemDataRole.UserRole + 1)
        self.reference_table = _RecordingTable()
        self.reference_table.setProperty("voiceReferences", True)
        self.reference_table.setAccessibleName("Voice references")
        self.reference_table.setModel(self.reference_proxy)
        self.reference_table.setIconSize(QSize(16, 16))
        self.reference_table.setVerticalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.reference_table.setHorizontalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.reference_table.setItemDelegate(
            _ReferenceTextDelegate(self.reference_table)
        )
        self.reference_table.setShowGrid(False)
        self.reference_table.setAlternatingRowColors(False)
        self.reference_table.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        self.reference_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.reference_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.reference_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.reference_table.setWordWrap(False)
        self.reference_table.verticalHeader().hide()
        header = self.reference_table.horizontalHeader()
        header.hide()
        header.moveSection(ReferenceColumn.PLAY, 0)
        header.moveSection(
            header.visualIndex(ReferenceColumn.STATUS), ReferenceColumn.LENGTH
        )
        header.moveSection(header.visualIndex(ReferenceColumn.PREVIEW), 1)
        for column in _RECORDING_ACTIONS:
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
            header.resizeSection(column, 36)
        header.setSectionResizeMode(
            ReferenceColumn.STATUS, QHeaderView.ResizeMode.Fixed
        )
        header.resizeSection(ReferenceColumn.STATUS, 28)
        header.setSectionResizeMode(
            ReferenceColumn.NUMBER, QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(
            ReferenceColumn.SOURCE, QHeaderView.ResizeMode.Interactive
        )
        header.resizeSection(ReferenceColumn.SOURCE, 128)
        header.setSectionResizeMode(
            ReferenceColumn.TEXT, QHeaderView.ResizeMode.Stretch
        )
        header.setSectionResizeMode(
            ReferenceColumn.LENGTH, QHeaderView.ResizeMode.ResizeToContents
        )
        self._build_recording_sort()
        self.reference_table.selectionModel().currentChanged.connect(
            self._reference_row_selected
        )
        self.reference_search.textChanged.connect(self._filter_references)
        self.reference_search.returnPressed.connect(self._focus_first_match)
        self.reference_table.clicked.connect(self._recording_clicked)
        self.reference_table.doubleClicked.connect(self._recording_double_clicked)
        self.reference_table.setAccessibleDescription(
            "Enter plays the original. Shift+Enter previews the phrase with this voice."
        )
        self.recording_results = QWidget()
        results_layout = QVBoxLayout(self.recording_results)
        results_layout.setContentsMargins(0, 0, 0, 0)
        results_layout.setSpacing(6)
        layout.addWidget(self.recording_results, 1)
        self.pinned_recording = self._build_pinned_recording()
        results_layout.addWidget(self.pinned_recording)
        results_layout.addWidget(self.reference_table, 1)
        self.no_recordings = QLabel("Clear the search to see all recordings.")
        self.no_recordings.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.no_recordings.setWordWrap(True)
        self.no_recordings.hide()
        results_layout.addWidget(self.no_recordings, 1)
        self._refresh_reference_icons()
        self.reference_table.installEventFilter(self)
        self.reference_proxy.rowsInserted.connect(self._show_search_results)
        self.reference_proxy.rowsRemoved.connect(self._show_search_results)

    def _build_pinned_recording(self) -> QFrame:
        pin = QFrame()
        pin.setProperty("pinnedRecording", True)
        pin.setAccessibleName("Current voice")
        row = QHBoxLayout(pin)
        row.setContentsMargins(5, 4, 5, 4)
        row.setSpacing(0)
        self.pinned_original = QPushButton()
        self.pinned_preview = QPushButton()
        for button in (self.pinned_original, self.pinned_preview):
            button.setAutoDefault(False)
            button.setFlat(True)
            button.setProperty("iconOnly", True)
            button.setFixedSize(36, 34)
            row.addWidget(button)
        self.pinned_original.clicked.connect(
            lambda: self._play_original(current_voice=True)
        )
        self.pinned_preview.clicked.connect(self.play_current)
        self.select_current = _RecordingTitle()
        self.select_current.clicked.connect(self._select_current_reference)
        self.pinned_number = QLabel()
        self.pinned_number.setContentsMargins(9, 0, 0, 0)
        self.pinned_duration = QLabel()
        self.pinned_duration.setContentsMargins(9, 0, 0, 0)
        header = self.reference_table.horizontalHeader()
        header.sectionResized.connect(self._align_pin)
        self.reference_table.verticalScrollBar().rangeChanged.connect(self._align_pin)
        self._align_pin()
        row.addWidget(self.pinned_number)
        row.addWidget(self.select_current, 1)
        badge = QLabel("Current")
        badge.setProperty("recordingDetails", True)
        row.addWidget(badge)
        row.addSpacing(10)
        row.addWidget(self.pinned_duration)
        pin.hide()
        return pin

    def _align_pin(self) -> None:
        table = self.reference_table
        self.pinned_number.setFixedWidth(table.columnWidth(ReferenceColumn.NUMBER))
        scroll = table.verticalScrollBar()
        gutter = scroll.sizeHint().width() if scroll.maximum() else 0
        self.pinned_duration.setFixedWidth(
            table.columnWidth(ReferenceColumn.LENGTH) + gutter
        )

    def _build_recording_sort(self) -> None:
        menu = QMenu(self.sort_recordings)
        order = QActionGroup(menu)
        for title, column, descending in (
            ("Recording order", ReferenceColumn.NUMBER, False),
            ("Reverse recording order", ReferenceColumn.NUMBER, True),
            ("Shortest first", ReferenceColumn.LENGTH, False),
            ("Longest first", ReferenceColumn.LENGTH, True),
            ("Text A-Z", ReferenceColumn.TEXT, False),
            ("Text Z-A", ReferenceColumn.TEXT, True),
            ("Source A-Z", ReferenceColumn.SOURCE, False),
            ("Source Z-A", ReferenceColumn.SOURCE, True),
        ):
            action = menu.addAction(title)
            action.setCheckable(True)
            order.addAction(action)
            action.setData((column, descending))
        self.sort_recordings.setMenu(menu)
        order.triggered.connect(self._sort_recordings)
        order.actions()[0].trigger()

    def _sort_recordings(self, action: QAction) -> None:
        column, descending = action.data()
        self.reference_table.sortByColumn(
            column,
            Qt.SortOrder.DescendingOrder if descending else Qt.SortOrder.AscendingOrder,
        )
        self.sort_recordings.setToolTip(f"Sort recordings\n{action.text()}")

    def _recording_clicked(self, index: QModelIndex) -> None:
        if index.column() in _RECORDING_ACTIONS:
            self._listen_to_reference(
                index, preview=index.column() == ReferenceColumn.PREVIEW
            )

    def _recording_double_clicked(self, index: QModelIndex) -> None:
        if index.column() not in _RECORDING_ACTIONS:
            self._listen_to_reference(index)

    def _refresh_reference_icons(self) -> None:
        self._reference_status_icons = {
            name: action_icon(name, self.reference_table.palette())
            for name in (
                "clock",
                "refresh-cw",
                "check",
                "x",
                "save",
                "play",
                "audio-lines",
                "square",
            )
        }
        for row in range(self.reference_model.rowCount()):
            for column in (ReferenceColumn.STATUS, *_RECORDING_ACTIONS):
                item = self.reference_model.item(row, column)
                name = item.data(_REFERENCE_STATUS_ICON_ROLE)
                item.setIcon(self._reference_status_icons[name] if name else QIcon())

    @staticmethod
    def _recording_action(state: str, *, preview: bool) -> tuple[str, str]:
        return {
            "idle": ("audio-lines", "Preview") if preview else ("play", "Play"),
            "preparing": ("refresh-cw", "Cancel"),
            "playing": ("square", "Stop"),
        }[state]

    def _update_recording_actions(
        self, row: int, original: str = "idle", preview: str = "idle"
    ) -> None:
        for column, state in (
            (ReferenceColumn.PLAY, original),
            (ReferenceColumn.PREVIEW, preview),
        ):
            is_preview = column == ReferenceColumn.PREVIEW
            if not is_preview and not self._candidate_has_reference(
                self._candidate_entries[row][0]
            ):
                continue
            item = self.reference_model.item(row, column)
            if is_preview:
                item.setEnabled(self.a_play.isEnabled())
            icon, action = self._recording_action(state, preview=is_preview)
            item.setData(icon, _REFERENCE_STATUS_ICON_ROLE)
            item.setIcon(self._reference_status_icons[icon])
            label = f"{action} recording {row + 1}"
            if is_preview:
                label = (
                    f"Preview phrase with recording {row + 1}"
                    if state == "idle"
                    else f"{action} preview for recording {row + 1}"
                )
            item.setData(label, Qt.ItemDataRole.AccessibleTextRole)
            item.setToolTip(label)

    def _update_pinned_actions(self) -> None:
        for button, source, preview in (
            (self.pinned_original, self.current_original, False),
            (self.pinned_preview, self.current_play, True),
        ):
            state = source.property("playbackState") or "idle"
            icon, action = self._recording_action(state, preview=preview)
            set_action_icon(button, icon)
            label = f"{action} current recording"
            if preview:
                label = (
                    "Preview phrase with the current voice"
                    if state == "idle"
                    else f"{action} current voice preview"
                )
            button.setAccessibleName(label)
            button.setToolTip(label)

    def _size_transient_controls(self) -> None:
        self.reference_table.verticalHeader().setDefaultSectionSize(
            max(40, self.reference_table.fontMetrics().height() + 12)
        )
        self.preview_text.setFixedHeight(
            self.preview_text.fontMetrics().lineSpacing() * 2 + 12
        )
        self.reference_transcript.setFixedHeight(
            self.reference_transcript.fontMetrics().lineSpacing() * 4 + 12
        )
        for button in (self.a_play, self.a_original):
            button.setMinimumWidth(button.sizeHint().width())

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            watched is self.reference_table
            and event.type() == QEvent.Type.KeyPress
            and isinstance(event, QKeyEvent)
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        ):
            if not event.isAutoRepeat():
                self._listen_to_reference(
                    self.reference_table.currentIndex(),
                    preview=bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier),
                )
            return True
        if event.type() == QEvent.Type.FontChange:
            self._size_transient_controls()
        elif watched is self.a_play and event.type() == QEvent.Type.EnabledChange:
            for row in range(self.reference_model.rowCount()):
                self.reference_model.item(row, ReferenceColumn.PREVIEW).setEnabled(
                    self.a_play.isEnabled()
                )
        elif (
            watched is self.reference_table
            and event.type() == QEvent.Type.PaletteChange
        ):
            self._refresh_reference_icons()
        return super().eventFilter(watched, event)

    def _initialize_preview_state(self, thread_pool: QThreadPool | None) -> None:
        self._audio_playing = False
        self._stream = PreviewStream(self)
        self._stream.started.connect(
            lambda: self._playback_state_changed(
                QMediaPlayer.PlaybackState.PlayingState
            )
        )
        self._stream.finished.connect(
            lambda: self._playback_state_changed(
                QMediaPlayer.PlaybackState.StoppedState
            )
        )
        self._stream.failed.connect(self._stream_failed)
        self._pending_playback_source: str | None = None
        self.preview_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.preview_runner.finished.connect(self._preview_finished)
        self.preview_runner.progressChanged.connect(self._preview_progress_changed)
        self.original_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.original_runner.finished.connect(self._original_finished)
        self.transcript_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.transcript_runner.finished.connect(self._transcript_finished)
        self._transcript_cancel = Event()
        self._checking_subtitle = False
        self._save_after_transcript = False
        self._transcriber: ReferenceTranscriber | None = None
        self.decision_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.decision_runner.finished.connect(self._decision_finished)
        self._previews: dict[PreviewKey, _PreviewAudio] = {}
        self._preview_errors: dict[PreviewKey, str] = {}
        self._preview_request: _PreviewRequest | None = None
        self._queued_preview_request = None
        self.cache_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.cache_runner.finished.connect(self._cache_finished)
        self._cache_cancel = Event()

    def _refresh_runtime(self) -> None:
        if self._candidate_entries and not (
            self._pending_decisions
            or self._shutdown_requested
            or self._cancel_requested
            or self._terminal_emitted
        ):
            self._refresh_reference_state()

    def _preview_progress_changed(self, message: str) -> None:
        request = self._preview_request
        if request is not None and not request.cancellation.is_set():
            self._set_preview_progress(message)

    def set_progress_hint(self, hint: str) -> None:
        """Share a stable line with the editor hint while a recording loads."""
        self._progress_hint = hint
        self.preview_progress.setWordWrap(False)
        self._refresh_progress()

    def set_playback_progress(self, message: str) -> None:
        self._playback_progress = message
        self._refresh_progress()

    def _set_preview_progress(self, message: str) -> None:
        self._preview_progress = message
        self._refresh_progress()

    def _refresh_progress(self) -> None:
        message = (
            self._playback_progress
            or self._preview_progress
            or ("Checking reference transcript…" if self._checking_subtitle else "")
            or self._progress_hint
        )
        self.preview_progress.setText(
            " ".join(message.split()) if self._progress_hint else message
        )
        self.preview_progress.setToolTip(message)
        self.preview_progress.setVisible(bool(message))

    @property
    def active(self) -> bool:
        return bool(
            self.preview_runner.active
            or self.original_runner.active
            or self.decision_runner.active
        )

    @property
    def current_selection(self) -> tuple[VoicePlan, VoiceGroup, str] | None:
        if self._plan is None or self._pending_decisions:
            return None
        if self._policy_choice is not None:
            return self._plan, self.current_group(), self._policy_choice[0]
        if not self._candidate_entries:
            return None
        return self._plan, self.current_group(), self._current_entry()[1]

    def start_policy(
        self, plan: VoicePlan, *, group_id: str, choice_id: str, label: str
    ) -> None:
        self.start(plan, group_id=group_id, policy_choice=(choice_id, label))

    def start(
        self,
        plan: VoicePlan,
        *,
        group_id: str,
        policy_choice: tuple[str, str] | None = None,
        selected_reference_cache_only: bool = False,
        selected_recording: RecordingIdentity | None = None,
    ) -> None:
        if not isinstance(plan, VoicePlan):
            raise VoiceAuditionUIError("Voice audition plan is invalid")
        groups = tuple(group for group in plan.groups if group.group_id == group_id)
        if len(groups) != 1:
            raise VoiceAuditionUIError("Voice plan must have one matching character")
        if policy_choice is None and any(
            not (group.candidate_inventory or group.candidates)
            and group.narrator_candidate is None
            for group in groups
        ):
            raise VoiceAuditionUIError("This character has no voice to inspect")
        if self._shutdown_requested:
            if self._owns_preview_service:
                self.preview_service = _preview_service_factory()
            elif getattr(self.preview_service, "supports_prefetch", False) is True:
                self.preview_service = cast(
                    _PrefetchVoiceAuditionPreviewer, self.preview_service
                ).new_session()
        self._cancel_preview_request()
        self.preview_runner.cancel()
        self._preview_request = None
        self._plan = plan
        self._policy_choice = policy_choice
        self._selected_reference_cache_only = selected_reference_cache_only
        self._group = groups[0]
        self._pending_decisions = []
        self._preview_errors.clear()
        self._save_succeeded = False
        self._cancel_requested = False
        self._terminal_emitted = False
        self._shutdown_requested = False
        self._save_actions_enabled = True
        self.retry_save_button.setVisible(False)
        self._text_refresh_timer.stop()
        self.setVisible(True)
        self._show_group(selected_recording)

    @property
    def selected_recording_number(self) -> int:
        return self._candidate_offset + 1

    @property
    def selected_recording(self) -> RecordingIdentity | None:
        """Stable recording identity, independent of reference table ordering."""
        if self._policy_choice is not None or not self._candidate_entries:
            return None
        candidate, _choice, narrator = self._current_entry()
        return candidate.source_id, candidate.reference_sha256s, narrator

    def current_group(self) -> VoiceGroup:
        if self._group is None:
            raise VoiceAuditionUIError("No character voice is selected")
        return self._group

    def play_a(self) -> None:
        request = self._queued_preview_request or self._preview_request
        if (
            self._playing_source == "preview"
            or self._pending_playback_source == "preview"
            or request is not None
            and not request.current_voice
            and not request.cancellation.is_set()
        ):
            self.stop_playback(explicit=True)
            return
        if (
            self.decision_runner.active
            or self._cancel_requested
            or not self._candidate_entries
            or not self._sample_text
        ):
            return
        if self._checking_subtitle:
            self._stop_player()
            self._pending_playback_source = "preview"
            self._set_playing_source(None)
            return
        if self.original_runner.active:
            self._stop_player()
        self._request_playback(self._start_candidate_preview, source="preview")

    def _start_candidate_preview(self) -> None:
        candidate, _choice, _narrator = self._current_entry()
        preview = self._ready_preview(candidate)
        if preview is not None:
            self._cancel_preview_request()
            self._set_decision_actions(True)
            self._play_preview(preview)
            return
        plan = self._require_plan()
        if self.model_setup and not self.model_setup.is_ready_for_use(
            plan.synthesis_backend, model_name=plan.synthesis_model
        ):
            self.model_setup.open_catalog()
            self._set_playing_source(self._playing_source)
            return
        request = _PreviewRequest(
            plan,
            self.current_group(),
            candidate,
            self._sample_text,
            VoiceAuditionCancellation(),
        )
        if self.preview_runner.active:
            self._cancel_preview_request()
            self._queued_preview_request = request
            self._set_playback_status(
                "Stopping the previous preview; the selected sample will play next."
            )
            self._set_playing_source(self._playing_source)
            self._refresh_runtime()
            return
        self._launch_preview_request(request)

    def _launch_preview_request(self, request: _PreviewRequest) -> None:
        if not request.current_voice:
            self._preview_errors.pop((request.candidate.source_id, request.text), None)
        self._stop_player()
        self._set_playback_status(
            "Preparing preview; it will play automatically. You can browse other voices.",
            current_voice=request.current_voice,
        )
        self._preview_request = request
        arguments: dict[str, object] = {
            "text": request.text,
            "cancel_event": request.cancellation,
        }
        generate: Callable[..., _PreviewAudio] = self.preview_service.generate
        if streams_preview(request.plan):
            generate = partial(
                generate,
                on_chunk=self._stream.listen(
                    partial(self._begin_stream, request.current_voice)
                ),
            )
        if not request.current_voice and request.plan.deferred_reference is not None:
            generate_resolved = generate

            def generate_deferred(
                plan: VoicePlan,
                group: VoiceGroup,
                source_id: str,
                *,
                text: str | None,
                cancel_event: Event,
                progress: Callable[[str], object],
            ) -> _PreviewAudio:
                if cancel_event.is_set():
                    raise VoiceAuditionCancelled("Voice preview was cancelled")
                assert plan.deferred_reference is not None
                plan, group = plan.deferred_reference(
                    plan, group, source_id, for_cloning=True, cancel_event=cancel_event
                )
                if cancel_event.is_set():
                    raise VoiceAuditionCancelled("Voice preview was cancelled")
                return generate_resolved(
                    plan,
                    group,
                    group.source_id,
                    text=text,
                    cancel_event=cancel_event,
                    progress=progress,
                )

            generate = generate_deferred

        self.preview_runner.start_with_progress(
            generate,
            request.plan,
            request.group,
            request.candidate.source_id,
            **arguments,
        )
        self._set_playing_source(self._playing_source)
        self._refresh_runtime()

    def refresh_save_action(self) -> None:
        selection_can_be_saved = (
            self._save_actions_enabled
            and not self._cancel_requested
            and not self._shutdown_requested
            and not self._terminal_emitted
            and not self._pending_decisions
            and not self._save_after_transcript
            and not self.decision_runner.active
            and self.current_selection is not None
            and (self.can_save_selection is None or self.can_save_selection())
        )
        self.a_use.setEnabled(selection_can_be_saved)

    def use_a(self) -> None:
        self.refresh_save_action()
        selection = self.current_selection
        if self.a_use.isEnabled() and selection is not None:
            if self._checking_subtitle:
                self._stop_player()
                self._save_after_transcript = True
                self.refresh_save_action()
                return
            self._record_choice(selection[2])

    def cancel(self) -> None:
        if self._terminal_emitted:
            return
        if self.decision_runner.active:
            self._set_status("Finishing the voice save before returning...")
            return
        self._cancel_requested = True
        self._text_refresh_timer.stop()
        self._cache_cancel.set()
        self.cache_runner.cancel()
        self._stop_player()
        self._cancel_preview_request(explicit=True)
        if getattr(self.preview_service, "supports_prefetch", False) is True:
            self.preview_service.cancel()
        self._set_decision_actions(False)
        self._set_status("Cancelling voice selection...")
        if not self.active:
            self._emit_cancelled()

    def event(self, event: QEvent) -> bool:
        # A source change explicitly hides the panel even when the list has
        # already hidden its parent comparison cards.
        if event.type() == QEvent.Type.HideToParent:
            self._cancel_transcription()
        if (
            event.type() in (QEvent.Type.Hide, QEvent.Type.HideToParent)
            and self._stream.active
        ):
            self.stop_playback()
        return super().event(event)

    def shutdown(self) -> None:
        self._cancel_transcription()
        self._transcriber = None
        self._stop_player()
        self._shutdown_requested = True
        self.refresh_save_action()
        self._cache_cancel.set()
        self.cache_runner.cancel()
        if getattr(self.preview_service, "supports_prefetch", False) is True:
            self.preview_service.cancel()
        self._text_refresh_timer.stop()
        if self.preview_runner.active:
            self._cancel_preview_request()
            return
        if not self.active:
            self.preview_service.close()

    def _show_group(self, selected_recording: RecordingIdentity | None) -> None:
        self._cancel_transcription()
        previous_source = (
            self._current_entry()[0].source_id if self._candidate_entries else None
        )
        self._candidate_offset = 0
        self._cancel_preview_request()
        self._previews = {}
        group = self.current_group()
        self.reference_browser.setEnabled(True)
        self.recording_results.setEnabled(True)
        self.a_use.show()
        self.phrase_box.show()
        self.a_original.setVisible(self._policy_choice is None)
        self.a_play.setVisible(self._policy_choice is None)
        if self._policy_choice is not None:
            self._candidate_entries = ()
            self.reference_browser.hide()
            self.reference_model.removeRows(0, self.reference_model.rowCount())
            self.a_box.hide()
            _choice, label = self._policy_choice
            self.candidate_voice_label.setText(label)
            self.candidate_voice_label.show()
            self.a_use.setText("Save")
            self.refresh_save_action()
            self._set_status("")
            self._refresh_saved_reference()
            self._refresh_current_actions()
            self.selectionChanged.emit()
            return
        candidates = group.candidate_inventory or group.candidates
        entries: list[CandidateEntry] = [
            (candidate, candidate.source_id, False) for candidate in candidates
        ]
        if group.narrator_candidate is not None:
            entries.append((group.narrator_candidate, default_voice_choice_id, True))
        entries.sort(
            key=lambda entry: (
                entry[0].source_id != group.source_id,
                not is_playable_main_voice_source(
                    entry[0].source_bank, entry[0].source_line_ids
                ),
            )
        )
        # A multi-file candidate's displayed duration is the sum of its clips.
        self._candidate_entries = tuple(
            entry
            for entry in entries
            if entry[0].supports_cloning_with(self._require_plan().synthesis_backend)
            and (
                len(entry[0].reference_sha256s) != 1
                or entry[0].reference_duration_seconds is None
                or not duration_rejection_reason(entry[0].reference_duration_seconds)
            )
        )
        if selected_recording is not None:
            self._candidate_offset = next(
                (
                    index
                    for index, (candidate, _choice, narrator) in enumerate(
                        self._candidate_entries
                    )
                    if (candidate.source_id, candidate.reference_sha256s, narrator)
                    == selected_recording
                ),
                0,
            )
        if (
            self._candidate_entries
            and previous_source != self._current_entry()[0].source_id
            and self._sample_text in self._game_phrases
        ):
            self._sample_text = None
        self._populate_reference_choices()
        self.update_reference_browser_visibility()
        self._show_preview_text(group)
        if not self._candidate_entries:
            for widget in (
                self.reference_browser,
                self.a_box,
                self.candidate_voice_label,
                self.a_original,
                self.a_play,
                self.a_use,
            ):
                widget.hide()
            self.refresh_save_action()
            self._set_status(
                "No usable recordings for this voice. Choose another voice."
            )
            self.selectionChanged.emit()
            return
        self._restore_cached_previews()
        self.reference_table.setEnabled(bool(self._candidate_entries))
        self._show_current_candidate()
        if (
            selected_recording is not None
            and self.selected_recording != selected_recording
        ):
            self._set_status(
                "The recording you compared is no longer available. "
                "Another recording is selected for preview. Your saved voice is unchanged."
            )

    @property
    def reference_source_names(self) -> tuple[str, ...]:
        """Owners of every listed reference, including the narrator fallback."""
        return tuple(
            dict.fromkeys(
                _candidate_name(candidate)
                for candidate, _choice, _narrator in self._candidate_entries
            )
        )

    def update_reference_browser_visibility(self) -> None:
        if self.isHidden():
            # The current voice stays visible while another source is loading.
            self.current_recording.hide()
        # A single recording already has its own Original button and transcript.
        self.reference_browser.setVisible(
            not self.isHidden() and len(self._candidate_entries) > 1
        )

    def _populate_reference_choices(self) -> None:
        table = self.reference_table
        rows_height = (
            len(self._candidate_entries) * table.verticalHeader().defaultSectionSize()
        )
        table.setMinimumHeight(min(200, rows_height + 2 * table.frameWidth()))
        self.reference_search.setToolTip(
            f"Search {len(self._candidate_entries)} recordings by transcript, source or number"
        )
        show_source = len(self.reference_source_names) > 1 or any(
            entry[2] for entry in self._candidate_entries
        )
        table.setColumnHidden(ReferenceColumn.SOURCE, not show_source)
        for action in self.sort_recordings.menu().actions():
            if action.data()[0] == ReferenceColumn.SOURCE:
                if not show_source and action.isChecked():
                    self.sort_recordings.menu().actions()[0].trigger()
                action.setVisible(show_source)

        with QSignalBlocker(self.reference_table.selectionModel()):
            self.reference_proxy.pin(None)
            self.reference_model.removeRows(0, self.reference_model.rowCount())
            for index, (candidate, _choice, narrator) in enumerate(
                self._candidate_entries
            ):
                source = _candidate_name(candidate)
                if narrator:
                    source = f"Narrator fallback - {source}"
                duration = (
                    f"{candidate.reference_duration_seconds:.1f} s"
                    if candidate.reference_duration_seconds is not None
                    else ""
                )
                self.reference_model.appendRow(
                    [
                        QStandardItem(),
                        QStandardItem(str(index + 1)),
                        QStandardItem(source),
                        QStandardItem(),
                        QStandardItem(duration),
                        QStandardItem(),
                        QStandardItem(),
                    ]
                )
                self._update_recording_actions(index)
                self.reference_model.item(index, ReferenceColumn.NUMBER).setData(
                    index, Qt.ItemDataRole.UserRole + 1
                )
                self.reference_model.item(index, ReferenceColumn.SOURCE).setData(
                    source.casefold(), Qt.ItemDataRole.UserRole + 1
                )
                self.reference_model.item(index, ReferenceColumn.LENGTH).setData(
                    candidate.reference_duration_seconds or 0,
                    Qt.ItemDataRole.UserRole + 1,
                )
            self.reference_search.clear()
            self._sync_reference_selection()
        self._refresh_saved_reference()

    def _filter_references(self, text: str) -> None:
        with QSignalBlocker(self.reference_table.selectionModel()):
            self.reference_proxy.setFilterFixedString(text)
            self._sync_reference_selection()

    def _sync_reference_selection(self) -> None:
        selected = self.reference_proxy.mapFromSource(
            self.reference_model.index(self._candidate_offset, ReferenceColumn.NUMBER)
        )
        self.reference_table.setCurrentIndex(selected)
        if not selected.isValid():
            self.reference_table.clearSelection()

    def _show_search_results(self) -> None:
        matches = self.reference_proxy.rowCount()
        self.reference_table.setVisible(bool(matches))
        self.no_recordings.setVisible(not matches)

    def _focus_first_match(self) -> None:
        first = self.reference_proxy.index(0, ReferenceColumn.NUMBER)
        if first.isValid() and self.reference_table.isEnabled():
            self.reference_table.setCurrentIndex(first)
            self.reference_table.setFocus()

    def _listen_to_reference(
        self, index: QModelIndex, *, preview: bool = False
    ) -> None:
        if index.isValid() and self.reference_table.isEnabled():
            row = self.reference_proxy.mapToSource(index).row()
            self.reference_table.setCurrentIndex(index)
            if row == self._candidate_offset:
                (self.a_play if preview else self.a_original).click()

    def _reference_row_selected(
        self, index: QModelIndex, _previous: QModelIndex
    ) -> None:
        if index.isValid():
            self._voice_reference_selected(
                self.reference_proxy.mapToSource(index).row()
            )

    def _current_reference_index(self) -> int | None:
        return next(
            (
                index
                for index, (candidate, *_) in enumerate(self._candidate_entries)
                if self.matches_saved_voice(candidate)
            ),
            None,
        )

    def _select_current_reference(self) -> None:
        row = self._current_reference_index()
        if row is None or not self.reference_table.isEnabled():
            return
        self._voice_reference_selected(row)
        with QSignalBlocker(self.reference_table.selectionModel()):
            self._sync_reference_selection()

    def _show_recording_details(
        self, label: QLabel, candidate: VoiceCandidate | None, row: int | None
    ) -> None:
        if candidate is None or self.isHidden():
            label.clear()
            label.hide()
            return
        text = f"Ref {row + 1}" if row is not None else self._current_recording_label
        duration = candidate.reference_duration_seconds
        if duration is None and row is not None:
            duration = self._candidate_entries[row][0].reference_duration_seconds
        if duration is not None:
            text += f" ({duration:.1f} s)"
        label.setText(text)
        label.show()

    @property
    def has_current_voice(self) -> bool:
        return self._current_voice is not None

    def matches_saved_voice(self, candidate: VoiceCandidate) -> bool:
        if self._current_voice is None:
            return False
        saved = self._current_voice[2]
        backend = self._current_voice[0].synthesis_backend
        same_recording = candidate.reference_sha256s in (
            saved.reference_sha256s,
            self._current_original_reference_sha256s,
        ) and (
            bool(candidate.reference_sha256s)
            and backend != "coqui-xtts"
            or candidate.source_speaker == saved.source_speaker
        )
        # A deferred game reference identifies the indexed recording before WAV decoding.
        same_deferred_recording = (
            not candidate.reference_sha256s
            and bool(saved.reference_sha256s)
            and self._plan is not None
            and self._plan.deferred_reference is not None
            and candidate.source_id == self._current_original_reference_source_id
        )
        return (same_recording or same_deferred_recording) and (
            backend not in TRANSCRIPT_BACKENDS
            or (candidate.reference_transcript or "").strip()
            == (saved.reference_transcript or "").strip()
        )

    def _refresh_saved_reference(self) -> None:
        current_row = self._current_reference_index()
        saved = self._current_voice[2] if self._current_voice else None
        self._show_recording_details(
            self.current_recording,
            saved if saved and saved.reference_sha256s else None,
            current_row,
        )
        selected = self._current_entry()[0] if self._candidate_entries else None
        self._show_recording_details(
            self.candidate_recording,
            selected if selected and self._candidate_has_reference(selected) else None,
            self._candidate_offset,
        )
        same_voice = selected is not None and self.matches_saved_voice(selected)
        same_settings = (
            self._plan is not None
            and self._current_voice is not None
            and preview_settings(self._plan) == preview_settings(self._current_voice[0])
        )
        self._refresh_pin(saved, current_row, same_settings)
        same_preview = same_voice and same_settings
        self.current_voice_box.setVisible(not same_preview)
        self.setTitle("Current voice" if same_preview else "New voice")
        self.candidate_voice_label.setAccessibleName(
            "Current voice" if same_preview else "New voice for comparison"
        )

    def _refresh_pin(
        self, saved: VoiceCandidate | None, row: int | None, same_settings: bool
    ) -> None:
        browsing = len(self._candidate_entries) > 1
        # A change in model or narrator policy is a real choice even for the same WAV.
        duplicate = (
            browsing
            and row is not None
            and same_settings
            and not self._current_is_fallback
            and not self._candidate_entries[row][2]
        )
        pinned = row if duplicate else None
        if pinned != self.reference_proxy.pinned_row:
            with QSignalBlocker(self.reference_table.selectionModel()):
                self.reference_proxy.pin(pinned)
                self._sync_reference_selection()
        self.pinned_recording.setVisible(browsing and saved is not None)
        if saved is None or not browsing:
            return
        candidate = self._candidate_entries[row][0] if row is not None else saved
        subtitle, transcript = _reference_text_parts(candidate)
        self.select_current.set_title(
            subtitle or transcript or self.current_voice_label.text()
        )
        self.select_current.setEnabled(row is not None)
        self.pinned_number.setText(str(row + 1) if row is not None else "")
        self.pinned_number.setVisible(row is not None)
        duration = (
            candidate.reference_duration_seconds or saved.reference_duration_seconds
        )
        self.pinned_duration.setText(
            f"{duration:.1f} s" if duration is not None else ""
        )
        set_style_flag(
            self.pinned_recording, "selected", self._candidate_offset == pinned
        )
        self._update_pinned_actions()

    def _show_preview_text(self, group: VoiceGroup) -> None:
        phrases: list[str | None] = []
        for candidate, _choice, _narrator in self._candidate_entries:
            phrases.extend(candidate.source_excerpts)
            phrases.append(candidate.reference_transcript)
        phrases = [
            group.sample_text,
            group.alternate_sample_text,
            *sorted(
                (text.strip() for text in phrases if text and text.strip()),
                key=lambda text: (text.casefold(), text),
            ),
        ]
        backend = self._require_plan().synthesis_backend
        phrases = [
            voice_sample_text(text, backend).strip()
            for text in phrases
            if text and text.strip()
        ]
        self._game_phrases = tuple(
            dict.fromkeys(
                text for text in phrases if text and text != COMPARISON_PREVIEW_TEXT
            )
        )
        self._sample_text = (
            self._sample_text
            if self._sample_text is not None
            else (
                self._game_phrases[0]
                if self._game_phrases
                else COMPARISON_PREVIEW_TEXT
                if self._require_plan().synthesis_language in {None, "en", "English"}
                else ""
            )
        )
        with QSignalBlocker(self.preview_text):
            self.preview_text.setPlainText(self._sample_text)
        self._refresh_current_actions()
        self.game_phrase_button.setVisible(bool(self._game_phrases))

    def _insert_game_phrase(self) -> None:
        if self.decision_runner.active or not self._game_phrases:
            return
        current = self.preview_text.toPlainText().strip()
        index = (
            (self._game_phrases.index(current) + 1) % len(self._game_phrases)
            if current in self._game_phrases
            else 0
        )
        self.preview_text.setPlainText(self._game_phrases[index])

    def _voice_reference_selected(self, index: int) -> None:
        if (
            self.decision_runner.active
            or not 0 <= index < len(self._candidate_entries)
            or index == self._candidate_offset
        ):
            return
        self._cancel_preview_request()
        self._update_recording_actions(self._candidate_offset)
        self._candidate_offset = index
        if self._sample_text in self._game_phrases[1:]:
            self.preview_text.setPlainText(self._game_phrases[0])
        if self._selected_reference_cache_only:
            self._text_refresh_timer.stop()
            self._restore_cached_previews()
        self._show_current_candidate()

    def _preview_text_edited(self) -> None:
        if not self.decision_runner.active:
            text = self.preview_text.toPlainText().strip()
            if text != self._sample_text:
                self._set_sample_text(text)

    def _set_sample_text(self, text: str) -> None:
        if (
            self._preview_request is not None
            or self._pending_playback_source is not None
            or self._playing_source is not None
            or self.original_runner.active
        ):
            self.stop_playback()
        self._cache_cancel.set()
        self.cache_runner.cancel()
        self._sample_text = text
        if self._candidate_entries:
            self.a_play.setEnabled(bool(text))
            self._set_status("")
            self.refresh_save_action()
            self._text_refresh_timer.start()
        self._refresh_current_actions()

    def _refresh_sample_previews(self) -> None:
        if self._candidate_entries:
            self._restore_cached_previews()
            self._refresh_runtime()

    def _open_reference_transcript(self) -> None:
        self.add_reference_transcript.hide()
        self.reference_transcript_label.show()
        self.reference_transcript.show()
        self._refresh_reference_text()
        self.reference_transcript.setFocus()
        self._set_transcript_hint("Transcribing…")
        self._start_transcription(self._current_entry()[0])

    def _toggle_subtitle_edit(self) -> None:
        candidate = self._current_entry()[0]
        if self.reference_transcript.isHidden():
            with QSignalBlocker(self.reference_transcript):
                self.reference_transcript.setPlainText(
                    candidate.reference_transcript or ""
                )
            self.reference_transcript.show()
            self.reference_transcript_label.show()
            self._refresh_reference_text()
            self.reference_transcript.setFocus()
            self.reference_transcript.selectAll()
        else:
            # Use the same preview invalidation and Save path as a manual edit.
            self.reference_transcript.setPlainText(candidate.source_excerpts[0])
            self._show_reference_text(self._current_entry()[0], can_edit=True)

    def _start_transcription(self, candidate: VoiceCandidate) -> None:
        if self._transcriber is None:
            self._transcriber = ReferenceTranscriber()
        self._transcript_cancel = Event()
        read_original = partial(
            _read_original,
            self.preview_service,
            self._require_plan(),
            self.current_group(),
            candidate.source_id,
            self._transcript_cancel,
        )
        if candidate.source_excerpts:
            self._checking_subtitle = True
            self._refresh_progress()
            self.transcript_runner.start(
                _resolve_subtitle,
                candidate,
                read_original,
                self._transcript_cancel,
                self._transcriber,
            )
            return
        self.transcript_runner.start(
            self._transcriber.draft, read_original, self._transcript_cancel
        )

    def _cancel_transcription(self) -> None:
        self._save_after_transcript = False
        if self.transcript_runner.cancel():
            self._transcript_cancel.set()
            if self._checking_subtitle:
                self._checking_subtitle = False
                if self._pending_playback_source == "preview":
                    self._stop_player()
                self._refresh_progress()
            self._set_transcript_hint()

    def _set_transcript_hint(
        self, text: str = "Match the original audio for voice cloning."
    ) -> None:
        self.transcript_hint.setText(text)
        self.reference_transcript.setAccessibleDescription(text)

    def _transcript_finished(self, text: str | None, error: Exception | None) -> None:
        if self._checking_subtitle:
            self._checking_subtitle = False
            self._refresh_progress()
            if text is not None:
                self._apply_reference_transcript(text, automatic=True)
            if self._save_after_transcript:
                self._save_after_transcript = False
                self.use_a()
            elif self._pending_playback_source == "preview":
                self._pending_playback_source = None
                self.play_a()
            return
        if error is not None or not text:
            self._set_transcript_hint(
                "Could not transcribe this recording. Type the words or leave blank."
            )
            return
        self.reference_transcript.setPlainText(text)

    def _show_reference_text(
        self, candidate: VoiceCandidate, *, can_edit: bool
    ) -> None:
        subtitle, transcript = _reference_text_parts(candidate)
        show_editor = can_edit and bool(transcript)
        with QSignalBlocker(self.reference_transcript):
            self.reference_transcript.setPlainText(transcript if show_editor else "")
        self.add_reference_transcript.setVisible(
            can_edit and not show_editor and not subtitle
        )
        self.subtitle_action.setVisible(
            can_edit
            and len(candidate.source_excerpts) == 1
            and candidate.reference_transcript is not None
        )
        self.reference_transcript.setVisible(show_editor)
        self.reference_transcript_label.setVisible(show_editor)
        self._refresh_reference_text()

    def _refresh_reference_text(self) -> None:
        candidate = self._current_entry()[0]
        subtitle, transcript = _reference_text_parts(candidate)
        editing = not self.reference_transcript.isHidden()
        self._set_transcript_hint()
        self.subtitle_action.setText(
            "Use subtitle" if editing else "Edit transcription"
        )
        self.transcript_hint.setVisible(editing)
        message = ""
        if not editing and self._candidate_has_reference(candidate):
            message = (
                "An exact transcript can improve voice cloning. "
                "English recordings can be transcribed on this device."
                if not self.add_reference_transcript.isHidden()
                else "Transcript unavailable. Use Original to listen to the recording."
            )
        self.candidate_text.set_words(
            subtitle, "" if editing else transcript, message=message
        )

    def _reference_transcript_edited(self) -> None:
        self._cancel_transcription()
        if self.decision_runner.active or not self._candidate_entries:
            return
        transcript = self.reference_transcript.toPlainText().strip()
        if (self._current_entry()[0].reference_transcript or "") == transcript:
            return
        preview = self._queued_preview_request or self._preview_request
        if preview is not None and not preview.current_voice:
            self._cancel_preview_request()
        if "preview" in (self._playing_source, self._pending_playback_source):
            self._stop_player()
        self._apply_reference_transcript(transcript, automatic=False)

    def _apply_reference_transcript(self, transcript: str, *, automatic: bool) -> None:
        candidate = self._current_entry()[0]
        was_saved_reference = self.matches_saved_voice(candidate)
        candidate = replace(candidate, reference_transcript=transcript)

        def updated(value: VoiceCandidate) -> VoiceCandidate:
            return candidate if value.source_id == candidate.source_id else value

        group = self.current_group()
        group = replace(
            group,
            candidates=tuple(updated(value) for value in group.candidates),
            candidate_inventory=tuple(
                updated(value) for value in group.candidate_inventory
            ),
            narrator_candidate=updated(group.narrator_candidate)
            if group.narrator_candidate
            else None,
        )
        self._group = group
        self._plan = replace(
            self._require_plan(),
            groups=tuple(
                group if value.group_id == group.group_id else value
                for value in self._require_plan().groups
            ),
        )
        self._candidate_entries = tuple(
            (updated(value), entry_choice, fallback)
            for value, entry_choice, fallback in self._candidate_entries
        )
        self._previews.clear()
        if self._preview_key(candidate) in self._preview_errors:
            self._set_status("")
        self._preview_errors.clear()
        self._cache_cancel.set()
        self.cache_runner.cancel()
        if automatic:
            self._show_reference_text(candidate, can_edit=True)
            self._refresh_reference_state()
        else:
            self._refresh_reference_text()
        if was_saved_reference != self.matches_saved_voice(candidate):
            self._refresh_saved_reference()
            self.selectionChanged.emit()
            self.refresh_save_action()
        self._text_refresh_timer.start()

    def _current_entry(self) -> CandidateEntry:
        return self._candidate_entries[self._candidate_offset]

    def _candidate_has_reference(self, candidate: VoiceCandidate) -> bool:
        return bool(candidate.reference_sha256s) or (
            self._require_plan().deferred_reference is not None
        )

    def _show_current_candidate(self) -> None:
        self._cancel_transcription()
        self._stop_player()
        candidate, _choice, _narrator = self._current_entry()
        self.candidate_voice_label.setText(_candidate_name(candidate))
        self.candidate_voice_label.show()
        reference_count = len(candidate.reference_sha256s)
        has_reference = self._candidate_has_reference(candidate)
        backend = self._require_plan().synthesis_backend
        uses_transcript = backend in TRANSCRIPT_BACKENDS
        can_edit = uses_transcript and has_reference
        self._show_reference_text(candidate, can_edit=can_edit)
        if (
            can_edit
            and candidate.source_excerpts
            and candidate.reference_transcript is None
        ):
            self._start_transcription(candidate)
        self.a_play.setEnabled(bool(self._sample_text))
        self.a_original.setVisible(has_reference)
        self.a_original.setEnabled(has_reference)
        self._set_playing_source(None)
        self.a_original.setToolTip(
            "Listen to the first original reference; generation uses the full reference set."
            if reference_count > 1 and not uses_transcript
            else "Listen to the original reference used for this voice."
            if has_reference
            else "This voice has no recorded reference."
        )
        self.a_use.setText("Save")
        self.a_use.setAccessibleDescription(
            "Save this voice for future speech and story preparation"
        )
        self.a_box.setVisible(True)
        self.reference_table.setEnabled(bool(self._candidate_entries))
        self.game_phrase_button.setEnabled(bool(self._game_phrases))
        self._refresh_reference_state()
        self.refresh_save_action()
        preview_error = self._preview_errors.get(self._preview_key(candidate))
        self._set_status(
            f"Preview failed for {_candidate_name(candidate)}: {preview_error}\n"
            + (
                "Listen to the original reference or retry."
                if has_reference
                else "Retry or choose another voice."
            )
            if preview_error is not None
            else "",
            error=preview_error is not None,
        )

        self._refresh_saved_reference()
        self.selectionChanged.emit()

    def _preview_finished(
        self, preview: _PreviewAudio | None, error: Exception | None
    ) -> None:
        self._set_preview_progress("")
        if self._shutdown_requested:
            if not self.active:
                self.preview_service.close()
            return
        if self._cancel_requested:
            if not self.active:
                self._emit_cancelled()
            return
        if error is not None and self._stream.active:
            self._stream.stop()
            self._set_playing_source(None)
        request = self._completed_preview_request(error)
        if request is None:
            if self._preview_request is None:
                self._stream.stop()
            return
        self._set_playing_source(self._playing_source)
        candidate = request.candidate
        if request.current_voice:
            if error is not None:
                self._set_playback_status(
                    f"Unable to prepare current voice preview "
                    f"({_candidate_name(candidate)}): {error}",
                    current_voice=True,
                    error=True,
                )
            else:
                assert preview is not None
                self._current_previews[request.text] = preview
                if not self._stream.finish():
                    self._play_preview(preview, current_voice=True)
            return
        if error is not None:
            self._preview_failed(request, error)
            return
        assert preview is not None
        self._previews[self._preview_key(candidate)] = preview
        self._set_decision_actions(True)
        if not self._stream.finish():
            self._play_preview(preview)
        self._refresh_runtime()

    def _begin_stream(self, current_voice: bool) -> None:
        self._set_playing_source("current-preview" if current_voice else "preview")
        guard = self._current_playback_guard if current_voice else self.playback_guard
        if guard is not None:
            guard()

    def _stream_failed(self, message: str) -> None:
        self._cancel_preview_request(explicit=True)
        self._preview_request = None
        self.preview_runner.cancel()
        self._playback_failed(message)

    def _preview_failed(self, request: _PreviewRequest, error: Exception) -> None:
        candidate = request.candidate
        from vntts.support import record_game_import

        record_game_import(
            "voice-preview",
            outcome="failed",
            command_kind="preview",
            exception_type=type(error).__name__,
            reason=str(error),
            traceback_tail="".join(format_exception(error))[-12000:],
        )
        self.a_play.setEnabled(True)
        self.a_original.setEnabled(self._candidate_has_reference(candidate))
        self.refresh_save_action()
        self.reference_table.setEnabled(bool(self._candidate_entries))
        self.game_phrase_button.setEnabled(bool(self._game_phrases))
        self._preview_errors[self._preview_key(candidate)] = str(error)
        self._set_status(
            f"Preview failed for {_candidate_name(candidate)}: {error}\n"
            + (
                "Listen to the original reference or retry."
                if self._candidate_has_reference(candidate)
                else "Retry or choose another voice."
            ),
            error=True,
        )
        self._refresh_reference_state()

    def _completed_preview_request(
        self, error: Exception | None
    ) -> _PreviewRequest | None:
        request = self._preview_request
        self._preview_request = None
        if request is None:
            return None
        if request.cancellation.is_set() or isinstance(error, VoiceAuditionCancelled):
            self._finish_cancelled_preview()
            return None
        if request.current_voice:
            if self._current_voice is None or (
                request.plan is not self._current_voice[0]
                or request.group != self._current_voice[1]
                or request.candidate != self._current_voice[2]
                or request.text != self._sample_text
            ):
                return None
            return request
        if request.plan is not self._plan or not self._candidate_entries:
            return None
        if (
            request.group != self.current_group()
            or request.text != self._sample_text
            or request.candidate.source_id != self._current_entry()[0].source_id
        ):
            return None
        return request

    def _finish_cancelled_preview(self) -> None:
        queued = self._queued_preview_request
        self._queued_preview_request = None
        if queued is not None and not queued.cancellation.is_set():
            self._launch_preview_request(queued)
            return
        if not self.decision_runner.active:
            self._set_decision_actions(True)
            self._set_playing_source(self._playing_source)
            if self._playing_source is None and not self.original_runner.active:
                self._set_playback_status(
                    "Preview preparation stopped. Browse voices or retry this preview."
                )
        self._refresh_runtime()
        self._maybe_complete()

    def _play_preview(
        self, preview: _PreviewAudio, *, current_voice: bool = False
    ) -> None:
        self._set_playing_source("current-preview" if current_voice else "preview")
        try:
            guard = (
                self._current_playback_guard if current_voice else self.playback_guard
            )
            if guard is not None:
                guard()
            payload = _read_verified_audio(preview.path, preview.audio_sha256)
            if isinstance(preview, VoiceAuditionPreview):
                preview.check_inputs()
        except (OSError, ValueError, VoiceAuditionError, VoiceAuditionUIError) as error:
            if current_voice:
                self._current_previews.pop(self._sample_text, None)
            else:
                key = self._preview_key(self._current_entry()[0])
                self._previews.pop(key, None)
            self._set_playing_source(None)
            self._set_playback_status(
                f"Unable to play generated preview "
                f"({self.current_voice_label.text() if current_voice else self.candidate_voice_label.text()}): {error}",
                current_voice=current_voice,
                error=True,
            )
            return
        player = self._ensure_player()
        player.stop()
        self._set_playing_source("current-preview" if current_voice else "preview")
        if player.play_bytes(payload, source=str(preview.path)) is None:
            if current_voice:
                self._current_previews.pop(self._sample_text, None)
            else:
                key = self._preview_key(self._current_entry()[0])
                self._previews.pop(key, None)
            self._set_playing_source(None)
            return
        if not self._audio_playing:
            self._set_playback_status(
                "Starting the generated preview...", current_voice=current_voice
            )

    def _cancel_preview_request(self, *, explicit: bool = False) -> None:
        if self._stream.active:
            self._stream.stop()
            self._set_playing_source(None)
        self._set_preview_progress("")
        pending = [
            request
            for request in (self._preview_request, self._queued_preview_request)
            if request is not None and not request.cancellation.is_set()
        ]
        for request in pending:
            if explicit:
                request.cancellation.stop()
            else:
                request.cancellation.set()
        self._queued_preview_request = None
        if pending:
            self._refresh_runtime()

    def _ready_preview(self, candidate: VoiceCandidate) -> _PreviewAudio | None:
        if (
            self._require_plan().deferred_reference is None
            and getattr(self.preview_service, "supports_prefetch", False) is True
        ):
            return cast(_PrefetchVoiceAuditionPreviewer, self.preview_service).peek(
                self._require_plan(),
                self.current_group(),
                candidate.source_id,
                text=self._sample_text,
                revalidate=False,
            )
        return self._previews.get(self._preview_key(candidate))

    def _preview_key(self, candidate: VoiceCandidate) -> PreviewKey:
        return candidate.source_id, self._sample_text

    def _availability(self, candidate: VoiceCandidate) -> str:
        if self._ready_preview(candidate) is not None:
            return "Ready"
        for request, state in (
            (self._queued_preview_request, "Queued"),
            (self._preview_request, "Preparing"),
        ):
            if (
                request is not None
                and not request.current_voice
                and not request.cancellation.is_set()
                and request.candidate.source_id == candidate.source_id
            ):
                return state
        if self._preview_key(candidate) in self._preview_errors:
            return "Preparation failed"
        return "Not prepared"

    def _refresh_reference_state(self) -> None:
        subtitles_only = any(
            candidate.source_excerpts for candidate, *_ in self._candidate_entries
        ) and not any(
            candidate.reference_transcript and not candidate.source_excerpts
            for candidate, *_ in self._candidate_entries
        )
        heading = self.reference_model.horizontalHeaderItem(ReferenceColumn.TEXT)
        heading.setText("Game subtitle" if subtitles_only else "Text")
        reference_font = self.reference_table.font()
        reference_font.setBold(False)
        current_voice_font = QFont(reference_font)
        current_voice_font.setBold(True)
        with QSignalBlocker(self.reference_table.selectionModel()):
            for index, (candidate, _choice, _narrator) in enumerate(
                self._candidate_entries
            ):
                availability = self._availability(candidate)
                is_current = self.matches_saved_voice(candidate)
                current = "Current voice reference" if is_current else ""
                icon, status = _PREVIEW_STATUS.get(
                    availability, ("save", "") if is_current else ("", "")
                )
                status_item = self.reference_model.item(index, ReferenceColumn.STATUS)
                status_item.setData(icon, _REFERENCE_STATUS_ICON_ROLE)
                status_item.setIcon(
                    self._reference_status_icons[icon] if icon else QIcon()
                )
                status_text = "\n".join(filter(None, (status, current)))
                status_item.setToolTip(status_text)
                status_item.setData(
                    status or current, Qt.ItemDataRole.AccessibleTextRole
                )
                origin = (
                    "Saved"
                    if candidate.candidate_origin == "saved"
                    else UNLINKED_BANK_LABEL
                    if candidate.candidate_origin == UNLINKED_BANK_MEDIA
                    else "Playable line"
                    if is_playable_main_voice_source(
                        candidate.source_bank, candidate.source_line_ids
                    )
                    else "Story reference"
                )
                # Recognition and corrections belong to the recording details.
                # Keep the row, its tooltip and sort key anchored to the game.
                subtitle, transcript = _reference_text_parts(candidate)
                text = subtitle or transcript
                search_text = "\n".join(
                    (
                        str(index + 1),
                        self.reference_model.item(index, ReferenceColumn.SOURCE).text(),
                        f"Source: {_candidate_name(candidate)}",
                        origin,
                        *candidate.source_titles,
                        "Game subtitle" if subtitle else "",
                        text or "No transcript",
                        f"{_TRANSCRIPTION_LABEL}\n{transcript}"
                        if subtitle and transcript
                        else "",
                        self.reference_model.item(index, ReferenceColumn.LENGTH).text(),
                        availability,
                    )
                )
                reference_item = self.reference_model.item(
                    index, ReferenceColumn.NUMBER
                )
                reference_item.setData(
                    ("Current voice reference\n" if is_current else "") + search_text,
                    _REFERENCE_SEARCH_ROLE,
                )
                transcript_item = self.reference_model.item(index, ReferenceColumn.TEXT)
                transcript_item.setText(text or "No transcript")
                transcript_item.setToolTip(text)
                transcript_item.setData(text.casefold(), Qt.ItemDataRole.UserRole + 1)
                for column in range(self.reference_model.columnCount()):
                    item = self.reference_model.item(index, column)
                    item.setData(
                        current,
                        Qt.ItemDataRole.AccessibleDescriptionRole,
                    )
                    item.setFont(current_voice_font if is_current else reference_font)
                    item.setData(candidate.source_id, Qt.ItemDataRole.UserRole)

    def _restore_cached_previews(self) -> None:
        self._cache_cancel.set()
        self.cache_runner.cancel()
        if (
            not self._sample_text
            or self._require_plan().deferred_reference is not None
            or getattr(self.preview_service, "supports_prefetch", False) is not True
        ):
            return
        self._cache_cancel = Event()
        plan, group, text = (
            self._require_plan(),
            self.current_group(),
            self._sample_text,
        )
        candidates = (
            (self._current_entry()[0],)
            if self._selected_reference_cache_only
            else tuple(entry[0] for entry in self._candidate_entries)
        )
        service, cancellation = self.preview_service, self._cache_cancel

        def read_cache() -> None:
            restore = getattr(service, "restore_cached", None)
            if getattr(service, "supports_prefetch", False) is True and callable(
                restore
            ):
                restore(
                    plan,
                    tuple(
                        (group, candidate.source_id, text) for candidate in candidates
                    ),
                    cancel_event=cancellation,
                )

        self.cache_runner.start(read_cache)

    def _cache_finished(self, _result: object, _error: Exception | None) -> None:
        if self._shutdown_requested or self._cancel_requested or self._terminal_emitted:
            return
        if self._pending_decisions or not self._candidate_entries:
            return
        self._refresh_runtime()

    def _play_original(self, *, current_voice: bool = False) -> None:
        source = "current-original" if current_voice else "original"
        if (
            self._playing_source == source
            or self._pending_playback_source == source
            or (
                self.original_runner.active
                and self._original_request is not None
                and self._original_request[3] == current_voice
            )
        ):
            self.stop_playback()
            return
        if (
            self._cancel_requested
            or self._shutdown_requested
            or self.decision_runner.active
        ):
            return
        if current_voice and self._current_voice is None:
            return
        if not current_voice and not self._candidate_entries:
            return
        self._request_playback(
            lambda: self._start_original(current_voice=current_voice), source=source
        )

    def _start_original(self, *, current_voice: bool) -> None:
        if current_voice:
            assert self._current_voice is not None
            plan, group, candidate = self._current_voice
        else:
            plan, group, candidate = (
                self._require_plan(),
                self.current_group(),
                self._current_entry()[0],
            )
        from vntts.support import record_game_import

        reference_sha256 = (
            candidate.reference_sha256s[0] if candidate.reference_sha256s else None
        )
        record_game_import(
            "voice-original-playback",
            outcome="requested",
            reference_sha256=reference_sha256,
        )
        self._cancel_preview_request()
        self._stop_player()
        self._set_playback_status(
            "Preparing original reference...", current_voice=current_voice
        )
        self._original_request = plan, group, candidate, current_voice
        if not current_voice and plan.deferred_reference is not None:
            self._original_cancel = Event()
            self.original_runner.start(
                _read_original,
                self.preview_service,
                plan,
                group,
                candidate.source_id,
                self._original_cancel,
            )
        else:
            self.original_runner.start(
                self.preview_service.reference_audio,
                plan,
                group,
                candidate.source_id,
            )
        self._set_playing_source(self._playing_source)

    def _original_finished(
        self, reference: VoiceAuditionReference | None, error: Exception | None
    ) -> None:
        from vntts.support import record_game_import

        request = self._original_request
        self._original_request = None
        if request is None or self._cancel_requested or self._shutdown_requested:
            return
        plan, group, candidate, current_voice = request
        if current_voice:
            if self._current_voice != (plan, group, candidate):
                return
        else:
            if not self._candidate_entries:
                return
            selected = self._current_entry()[0]
            if (candidate.source_id, candidate.reference_sha256s) != (
                selected.source_id,
                selected.reference_sha256s,
            ):
                return
        self._set_playing_source(None)
        guard = self._current_playback_guard if current_voice else self.playback_guard
        if error is None and guard is not None:
            try:
                guard()
            except (OSError, ValueError, VoiceAuditionUIError) as failure:
                error = failure
        if error is not None:
            self._set_playback_status(
                f"Unable to play original reference ({_candidate_name(candidate)}): {error}",
                current_voice=current_voice,
                error=True,
            )
            record_game_import(
                "voice-original-playback", outcome="failed", reason=str(error)
            )
            return
        if reference is None:
            self._set_playback_status(
                "This voice has no recorded reference.",
                current_voice=current_voice,
                error=True,
            )
            record_game_import("voice-original-playback", outcome="unavailable")
            return
        self._play_original_reference(reference, candidate, current_voice=current_voice)

    def _play_original_reference(
        self,
        reference: VoiceAuditionReference,
        candidate: VoiceCandidate,
        *,
        current_voice: bool,
    ) -> None:
        player = self._ensure_player()
        self._set_playback_status(
            f"Starting the original reference for {_candidate_name(candidate)}...",
            current_voice=current_voice,
        )
        self._set_playing_source("current-original" if current_voice else "original")
        if player.play_bytes(reference.payload, source=str(reference.path)) is None:
            self._set_playing_source(None)
            return

    def _record_choice(self, source_id: str) -> None:
        if self._pending_decisions or self.decision_runner.active:
            return
        self._cancel_preview_request()
        self._stop_player()
        self._pending_decisions.append((self.current_group(), source_id))
        self._start_save()

    def _start_save(self) -> None:
        self._text_refresh_timer.stop()
        self._cache_cancel.set()
        self.cache_runner.cancel()
        if self.decision_runner.active or not self._pending_decisions:
            return
        if getattr(self.preview_service, "supports_prefetch", False) is True:
            self.preview_service.cancel()
        self.retry_save_button.setVisible(False)
        self._set_decision_actions(False)
        self._set_status("Saving voice choice in the background...")
        self.beforeSave.emit(tuple(self._pending_decisions))
        self.decision_runner.start(
            self.decisions.remember_many,
            tuple(self._pending_decisions),
        )

    def _decision_finished(self, _result: object, error: Exception | None) -> None:
        if self._shutdown_requested:
            if not self.active:
                self.preview_service.close()
            return
        if self._cancel_requested:
            if not self.active:
                self._emit_cancelled()
            return
        if error is not None:
            self.retry_save_button.setVisible(True)
            self.retry_save_button.setEnabled(True)
            self._set_status(f"Unable to save the voice choices: {error}", error=True)
            self.saveFailed.emit()
            return
        self._save_succeeded = True
        self._maybe_complete()

    def _maybe_complete(self) -> None:
        if self._cancel_requested:
            if not self.active:
                self._emit_cancelled()
            return
        if not self._save_succeeded or self.active:
            return
        self._terminal_emitted = True
        self._text_refresh_timer.stop()
        self.setVisible(False)
        self.completed.emit()

    def _set_decision_actions(self, enabled: bool) -> None:
        enabled = bool(enabled) and not self._cancel_requested
        candidate = self._current_entry()[0] if self._candidate_entries else None
        self.a_play.setEnabled(
            enabled and candidate is not None and bool(self._sample_text)
        )
        self._save_actions_enabled = enabled
        self.refresh_save_action()
        self.a_original.setEnabled(
            enabled
            and candidate is not None
            and self._candidate_has_reference(candidate)
        )
        self.reference_table.setEnabled(enabled and bool(self._candidate_entries))
        self.reference_browser.setEnabled(enabled)
        self.recording_results.setEnabled(enabled)
        self.game_phrase_button.setEnabled(enabled and bool(self._game_phrases))
        self.preview_text.setEnabled(enabled)
        self.add_reference_transcript.setEnabled(enabled)
        self.subtitle_action.setEnabled(enabled)
        self.reference_transcript.setEnabled(enabled)
        self._refresh_current_actions()
        if not enabled:
            self._cancel_transcription()
            self.current_play.setEnabled(False)
            self.current_original.setEnabled(False)

    def _emit_cancelled(self) -> None:
        if self._terminal_emitted:
            return
        self._terminal_emitted = True
        self._shutdown_requested = True
        self._text_refresh_timer.stop()
        self.setVisible(False)
        if (
            self._owns_preview_service
            or getattr(self.preview_service, "supports_prefetch", False) is True
        ):
            self.preview_service.close()
        self.cancelled.emit()

    def _check_playback_available(self, *, current_voice: bool = False) -> bool:
        try:
            check_available = getattr(self._ensure_player(), "check_available", None)
            if callable(check_available):
                check_available()
        except PcmPlaybackError as error:
            if current_voice:
                self._set_playback_status(
                    f"Unable to play current voice sample "
                    f"({self.current_voice_label.text()}): {error}",
                    current_voice=True,
                    error=True,
                )
            else:
                self._playback_failed(str(error))
            return False
        return True

    def _playback_failed(self, message: str) -> None:
        current_voice = self._playing_source in {"current-preview", "current-original"}
        voice = (
            self.current_voice_label.text()
            if current_voice
            else self.candidate_voice_label.text()
        )
        self._set_playing_source(None)
        self._set_playback_status(
            f"Unable to play voice sample ({voice}): {message}",
            current_voice=current_voice,
            error=True,
        )

    def _ensure_player(self) -> _PreviewPlayer:
        if self.player is None:
            player = QMediaPlayer(self)
            self.player = player
            self._connect_player()
        return self.player

    def _connect_player(self) -> None:
        error_signal = getattr(self.player, "errorOccurred", None)
        connect_error = getattr(error_signal, "connect", None)
        if callable(connect_error):
            connect_error(lambda _code, message: self._playback_failed(message))
        signal = getattr(self.player, "playbackStateChanged", None)
        connect = getattr(signal, "connect", None)
        if callable(connect):
            connect(self._playback_state_changed)

    def _playback_state_changed(self, state: object) -> None:
        current_voice = self._playing_source in {"current-preview", "current-original"}
        if getattr(state, "name", "") == "PlayingState":
            if self._playing_source is None:
                return
            self._audio_playing = True
            self._set_playing_source(self._playing_source)
            self._set_playback_status(
                "Playing the generated preview."
                if self._playing_source in {"preview", "current-preview"}
                else "Playing the original reference.",
                current_voice=current_voice,
            )
        if getattr(state, "name", "") == "StoppedState":
            if self._playing_source is not None:
                self._set_playback_status(
                    "Current voice playback finished."
                    if self._playing_source.startswith("current-")
                    else "Playback finished. Use this voice if suitable.",
                    current_voice=current_voice,
                )
            self._set_playing_source(None)

    def stop_playback(self, *, explicit: bool = False) -> None:
        current_voice = self._playing_source in {
            "current-preview",
            "current-original",
        } or bool(self._original_request and self._original_request[3])
        self._cancel_preview_request(explicit=explicit)
        self._stop_player()
        self._set_playback_status("Playback stopped.", current_voice=current_voice)

    def _set_playing_source(self, source: str | None) -> None:
        if source != self._playing_source or source is None:
            self._audio_playing = False
        self._playing_source = source
        request = self._queued_preview_request or self._preview_request
        current_busy = bool(
            request is not None
            and request.current_voice
            and not request.cancellation.is_set()
        )
        candidate_busy = bool(
            self._candidate_entries
            and source != "preview"
            and request is not None
            and not request.current_voice
            and not request.cancellation.is_set()
            and request.candidate.source_id == self._current_entry()[0].source_id
        )
        preparing_original = (
            self.original_runner.active
            and self._original_request is not None
            and not self._original_request[3]
        )
        multiple = bool(
            self._candidate_entries
            and len(self._current_entry()[0].reference_sha256s) > 1
        )
        preparing_current = (
            self.original_runner.active
            and self._original_request is not None
            and self._original_request[3]
        )
        for button, target, busy, label in (
            (
                self.a_original,
                "original",
                preparing_original,
                "first original reference" if multiple else "original reference",
            ),
            (self.a_play, "preview", candidate_busy, "voice preview"),
            (
                self.current_original,
                "current-original",
                preparing_current,
                "current voice original reference",
            ),
            (
                self.current_play,
                "current-preview",
                current_busy,
                "current voice preview",
            ),
        ):
            set_playback_button_state(
                button,
                "playing"
                if source == target and self._audio_playing
                else "preparing"
                if busy or source == target or self._pending_playback_source == target
                else "idle",
                label=label,
            )

        self._update_pinned_actions()
        if self._candidate_entries:
            self._update_recording_actions(
                self._candidate_offset,
                self.a_original.property("playbackState"),
                self.a_play.property("playbackState"),
            )

    def _request_playback(self, action: Callable[[], None], *, source: str) -> None:
        self._playback_request_serial += 1
        serial = self._playback_request_serial
        self._pending_playback_source = source
        self._set_playing_source(self._playing_source)

        def continue_playback() -> None:
            if (
                serial != self._playback_request_serial
                or self._cancel_requested
                or self._shutdown_requested
            ):
                return
            if self._check_playback_available(
                current_voice=source.startswith("current-")
            ):
                self._playback_request_serial += 1
                self._pending_playback_source = None
                action()
            else:
                self._pending_playback_source = None
                self._set_playing_source(self._playing_source)

        if self.before_playback is None:
            continue_playback()
        else:
            try:
                self.before_playback(continue_playback)
            except Exception as error:
                self.stop_playback()
                self._set_playback_status(
                    f"Unable to start playback: {error}",
                    current_voice=source.startswith("current-"),
                    error=True,
                )

    def _stop_player(self) -> None:
        self._stream.stop()
        self._set_preview_progress("")
        self._playback_request_serial += 1
        self._pending_playback_source = None
        self._original_cancel.set()
        self.original_runner.cancel()
        self._original_request = None
        if self.player is not None:
            self.player.stop()
        self._set_playing_source(None)

    def _require_plan(self) -> VoicePlan:
        assert self._plan is not None
        return self._plan


__all__ = ["VoiceAuditionPanel", "VoiceAuditionUIError"]
