"""Guided player UI for selecting content to prepare for offline speech."""

import logging
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import monotonic, process_time
from typing import TypeGuard, cast

from PySide6.QtCore import (
    QEvent,
    QModelIndex,
    QObject,
    QPoint,
    QSignalBlocker,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QCloseEvent,
    QIcon,
    QKeyEvent,
    QResizeEvent,
    QShowEvent,
    QStandardItemModel,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from vntts.action_icons import action_icon, set_action_icon
from vntts.application_directories import get_local_data_directory
from vntts.async_ui import LatestTaskRunner
from vntts.audio.ui.button import set_playback_button_state
from vntts.audio.ui.player import QtPcmPlayer
from vntts.content_revision import SourceSignature, reusable_file_signature
from vntts.document_identity import sha256_file
from vntts.game_audio_decoder import DecoderSetupRequired, confirm_decoder_setup
from vntts.game_content_importer import (
    CoveringVoiceCatalog,
    GameContentImportCancelled,
    Reverse1999GameImporter,
)
from vntts.game_narrator import (
    load_original_reference,
    narrator_preview_plan,
)
from vntts.game_source_menu import GameSourceMenu
from vntts.generation_database import state_path as generation_state_path
from vntts.inline_notice import InlineNotice
from vntts.model_download_ui import ModelSetup
from vntts.model_picker_ui import InstalledModelPicker, ModelPickerRow
from vntts.person_link_suggestions import PersonLinkSuggestion
from vntts.pocket_setup_ui import PocketSetupControl
from vntts.pregeneration_audition import COMPARISON_PREVIEW_TEXT
from vntts.pregeneration_audition_ui import (
    VoicePreviewNotice,
    _preview_service_factory,
    _VoiceAuditionPreviewer,
    preview_tooltip,
    voice_preview_progress_label,
)
from vntts.pregeneration_failures import (
    PreparationFailure,
    ReviewSource,
)
from vntts.pregeneration_failures_ui import PreparationFailuresPanel
from vntts.pregeneration_generation import (
    OfflineGenerationCancelled,
    OfflineGenerationProgress,
    OfflineGenerationResult,
    OfflineGenerationWorker,
    runtime_generation_state_path,
)
from vntts.pregeneration_pack import (
    OfflinePackError,
    OfflinePackPublisher,
    OfflinePackResult,
    OfflinePreparationChanges,
    StoryAudioCoverage,
    StoryAudioInspector,
    load_saved_pack,
)
from vntts.pregeneration_queue import (
    PregenerationInput,
    PregenerationInputStore,
    PregenerationQueueCancelled,
    PregenerationQueueError,
)
from vntts.pregeneration_recovery import OfflineRecoveryResult, OfflineRecoveryWorker
from vntts.pregeneration_results_ui import StoryGenerationSummary
from vntts.pregeneration_retakes import StoryRetakeError, generate_story_retakes
from vntts.pregeneration_setup import (
    ContentDiscovery,
    GameContent,
    PregenerationJob,
    PregenerationJobStore,
    PregenerationSetupError,
    StoryContentChanged,
    StorySelection,
    discover_game_content,
    inspect_story_index,
)
from vntts.pregeneration_voices import (
    PregenerationVoiceCancelled,
    PregenerationVoiceError,
    VoiceCandidate,
    VoiceDecisionStore,
    VoiceGroup,
    VoicePlan,
    VoicePlanStore,
    player_voice_catalog_is_current,
    pregeneration_narrator_source_id,
    resolve_pregeneration_settings,
    voice_catalog_for_manifest,
)
from vntts.preparation_state import (
    PreparationStage,
    PreparationState,
    StopAction,
    StopDestination,
)
from vntts.preview_content_advisor import PreviewContentAdvisor
from vntts.reading.sequence.prepare import (
    PreparedSequenceCancelled,
    PreparedSequenceError,
    SequencePreparation,
)
from vntts.reading.sequence.status import (
    PreparedSequenceResult,
    SequenceUnavailableReason,
)
from vntts.release_backends import speech_model_profile, speech_model_selection
from vntts.role_portrait import role_icon, role_portrait, role_portraits
from vntts.section_button import SectionButton
from vntts.settings import AppSettings, restart_required_setting_changes
from vntts.source_audio_progress import SourceAudioProgress
from vntts.source_audio_semantics import source_audio_semantics_need_migration
from vntts.speech.backends.pocket.model import pocket_model_ready
from vntts.speech.presentation import (
    compact_runtime_label,
    speech_configuration_label,
    speech_configuration_rows,
    speech_model_label,
)
from vntts.story_audio_index import (
    StoryAudioIndex,
    StoryAudioState,
    record_interruption,
    record_publication,
    reopen_saved_reviews,
)
from vntts.story_voice_confirmation import confirmed_covering_jobs
from vntts.story_voice_preview_ui import StoryVoicePreview
from vntts.support import record_background_operation, record_game_import
from vntts.theme import set_style_flag
from vntts.ui_text import (
    copy_text_button,
    make_text_copyable,
    plain_label_text,
    set_labeled_text,
)
from vntts.voice_candidate_cache import prune_obsolete_voice_candidate_caches
from vntts.voice_library import (
    VoiceBindingRollback,
    VoiceLibrary,
    VoiceLibraryError,
    VoiceLibraryReadSnapshot,
)
from vntts.voices import (
    CharacterVoiceRegistry,
    VoiceChoice,
    application_voice_library,
    built_in_speaker_label,
    built_in_speakers,
    compatible_voice_binding,
    default_voice_choice_id,
    find_default_voice_manifest,
    is_narrator,
    normalize_character_name,
    remember_voice_binding,
    voice_binding_label,
    voice_binding_matches_references,
    voice_binding_source_id,
    voice_source_label,
)


@dataclass(frozen=True)
class _SemanticVoicePlan:
    plan: VoicePlan
    job: PregenerationJob
    unconfirmed: frozenset[str] | None = None


@dataclass(frozen=True)
class _SavedGenerationResults:
    pack: OfflinePackResult
    review_sources: tuple[ReviewSource, ...]
    accepted_line_ids: frozenset[str] = frozenset()


def _prepare_runtime_sequence(
    generation_input: PregenerationInput,
    cancellation: Event,
    playback: SequencePreparation | None = None,
) -> PreparedSequenceResult:
    """Worker-safe optional playback setup; never makes preparation fail."""
    try:
        plan = (playback or SequencePreparation()).prepare(
            generation_input.story_index,
            generation_input.directory / "live-sequence.json",
            generation_input.story_index_sha256,
            generation_input.fish_context_plan_sha256,
            cancellation=cancellation,
        )
    except PreparedSequenceCancelled:
        return PreparedSequenceResult(reason=SequenceUnavailableReason.CANCELLED)
    except PreparedSequenceError as error:
        logging.getLogger(__name__).info("Story order is unavailable: %s", error)
        return PreparedSequenceResult(reason=error.reason)
    return PreparedSequenceResult(plan=plan)


class _StorySelectionCheckbox(QCheckBox):
    def nextCheckState(self) -> None:
        self.setCheckState(
            Qt.CheckState.Unchecked
            if self.checkState() == Qt.CheckState.Checked
            else Qt.CheckState.Checked
        )


class _StorySelectionHeader(QHeaderView):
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


class _WrappingPanel(QWidget):
    """Reserve space for wrapped controls when embedded in the dashboard stack."""

    def minimumSizeHint(self) -> QSize:
        size = super().minimumSizeHint()
        size.setHeight(max(size.height(), self.heightForWidth(self.width())))
        return size

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self.updateGeometry()


class _StorySelectionPanel(_WrappingPanel):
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


class _ViewedStoryTitle(QLabel):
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


class _LibrarySearch(QLineEdit):
    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape and self.text():
            self.clear()
            event.accept()
            return
        super().keyPressEvent(event)
        # Keep Return in the search field from also pressing the dialog's default button.
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event.accept()


class _StoryStatusTree(QTreeWidget):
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


class _StoryTree(_StoryStatusTree):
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


@dataclass(frozen=True)
class _VoiceRouteRow:
    """Visible and accessible data for one character, independent of the plan."""

    group_id: str
    character: str
    routing_role: str
    route: str
    columns: tuple[str, str, str, str, str]
    reference_details: str
    suggested_link: bool
    portrait_image: str | None
    portrait_image_sha256: str | None
    portrait_revision: SourceSignature | str | None

    def item(self) -> QListWidgetItem:
        display_role, voice, status, lines, _explanation = self.columns
        attention = self.route == "needs-audition"
        prefix = (
            "REVIEW VOICE: "
            if attention
            else "POSSIBLE SAME PERSON: "
            if self.suggested_link
            else ""
        )
        item = QListWidgetItem(
            f"{prefix}{display_role} -> {voice} | {status} | {lines} "
            f"line{'s' if lines != '1' else ''}\n{self.reference_details}"
        )
        if prefix:
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            action = (
                "Select this role and click Change voice to choose a "
                "character voice. Continuing without a choice uses Narrator."
                if attention
                else "Optional: open More actions and choose Link same person."
            )
            item.setData(Qt.ItemDataRole.AccessibleDescriptionRole, action)
        item.setData(Qt.ItemDataRole.UserRole, self.routing_role)
        item.setData(int(Qt.ItemDataRole.UserRole) + 1, self.group_id)
        item.setData(int(Qt.ItemDataRole.UserRole) + 2, self.columns)
        item.setData(int(Qt.ItemDataRole.UserRole) + 3, self.reference_details)
        item.setData(int(Qt.ItemDataRole.UserRole) + 4, self.route)
        item.setIcon(
            QIcon(
                role_portrait(
                    self.character,
                    self.portrait_image,
                    self.portrait_image_sha256,
                    size=34,
                )
            )
        )
        return item


class _VoiceRouteList(QListWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setProperty("voiceRoutes", True)
        self.header = QWidget()
        self._columns = self.column_layout(self.header)
        for column, title in enumerate(
            ("Character", "Voice", "Preview", "Selected by", "Lines")
        ):
            label = QLabel(title)
            font = label.font()
            font.setBold(True)
            label.setFont(font)
            if column == 2:
                label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self._preview_heading = label
            elif column == 4:
                label.setAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                self._lines_heading = label
            else:
                label.setWordWrap(True)
                label.setSizePolicy(
                    QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
                )
            self._columns.addWidget(label, 0, column)
        self._row_resize_timer = QTimer(self)
        self._row_resize_timer.setSingleShot(True)
        self._row_resize_timer.timeout.connect(self.resize_rows)

    @staticmethod
    def column_layout(parent: QWidget) -> QGridLayout:
        layout = QGridLayout(parent)
        layout.setHorizontalSpacing(12)
        for column, stretch in enumerate((3, 3, 0, 2, 1)):
            layout.setColumnStretch(column, stretch)
        return layout

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.LayoutRequest:
            # A batch of cards can post one request per row in the same event turn.
            self._row_resize_timer.start()
        if event.type() in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonDblClick,
        ):
            group_id = watched.property("voice_group_id")
            for row in range(self.count()):
                item = self.item(row)
                if item.data(int(Qt.ItemDataRole.UserRole) + 1) == group_id:
                    self.setCurrentItem(item)
                    self.setFocus(Qt.FocusReason.MouseFocusReason)
                    if event.type() == QEvent.Type.MouseButtonDblClick:
                        self.itemDoubleClicked.emit(item)
                        return True
                    break
        return super().eventFilter(watched, event)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.resize_rows()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self.resize_rows()

    def resize_rows(self) -> None:
        self._row_resize_timer.stop()
        if not self.count() or (first := self.itemWidget(self.item(0))) is None:
            return
        viewport = self.viewport().geometry()
        # Qt starts each item widget just after its portrait. Every role has
        # the same square thumbnail, including roles without an image.
        padding = self.style().pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin) + 1
        insets = []
        for row in range(self.count()):
            icon = self.item(row).icon()
            inset = (
                0
                if icon.isNull()
                else icon.actualSize(self.iconSize()).width() + 2 * padding
            )
            insets.append(inset)
        portrait = max(insets)
        horizontal, vertical = 10, 6
        self._columns.setContentsMargins(
            viewport.left() + portrait + horizontal,
            0,
            self.width() - viewport.right() - 1 + horizontal,
            0,
        )
        button = first.findChild(QPushButton, "voice_preview_button")
        assert button is not None
        metrics = button.fontMetrics()
        text_width = max(metrics.horizontalAdvance(text) for text in ("Play", "Stop"))
        preview_width = max(
            self._preview_heading.sizeHint().width(),
            button.sizeHint().width()
            - metrics.horizontalAdvance(button.text())
            + text_width,
        )
        lines_width = self._lines_heading.sizeHint().width()
        self._columns.setColumnMinimumWidth(2, preview_width)
        row_floor = max(self.fontMetrics().height(), button.sizeHint().height())
        if portrait:
            row_floor = max(row_floor, self.iconSize().height())
        ordinary_height = row_floor + 2 * vertical
        for row, inset in enumerate(insets):
            item = self.item(row)
            card = self.itemWidget(item)
            if card is not None and (layout := card.layout()) is not None:
                grid = cast(QGridLayout, layout)
                grid.setContentsMargins(
                    horizontal + portrait - inset, vertical, horizontal, vertical
                )
                for column, minimum in ((2, preview_width), (4, lines_width)):
                    if grid.columnMinimumWidth(column) != minimum:
                        grid.setColumnMinimumWidth(column, minimum)
                height = max(
                    layout.totalHeightForWidth(viewport.width() - inset),
                    ordinary_height,
                )
                hint = QSize(viewport.width(), height)
                if hint != item.sizeHint():
                    item.setSizeHint(hint)
        self.setMinimumHeight(4 * ordinary_height + 2 * self.frameWidth())


class OfflineAudioPreparationDialog(QDialog):
    cancel_button: QPushButton
    continue_button: QPushButton

    decoderProgress = Signal(str)
    sourceAudioProgress = Signal(object)
    importProgress = Signal(object)
    phaseChanged = Signal(str)
    activityChanged = Signal(bool)
    preparationRequested = Signal()
    offlinePreferencesChanged = Signal(object)
    readingRequested = Signal(bool)
    readingLineObserved = Signal(str, str)
    preparedNarratorRequested = Signal()
    closeCancelled = Signal()

    def __init__(
        self,
        settings: AppSettings,
        *,
        discovery: Callable[[], ContentDiscovery] | None = None,
        job_store: PregenerationJobStore | None = None,
        voice_plan_store: VoicePlanStore | None = None,
        voice_decisions: VoiceDecisionStore | None = None,
        audition_service: _VoiceAuditionPreviewer | None = None,
        preview_player: QtPcmPlayer | None = None,
        input_store: PregenerationInputStore | None = None,
        generator: OfflineGenerationWorker | None = None,
        recovery: OfflineRecoveryWorker | None = None,
        publisher: OfflinePackPublisher | None = None,
        base_pack: str | Path | None = None,
        playback_settings: AppSettings | None = None,
        importer: Reverse1999GameImporter | None = None,
        game_narrator_chooser: Callable[..., AppSettings | None] | None = None,
        thread_pool: QThreadPool | None = None,
        voice_library: VoiceLibrary | None = None,
        model_setup: ModelSetup | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self._voice_editor_open = False
        self.model_setup = model_setup or ModelSetup.for_standalone_editor()
        self._playback_settings = playback_settings
        self.voice_library = voice_library or application_voice_library()
        self._voice_routes_library: VoiceLibraryReadSnapshot | None = None
        self._selection_wait_started: float | None = None
        self.job_store = job_store or PregenerationJobStore()
        self._background_discovery = discovery is None
        self.discovery = discovery
        self.voice_decisions = voice_decisions or VoiceDecisionStore(
            get_local_data_directory() / "pregeneration" / "voice-decisions.json",
            voice_library=self.voice_library,
            catalog=self.job_store.catalog,
        )
        self.voice_plan_store = voice_plan_store or VoicePlanStore(
            self.job_store,
            decisions=self.voice_decisions,
            voice_library=self.voice_library,
        )
        if self.voice_decisions.voice_library is None:
            self.voice_decisions.voice_library = self.voice_library
        if self.voice_plan_store.voice_library is None:
            self.voice_plan_store.voice_library = self.voice_library
        self.input_store = input_store or PregenerationInputStore(self.job_store)
        self.generator = generator or OfflineGenerationWorker()
        self.recovery = recovery or OfflineRecoveryWorker(self.generator)
        self.publisher = publisher or OfflinePackPublisher(
            base_pack=base_pack or settings.game_pack
        )
        self._owns_importer = importer is None
        self.importer = importer or Reverse1999GameImporter()
        self.game_narrator_chooser = game_narrator_chooser
        self._initialize_task_runners(audition_service, preview_player, thread_pool)
        self._initialize_state()
        self.readingLineObserved.connect(self._reading_line_observed)
        self._configure_window()
        model_controls = self._build_model_controls()
        self._build_source_controls()
        story_filters, selection_actions = self._build_story_selection_controls()
        self._build_progress_panel()
        self._build_voice_confirmation()
        self._build_discovery_panel()
        self._build_buttons()
        self._build_layout(model_controls, story_filters, selection_actions)
        self._finish_setup()
        self.model_setup.models_changed.connect(self._models_changed)

    def _initialize_task_runners(
        self,
        audition_service: _VoiceAuditionPreviewer | None,
        preview_player: QtPcmPlayer | None,
        thread_pool: QThreadPool | None,
    ) -> None:
        self.discovery_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.discovery_runner.finished.connect(self._discovery_finished)
        self.audio_index_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.audio_index_runner.finished.connect(self._audio_index_finished)
        self._index_cancel = Event()
        self._audio_index = StoryAudioIndex()
        self.saved_pack_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self._saved_pack_cancel = Event()
        self.saved_pack_runner.finished.connect(self._saved_pack_finished)
        self.import_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.import_runner.finished.connect(self._import_finished)
        self.importProgress.connect(self._import_progress)
        self.voice_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.decoderProgress.connect(self._decoder_progress)
        self.sourceAudioProgress.connect(self._source_audio_progress)
        self.voice_runner.finished.connect(self._voice_plan_finished)
        self.audition_service = audition_service or _preview_service_factory()
        reserve_backend = getattr(
            type(self.audition_service), "reserve_generation_backend", None
        )
        if isinstance(self.generator, OfflineGenerationWorker) and callable(
            reserve_backend
        ):
            self.generator.backend_reservation = lambda backend, cancellation: (
                reserve_backend(
                    self.audition_service,
                    backend,
                    cancel_event=cancellation or self.voice_cancel_event,
                )
            )
        preview_root = getattr(self.audition_service, "root", None)
        if not isinstance(preview_root, (str, Path)):
            owner = getattr(self.audition_service, "owner", None)
            preview_root = getattr(getattr(owner, "service", None), "root", None)
        self.content_advisor = PreviewContentAdvisor(
            preview_root if isinstance(preview_root, (str, Path)) else None
        )
        self._narrator_player = preview_player
        self._narrator_player_connected = False
        self._summary_preview_target: str | None = None
        self.summary_voice_preview = StoryVoicePreview(
            self.audition_service,
            self,
            player=preview_player,
            thread_pool=thread_pool,
        )
        self.input_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.input_runner.finished.connect(self._generation_input_finished)
        self.sequence_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.sequence_runner.finished.connect(self._prepared_sequence_finished)
        self.generation_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.generation_runner.finished.connect(self._generation_finished)
        self.retake_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.retake_runner.progressChanged.connect(self._retake_progress)
        self.retake_runner.finished.connect(self._retakes_finished)
        self.recovery_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.recovery_runner.finished.connect(self._recovery_finished)
        self.publication_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.publication_runner.finished.connect(self._publication_finished)
        self._voice_progress_started_at: float | None = None
        self._voice_progress_updated_at = monotonic()
        self.progress_timer = QTimer(self)
        self.progress_timer.setInterval(500)
        self.progress_timer.timeout.connect(self._poll_generation_progress)
        self.progress_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.progress_runner.finished.connect(self._progress_finished)
        for runner in (
            self.discovery_runner,
            self.import_runner,
            self.voice_runner,
            self.input_runner,
            self.sequence_runner,
            self.generation_runner,
            self.retake_runner,
            self.recovery_runner,
            self.publication_runner,
            self.saved_pack_runner,
        ):
            runner.activeChanged.connect(self.activityChanged.emit)

    def _initialize_state(self) -> None:
        self._refresh_focus: QWidget | None = None
        self._progress_baseline: tuple[float, int] | None = None
        self._progress_snapshot: OfflineGenerationProgress | None = None
        self._reading_line_id: str | None = None
        self._progress_changed_at = monotonic()
        self._progress_error: str | None = None
        self._last_confirmed_runtime_status: str | None = None
        self.import_cancel_event = Event()
        self.voice_cancel_event = Event()
        self._preparing_output = Event()
        self.workflow = PreparationState()
        self._automatic_import = False
        self._content: tuple[GameContent, ...] = ()
        self._displayed_content: GameContent | None = None
        self._story_selection_drafts: dict[str, set[str]] = {}
        self._story_groups: dict[str, QTreeWidgetItem] = {}
        self._story_group_expansion: dict[tuple[str, str], bool] = {}
        self._story_filter_key: tuple[str | None, str, str | None] | None = None
        self._filtered_story_group_expansion: dict[str, bool] = {}
        self._unsaved_story_selections: dict[
            str, tuple[GameContent, tuple[str, ...]]
        ] = {}
        self._stories_with_jobs: set[str] = set()
        self._preparation_catalog_error: Exception | None = None
        self._job: PregenerationJob | None = None
        self._selection_error = ""
        self._voice_plan: VoicePlan | None = None
        self._unconfirmed_groups: frozenset[str] | None = None
        self._voice_plan_before_edit: VoicePlan | None = None
        self._voice_change_rows: tuple[tuple[str, str], ...] = ()
        self._prepared_voice_manifest: str | Path | None = None
        self._prepared_voice_job: str | None = None
        self._generation_input: PregenerationInput | None = None
        self._accepted_result_lines: frozenset[str] = frozenset()
        self._retake_count = 0
        self._prepared_sequence_result: PreparedSequenceResult | None = None
        self._generation_result: OfflineGenerationResult | None = None
        self._recovery_result: OfflineRecoveryResult | None = None
        self._pack_result: OfflinePackResult | None = None
        self._generation_configuration: tuple[AppSettings, str | None] | None = None
        self._provisional_binding_rollback: VoiceBindingRollback | None = None
        self._preparation_changes: OfflinePreparationChanges | None = None
        self._resume_error_details = ""

    def _configure_window(self) -> None:
        self.setWindowTitle("Generate story audio")
        self.setMinimumSize(620, 440)
        self.resize(860, 720)
        self.step = QLabel("Story library")
        self.step.setProperty("step", True)
        self.step.setAccessibleName("Stories")
        self.story_context = QLabel("Select the stories you want to read.")
        self.story_context.setWordWrap(True)
        self.story_context.setAccessibleName("Selected stories")
        self.story_context.hide()

    def _build_model_controls(self) -> QWidget:
        self.engine_choice = InstalledModelPicker()
        self.engine_choice.opening.connect(
            lambda: self._models_changed(only_if_selection_changed=True)
        )
        self.engine_choice.setAccessibleName("Speech model for Stories")
        self._refresh_engine_choices()
        self.engine_choice.currentIndexChanged.connect(self._engine_changed)
        self.models_button = QPushButton()
        self.models_button.clicked.connect(self.model_setup.open_catalog)
        self.engine_controls = ModelPickerRow(self.engine_choice, self.models_button)

        controls = QWidget()
        layout = QVBoxLayout(controls)
        layout.setContentsMargins(0, 0, 0, 0)
        fields = QFormLayout()
        fields.setContentsMargins(0, 0, 0, 0)
        fields.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        fields.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        fields.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        fields.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.model_label = QLabel("Speech model")
        self.model_label.setBuddy(self.engine_controls)
        fields.addRow(self.model_label, self.engine_controls)
        layout.addLayout(fields)

        self.pocket_setup = PocketSetupControl(
            self, model_setup=self.model_setup, catalog_only=True
        )
        self.pocket_setup.readyChanged.connect(self._pocket_ready_changed)
        self._update_pocket_setup_visibility()

        layout.addWidget(self.pocket_setup)
        return controls

    def _build_source_controls(self) -> None:
        self._offer_game_source: bool | None = None
        self.game_source_button = QPushButton("Choose game...")
        self.game_source_button.setAutoDefault(False)
        self.game_source_button.setAccessibleDescription(
            "Switch games or import game content"
        )
        self.game_source_menu = GameSourceMenu(self.game_source_button)
        self.game_source_button.setMenu(self.game_source_menu)
        self.game_source_menu.source_selected.connect(self._source_changed)
        self.game_source_menu.aboutToShow.connect(self._game_source_menu_opened)
        self.detect_game_action = self.game_source_menu.addAction("Find installed game")
        set_action_icon(self.detect_game_action, "locate-fixed")
        self.detect_game_action.triggered.connect(self.import_installed_game)
        self.import_game_folder_action = self.game_source_menu.addAction(
            "Choose game folder..."
        )
        set_action_icon(self.import_game_folder_action, "folder-open")
        self.import_game_folder_action.triggered.connect(self.choose_game_folder)
        self.import_index_action = self.game_source_menu.addAction(
            "Import extracted story index..."
        )
        set_action_icon(self.import_index_action, "file-text")
        self.import_index_action.triggered.connect(self.browse)

        self.source_summary = QLabel()
        self.refresh_sources = QPushButton()
        self.refresh_sources.setAutoDefault(False)
        self.refresh_sources.setAccessibleName("Refresh game content")
        self.refresh_sources.setToolTip("Refresh game content")
        set_action_icon(self.refresh_sources, "refresh-cw")
        self.refresh_sources.setFixedWidth(self.refresh_sources.sizeHint().height() + 8)
        self.refresh_sources.clicked.connect(self.refresh)
        self.refresh_sources.hide()
        self.source_controls = QWidget()
        row = QHBoxLayout(self.source_controls)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.game_source_button)
        row.addWidget(self.source_summary)
        row.addWidget(self.refresh_sources)
        row.addStretch()

    def _game_source_menu_opened(self) -> None:
        self._offer_game_source = False

    def _offer_first_game(self) -> None:
        if (
            self._offer_game_source
            and not self._content
            and self.game_source_button.isVisible()
            and self.game_source_button.isEnabled()
            and self.workflow.stage is not PreparationStage.IMPORTING
        ):
            button = self.game_source_button
            self.game_source_menu.popup(button.mapToGlobal(QPoint(0, button.height())))

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if not self.isWindow() and not self.has_pending_work():
            self._set_cancel_action()
        QTimer.singleShot(0, self, self._offer_first_game)

    def _set_cancel_action(
        self, task: str | None = None, *, close: bool = False
    ) -> None:
        # Only a standalone dialog needs a dismissal action. The embedded
        # library offers a way back from results and a stop during work.
        back = not self.isWindow() and self._pack_result is not None and task is None
        self.cancel_button.setVisible(self.isWindow() or task is not None or back)
        label = "Back to stories" if back else "Close" if close else "Cancel"
        self.cancel_button.setText(task or label)
        set_action_icon(self.cancel_button, "chevron-left" if back else "x")

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if not self.isWindow() and event.key() == Qt.Key.Key_Escape:
            if not self.cancel_button.isHidden():
                self.cancel_button.click()
            elif self.workflow.awaiting_confirmation:
                self.back_to_story_selection.click()
            elif not self.progress_change_selection.isHidden():
                self.progress_change_selection.click()
            event.accept()
            return
        super().keyPressEvent(event)

    def _build_story_selection_controls(self) -> tuple[QHBoxLayout, QHBoxLayout]:
        self._build_story_list_controls()
        story_filters = self._build_story_filters()
        selection_actions = self._build_story_selection_actions()
        self._build_story_selection_status()
        return story_filters, selection_actions

    def _build_story_list_controls(self) -> None:
        self.source_status = QLabel()
        self.source_status.setWordWrap(True)
        self.source_status.setAccessibleName("Game content status")
        self.stories = _StoryTree()
        self.story_selection_header = _StorySelectionHeader(self.stories)
        self.stories.setHeader(self.story_selection_header)
        self.stories.setHeaderLabels(("", "Audio status"))
        self.stories.headerItem().setTextAlignment(
            0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.stories.headerItem().setTextAlignment(
            1, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.story_selection_header.checkbox.clicked.connect(self._set_all_checked)
        self.stories.header().setStretchLastSection(False)
        self.stories.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.stories.header().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        self.stories.setIndentation(18)
        self.stories.setAlternatingRowColors(True)
        self.stories.setAccessibleName("Stories, stages, and chapters")
        self.stories.setAccessibleDescription(
            "Check a story to select all its episodes, or check individual episodes. "
            "Space toggles the focused checkbox."
        )
        self.stories.update_minimum_height()
        self.stories.itemChanged.connect(self._story_item_changed)
        self.stories.currentItemChanged.connect(self._story_audio_changed)
        self.stories.itemExpanded.connect(self._story_group_expansion_changed)
        self.stories.itemCollapsed.connect(self._story_group_expansion_changed)
        self.story_details = QWidget()
        self.story_details.setProperty("storyDetails", True)
        self.story_details.hide()
        self.viewed_story = _ViewedStoryTitle()
        self.viewed_selection = QLabel()
        self.viewed_selection.setProperty("storyMembership", True)
        self.story_audio_status = QLabel()
        self.story_audio_status.setTextFormat(Qt.TextFormat.PlainText)
        self.story_audio_status.setWordWrap(True)
        self.story_audio_status.setAccessibleName("Story audio coverage")
        self.use_prepared_narrator = QPushButton("Use prepared narration")
        self.use_prepared_narrator.clicked.connect(self.preparedNarratorRequested)
        self.use_prepared_narrator.hide()
        heading = QHBoxLayout()
        heading.setSpacing(8)
        heading.addWidget(QLabel("Viewing"))
        heading.addWidget(self.viewed_story, 1)
        heading.addWidget(self.viewed_selection)
        audio = QHBoxLayout()
        audio.addWidget(self.story_audio_status, 1)
        audio.addWidget(self.use_prepared_narrator)
        details = QVBoxLayout(self.story_details)
        details.setContentsMargins(10, 5, 10, 5)
        details.setSpacing(2)
        details.addLayout(heading)
        details.addLayout(audio)

    def _build_story_filters(self) -> QHBoxLayout:
        self.story_search = _LibrarySearch()
        self.story_search.setPlaceholderText("Search stories...")
        self.story_search.setAccessibleName(
            "Search stories by title, character, or episode"
        )
        self.story_search.setClearButtonEnabled(True)
        self.story_search.textChanged.connect(self._filter_stories)
        self.story_search.returnPressed.connect(self._open_story_match)
        self.story_filter = QComboBox()
        self.story_filter.setAccessibleName("Filter stories")
        for label, status in (
            ("All stories", None),
            ("Audio needed", "not_started"),
            ("Preparing", "preparing"),
            ("Selected", "selected"),
            ("Some audio saved", "in_progress"),
            ("Ready", "ready"),
            ("Needs attention", "attention"),
        ):
            self.story_filter.addItem(label, status)
        self.story_filter.currentIndexChanged.connect(self._filter_stories)
        story_filters = QHBoxLayout()
        story_filters.addWidget(self.story_search, 1)
        story_filters.addWidget(self.story_filter)
        self.expand_stories_button = QPushButton("Expand all")
        set_action_icon(self.expand_stories_button, "expand")
        self.expand_stories_button.setToolTip("Show every story and stage")
        self.expand_stories_button.clicked.connect(self._toggle_story_expansion)
        story_filters.addWidget(self.expand_stories_button)
        self.story_filter_status = QLabel()
        self.story_filter_status.setProperty("storyTotals", True)
        self.story_filter_status.setWordWrap(True)
        self.story_filter_status.setAccessibleName("Shown and selected story counts")
        self.no_matching_stories = QLabel("No matching stories")
        self.clear_story_filters = QPushButton("Clear filters")
        self.clear_story_filters.setAutoDefault(False)
        self.clear_story_filters.clicked.connect(self._clear_story_filters)
        empty = QVBoxLayout(self.stories.viewport())
        empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty.addWidget(self.no_matching_stories, 0, Qt.AlignmentFlag.AlignHCenter)
        empty.addWidget(self.clear_story_filters, 0, Qt.AlignmentFlag.AlignHCenter)
        self.no_matching_stories.hide()
        self.clear_story_filters.hide()
        self.hidden_story_notice = QPushButton()
        self.hidden_story_notice.setFlat(True)
        self.hidden_story_notice.clicked.connect(self._show_selected_stories)
        self.hidden_story_notice.hide()
        return story_filters

    def _build_story_selection_actions(self) -> QHBoxLayout:
        selection_actions = QHBoxLayout()
        self.clear_story_selection_button = QPushButton("Clear selection")
        set_action_icon(self.clear_story_selection_button, "x")
        self.clear_story_selection_button.setToolTip(
            "Clear every selected story, including stories hidden by filters"
        )
        self.clear_story_selection_button.clicked.connect(
            lambda: self._set_all_checked(False, include_hidden=True)
        )
        self.selection_line_count = QLabel()
        self.selection_line_count.setProperty("storyLines", True)
        self.selection_line_count.setAccessibleName("Lines in the selected stories")
        selection_actions.setSpacing(10)
        selection_actions.addWidget(self.selection_line_count)
        selection_actions.addWidget(self.story_filter_status, 1)
        selection_actions.addWidget(self.clear_story_selection_button)
        return selection_actions

    def _build_story_selection_status(self) -> None:
        self.edit_story_voices = QPushButton("Edit voices…")
        set_action_icon(self.edit_story_voices, "settings")
        self.edit_story_voices.setAccessibleName("Edit voices for selected stories")
        self.edit_story_voices.setToolTip(
            "Review voices and see how many lines need new audio for the selected stories."
        )
        self.edit_story_voices.clicked.connect(self._edit_story_voices_requested)
        self.edit_story_voices.hide()
        self.selection_notice = InlineNotice()
        self.selection_status = self.selection_notice.label
        self.selection_status.setAccessibleName("Preparation error")
        self.selection_notice_scroll = QScrollArea()
        self.selection_notice_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.selection_notice_scroll.setWidgetResizable(True)
        self.selection_notice_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.selection_notice_scroll.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum
        )
        self.selection_notice_scroll.setWidget(self.selection_notice)
        self.selection_notice_scroll.hide()
        self._size_selection_notice()
        self.resume_status = QLabel()
        self.resume_status.setTextFormat(Qt.TextFormat.PlainText)
        self.resume_status.setWordWrap(True)
        self.resume_status.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        self.resume_status.setAccessibleName("Story generation status detail")
        self.copy_resume_error = copy_text_button(
            "Copy error details", lambda: self._resume_error_details, self
        )
        self.copy_resume_error.setAccessibleName("Copy generation error details")
        self.copy_resume_error.hide()

    def _build_progress_panel(self) -> None:
        self.progress_panel = QWidget()
        self.progress_phase = QLabel()
        self.progress_phase.setTextFormat(Qt.TextFormat.PlainText)
        self.progress_phase.setWordWrap(True)
        self.progress_phase.setProperty("heading", True)
        self.progress_phase.setAccessibleName("Story generation stage")
        phase_font = self.progress_phase.font()
        phase_font.setBold(True)
        phase_font.setPointSizeF(phase_font.pointSizeF() * 1.2)
        self.progress_phase.setFont(phase_font)
        self.progress_game_title = QLabel(wordWrap=True)
        self.progress_game_title.setTextFormat(Qt.TextFormat.PlainText)
        self.progress_game_title.setProperty("heading", True)
        self.progress_scope = QWidget()
        scope_layout = QHBoxLayout(self.progress_scope)
        scope_layout.setContentsMargins(0, 0, 0, 0)
        scope_layout.setSpacing(12)
        scope_layout.addWidget(self.progress_game_title)
        self.progress_selected_stories = QLabel()
        self.progress_selected_chapters = QLabel()
        for label, name in (
            (self.progress_selected_stories, "Selected stories"),
            (self.progress_selected_chapters, "Selected chapters"),
        ):
            label.setAccessibleName(name)
            scope_layout.addWidget(label)
        self.progress_configuration = QLabel()
        self.progress_configuration.setWordWrap(True)
        self.progress_configuration.setAccessibleName("Locked generation configuration")
        self.copy_progress_configuration = copy_text_button(
            "Copy config details", self._full_generation_details, self
        )
        self.copy_progress_configuration.setAccessibleName(
            "Copy locked generation configuration"
        )
        self.progress_bar = QProgressBar()
        self.progress_bar.setAccessibleName("Audio generation progress")
        self.progress_bar.setTextVisible(True)
        self.progress_counts = QLabel()
        self.progress_counts.setAccessibleName("Processed lines")
        self.progress_counts.setWordWrap(True)
        self.progress_counts.setProperty("roleCaption", True)
        self.progress_timing = QLabel()
        self.progress_timing.setTextFormat(Qt.TextFormat.PlainText)
        self.progress_timing.setWordWrap(True)
        self.progress_timing.setAccessibleName("Progress freshness and remaining time")
        self.progress_timing.setProperty("step", True)
        self.progress_timing.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.progress_runtime = QLabel()
        self.progress_runtime.setWordWrap(True)
        self.progress_runtime.setTextFormat(Qt.TextFormat.PlainText)
        self.progress_runtime.setAccessibleName("Offline generation device")
        self.progress_cancel_consequence = QLabel()
        self.progress_cancel_consequence.setAccessibleName(
            "Cancel and resume consequence"
        )
        self.progress_cancel_consequence.setWordWrap(True)
        self.results_summary = StoryGenerationSummary()
        self._build_progress_story_readiness()
        self.play_ready_button = QPushButton("Read")
        self.play_ready_button.setProperty("mainAction", True)
        set_action_icon(self.play_ready_button, "play")
        self.play_ready_button.clicked.connect(self._request_progress_reading)
        self._layout_progress_panel()

    def _request_progress_reading(self) -> None:
        # Only in-progress audio needs a temporary connection to this job.
        # Normal Reading discovers saved audio, including reopened results.
        self.readingRequested.emit(self._pack_result is None)

    def set_reading_status(self, message: str) -> None:
        self.reading_status.setText(message)
        self.reading_status.setVisible(bool(message))

    def set_voice_editor_open(self, opened: bool) -> None:
        if self._voice_editor_open == opened:
            return
        self._voice_editor_open = opened
        if self.workflow.awaiting_confirmation:
            if opened:
                self.summary_voice_preview.pause_preparation()
            else:
                self.summary_voice_preview.resume_preparation()
            self._refresh_voice_confirmation()
        elif not self.has_pending_work():
            self._set_import_controls(True)

    def _build_progress_story_readiness(self) -> None:
        self.progress_story_readiness_label = QLabel("Reading availability")
        self.progress_story_readiness_label.setToolTip(
            "Includes original game audio and prepared speech. Read without waiting "
            "shows how many lines can be read in a row from the start or current "
            "position before more audio is needed."
        )
        self.progress_story_readiness_label.setProperty("roleCaption", True)
        self.progress_read_hint = QLabel(wordWrap=True)
        self.progress_read_hint.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.progress_read_hint.hide()
        self.progress_story_readiness = _StoryStatusTree()
        self.progress_story_readiness.setColumnCount(3)
        self.progress_story_readiness.setHeaderLabels(
            ["Story", "Ready lines", "Read without waiting"]
        )
        self.progress_story_readiness.setRootIsDecorated(False)
        self.progress_story_readiness.setItemsExpandable(True)
        self.progress_story_readiness.setIndentation(18)
        self._progress_story_selections: tuple[StorySelection, ...] = ()
        self._progress_story_items: dict[str, QTreeWidgetItem] = {}
        self._progress_story_groups: list[tuple[QTreeWidgetItem, tuple[str, ...]]] = []
        self.progress_story_readiness.setAlternatingRowColors(True)
        self.progress_story_readiness.header().setStretchLastSection(False)
        self.progress_story_readiness.header().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        for column in (1, 2):
            self.progress_story_readiness.header().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        self.progress_story_readiness.setAccessibleName("Audio availability by story")
        self.progress_story_readiness.setAccessibleDescription(
            "Story totals cover selected chapters. Use Left and Right to collapse "
            "or expand a story and inspect its chapters."
        )
        self.progress_story_readiness.setSelectionMode(
            QAbstractItemView.SelectionMode.NoSelection
        )
        self.progress_story_readiness.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.progress_story_readiness.setWordWrap(True)
        self.progress_story_readiness.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored
        )
        self.progress_story_readiness.setMinimumHeight(134)

    def _layout_progress_panel(self) -> None:
        progress_layout = QVBoxLayout(self.progress_panel)
        progress_layout.setContentsMargins(0, 0, 0, 0)
        title = QHBoxLayout()
        title.addWidget(self.progress_phase, 1)
        title.addWidget(self.progress_scope)
        progress_layout.addLayout(title)
        progress_layout.addWidget(self.resume_status)
        progress_layout.addWidget(self.progress_bar)
        line = QHBoxLayout()
        line.addWidget(self.progress_counts, 2)
        line.addWidget(self.progress_timing, 3)
        progress_layout.addLayout(line)
        progress_layout.addWidget(self.results_summary)
        self.failures_panel = PreparationFailuresPanel(
            self, thread_pool=self.progress_runner.thread_pool
        )
        self.failures_panel.line_location = self._failure_location
        self.failures_panel.recordingAccepted.connect(
            lambda line_id: self._add_result_recordings(frozenset({line_id}))
        )
        self.failures_panel.retakesRequested.connect(self._start_retakes)
        self._failure_counts: tuple[int, int] | None = None
        progress_layout.addWidget(self.failures_panel)
        self.readiness_panel = QWidget()
        chapters = QVBoxLayout(self.readiness_panel)
        chapters.setContentsMargins(0, 0, 0, 0)
        readiness = QHBoxLayout()
        readiness.addWidget(self.progress_story_readiness_label)
        readiness.addWidget(self.progress_read_hint, 1)
        chapters.addLayout(readiness)
        chapters.addWidget(self.progress_story_readiness, 1)
        progress_layout.addWidget(self.readiness_panel, 1)
        self.failures_panel.toggle.toggled.connect(self.readiness_panel.setHidden)
        self.progress_change_selection = QPushButton("Change stories or voices...")
        set_action_icon(self.progress_change_selection, "pencil")
        self.progress_change_selection.clicked.connect(self._return_to_story_selection)
        self.progress_change_selection.hide()
        progress_layout.addWidget(
            self.progress_change_selection, alignment=Qt.AlignmentFlag.AlignLeft
        )
        self.progress_details_toggle = SectionButton("Generation details")
        self.progress_details_toggle.setAccessibleDescription(
            "Show device, locked voice and model configuration, and source details"
        )
        progress_layout.addWidget(
            self.progress_details_toggle, alignment=Qt.AlignmentFlag.AlignLeft
        )
        self.progress_details = QWidget()
        details_layout = QVBoxLayout(self.progress_details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        configuration_row = QHBoxLayout()
        configuration_row.addWidget(self.progress_configuration, 1)
        configuration_row.addWidget(self.copy_progress_configuration)
        details_layout.addWidget(self.progress_runtime)
        details_layout.addLayout(configuration_row)
        details_layout.addWidget(self.story_context)
        progress_layout.addWidget(self.progress_details)
        self.progress_details.hide()
        self.progress_details_toggle.toggled.connect(self.progress_details.setVisible)
        self.progress_panel.hide()

    def _build_voice_confirmation(self) -> None:
        self.voice_confirmation = QWidget()
        self.voice_confirmation.installEventFilter(self.summary_voice_preview)
        self.voice_confirmation.setVisible(False)
        self.confirmed_narrator = QLabel(
            wordWrap=True, textFormat=Qt.TextFormat.PlainText
        )
        self.confirmed_narrator.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.confirmed_narrator.setAccessibleName("Narrator for generated audio")
        self.edit_confirmed_narrator = QPushButton("Change…")
        self.edit_confirmed_narrator.setAccessibleName("Change narrator voice")
        self.edit_confirmed_narrator.setToolTip(
            "Choose the narrator voice for Stories."
        )
        set_action_icon(self.edit_confirmed_narrator, "settings")
        self.play_summary_narrator = QPushButton("Play")
        set_action_icon(self.play_summary_narrator, "play")
        self.play_summary_narrator.setAccessibleName("Play narrator preview")
        self.play_summary_narrator.setToolTip("Play the narrator preview.")
        self.play_summary_narrator.clicked.connect(self._play_summary_narrator)
        self.edit_confirmed_narrator.clicked.connect(self._choose_game_narrator)
        self.change_summary = QLabel()
        self.change_summary.setWordWrap(True)
        self.change_summary.setAccessibleName("Changes before generation")
        self._build_generation_estimate()
        self._build_narrator_confirmation_controls()
        self._build_voice_route_confirmation_controls()
        self._confirmation_notice = VoicePreviewNotice(
            "Story voice selection status", compact=True
        )
        self.voice_confirmation_status = self._confirmation_notice.text
        self.copy_confirmation_error = copy_text_button(
            "Copy",
            self.voice_confirmation_status.toPlainText,
            self._confirmation_notice,
        )
        self.copy_confirmation_error.setAccessibleName("Copy voice error details")
        self.copy_confirmation_error.setAutoDefault(False)
        notice_layout = self._confirmation_notice.layout()
        assert notice_layout is not None
        notice_layout.setContentsMargins(10, 3, 6, 3)
        notice_layout.addWidget(self.copy_confirmation_error)
        self.summary_voice_preview.statusChanged.connect(
            self._summary_preview_status_changed
        )
        self.summary_voice_preview.errorOccurred.connect(
            lambda message: self._set_confirmation_status(message, error=True)
        )
        self.summary_voice_preview.activeChanged.connect(self._summary_preview_changed)
        self.summary_voice_preview.stateChanged.connect(
            lambda _state: self._summary_preview_changed(
                self.summary_voice_preview.active
            )
        )
        self._layout_voice_confirmation()
        uses_chooser = self.game_narrator_chooser is not None
        self.edit_confirmed_narrator.setVisible(uses_chooser)
        self.confirmed_narrator.setVisible(uses_chooser)
        self.narrator_controls.setVisible(not uses_chooser)

    def _build_generation_estimate(self) -> None:
        self.generation_estimate = _WrappingPanel()
        self.generation_estimate.setAccessibleName("Confirmed generation estimate")
        self.generation_estimate.setProperty("storyDetails", True)
        layout = QHBoxLayout(self.generation_estimate)
        layout.setContentsMargins(10, 6, 10, 6)
        self._generation_values: dict[str, tuple[QWidget, QLabel]] = {}
        for caption in (
            "To generate",
            "Saved recordings",
            "Original game audio",
            "Additional storage",
        ):
            metric = QWidget()
            column = QVBoxLayout(metric)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(2)
            title = QLabel(caption, wordWrap=True)
            value = QLabel(wordWrap=True)
            value.setProperty("roleCaption", True)
            value.setAccessibleName(caption)
            column.addWidget(title)
            column.addWidget(value)
            layout.addWidget(metric, 1)
            self._generation_values[caption] = (metric, value)
        self.generation_estimate.hide()

    def _build_narrator_confirmation_controls(self) -> None:
        self.narrator_choice = QComboBox()
        self._narrator_choices: tuple[VoiceChoice, ...] | None = None
        self.narrator_choice.setAccessibleName("Narrator voice for offline generation")
        self.narrator_choice.currentIndexChanged.connect(self._narrator_choice_changed)
        self.play_narrator_reference = QPushButton("Reference")
        set_playback_button_state(
            self.play_narrator_reference, "idle", label="original game reference"
        )
        self.play_narrator_reference.clicked.connect(self._play_narrator_reference)
        narrator_choice_row = QHBoxLayout()
        narrator_choice_row.setContentsMargins(0, 0, 0, 0)
        narrator_choice_row.addWidget(self.narrator_choice, 1)
        narrator_choice_row.addWidget(self.play_narrator_reference)
        self.narrator_controls = QWidget()
        self.narrator_controls.setLayout(narrator_choice_row)

    def _build_voice_route_confirmation_controls(self) -> None:
        self.voice_search = _LibrarySearch()
        self.voice_search.setPlaceholderText("Find a character or voice…")
        self.voice_search.setAccessibleName("Find a character or assigned voice")
        self.voice_search.setClearButtonEnabled(True)
        self.voice_search.textChanged.connect(self._filter_voice_routes)
        self.voice_search.returnPressed.connect(self._focus_voice_match)
        self.voice_filter = QComboBox()
        self.voice_filter.setAccessibleName("Filter character voices")
        self.voice_filter.setToolTip(
            "Only the list is filtered. Generation includes all selected stories."
        )
        self.voice_filter.currentIndexChanged.connect(self._filter_voice_routes)
        self._voice_list_job: str | None = None
        self._voice_rows: tuple[_VoiceRouteRow, ...] = ()
        self.voice_routes = _VoiceRouteList()
        role_portraits().changed.connect(self._refresh_route_portraits)
        self.voice_routes.setIconSize(QSize(34, 34))
        self.voice_routes.setAccessibleName("Character voices for selected stories")
        self._summary_preview_rows: dict[str, QPushButton] = {}
        self.voice_routes.setAlternatingRowColors(True)
        self.voice_routes.setVerticalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self.voice_routes_header = self.voice_routes.header
        self.voice_routes.itemDoubleClicked.connect(
            lambda _item: self._choose_character_voice()
        )
        self.voice_route_details = QLabel()
        self.voice_route_details.setTextFormat(Qt.TextFormat.PlainText)
        self.voice_route_details.setWordWrap(True)
        self.voice_route_details.setAccessibleName("Selected voice reference details")
        self.voice_routes.currentItemChanged.connect(self._show_voice_route_details)
        self.voice_route_summary = QLabel()
        self.voice_route_summary.setWordWrap(True)
        self.voice_route_summary.setProperty("roleCaption", True)
        self.voice_routes_empty = QLabel(
            "No character voices need to be chosen for these stories."
        )
        self.voice_routes_empty.setWordWrap(True)
        self.voice_routes_empty.setAccessibleName("Character voice list status")
        self.voice_routes_empty.hide()
        self.no_matching_voices = QLabel("No matching characters")
        self.no_matching_voices.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.no_matching_voices.hide()
        empty = QVBoxLayout(self.voice_routes.viewport())
        empty.addWidget(self.no_matching_voices)
        self.inspect_character_voice = QPushButton("Change voice…")
        set_action_icon(self.inspect_character_voice, "settings")
        self.inspect_character_voice.setAccessibleDescription(
            "Listen to a role's game references and choose its voice."
        )
        self.inspect_character_voice.setEnabled(False)
        self.inspect_character_voice.clicked.connect(self._choose_character_voice)
        self.voice_routes.currentItemChanged.connect(
            lambda _item, _previous: self._stop_summary_preview()
        )
        self.link_identity = QPushButton("Link same person...")
        set_action_icon(self.link_identity, "link")
        self.link_identity.clicked.connect(self._link_selected_person)
        self.unlink_identity = QPushButton("Unlink name")
        set_action_icon(self.unlink_identity, "unlink")
        self.unlink_identity.clicked.connect(self._unlink_selected_person)
        self.identity_suggestion = QLabel()
        self.identity_suggestion.setTextFormat(Qt.TextFormat.PlainText)
        self.identity_suggestion.setWordWrap(True)
        self.identity_suggestion.setAccessibleName("Possible same-person match")
        self.identity_suggestion.hide()
        self.voice_routes.currentItemChanged.connect(
            lambda _item, _previous: self._update_voice_route_actions()
        )
        self._build_more_voice_actions()
        self.back_to_story_selection = QPushButton("Stories")
        set_action_icon(self.back_to_story_selection, "chevron-left")
        self.back_to_story_selection.setAccessibleName("Back to stories")
        self.back_to_story_selection.setToolTip("Back to story selection.")
        self.back_to_story_selection.clicked.connect(self._return_to_story_selection)

    def _build_more_voice_actions(self) -> None:
        self.more_voice_actions_toggle = SectionButton("More actions")
        self.more_voice_actions = QWidget()
        actions = QVBoxLayout(self.more_voice_actions)
        actions.setContentsMargins(8, 4, 8, 4)
        actions.addWidget(self.voice_route_details)
        actions.addWidget(self.identity_suggestion)
        buttons = QHBoxLayout()
        buttons.addWidget(self.link_identity)
        buttons.addWidget(self.unlink_identity)
        buttons.addStretch()
        self.rematch_voices = QPushButton("Rematch voices…")
        self.rematch_voices.setAccessibleName(
            "Rematch character voices for selected stories"
        )
        self.rematch_voices.setToolTip(
            "Match character voices again for all selected stories."
        )
        self.rematch_voices.clicked.connect(self._rematch_character_voices)
        buttons.addWidget(self.rematch_voices)
        actions.addLayout(buttons)
        self.more_voice_actions.hide()
        self.more_voice_actions_toggle.toggled.connect(
            self._update_confirmation_options
        )

    def _layout_voice_confirmation(self) -> None:
        confirmation_layout = QVBoxLayout(self.voice_confirmation)
        confirmation_layout.setContentsMargins(0, 0, 0, 0)
        self.narrator_panel = QWidget()
        self.narrator_panel.setProperty("storyDetails", True)
        self.narrator_panel.setAccessibleName("Narrator")
        narrator_row = QHBoxLayout(self.narrator_panel)
        narrator_row.setContentsMargins(10, 5, 6, 5)
        narrator_label = QLabel("Narrator")
        narrator_label.setProperty("roleCaption", True)
        narrator_row.addWidget(narrator_label)
        narrator_row.addSpacing(6)
        narrator_row.addWidget(self.confirmed_narrator, 1)
        narrator_row.addWidget(self.narrator_controls, 1)
        narrator_row.addWidget(self.play_summary_narrator)
        narrator_row.addWidget(self.edit_confirmed_narrator)
        confirmation_layout.addWidget(self.narrator_panel)
        self.character_heading = QLabel("Character voices")
        self.character_heading.setProperty("roleCaption", True)
        character_actions = QHBoxLayout()
        character_actions.addWidget(self.character_heading)
        character_actions.addWidget(self.voice_search, 1)
        character_actions.addWidget(self.voice_filter)
        confirmation_layout.addLayout(character_actions)
        confirmation_layout.addWidget(self.voice_route_summary)
        confirmation_layout.addWidget(self.voice_routes_header)
        confirmation_layout.addWidget(self.voice_routes, 1)
        confirmation_layout.addWidget(
            self.voice_routes_empty, 1, Qt.AlignmentFlag.AlignTop
        )
        actions = QHBoxLayout()
        actions.addWidget(self.back_to_story_selection)
        self.voice_scope = _ViewedStoryTitle()
        actions.addWidget(self.voice_scope, 1)
        self.summary_preview_progress = voice_preview_progress_label()
        self.summary_preview_progress.hide()
        actions.addWidget(self.summary_preview_progress, 1)
        self.summary_voice_preview.runner.progressChanged.connect(
            self._show_preview_progress
        )
        actions.addWidget(self.more_voice_actions_toggle)
        actions.addWidget(self.inspect_character_voice)
        confirmation_layout.addLayout(actions)
        self.confirmation_options_scroll = QScrollArea()
        self.confirmation_options_scroll.setWidgetResizable(True)
        self.confirmation_options_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.confirmation_options_scroll.setWidget(self.more_voice_actions)
        confirmation_layout.addWidget(self.confirmation_options_scroll)
        confirmation_layout.addWidget(self.generation_estimate)
        confirmation_layout.addWidget(self.change_summary)
        confirmation_layout.addWidget(self._confirmation_notice)
        self._update_confirmation_options()

    def _show_preview_progress(self, text: str) -> None:
        self.summary_preview_progress.setText(text)
        self.summary_preview_progress.setVisible(bool(text))
        self.voice_scope.setVisible(not text)

    def _set_confirmation_status(self, text: str, *, error: bool = False) -> None:
        self._confirmation_notice.set_message(text, error=error)
        self.copy_confirmation_error.setVisible(error)
        self._confirmation_notice.setVisible(bool(text))

    def _update_confirmation_options(self) -> None:
        actions_open = (
            self.voice_routes.currentItem() is not None
            and self.more_voice_actions_toggle.isChecked()
        )
        self.more_voice_actions.setVisible(actions_open)
        self.confirmation_options_scroll.setVisible(actions_open)
        line_height = self.fontMetrics().height()
        self.confirmation_options_scroll.setMinimumHeight(
            3 * line_height
            + self.confirmation_options_scroll.horizontalScrollBar().sizeHint().height()
        )
        self.confirmation_options_scroll.setMaximumHeight(10 * line_height)

    def _build_discovery_panel(self) -> None:
        self.discovery_panel = QGroupBox("Loading game content")
        self.discovery_panel.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Maximum,
        )
        self.discovery_panel.setAccessibleName("Loading game content")
        self.discovery_message = QLabel("Finding local stories...")
        self.discovery_message.setWordWrap(True)
        self.discovery_message.setStyleSheet("font-weight: 600;")
        self.discovery_progress = QProgressBar()
        self.discovery_progress.setRange(0, 0)
        self.discovery_progress.setTextVisible(False)
        self.discovery_progress.setAccessibleName("Finding local game content")
        self.discovery_layout = QVBoxLayout(self.discovery_panel)
        self.discovery_layout.addWidget(self.discovery_message)
        self.discovery_layout.addWidget(self.discovery_progress)
        self.discovery_panel.hide()

    def _build_buttons(self) -> None:
        self.reading_status = QLabel()
        self.reading_status.setWordWrap(True)
        self.reading_status.setTextFormat(Qt.TextFormat.PlainText)
        self.reading_status.setAccessibleName("Reading status")
        self.reading_status.hide()
        self.buttons = QDialogButtonBox()
        self.buttons.addButton(
            self.play_ready_button, QDialogButtonBox.ButtonRole.ActionRole
        )
        self.play_ready_button.hide()
        self.buttons.addButton(
            self.edit_story_voices, QDialogButtonBox.ButtonRole.ActionRole
        )
        cancel_button = self.buttons.addButton(
            "Cancel", QDialogButtonBox.ButtonRole.RejectRole
        )
        continue_button = self.buttons.addButton(
            "Continue", QDialogButtonBox.ButtonRole.AcceptRole
        )
        assert cancel_button is not None
        assert continue_button is not None
        self.cancel_button = cancel_button
        set_action_icon(self.cancel_button, "x")
        self.continue_button = continue_button
        self.continue_button.setProperty("mainAction", True)
        set_action_icon(self.continue_button, "chevron-right")
        self.continue_button.setDefault(True)
        self.continue_button.setAccessibleDescription(
            "Save this selection and continue with story audio"
        )
        self.continue_button.clicked.connect(self._continue_requested)
        self.cancel_button.clicked.connect(self._cancel_button_clicked)

    def _build_layout(
        self,
        model_controls: QWidget,
        story_filters: QHBoxLayout,
        selection_actions: QHBoxLayout,
    ) -> None:
        self.selection_panel = _StorySelectionPanel(
            self.source_controls, model_controls
        )
        selection_layout = QVBoxLayout(self.selection_panel)
        selection_layout.setContentsMargins(0, 0, 0, 0)
        selection_layout.setSpacing(4)
        selection_layout.addLayout(self.selection_panel.toolbar)
        selection_layout.addWidget(self.source_status)
        selection_layout.addWidget(self.selection_notice_scroll)
        self.story_browser = QWidget()
        story_browser = self.story_browser
        story_browser.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        story_layout = QVBoxLayout(story_browser)
        story_layout.setContentsMargins(0, 0, 0, 0)
        story_layout.setSpacing(4)
        story_layout.addLayout(story_filters)
        story_layout.addWidget(self.stories, 1)
        story_layout.addWidget(self.story_details)
        story_layout.addLayout(selection_actions)
        story_layout.addWidget(self.hidden_story_notice)
        selection_layout.addWidget(story_browser, 1)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.discovery_panel, alignment=Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self.progress_panel, 1)
        self.content_scroll = QScrollArea()
        self.content_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.content_scroll.setWidgetResizable(True)
        self.content_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.content_scroll.setWidget(content)
        shell = QVBoxLayout(self)
        shell.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        shell.addWidget(self.step)
        shell.addWidget(self.selection_panel, 1)
        shell.addWidget(self.voice_confirmation, 1)
        shell.addWidget(self.content_scroll, 1)
        shell.addWidget(self.copy_resume_error)
        self.progress_cancel_consequence.hide()
        shell.addWidget(self.progress_cancel_consequence)
        shell.addWidget(self.reading_status)
        shell.addWidget(self.buttons)
        self._configure_text_accessibility()

    def _size_selection_notice(self) -> None:
        line_height = self.fontMetrics().height()
        self.selection_notice_scroll.setMinimumHeight(line_height + 16)
        self.selection_notice_scroll.setMaximumHeight(3 * line_height + 16)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            if hasattr(self, "selection_notice_scroll"):
                self._size_selection_notice()
            if hasattr(self, "confirmation_options_scroll"):
                self._update_confirmation_options()

    def _configure_text_accessibility(self) -> None:
        make_text_copyable(self)
        # These labels share a row with a stretching sibling. Keep their text
        # width when make_text_copyable relaxes the width of wrapping labels.
        for label in (self.story_filter_status, self.progress_game_title):
            policy = label.sizePolicy()
            policy.setHorizontalPolicy(QSizePolicy.Policy.Preferred)
            label.setSizePolicy(policy)
        self.setTabOrder(self.story_search, self.story_filter)
        self.setTabOrder(self.story_filter, self.expand_stories_button)
        self.setTabOrder(
            self.expand_stories_button, self.story_selection_header.checkbox
        )
        self.setTabOrder(self.story_selection_header.checkbox, self.stories)
        self.setTabOrder(self.stories, self.use_prepared_narrator)
        self.setTabOrder(self.use_prepared_narrator, self.clear_story_selection_button)
        self.voice_route_details.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setTabOrder(self.voice_search, self.voice_filter)
        self.setTabOrder(self.voice_filter, self.voice_routes)
        self.setTabOrder(self.voice_routes, self.back_to_story_selection)
        self.setTabOrder(self.back_to_story_selection, self.more_voice_actions_toggle)
        self.setTabOrder(self.more_voice_actions_toggle, self.inspect_character_voice)
        self.setTabOrder(self.inspect_character_voice, self.voice_route_details)
        self.setTabOrder(self.voice_route_details, self.link_identity)
        self.setTabOrder(self.link_identity, self.unlink_identity)
        self.setTabOrder(self.unlink_identity, self.rematch_voices)

    def _record_story_stage(self, stage: str, **details: object) -> None:
        self.importer._record(f"stories-{stage}", **details)

    def _wait_for_story_action(self) -> None:
        self._selection_wait_started = monotonic()
        self._record_story_stage("user-action", outcome="waiting")

    def _story_action(self, action: str) -> None:
        if self._selection_wait_started is not None:
            self._record_story_stage(
                "user-action",
                outcome=action,
                elapsed_ms=(monotonic() - self._selection_wait_started) * 1000,
            )
            self._selection_wait_started = None
        self._record_story_stage("intent", outcome=action)

    def _finish_setup(self) -> None:
        availability = self.importer.availability()
        for action in (self.detect_game_action, self.import_game_folder_action):
            action.setEnabled(availability.available)
            if not availability.available:
                action.setToolTip(availability.message)
        if self._background_discovery:
            self._set_discovery_loading(True)
            QTimer.singleShot(0, self, self.refresh)
        else:
            self.refresh()

    def refresh(self) -> None:
        self._story_action("refresh")
        self._refresh_focus = self.focusWidget()
        self.discovery_message.setText("Finding local stories...")
        self._cancel_audio_index()
        self._audio_index = StoryAudioIndex()
        self._prepared_voice_manifest = None
        self._prepared_voice_job = None
        self._story_audio_changed()
        if self._background_discovery:
            self._set_discovery_loading(True)
            queued_at = monotonic()
            self._record_story_stage("discovery-queued", outcome="queued")
            self.discovery_runner.start(
                self._discover_content_and_check_updates, queued_at
            )
            return
        self._apply_discovery(self._discover_content())
        self._wait_for_story_action()

    def _choose_game_narrator(self) -> None:
        if self.has_pending_work():
            return
        assert self.game_narrator_chooser is not None
        self._stop_summary_preview()
        previous_voices = self.voice_library.bindings()
        settings = self.game_narrator_chooser(self.settings, self)
        if settings is None:
            return
        self.apply_narrator_settings(
            settings,
            voice_changed=self.voice_library.bindings() != previous_voices,
        )

    def _choose_character_voice(self) -> None:
        item = self.voice_routes.currentItem()
        if item is None or self.has_pending_work() or self._voice_plan_needs_update():
            return
        character = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(character, str) or not character:
            return
        if not self._generation_engine_available():
            self.model_setup.open_catalog()
            return
        self._open_character_voice(character)

    def _open_character_voice(self, character: str) -> None:
        self._stop_summary_preview()
        self._stop_narrator_reference()
        if self.game_narrator_chooser is not None:
            settings = self.game_narrator_chooser(
                self.settings, self, character=character
            )
        else:
            from vntts.game_narrator_ui import GameNarratorDialog

            dialog = GameNarratorDialog(
                self.settings,
                self,
                importer=self.importer,
                voice_library=self.voice_library,
                model_setup=self.model_setup,
                defer_voice_context=True,
            )
            dialog.set_voice_context(self._voice_plan, character=character)
            settings = (
                dialog.result_settings
                if dialog.exec() == QDialog.DialogCode.Accepted
                else None
            )
        if settings is not None:
            self.apply_narrator_settings(
                settings,
                voice_changed=True,
            )

    def _summary_preview_changed(self, active: bool) -> None:
        state = self.summary_voice_preview.state if active else "idle"
        unavailable = (
            self.play_summary_narrator.toolTip()
            if not self.play_summary_narrator.isEnabled()
            else None
        )
        self.play_summary_narrator.setText(
            "Stop" if active and self._summary_preview_target == "narrator" else "Play"
        )
        set_playback_button_state(
            self.play_summary_narrator,
            state if self._summary_preview_target == "narrator" else "idle",
            label="narrator preview",
        )
        self.play_summary_narrator.setAccessibleDescription("")
        if unavailable is not None:
            self.play_summary_narrator.setToolTip(unavailable)
        for group_id, button in self._summary_preview_rows.items():
            button.setText(
                "Stop"
                if active and group_id == self._summary_preview_target
                else "Play"
            )
            set_playback_button_state(
                button,
                state if group_id == self._summary_preview_target else "idle",
                label=f"voice for {button.property('voice_role')}",
            )
            button.setAccessibleDescription("")

    def _summary_preview_status_changed(self, message: str) -> None:
        button = (
            self.play_summary_narrator
            if self._summary_preview_target == "narrator"
            else self._summary_preview_rows.get(self._summary_preview_target or "")
        )
        if button is not None:
            button.setToolTip(f"{button.accessibleName()}.\n{preview_tooltip(message)}")
            button.setAccessibleDescription(message)

    def _stop_summary_preview(self, *, explicit: bool = False) -> None:
        self.summary_voice_preview.stop(explicit=explicit)
        self._summary_preview_changed(False)
        self._summary_preview_target = None

    def _summary_narrator_request(
        self, role: VoiceGroup | None = None
    ) -> tuple[VoicePlan, VoiceGroup, str]:
        plan = self._voice_plan
        source = self.narrator_choice.currentData()
        if plan is None or not isinstance(source, str):
            raise ValueError(
                "Choose a narrator in Voices before previewing its fallback."
            )
        for group in ((role,) if role is not None else ()) + plan.groups:
            if (
                group.narrator_candidate
                and group.narrator_candidate.source_id == source
            ):
                return plan, group, source
        settings = resolve_pregeneration_settings(self.settings).updated(
            speech_backend=plan.synthesis_backend,
            tts_model=plan.synthesis_model,
            tts_language=plan.synthesis_language,
            tts_profile=plan.synthesis_profile,
        )
        preview = narrator_preview_plan(
            settings, plan.voice_manifest, source, COMPARISON_PREVIEW_TEXT, plan=plan
        )
        return preview, preview.groups[0], source

    def _play_summary_narrator(self) -> None:
        self._play_summary_voice("narrator")

    def _play_summary_voice(self, target: str) -> None:
        if self._summary_preview_target == target and self.summary_voice_preview.active:
            self._stop_summary_preview(explicit=True)
            return
        if (
            not self.workflow.awaiting_confirmation
            or self._voice_editor_open
            or self._voice_plan is None
            or self.has_pending_work()
            or self._voice_plan_needs_update()
        ):
            return
        self._stop_summary_preview()
        self._set_confirmation_status("")
        self._stop_narrator_reference()
        self._summary_preview_target = target
        try:
            if target == "narrator":
                plan, group, source = self._summary_narrator_request()
            else:
                selected_group = next(
                    (
                        value
                        for value in self._voice_plan.groups
                        if value.group_id == target
                    ),
                    None,
                )
                if selected_group is None:
                    raise ValueError("Select a voice role first.")
                group = selected_group
                if group.route in {"narrator", "needs-audition"}:
                    plan, group, source = self._summary_narrator_request(group)
                elif group.route == "voice":
                    plan, source = self._voice_plan, group.source_id
                else:
                    raise ValueError(
                        "Inspect this role and choose a supported voice first."
                    )
            text = (
                COMPARISON_PREVIEW_TEXT
                if plan.synthesis_language in {None, "en", "English"}
                else group.sample_text
            )
            if not self.model_setup.is_ready_for_use(
                plan.synthesis_backend, model_name=plan.synthesis_model
            ):
                self.model_setup.open_catalog()
                return
            self.summary_voice_preview.play(plan, group, source, text)
        except (OSError, ValueError, PregenerationVoiceError) as error:
            logging.getLogger(__name__).exception("Unable to preview story voice")
            self._set_confirmation_status(
                f"Unable to preview this voice: {error}", error=True
            )

    def _selected_routing_role(self) -> str | None:
        item = self.voice_routes.currentItem()
        role = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        return role if isinstance(role, str) and role else None

    def _update_voice_route_actions(
        self, *, library: VoiceLibrary | None = None, changed: bool | None = None
    ) -> None:
        role = self._selected_routing_role()
        if library is None:
            library = self._read_voice_routes_library()
        if changed is None:
            changed = self._voice_plan_needs_update(library=library)
        available = not changed and not self.has_pending_work()
        ready = role is not None and available
        can_change = ready and not self._voice_editor_open
        self.inspect_character_voice.setEnabled(can_change)
        for button in self._summary_preview_rows.values():
            button.setEnabled(available and not self._voice_editor_open)
        if role and normalize_character_name(role) == "narrator":
            role = None
        linked = bool(role and library.linked_variant_key(role))
        aliases = self._linked_person_aliases(role, library=library)
        self.link_identity.setEnabled(
            can_change and bool(role) and not linked and not aliases
        )
        self.unlink_identity.setEnabled(can_change and (linked or bool(aliases)))
        suggestions = (
            self._suggested_person_links(role, library=library) if not linked else ()
        )
        if suggestions:
            matches = ", ".join(
                f"{target} ({len(suggestion.shared_portraits)} matching portraits, "
                f"{len(suggestion.shared_source_banks)} shared voice bank"
                f"{'s' if len(suggestion.shared_source_banks) != 1 else ''})"
                for target, suggestion in suggestions
            )
            self.identity_suggestion.setText(
                f"Possible same person: {matches}. Confirm before linking; "
                "Linking shares one voice across both names."
            )
        elif aliases:
            self.identity_suggestion.setText(f"Linked names: {', '.join(aliases)}")
        self.identity_suggestion.setAccessibleName(
            "Linked character names" if aliases else "Possible same-person match"
        )
        self.identity_suggestion.setVisible(bool(suggestions or aliases))
        self.more_voice_actions_toggle.setText(
            "More actions (possible match)" if suggestions else "More actions"
        )

    def _read_voice_routes_library(self) -> VoiceLibraryReadSnapshot:
        self._voice_routes_library = self.voice_library.read_snapshot(
            self._voice_routes_library
        )
        return self._voice_routes_library

    def _linked_person_aliases(
        self, role: str | None, *, library: VoiceLibrary | None = None
    ) -> tuple[str, ...]:
        if role is None:
            return ()
        role_key = normalize_character_name(role)
        aliases = (library or self.voice_library).person_aliases()
        return tuple(
            sorted(
                alias
                for alias, canonical in aliases.items()
                if normalize_character_name(canonical) == role_key
            )
        )

    def _suggested_person_links(
        self,
        role: str | None,
        *,
        plan: VoicePlan | None = None,
        library: VoiceLibrary | None = None,
    ) -> tuple[tuple[str, PersonLinkSuggestion], ...]:
        plan = plan or self._voice_plan
        if role is None or plan is None or not plan.person_link_suggestions:
            return ()
        if self._job is not None and (
            plan.job_id != self._job.job_id
            or plan.story_index_sha256 != self._job.story_index_sha256
        ):
            return ()
        key = normalize_character_name(role)
        relevant = tuple(
            suggestion
            for suggestion in plan.person_link_suggestions
            if key == normalize_character_name(suggestion.left_role)
            or key == normalize_character_name(suggestion.right_role)
        )
        library = library or self.voice_library
        if not relevant or library.linked_variant_key(role):
            return ()
        canonical_key = normalize_character_name(library.canonical_role(role))
        matches: dict[str, tuple[str, PersonLinkSuggestion]] = {}
        for suggestion in relevant:
            left = normalize_character_name(suggestion.left_role)
            right = normalize_character_name(suggestion.right_role)
            target = (
                suggestion.right_role
                if key == left
                else suggestion.left_role
                if key == right
                else None
            )
            if target is None:
                continue
            target = library.canonical_role(target)
            target_key = normalize_character_name(target)
            if target_key == canonical_key:
                continue
            previous = matches.get(target_key)
            if previous is None or len(suggestion.shared_portraits) > len(
                previous[1].shared_portraits
            ):
                matches[target_key] = target, suggestion
        return tuple(sorted(matches.values(), key=lambda match: match[0].casefold()))

    def _link_selected_person(self) -> None:
        role = self._selected_routing_role()
        plan = self._voice_plan
        if (
            role is None
            or normalize_character_name(role) == "narrator"
            or plan is None
            or self.has_pending_work()
            or self._voice_plan_needs_update()
        ):
            return
        suggestions = self._suggested_person_links(role)
        suggested_names = [target for target, _suggestion in suggestions]
        suggested_keys = {normalize_character_name(name) for name in suggested_names}
        other_names = sorted(
            {
                self.voice_library.canonical_role(group.routing_role or group.character)
                for group in plan.groups
                if normalize_character_name(group.routing_role or group.character)
                != normalize_character_name(role)
                and normalize_character_name(group.character) != "narrator"
                and normalize_character_name(
                    self.voice_library.canonical_role(
                        group.routing_role or group.character
                    )
                )
                != normalize_character_name(role)
            },
            key=str.casefold,
        )
        names = suggested_names + [
            name
            for name in other_names
            if normalize_character_name(name) not in suggested_keys
        ]
        if len(suggestions) != 1:
            names.insert(0, "")
        prompt = f"Treat {role} as another name for:"
        if len(suggestions) == 1:
            prompt = (
                f"Game evidence suggests {suggestions[0][0]}. "
                "Confirm the identity, or choose another name:"
            )
        target, accepted = QInputDialog.getItem(
            self,
            "Link character names",
            prompt,
            names,
            0,
            True,
        )
        if not accepted:
            return
        target = target.strip()
        if not target or normalize_character_name(target) == normalize_character_name(
            role
        ):
            self._set_confirmation_status(
                "Enter a different character name to share its voice."
            )
            return
        affected_line_ids = {
            line_id
            for group in plan.groups
            if normalize_character_name(group.routing_role or group.character)
            == normalize_character_name(role)
            for line_id in group.line_ids
        }
        content = self.current_content()
        stories = (
            [
                _story_title(selection)
                for selection in content.selections
                if self._job is not None
                and selection.selection_id in self._job.selected_story_ids
                and affected_line_ids.intersection(selection.line_ids)
            ]
            if content is not None
            else []
        )
        story_preview = ", ".join(stories[:4]) or "selected stories"
        if len(stories) > 4:
            story_preview += f" and {len(stories) - 4} more"
        if (
            QMessageBox.question(
                self,
                "Link character names",
                f"Treat {role} as another name for {target}? This affects "
                f"{len(affected_line_ids)} lines in {story_preview}, plus future stories. "
                "Both names will share one voice choice and reference list. "
                "The earlier separate choice can be restored by unlinking.",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        try:
            self.voice_library.link_person(target, role)
        except (OSError, VoiceLibraryError) as error:
            logging.getLogger(__name__).exception("Unable to link character names")
            self._set_confirmation_status(f"Unable to link names: {error}", error=True)
            return
        self._replan_voice_choices()

    def _unlink_selected_person(self) -> None:
        role = self._selected_routing_role()
        if role is None or self.has_pending_work() or self._voice_plan_needs_update():
            return
        try:
            if not self.voice_library.linked_variant_key(role):
                aliases = self._linked_person_aliases(role)
                if not aliases:
                    return
                role = aliases[0]
                if len(aliases) > 1:
                    role, accepted = QInputDialog.getItem(
                        self,
                        "Unlink character name",
                        "Name to separate from this character:",
                        aliases,
                        0,
                        False,
                    )
                    if not accepted:
                        return
            if not self.voice_library.unlink_person(role):
                return
        except (OSError, VoiceLibraryError) as error:
            logging.getLogger(__name__).exception("Unable to unlink character name")
            self._set_confirmation_status(f"Unable to unlink name: {error}", error=True)
            return
        self._replan_voice_choices()

    def _return_to_story_selection(self) -> None:
        if self.has_pending_work():
            return
        self.clear_reading_position()
        self._stop_narrator_reference()
        self.failures_panel.stop()
        self._clear_resume_error()
        self.workflow.awaiting_confirmation = False
        self._voice_plan = None
        self._voice_plan_before_edit = None
        self._unconfirmed_groups = None
        self._generation_result = None
        self._recovery_result = None
        self._pack_result = None
        self._accepted_result_lines = frozenset()
        self._prepared_sequence_result = None
        self._generation_configuration = None
        self._prepared_voice_manifest = None
        self._prepared_voice_job = None
        self._generation_input = None
        self.failures_panel.set_input(None)
        self._preparation_changes = None
        self.voice_confirmation.hide()
        self._set_progress_visible(False)
        self.content_scroll.hide()
        self.selection_panel.show()
        self.step.setText("Story library")
        self.continue_button.show()
        self.continue_button.setDefault(True)
        self.continue_button.setText("Continue")
        set_action_icon(self.continue_button, "chevron-right")
        self._set_cancel_action()
        self.cancel_button.setEnabled(True)
        self.continue_button.setAccessibleDescription(
            "Save this selection and continue with story audio"
        )
        self._set_import_controls(True)

    @property
    def playback_settings(self) -> AppSettings:
        return self._playback_settings or self.settings

    def apply_playback_settings(self, settings: AppSettings) -> None:
        previous = self.playback_settings
        self._playback_settings = settings
        if settings == previous:
            return
        content = self.current_content()
        if settings.game_pack != previous.game_pack and content is not None:
            try:
                self._load_audio_index(content)
            except (OSError, ValueError, PregenerationSetupError) as error:
                self._preparation_catalog_error = error
        self._refresh_story_statuses()
        if not self.has_pending_work() and not self.selection_panel.isHidden():
            self._selection_changed()

    def apply_narrator_settings(
        self, settings: AppSettings, *, voice_changed: bool = False
    ) -> None:
        if self.has_pending_work():
            return
        previous = resolve_pregeneration_settings(self.settings)
        selected = resolve_pregeneration_settings(settings)
        voice_changed = voice_changed or (
            previous.effective_speaker_announcement_mode
            != selected.effective_speaker_announcement_mode
        )
        same_engine = (
            previous.speech_backend == selected.speech_backend
            and previous.tts_model == selected.tts_model
            and selected.tts_profile == previous.tts_profile
            and selected.xtts_terms_accepted == previous.xtts_terms_accepted
        )
        self.settings = settings
        if (
            not voice_changed
            and same_engine
            and not restart_required_setting_changes(previous, selected)
        ):
            self._update_pocket_setup_visibility()
            return
        current_job = self._job if self.workflow.awaiting_confirmation else None
        content = self.current_content()
        if (
            voice_changed
            and same_engine
            and current_job is not None
            and content is not None
            and str(content.catalog_story_index) == current_job.catalog_story_index
            and content.catalog_story_index_sha256
            == current_job.catalog_story_index_sha256
            and set(self.selected_story_ids()) == set(current_job.selected_story_ids)
            and self._generation_engine_available()
        ):
            self._replan_voice_choices()
            return
        self.summary_voice_preview.cancel_preparation()
        self.pocket_setup.refresh()
        self._refresh_engine_choices()
        self._return_to_story_selection()
        if current_job is not None:
            self._save_selection()

    def _engine_changed(self) -> None:
        backend = self.engine_choice.currentData()
        if backend is None:
            return
        backend, model = speech_model_selection(backend)
        self.settings = self.settings.updated(
            offline_speech_backend=backend,
            offline_tts_model=model,
            offline_tts_profile=speech_model_profile(backend, "stable"),
        )
        self._voice_plan = None
        self._update_pocket_setup_visibility()
        self._selection_changed()
        self.offlinePreferencesChanged.emit(self.settings)

    def _generation_engine_available(self) -> bool:
        return (
            self.settings.offline_speech_backend != "coqui-xtts"
            or self.settings.xtts_terms_accepted
        ) and self.settings.offline_model_choice in self.model_setup.ready_models(
            resolve_pregeneration_settings(self.settings)
        )

    def _refresh_engine_choices(self) -> None:
        settings = resolve_pregeneration_settings(self.settings)
        ready = dict(self.model_setup.ready_models(settings))
        for backend, engine in (("moss-tts", "MOSS"), ("coqui-xtts", "XTTS")):
            if backend in ready:
                model = (
                    settings.effective_tts_model
                    if backend == settings.speech_backend
                    else None
                )
                name = speech_model_label(backend, model)
                ready[backend] = (
                    name
                    if name.startswith((engine, "OpenMOSS"))
                    else f"{engine} {name}"
                )
        self.engine_choice.set_models(ready, self.settings.offline_model_choice)

    def _models_changed(self, *, only_if_selection_changed: bool = False) -> None:
        previous = self.engine_choice.currentData()
        self._refresh_engine_choices()
        selected = self.engine_choice.currentData()
        if only_if_selection_changed and selected == previous:
            return
        self.pocket_setup.refresh()
        self._update_pocket_setup_visibility()
        if not self.has_pending_work():
            self._selection_changed()

    def _pocket_ready_changed(self, _ready: bool) -> None:
        if (
            self.has_pending_work()
            or resolve_pregeneration_settings(self.settings).speech_backend
            != "pocket-tts"
        ):
            return
        selected_narrator = (
            self.narrator_choice.currentData()
            if self.workflow.awaiting_confirmation
            else None
        )
        if self.workflow.awaiting_confirmation and self._voice_plan is not None:
            self._show_voice_confirmation(self._voice_plan)
            if not self.workflow.awaiting_confirmation:
                return
            selected_index = self.narrator_choice.findData(selected_narrator)
            if selected_narrator is not None and selected_index >= 0:
                self.narrator_choice.setCurrentIndex(selected_index)
            elif selected_narrator is not None:
                self._set_confirmation_status(
                    "The previous narrator is unavailable with this model. "
                    "Choose another narrator before generation."
                )
        else:
            self._update_pocket_setup_visibility()
            self._voice_plan = None

    def _update_pocket_setup_visibility(self) -> None:
        settings = resolve_pregeneration_settings(self.settings)
        model = (
            settings.effective_tts_model
            if settings.speech_backend == "pocket-tts"
            else None
        )
        if self.pocket_setup.model_name != model:
            self.pocket_setup.model_name = model
            self.pocket_setup.refresh()
        self.pocket_setup.setVisible(
            self.engine_choice.currentData() is not None
            and settings.speech_backend == "pocket-tts"
            and not self.pocket_setup.is_ready
            and (
                bool(settings.tts_speaker_wav)
                or any(
                    binding.route == "voice" and binding.source_sha256s
                    for binding in self.voice_library.bindings()
                )
            )
        )

    def _narrator_configuration_values(self) -> tuple[AppSettings, str | None]:
        settings = resolve_pregeneration_settings(self.settings)
        if self.workflow.awaiting_confirmation and self._voice_plan is not None:
            plan = self._voice_plan
            if isinstance(plan.synthesis_backend, str):
                settings = settings.updated(
                    speech_backend=plan.synthesis_backend,
                    tts_model=plan.synthesis_model,
                )
            narrator = (
                self.narrator_choice.currentText()
                if self.narrator_choice.currentData() is not None
                else "Not selected for generation"
            )
            return settings, narrator
        binding = compatible_voice_binding(
            self.voice_library.binding("Narrator"), settings.speech_backend
        )
        label = voice_binding_label(binding)
        return settings, voice_source_label(label) if label is not None else None

    def _update_confirmed_narrator(self) -> None:
        settings, narrator = self._narrator_configuration_values()
        self.confirmed_narrator.setText(
            speech_configuration_rows(settings, narrator=narrator)[0][1]
        )
        self.confirmed_narrator.setToolTip(
            self._full_narrator_configuration((settings, narrator))
        )

    def _full_narrator_configuration(
        self, configuration: tuple[AppSettings, str | None] | None = None
    ) -> str:
        settings, narrator = configuration or self._narrator_configuration_values()
        return "Settings for this generation\n" + speech_configuration_label(
            settings, narrator=narrator
        )

    def _full_generation_details(self) -> str:
        content = self.current_content()
        runtime = self.progress_runtime.toolTip() or self.progress_runtime.text()
        settings, narrator = (
            self._generation_configuration or self._narrator_configuration_values()
        )
        return (
            "Settings for this generation\n"
            + speech_configuration_label(settings, narrator=narrator)
            + (
                f"\nSource story index: {content.story_index}\n"
                f"{plain_label_text(self.story_context)}"
                if content is not None
                else ""
            )
            + (f"\nRuntime: {runtime}" if runtime else "")
        )

    def _voice_choices(self, plan: VoicePlan) -> tuple[VoiceChoice, ...]:
        choices: list[VoiceChoice] = []
        if isinstance(plan.synthesis_backend, str):
            backend, model = plan.synthesis_backend, plan.synthesis_model
        else:
            settings = resolve_pregeneration_settings(self.settings)
            backend, model = settings.speech_backend, settings.effective_tts_model
        if backend == "zonos3-mini":
            choices.append(
                VoiceChoice(
                    default_voice_choice_id,
                    "Automatic voice",
                    "ZONOS3-Mini generates a voice without a reference recording",
                )
            )
        choices.extend(
            VoiceChoice(
                f"preset:{name}", built_in_speaker_label(name), "Built-in voice"
            )
            for name in built_in_speakers(backend, model)
        )
        if isinstance(plan.voice_manifest, (str, bytes)) and (
            backend != "pocket-tts" or pocket_model_ready(model)
        ):
            catalog = voice_catalog_for_manifest(
                plan.voice_manifest, plan if isinstance(plan, VoicePlan) else None
            )
            choices.extend(catalog.narrator_choices(backend))
        return tuple(choices)

    def _populate_narrator_choices(self, choices: tuple[VoiceChoice, ...]) -> None:
        current = pregeneration_narrator_source_id(
            resolve_pregeneration_settings(self.settings),
            voice_library=self.voice_library,
        )
        combo = self.narrator_choice
        previous = self._narrator_choices
        with QSignalBlocker(combo):
            if previous is None:
                combo.addItem("Choose voice...", None)
                model = combo.model()
                if isinstance(model, QStandardItemModel):
                    model.item(0).setEnabled(False)
                previous = ()
            for row, choice in enumerate(choices, start=1):
                if row > len(previous):
                    combo.addItem(voice_source_label(choice.label), choice.id)
                elif previous[row - 1] == choice:
                    continue
                else:
                    combo.setItemText(row, voice_source_label(choice.label))
                    combo.setItemData(row, choice.id)
                combo.setItemData(row, choice.description, Qt.ItemDataRole.ToolTipRole)
            for row in range(combo.count() - 1, len(choices), -1):
                combo.removeItem(row)
            self._narrator_choices = choices
            combo.setCurrentIndex(max(0, combo.findData(current)))

    def _show_voice_confirmation(self, plan: VoicePlan) -> None:
        self._voice_plan = plan
        if not self._unconfirmed_groups:
            # A missing narrator or model can still require the full editor.
            self._unconfirmed_groups = None
        self.continue_button.setDefault(True)
        self.cancel_button.setAutoDefault(True)
        self.step.setText("Choose voices")
        self._update_pocket_setup_visibility()
        self.content_scroll.verticalScrollBar().setValue(0)
        try:
            choices = self._voice_choices(plan)
        except (OSError, ValueError, PregenerationVoiceError) as error:
            self.summary_voice_preview.cancel_preparation()
            self.workflow.awaiting_confirmation = False
            self.voice_confirmation.hide()
            self._set_progress_visible(False)
            self.content_scroll.hide()
            self.selection_panel.show()
            self._set_import_controls(
                self.workflow.stage is not PreparationStage.PREPARING_INPUTS
            )
            self.continue_button.setText("Retry voice matching")
            set_action_icon(self.continue_button, "refresh-cw")
            self._set_selection_status(f"Unable to show character voices: {error}")
            return
        self.workflow.show_confirmation()
        self.content_scroll.hide()
        self.continue_button.show()
        self.pocket_setup.setEnabled(True)
        self.selection_panel.hide()
        self._set_progress_visible(False)
        self.edit_story_voices.hide()
        self.voice_confirmation.show()
        self._populate_narrator_choices(choices)
        self.narrator_panel.setVisible(
            self._unconfirmed_groups is None
            or (self._needs_narrator() and self.narrator_choice.currentData() is None)
            or any(
                is_narrator(group.character)
                or group.route in {"narrator", "needs-audition"}
                for group in self._review_groups(plan)
            )
        )
        self.character_heading.setText(
            "New or changed voices" if self._unconfirmed_groups else "Character voices"
        )
        self.continue_button.setText("Generate audio")
        set_action_icon(self.continue_button, "wand-sparkles")
        self.continue_button.setAccessibleDescription(
            "Generate the selected stories with the voices shown"
        )
        self._set_cancel_action(
            "Cancel preparation"
            if self.workflow.stage is PreparationStage.PREPARING_INPUTS
            else None
        )
        self.cancel_button.setEnabled(True)
        self._show_voice_scope()
        self._prepare_summary_previews(plan)
        self._wait_for_story_action()

    def _show_voice_scope(self) -> None:
        content = self.current_content()
        selected = set(self._job.selected_story_ids) if self._job is not None else set()
        stories = (
            [story for story in content.selections if story.selection_id in selected]
            if content
            else []
        )
        if len(stories) == 1:
            scope = _story_title(stories[0])
        elif (
            stories
            and stories[0].parent_story_title
            and len({story.parent_story_id for story in stories}) == 1
        ):
            scope = f"{stories[0].parent_story_title} · {len(stories)} episodes"
        elif stories:
            scope = _story_count_label(stories)
        else:
            scope = ""
        self.voice_scope.set_title(scope)
        self.voice_scope.setAccessibleName(scope)

    def _review_groups(self, plan: VoicePlan) -> tuple[VoiceGroup, ...]:
        if not isinstance(plan.groups, (tuple, list)):
            return ()
        if self._unconfirmed_groups is None:
            return plan.groups
        return tuple(
            group for group in plan.groups if group.group_id in self._unconfirmed_groups
        )

    def _prepare_summary_previews(self, plan: VoicePlan) -> None:
        library = self._read_voice_routes_library()
        groups = self._review_groups(plan)
        labels = self._voice_selection_labels(groups, library=library)
        self._narrator_choice_changed(library=library, labels=labels)
        if self.model_setup and not self.model_setup.is_ready_for_use(
            plan.synthesis_backend, model_name=plan.synthesis_model
        ):
            self.summary_voice_preview.cancel_preparation()
            return
        requests: list[tuple[VoicePlan, VoiceGroup, str, str]] = []
        narrator_requests: list[tuple[VoicePlan, VoiceGroup, str, str]] = []
        for group in sorted(
            groups,
            key=lambda group: (
                not labels[group.group_id].startswith("automatic"),
                -len(group.line_ids),
                group.character.casefold(),
            ),
        ):
            if group.route == "voice" and not is_narrator(group.character):
                text = (
                    COMPARISON_PREVIEW_TEXT
                    if plan.synthesis_language in {None, "en", "English"}
                    else group.sample_text
                )
                requests.append((plan, group, group.source_id, text))
            elif group.route in {"narrator", "needs-audition"}:
                try:
                    narrator_plan, narrator_group, source = (
                        self._summary_narrator_request(group)
                    )
                except OSError, ValueError, PregenerationVoiceError:
                    continue
                text = (
                    COMPARISON_PREVIEW_TEXT
                    if narrator_plan.synthesis_language in {None, "en", "English"}
                    else narrator_group.sample_text
                )
                narrator_requests.append((narrator_plan, narrator_group, source, text))
        if not self.narrator_panel.isHidden():
            try:
                narrator_plan, narrator_group, source = self._summary_narrator_request()
            except OSError, ValueError, PregenerationVoiceError:
                pass
            else:
                text = (
                    COMPARISON_PREVIEW_TEXT
                    if narrator_plan.synthesis_language in {None, "en", "English"}
                    else narrator_group.sample_text
                )
                narrator_requests.append((narrator_plan, narrator_group, source, text))
        self.summary_voice_preview.prepare(requests + narrator_requests)

    def _render_voice_routes(
        self,
        plan: VoicePlan | None,
        *,
        library: VoiceLibrary | None = None,
        labels: dict[str, str] | None = None,
    ) -> None:
        job_id = plan.job_id if plan is not None else None
        new_job = job_id != self._voice_list_job
        self._voice_list_job = job_id
        previous = None if new_job else self.voice_routes.currentItem()
        selected_character = (
            previous.data(int(Qt.ItemDataRole.UserRole) + 1) if previous else None
        )
        plan_groups = self._review_groups(plan) if plan is not None else ()
        groups = tuple(
            group
            for group in plan_groups
            if normalize_character_name(group.character) != "narrator"
        )
        if library is None:
            library = self._read_voice_routes_library()
        suggested_roles = {
            normalize_character_name(group.routing_role or group.character)
            for group in groups
            if self._suggested_person_links(
                group.routing_role or group.character, plan=plan, library=library
            )
        }
        needs_review = sum(group.route == "needs-audition" for group in groups)
        narrator_count = needs_review + sum(
            group.route == "narrator" for group in groups
        )
        with QSignalBlocker(self.voice_search), QSignalBlocker(self.voice_filter):
            previous_filter = self.voice_filter.currentData()
            if new_job or len(groups) < 2:
                self.voice_search.clear()
            self.voice_filter.clear()
            self.voice_filter.addItem(f"All ({len(groups)})", "all")
            if 0 < needs_review < len(groups):
                self.voice_filter.addItem(f"Review ({needs_review})", "needs-audition")
            if 0 < narrator_count < len(groups) and narrator_count != needs_review:
                self.voice_filter.addItem(f"Narrator ({narrator_count})", "narrator")
            if not new_job:
                self.voice_filter.setCurrentIndex(
                    max(0, self.voice_filter.findData(previous_filter))
                )
        if new_job:
            self.more_voice_actions_toggle.setChecked(False)
        self.voice_search.setVisible(len(groups) > 1)
        self.voice_filter.setVisible(self.voice_filter.count() > 1)
        self.character_heading.setVisible(bool(groups))
        if labels is None:
            labels = self._voice_selection_labels(groups, library=library)
        ordered = sorted(
            groups,
            key=lambda value: (
                value.route != "needs-audition",
                -len(value.line_ids),
                value.character.casefold(),
                value.group_id,
            ),
        )
        rows = tuple(
            self._voice_route_row(
                group,
                status=labels[group.group_id],
                suggested_link=normalize_character_name(
                    group.routing_role or group.character
                )
                in suggested_roles,
                library=library,
            )
            for group in ordered
        )
        if new_job or rows != self._voice_rows:
            with QSignalBlocker(self.voice_routes):
                if new_job or [row.group_id for row in rows] != [
                    row.group_id for row in self._voice_rows
                ]:
                    self._summary_preview_rows.clear()
                    self.voice_routes.clear()
                    self._voice_rows = ()
                for index, row in enumerate(rows):
                    if self._voice_rows:
                        if row == self._voice_rows[index]:
                            continue
                        self.voice_routes.takeItem(index)
                    item = row.item()
                    self.voice_routes.insertItem(index, item)
                    self._set_voice_route_card(item)
                    if row.group_id == selected_character:
                        self.voice_routes.setCurrentItem(item)
            self._voice_rows = rows
            self.voice_routes.resize_rows()
        self.voice_routes.setVisible(bool(groups))
        self.voice_routes_header.setVisible(bool(groups))
        self.voice_routes_empty.setVisible(not groups)
        self.inspect_character_voice.setVisible(bool(groups))
        self.more_voice_actions_toggle.setVisible(bool(groups))
        self._filter_voice_routes(rebuilt=True)

    def _filter_voice_routes(
        self, _value: object = None, *, rebuilt: bool = False
    ) -> None:
        query = self.voice_search.text().strip().casefold()
        scope = self.voice_filter.currentData()
        routes = self.voice_routes
        current = routes.currentItem()
        first_row = -1
        shown = needs_review = 0
        with QSignalBlocker(routes):
            for row in range(routes.count()):
                item = routes.item(row)
                role, voice, *_ = item.data(int(Qt.ItemDataRole.UserRole) + 2)
                route = item.data(int(Qt.ItemDataRole.UserRole) + 4)
                matches = (
                    scope == "all"
                    or scope == route
                    or (scope == "narrator" and route == "needs-audition")
                )
                visible = matches and (
                    query in role.casefold() or query in voice.casefold()
                )
                item.setHidden(not visible)
                if visible:
                    shown += 1
                    needs_review += route == "needs-audition"
                    if first_row == -1:
                        first_row = row
            if current is None or current.isHidden():
                routes.setCurrentRow(first_row)
        selected = routes.currentItem()
        self.no_matching_voices.setVisible(bool(routes.count()) and not shown)
        if shown < routes.count():
            summary = f"Showing {shown} of {routes.count()} roles. Generation includes all selected stories."
        elif needs_review and self.narrator_choice.currentData() is not None:
            summary = (
                f"Optional review for {needs_review} {'role' if needs_review == 1 else 'roles'}. "
                "Keep the narrator or choose another voice."
            )
        else:
            summary = ""
        self.voice_route_summary.setText(summary)
        self.voice_route_summary.setVisible(bool(summary))
        if current is selected and not rebuilt:
            return
        if current is not None and not rebuilt:
            self._stop_summary_preview()
        self.more_voice_actions_toggle.setEnabled(selected is not None)
        self._show_voice_route_details(selected)
        if not rebuilt:
            self._update_voice_route_actions()
        self._update_confirmation_options()

    def _focus_voice_match(self) -> None:
        if (item := self.voice_routes.currentItem()) is not None:
            self.voice_routes.setFocus()
            self.voice_routes.scrollToItem(item)

    def _refresh_route_portraits(self) -> None:
        for index, row in enumerate(self._voice_rows):
            if not row.portrait_image:
                self.voice_routes.item(index).setIcon(role_icon(row.character, size=34))

    def _voice_route_row(
        self,
        group: VoiceGroup,
        *,
        status: str,
        suggested_link: bool,
        library: VoiceLibrary,
    ) -> _VoiceRouteRow:
        routing_role = group.routing_role or group.character
        display_role = (
            f"{routing_role} (same person as {group.character})"
            if normalize_character_name(routing_role)
            != normalize_character_name(group.character)
            else group.character
        )
        lines = len(group.line_ids)
        narrator_missing = self.narrator_choice.currentData() is None
        if group.route in {"needs-audition", "narrator"}:
            source = self.narrator_choice.currentText()
            route = (
                "Narrator required"
                if narrator_missing
                else source
                if group.character == "Narrator"
                else f"Narrator ({source})"
            )
        else:
            route = group.source_character or group.source_speaker or "No voice"
        candidate = next(
            (
                value
                for value in (*group.candidate_inventory, group.narrator_candidate)
                if value is not None and value.source_id == group.source_id
            ),
            None,
        )
        if route.startswith("Player candidate "):
            route = voice_source_label(route)
        explanation = (
            "Choose a narrator voice before generation"
            if group.route in {"narrator", "needs-audition"} and narrator_missing
            else _voice_resolution_label(group.resolution)
        )
        reference = self._voice_reference_details(
            group, candidate, explanation, library
        )
        reference_details = (
            f"{display_role}: {reference}" if reference else display_role
        )
        # Portraits can disappear or be replaced without changing the voice plan.
        revision = None
        if group.portrait_image and group.portrait_image_sha256:
            path = Path(group.portrait_image)
            try:
                revision = reusable_file_signature(path) or sha256_file(path)
            except OSError:
                pass
        return _VoiceRouteRow(
            group.group_id,
            group.character,
            routing_role,
            group.route,
            (display_role, route, status, str(lines), explanation),
            reference_details,
            suggested_link,
            group.portrait_image,
            group.portrait_image_sha256,
            revision,
        )

    def _voice_reference_details(
        self,
        group: VoiceGroup,
        candidate: VoiceCandidate | None,
        explanation: str,
        library: VoiceLibrary,
    ) -> str:
        if group.route in {"narrator", "needs-audition"}:
            if self.narrator_choice.currentData() is None:
                return ""
            if self.narrator_choice.currentData() != pregeneration_narrator_source_id(
                resolve_pregeneration_settings(self.settings),
                voice_library=library,
            ):
                return ""
            candidate = group.narrator_candidate
            references = (
                len(candidate.reference_sha256s) if candidate is not None else 0
            )
        else:
            references = len(group.reference_sha256s)
        duration = (
            f", {candidate.reference_duration_seconds:.1f} s total"
            if candidate is not None
            and candidate.reference_duration_seconds is not None
            else ""
        )
        return (
            f"{references} reference recording{'s' if references != 1 else ''}{duration}. {explanation}".rstrip()
            if references
            else explanation
        )

    def _voice_selection_labels(
        self, groups: Sequence[VoiceGroup], *, library: VoiceLibrary | None = None
    ) -> dict[str, str]:
        if library is None:
            library = (
                self._read_voice_routes_library()
                if any(group.resolution.startswith("saved-") for group in groups)
                else self.voice_library
            )
        return {
            group.group_id: self._voice_selection_label(group, library)
            for group in groups
        }

    @staticmethod
    def _voice_selection_label(group: VoiceGroup, library: VoiceLibrary) -> str:
        if group.route == "needs-audition":
            return "automatic (review optional)"
        if group.resolution == "saved-player-decision":
            return "chosen by you"
        if not group.resolution.startswith("saved-"):
            return "automatic"
        binding = library.binding(group.character)
        if binding is None or not (
            voice_binding_source_id(binding) == group.source_id
            or (
                binding.source_sha256s
                and voice_binding_matches_references(binding, group.reference_sha256s)
            )
        ):
            return "saved choice"
        method = binding.provenance.get("method")
        return (
            "automatic"
            if method == "automatic"
            else "chosen by you"
            if method == "manual"
            else "saved choice"
        )

    def _show_voice_route_details(
        self, item: QListWidgetItem | None, _previous: QListWidgetItem | None = None
    ) -> None:
        self.voice_route_details.setText(
            item.data(int(Qt.ItemDataRole.UserRole) + 3) if item is not None else ""
        )
        self.voice_route_details.setVisible(item is not None)

    def _set_voice_route_card(self, item: QListWidgetItem) -> None:
        role, voice, status, coverage, _explanation = item.data(
            int(Qt.ItemDataRole.UserRole) + 2
        )
        card = QWidget()
        group_id = item.data(int(Qt.ItemDataRole.UserRole) + 1)
        card.setProperty("voice_group_id", group_id)
        card.installEventFilter(self.voice_routes)
        layout = self.voice_routes.column_layout(card)
        for column, value in ((0, role), (1, voice), (3, status), (4, coverage)):
            label = QLabel(value)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(column != 4)
            policy = label.sizePolicy()
            policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
            label.setSizePolicy(policy)
            if column == 4:
                label.setAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
            if column == 0:
                font = label.font()
                font.setBold(True)
                label.setFont(font)
            label.setProperty("voice_group_id", group_id)
            label.installEventFilter(self.voice_routes)
            layout.addWidget(label, 0, column)
        button = QPushButton("Play")
        button.setObjectName("voice_preview_button")
        button.setProperty("voice_group_id", group_id)
        button.setProperty("voice_role", role)
        set_playback_button_state(button, "idle", label=f"voice for {role}")
        button.clicked.connect(lambda: self._play_voice_route(item, group_id))
        layout.addWidget(button, 0, 2)
        self._summary_preview_rows[group_id] = button
        item.setSizeHint(card.sizeHint())
        summary = item.text()
        item.setData(Qt.ItemDataRole.AccessibleTextRole, summary)
        item.setToolTip(summary)
        item.setText("")
        self.voice_routes.setItemWidget(item, card)

    def _play_voice_route(self, item: QListWidgetItem, group_id: str) -> None:
        self.voice_routes.setCurrentItem(item)
        self._play_summary_voice(group_id)

    def _narrator_choice_changed(
        self,
        _index: int | None = None,
        *,
        library: VoiceLibrary | None = None,
        labels: dict[str, str] | None = None,
    ) -> None:
        self._stop_summary_preview()
        source_id = self.narrator_choice.currentData()
        self.narrator_choice.setToolTip(self.narrator_choice.currentText())
        self._update_confirmed_narrator()
        self._stop_narrator_reference()
        self.play_narrator_reference.setEnabled(
            isinstance(source_id, str) and source_id.startswith("character:")
        )
        if library is None:
            library = self._read_voice_routes_library()
        if self._voice_plan is not None:
            self._render_voice_routes(self._voice_plan, library=library, labels=labels)
        self._refresh_voice_confirmation(library=library)

    def _needs_narrator(self) -> bool:
        plan = self._voice_plan
        if not plan or not isinstance(plan.groups, (tuple, list)) or not plan.groups:
            return False
        # These engines require a narrator reference even for a dedicated cast.
        return plan.synthesis_backend in {"moss-tts", "fish-s2-pro", "qwen-tts"} or any(
            group.route in {"narrator", "needs-audition"} for group in plan.groups
        )

    def _refresh_voice_confirmation(
        self, *, library: VoiceLibrary | None = None
    ) -> None:
        source_id = self.narrator_choice.currentData()
        ready = source_id is not None or not self._needs_narrator()
        if library is None:
            library = self._read_voice_routes_library()
        changed = self._voice_plan_needs_update(library=library)
        if changed and self.workflow.stage is not PreparationStage.PREPARING_INPUTS:
            set_labeled_text(
                self.change_summary,
                (
                    (
                        "Voice changes",
                        "Apply these changes to review character voices or start generation. Existing recordings stay unchanged.",
                    ),
                ),
            )
        else:
            set_labeled_text(
                self.change_summary,
                self._confirmation_change_rows()
                if self.workflow.stage is not PreparationStage.PREPARING_INPUTS
                else (),
            )
        self._show_generation_estimate(
            self._preparation_changes
            if not (changed or self.workflow.stage is PreparationStage.PREPARING_INPUTS)
            else None
        )
        self.change_summary.setVisible(bool(self.change_summary.text()))
        self.continue_button.setText(
            "Apply voice changes" if changed else "Generate audio"
        )
        set_action_icon(self.continue_button, "check" if changed else "wand-sparkles")
        can_change = (
            self.workflow.stage is not PreparationStage.PREPARING_INPUTS
            and not self._voice_editor_open
        )
        self.continue_button.setEnabled(ready and can_change)
        self.narrator_choice.setEnabled(can_change)
        self.pocket_setup.setEnabled(can_change)
        self.back_to_story_selection.setEnabled(
            self.workflow.stage is not PreparationStage.PREPARING_INPUTS
        )
        self.edit_confirmed_narrator.setEnabled(
            self.workflow.stage is not PreparationStage.PREPARING_INPUTS
        )
        self.rematch_voices.setEnabled(
            can_change
            and self._job is not None
            and not self.has_pending_work()
            and bool(
                self._voice_plan
                and any(
                    not is_narrator(group.character)
                    for group in self._voice_plan.groups
                )
            )
        )
        can_preview = isinstance(source_id, str) and (
            source_id.startswith("character:")
            or source_id == default_voice_choice_id
            and self._voice_plan is not None
            and self._voice_plan.synthesis_backend == "zonos3-mini"
            or source_id.startswith("preset:")
            and self._voice_plan is not None
            and self._voice_plan.synthesis_backend == "pocket-tts"
        )
        self.play_summary_narrator.setEnabled(
            can_preview and not changed and can_change
        )
        self.play_summary_narrator.setToolTip(
            "Play the narrator preview shown here."
            if can_preview
            else "Choose a narrator voice in Voices."
        )
        self._update_voice_route_actions(library=library, changed=changed)
        self._set_confirmation_status(
            "Checking saved audio before generation..."
            if self.workflow.stage is PreparationStage.PREPARING_INPUTS
            else "Choose a narrator before generation."
            if not ready
            else ""
        )

    def _confirmation_change_rows(self) -> tuple[tuple[str, str], ...]:
        rows = self._voice_change_rows
        if len(rows) > 1:
            rows = (("Voice changes", f"{len(rows)} character voices updated"),)
        return rows

    def _show_generation_estimate(
        self, changes: OfflinePreparationChanges | None
    ) -> None:
        self.generation_estimate.setVisible(changes is not None)
        if changes is None:
            return
        resources = changes.resources
        storage = ""
        if resources is not None:
            megabytes = max(1, (resources.remaining_disk_bytes + 999_999) // 1_000_000)
            storage = (
                f"About {megabytes} MB" if resources.remaining_items else "No new WAVs"
            )
        line_count = changes.new + changes.failed
        for caption, text in (
            ("To generate", f"{line_count} {'line' if line_count == 1 else 'lines'}"),
            (
                "Saved recordings",
                f"{changes.reused} to reuse" if changes.reused else "",
            ),
            (
                "Original game audio",
                f"{changes.original} {'line' if changes.original == 1 else 'lines'}"
                if changes.original
                else "",
            ),
            ("Additional storage", storage),
        ):
            widget, value = self._generation_values[caption]
            value.setText(text)
            widget.setVisible(bool(text))
        to_generate = self._generation_values["To generate"][1]
        to_generate.setToolTip(
            f"Includes {changes.failed} previously failed" if changes.failed else ""
        )

    def _voice_plan_needs_update(self, *, library: VoiceLibrary | None = None) -> bool:
        source_id = self.narrator_choice.currentData()
        return (
            source_id is not None
            and source_id
            != pregeneration_narrator_source_id(
                resolve_pregeneration_settings(self.settings),
                voice_library=library or self.voice_library,
            )
        ) or (
            self._voice_plan is not None
            and self._voice_plan.synthesis_backend == "pocket-tts"
            and self._voice_plan.pocket_voice_cloning
            != pocket_model_ready(self._voice_plan.synthesis_model)
        )

    def _play_narrator_reference(self) -> None:
        if self.play_narrator_reference.property("playbackState") != "idle":
            self._stop_narrator_reference()
            return
        self._stop_summary_preview()
        source_id = self.narrator_choice.currentData()
        if not (
            self._voice_plan is not None
            and self._voice_plan.voice_manifest
            and isinstance(source_id, str)
            and source_id.startswith("character:")
        ):
            self._set_confirmation_status(
                "Choose an imported narrator voice before listening."
            )
            return
        set_playback_button_state(
            self.play_narrator_reference, "preparing", label="original game reference"
        )
        try:
            reference = load_original_reference(
                self._voice_plan.voice_manifest, source_id, plan=self._voice_plan
            )
            if self._narrator_player is None:
                self._narrator_player = QtPcmPlayer(self)
            if not self._narrator_player_connected:
                self._narrator_player_connected = True
                self._narrator_player.errorOccurred.connect(
                    lambda _code, message: self._narrator_reference_failed(message)
                )
                self._narrator_player.playbackStateChanged.connect(
                    self._narrator_reference_changed
                )
            self._narrator_player.stop()
            clip = self._narrator_player.play_bytes(
                reference.payload, source=str(reference.path)
            )
            if clip is None:
                self._stop_narrator_reference()
                return
        except Exception as error:
            logging.getLogger(__name__).exception("Unable to play original game voice")
            self._narrator_reference_failed(str(error))

    def _narrator_reference_changed(self, state: object) -> None:
        current = self.play_narrator_reference.property("playbackState")
        if current == "preparing" and getattr(state, "name", "") == "PlayingState":
            set_playback_button_state(
                self.play_narrator_reference, "playing", label="original game reference"
            )
        elif current == "playing" and getattr(state, "name", "") == "StoppedState":
            self._stop_narrator_reference()

    def _stop_narrator_reference(self) -> None:
        set_playback_button_state(
            self.play_narrator_reference, "idle", label="original game reference"
        )
        if self._narrator_player is not None:
            self._narrator_player.stop()

    def _narrator_reference_failed(self, message: str) -> None:
        if self.play_narrator_reference.property("playbackState") != "idle":
            self._stop_narrator_reference()
            self._set_confirmation_status(
                f"Unable to play the original game voice: {message}", error=True
            )

    def _confirm_voice_plan(self) -> None:
        self._story_action("confirm-voices")
        if self.workflow.stage is PreparationStage.PREPARING_INPUTS:
            return
        self._stop_narrator_reference()
        source_id = self.narrator_choice.currentData()
        current = pregeneration_narrator_source_id(
            resolve_pregeneration_settings(self.settings),
            voice_library=self.voice_library,
        )
        assert self._voice_plan is not None
        planned_cloning = self._voice_plan.pocket_voice_cloning
        controls_changed = (
            self._voice_plan.synthesis_backend == "pocket-tts"
            and isinstance(planned_cloning, bool)
            and (
                planned_cloning != pocket_model_ready(self._voice_plan.synthesis_model)
            )
        )
        narrator_changed = source_id is not None and source_id != current
        if controls_changed or narrator_changed:
            if narrator_changed:
                rollback = self.voice_library.binding_rollback()
                try:
                    manifest = self._voice_plan.voice_manifest
                    catalog = (
                        voice_catalog_for_manifest(manifest, self._voice_plan)
                        if manifest and source_id.startswith("character:")
                        else None
                    )
                    registry = catalog.registry if catalog else CharacterVoiceRegistry()
                    if source_id.startswith("preset:") and source_id.removeprefix(
                        "preset:"
                    ) not in built_in_speakers(
                        self._voice_plan.synthesis_backend,
                        self._voice_plan.synthesis_model,
                    ):
                        raise ValueError(
                            "This built-in voice is unavailable with the selected model."
                        )
                    expected = None
                    if catalog:
                        reason = catalog.narrator_duration_rejection_reason(
                            source_id, self._voice_plan.synthesis_backend
                        )
                        if reason:
                            raise ValueError(reason)
                        selected = registry.resolve_source(source_id)
                        if selected:
                            expected = catalog.published_hashes(selected)
                    remember_voice_binding(
                        self.voice_library,
                        registry,
                        "Narrator",
                        source_id,
                        method="manual",
                        evidence={"selected_in": "story-preparation"},
                        algorithm="story-preparation-v1",
                        rollback=rollback,
                        expected_reference_sha256s=expected,
                    )
                except Exception as error:
                    self._set_confirmation_status(
                        f"Unable to save the narrator choice: {error}", error=True
                    )
                    return
                self._provisional_binding_rollback = rollback
                self._update_pocket_setup_visibility()
            self._replan_voice_choices()
            return
        self._generation_configuration = self._narrator_configuration_values()
        self.workflow.confirm_voices()
        self.pocket_setup.setEnabled(False)
        self.voice_confirmation.hide()
        if self._generation_input is None:
            self._start_generation_input(self._voice_plan)
            return
        self._start_generation()

    def _discover_content(self) -> ContentDiscovery:
        started = monotonic()
        self._record_story_stage("discovery", outcome="started")
        try:
            if self.discovery is not None:
                discovery = self.discovery()
            else:
                errors: tuple[str, ...] = ()
                try:
                    extra_paths = self.job_store.source_story_indexes()
                except (OSError, ValueError, PregenerationSetupError) as error:
                    extra_paths = ()
                    errors = (str(error),)
                    record_game_import(
                        "preparation-catalog", outcome="failed", reason=str(error)
                    )
                discovery = discover_game_content(
                    self.settings, extra_paths=extra_paths
                )
                discovery = ContentDiscovery(
                    discovery.content, discovery.errors + errors
                )
        except (OSError, PregenerationSetupError) as error:
            discovery = ContentDiscovery((), (str(error),))
        if not isinstance(discovery, ContentDiscovery):
            raise TypeError("discovery must return ContentDiscovery")
        self._record_story_stage(
            "discovery", outcome="complete", elapsed_ms=(monotonic() - started) * 1000
        )
        return discovery

    def _discover_content_and_check_updates(
        self, queued_at: float | None = None
    ) -> tuple[ContentDiscovery, bool]:
        self._record_story_stage(
            "discovery-worker",
            outcome="started",
            elapsed_ms=(monotonic() - queued_at) * 1000 if queued_at is not None else 0,
        )
        discovery = self._discover_content()
        changed = (
            self.importer.availability().available
            and self.importer.installed_story_changed()
        )
        self._record_story_stage(
            "discovery-result", outcome="update-required" if changed else "unchanged"
        )
        return discovery, changed

    def _refresh_stale_voice_job(
        self, job: PregenerationJob
    ) -> tuple[
        ContentDiscovery, GameContent | None, PregenerationJob | None, str | None
    ]:
        discovery = self._discover_content()
        source = Path(job.catalog_story_index).expanduser().resolve()
        content = next(
            (
                value
                for value in discovery.content
                if Path(value.story_index).expanduser().resolve() == source
            ),
            None,
        )
        if content is None:
            return (
                discovery,
                None,
                None,
                (
                    "The game story source changed and could not be found again. "
                    "Your voice choice was saved; select the story source and continue."
                ),
            )
        available = {selection.selection_id for selection in content.selections}
        missing = set(job.selected_story_ids) - available
        if missing:
            return (
                discovery,
                content,
                None,
                (
                    "The updated game content no longer contains every selected story. "
                    "Your voice choice was saved; review the story selection and continue."
                ),
            )
        try:
            if sha256_file(source) != content.story_index_sha256:
                raise StoryContentChanged("Game story content changed again")
            fresh_job = self.job_store.create_or_resume(content, job.selected_story_ids)
        except (OSError, PregenerationSetupError, StoryContentChanged) as error:
            return (
                discovery,
                content,
                None,
                (
                    f"Unable to refresh the selected stories: {error}. "
                    "Your voice choice was saved; refresh Stories and retry."
                ),
            )
        return discovery, content, fresh_job, None

    def _discovery_finished(self, discovery: object, error: Exception | None) -> None:
        self._record_story_stage(
            "discovery-received", outcome="failed" if error else "complete"
        )
        if self.workflow.stage is PreparationStage.REFRESHING_STORY:
            self._stale_voice_job_finished(discovery, error)
            return
        changed = False
        if (
            isinstance(discovery, tuple)
            and len(discovery) == 2
            and isinstance(discovery[0], ContentDiscovery)
            and isinstance(discovery[1], bool)
        ):
            discovery, changed = discovery
        if error is None and not isinstance(discovery, ContentDiscovery):
            error = TypeError("Content discovery returned an invalid result")
        if error is not None:
            discovery = ContentDiscovery((), (str(error),))
        assert isinstance(discovery, ContentDiscovery)
        self._set_discovery_loading(False)
        self._apply_discovery(discovery, upgrade_portraits=not changed)
        if self._background_discovery and changed:
            self._start_import(None, automatic=True)
        else:
            self._wait_for_story_action()

    def _stale_voice_job_finished(
        self, result: object, error: Exception | None
    ) -> None:
        if self.workflow.stop_destination:
            self.workflow.finish()
            self._finish_cancellation()
            return
        if error is not None or not (
            isinstance(result, tuple)
            and len(result) == 4
            and isinstance(result[0], ContentDiscovery)
        ):
            reason = error or PregenerationVoiceError("Invalid story refresh result")
            self.workflow.finish()
            self._provisional_binding_rollback = None
            self._show_voice_plan_error(self._voice_plan_completion_error(None, reason))
            return
        discovery, content, job, reason = result
        if isinstance(content, GameContent) and isinstance(job, PregenerationJob):
            self._story_selection_drafts[content.story_index_sha256] = set(
                job.selected_story_ids
            )
        self._apply_discovery(discovery)
        if isinstance(content, GameContent):
            index = next(
                (
                    index
                    for index, value in enumerate(self._content)
                    if Path(value.story_index).expanduser().resolve()
                    == Path(content.story_index).expanduser().resolve()
                ),
                -1,
            )
            if index >= 0:
                self._source_changed(self._content[index])
        if not isinstance(job, PregenerationJob):
            self.workflow.finish()
            self._provisional_binding_rollback = None
            self._show_voice_plan_error(
                self._voice_plan_completion_error(
                    None,
                    PregenerationVoiceError(reason or "Unable to refresh game stories"),
                )
            )
            return
        self._job = job
        self._voice_plan = None
        self._generation_configuration = None
        self._prepared_voice_manifest = None
        self._prepared_voice_job = None
        self.step.setText("Choose voices")
        self._show_waiting_phase(
            "Matching updated game stories",
            "The game content changed while choosing voices. Reusing your saved "
            "voice choice with the updated stories...",
            "Cancel stops voice matching. Your saved voice choice remains available.",
        )
        self.workflow.stage = PreparationStage.PLANNING_VOICES
        self._queue_voice_plan(job, self.workflow.rematch)

    def _set_discovery_loading(self, loading: bool) -> None:
        slot = self.selection_panel.source_slot
        if loading and (
            not self._content or self.workflow.stage is PreparationStage.IMPORTING
        ):
            if self.discovery_layout.indexOf(self.source_controls) < 0:
                slot.removeWidget(self.source_controls)
                self.discovery_layout.addWidget(self.source_controls)
            self.source_controls.setVisible(
                self.workflow.stage is not PreparationStage.IMPORTING
            )
        else:
            if slot.indexOf(self.source_controls) < 0:
                self.discovery_layout.removeWidget(self.source_controls)
                slot.addWidget(self.source_controls)
            self.source_controls.show()
        self.refresh_sources.setEnabled(not loading)
        self.game_source_button.setEnabled(
            not loading
            or (
                not self._content
                and self.workflow.stage is not PreparationStage.IMPORTING
            )
        )
        if (
            loading
            and self._content
            and self.workflow.stage is not PreparationStage.IMPORTING
        ):
            self.edit_story_voices.hide()
            self.continue_button.setEnabled(False)
            return
        if loading:
            self.phaseChanged.emit("Finding installed stories")
        self.voice_confirmation.hide()
        self.pocket_setup.setEnabled(not loading)
        self.discovery_panel.setVisible(loading)
        self.selection_panel.setVisible(not loading)
        self.content_scroll.setVisible(loading)
        self.selection_panel.setEnabled(not loading)
        self.continue_button.show()
        if loading:
            self.edit_story_voices.hide()
            self.continue_button.setEnabled(False)
        else:
            self._selection_changed()

    def _apply_discovery(
        self, discovery: ContentDiscovery, *, upgrade_portraits: bool = False
    ) -> None:
        started = monotonic()
        self._record_story_stage("catalog-application", outcome="started")
        previous = self.current_content()
        previous_sha = previous.story_index_sha256 if previous else None
        preserve_navigation = (
            previous is not None and self._preparation_catalog_error is None
        )
        focused = self._refresh_focus or self.focusWidget()
        self._refresh_focus = None
        current_story = self.stories.current_story_item()
        current_story_id = (
            current_story.data(0, Qt.ItemDataRole.UserRole) if current_story else None
        )
        scroll_position = self.stories.verticalScrollBar().value()
        for content in discovery.content:
            self._carry_story_selection(content)
        self._content = discovery.content
        self.game_source_menu.set_sources(self._content)
        current = None
        if previous is not None:
            current = next(
                (
                    item
                    for item in self._content
                    if item.story_index == previous.story_index
                ),
                None,
            )
            if current is None:
                current = next(
                    (
                        item
                        for item in self._content
                        if item.story_index_sha256 == previous_sha
                    ),
                    None,
                )
        if current is None and self._content:
            current = self._content[0]
        self.source_status.setText(
            discovery.errors[0] if not current and discovery.errors else ""
        )
        self.source_status.setVisible(bool(self.source_status.text()))
        self._source_changed(current, refresh=True, upgrade_portraits=upgrade_portraits)
        if self._offer_game_source is None:
            self._offer_game_source = not self._content and not discovery.errors
        if self._offer_game_source:
            QTimer.singleShot(0, self, self._offer_first_game)
        self.content_scroll.hide()
        self.voice_confirmation.hide()
        self.selection_panel.show()
        self._selection_changed()
        current = self.current_content()
        if (
            preserve_navigation
            and current is not None
            and current.story_index_sha256 == previous_sha
        ):
            if current_story_id is not None:
                for row in range(self.stories.count()):
                    item = self.stories.item(row)
                    if item.data(0, Qt.ItemDataRole.UserRole) == current_story_id:
                        if not item.isHidden():
                            self.stories.setCurrentItem(item)
                        break
            self.stories.doItemsLayout()
            self.stories.verticalScrollBar().setValue(scroll_position)
        if preserve_navigation:

            def restore_navigation() -> None:
                if current is not None and current.story_index_sha256 == previous_sha:
                    self.stories.verticalScrollBar().setValue(scroll_position)
                if (
                    focused is not None
                    and isValid(focused)
                    and focused.isVisibleTo(self)
                ):
                    focused.setFocus(Qt.FocusReason.OtherFocusReason)

            QTimer.singleShot(0, self, restore_navigation)
        self._record_story_stage(
            "catalog-application",
            outcome="complete",
            elapsed_ms=(monotonic() - started) * 1000,
        )

    def browse(self) -> None:
        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Choose extracted story content",
            "",
            "VNTTS story indexes (*.jsonl);;All files (*)",
        )
        if not path:
            return
        try:
            content = inspect_story_index(path, provider_id="selected-story-index")
        except PregenerationSetupError as error:
            self._show_source_status(str(error))
            return
        self._stop_discovery_for_manual_source()
        status = "Selected extracted game content is ready."
        try:
            self.job_store.remember_story_source(content.story_index)
        except (OSError, ValueError, PregenerationSetupError) as error:
            status += (
                f" Unable to remember this source: {error}. It is available in "
                "this window; select it again after refreshing or reopening."
            )
        self._select_content(content, status)

    def _select_content(self, content: GameContent, status: str) -> None:
        self._prepared_voice_manifest = None
        self._prepared_voice_job = None
        removed_selections = self._carry_story_selection(content)
        self._content = tuple(
            value
            for value in self._content
            if value.story_index != content.story_index
            and value.story_index_sha256 != content.story_index_sha256
        ) + (content,)
        self.game_source_menu.set_sources(self._content)
        self._source_changed(content, refresh=True)
        if removed_selections:
            status += (
                f" {len(removed_selections)} previously selected stories are no "
                "longer available; review the selection before continuing."
            )
        self._show_source_status(status)

    def _carry_story_selection(self, content: GameContent) -> set[str]:
        pending = (
            draft for draft, _selected in self._unsaved_story_selections.values()
        )
        previous = next(
            (
                source
                for source in (*self._content, *pending)
                if source.story_index == content.story_index
                and source.story_index_sha256 != content.story_index_sha256
                and source.story_index_sha256 in self._story_selection_drafts
            ),
            None,
        )
        if previous is None:
            return set()
        previous_checksum = previous.story_index_sha256
        self._unsaved_story_selections.pop(previous_checksum, None)
        if content.story_index_sha256 in self._story_selection_drafts:
            return set()
        previous_ids = self._story_selection_drafts[previous_checksum]
        selected = tuple(
            selection.selection_id
            for selection in content.selections
            if selection.selection_id in previous_ids
        )
        self._story_selection_drafts[content.story_index_sha256] = set(selected)
        self._unsaved_story_selections[content.story_index_sha256] = (content, selected)
        return previous_ids.difference(selected)

    def import_installed_game(self) -> None:
        self._stop_discovery_for_manual_source()
        self._start_import(None)

    def choose_game_folder(self) -> None:
        self._story_action("choose-game-folder")
        self._record_story_stage("folder-dialog", outcome="waiting")
        started = monotonic()
        path = QFileDialog.getExistingDirectory(
            self,
            "Choose the Reverse: 1999 installation folder",
        )
        self._record_story_stage(
            "folder-dialog",
            outcome="selected" if path else "cancelled",
            elapsed_ms=(monotonic() - started) * 1000,
        )
        if path:
            self._stop_discovery_for_manual_source()
            self._start_import(path)

    def _stop_discovery_for_manual_source(self) -> None:
        if self.discovery_runner.cancel():
            self._set_discovery_loading(False)

    def _start_import(
        self, installation_root: str | None, *, automatic: bool = False
    ) -> None:
        self._story_action("automatic-import" if automatic else "manual-import")
        if self.workflow.stage is PreparationStage.IMPORTING:
            return
        preflight_started = monotonic()
        self._record_story_stage("import-preflight", outcome="started")
        availability = self.importer.availability()
        if not availability.available:
            self._record_story_stage(
                "import-preflight",
                outcome="unavailable",
                elapsed_ms=(monotonic() - preflight_started) * 1000,
            )
            self._show_source_status(availability.message)
            return
        self.workflow.stage = PreparationStage.IMPORTING
        self._automatic_import = automatic
        self.discovery_message.setText(
            "Updating the story list. Previous recordings remain saved. "
            "You can cancel this update."
            if automatic
            else "Finding the installed game and importing story content..."
        )
        self.discovery_progress.setRange(0, 0)
        self.discovery_progress.setAccessibleName("Story import progress")
        self._set_discovery_loading(True)
        self.continue_button.hide()
        self.phaseChanged.emit("Importing installed game")
        self.import_cancel_event.clear()
        self._set_import_controls(False)
        self._set_cancel_action("Cancel import")
        self.cancel_button.setEnabled(True)
        self._show_source_status(
            "Updating stories from the installed game..."
            if automatic
            else "Finding the installed game and importing story content..."
        )
        protected = tuple(
            path
            for path in (
                self._prepared_voice_manifest,
                self._voice_plan.voice_manifest if self._voice_plan else None,
                self.settings.voice_manifest,
            )
            if path
        )
        self._record_story_stage(
            "import-preflight",
            outcome="complete",
            elapsed_ms=(monotonic() - preflight_started) * 1000,
        )
        queued_at = monotonic()
        self._record_story_stage("import-queued", outcome="queued")
        self.import_runner.start(
            self._import_and_prune,
            self.import_cancel_event,
            installation_root,
            protected,
            queued_at=queued_at,
        )

    def _import_and_prune(
        self,
        cancel_event: Event,
        installation_root: str | None,
        protected: tuple[str | Path, ...],
        *,
        queued_at: float | None = None,
    ) -> GameContent:
        self._record_story_stage(
            "import-worker",
            outcome="started",
            elapsed_ms=(monotonic() - queued_at) * 1000 if queued_at is not None else 0,
        )
        content = self.importer.import_installed(
            cancel_event, installation_root, progress=self.importProgress.emit
        )
        if isinstance(self.importer.output_root, Path):
            prune_obsolete_voice_candidate_caches(
                self.importer.output_root / "reverse1999" / "voice-candidates",
                self.job_store.root,
                protected_paths=protected,
            )
        self._record_story_stage("import-result", outcome="complete")
        return content

    def _import_progress(self, value: object) -> None:
        if (
            not isinstance(value, SourceAudioProgress)
            or self.workflow.stage is not PreparationStage.IMPORTING
            or self.import_cancel_event.is_set()
        ):
            return
        phases = {
            "configuration": ("Loading game configuration", ""),
            "banks": ("Indexing game audio", "audio bank files"),
            "story-assets": ("Extracting story dialogue", "story assets"),
            "artifacts": ("Saving game indexes", ""),
            "portraits": ("Preparing character portraits", "game archives"),
            "voice-durations": ("Indexing original audio lengths", "audio banks"),
            "catalog": ("Building the Stories catalog", "dialogue rows"),
        }
        phase, unit = phases[value.stage]
        self.discovery_progress.setRange(0, value.total)
        if value.total:
            self.discovery_progress.setValue(value.processed)
            self.discovery_message.setText(
                f"{phase}. {value.processed:,} of {value.total:,} {unit} processed."
            )
        else:
            self.discovery_message.setText(f"{phase}...")

    def current_content(self) -> GameContent | None:
        return self._displayed_content

    def selected_story_ids(self) -> tuple[str, ...]:
        return tuple(
            self.stories.item(row).data(0, Qt.ItemDataRole.UserRole)
            for row in range(self.stories.count())
            if self.stories.item(row).checkState(0) == Qt.CheckState.Checked
        )

    def job(self) -> PregenerationJob | None:
        return self._job

    def voice_plan(self) -> VoicePlan | None:
        return self._voice_plan

    def generation_input(self) -> PregenerationInput | None:
        return self._generation_input

    def runtime_playback_settings(self) -> AppSettings | None:
        generation_input = self._generation_input
        if generation_input is None or self._preparing_output.is_set():
            return None
        state_path = runtime_generation_state_path(generation_input)
        if not state_path.is_file():
            return None
        sequence = self._sequence_handoff_result()
        context_plan = (
            generation_input.directory / "live-sequence.json"
            if generation_input.fish_context_plan_sha256 is not None
            and sequence.reason != SequenceUnavailableReason.INVALID_PLAN
            else None
        )
        reading_plan = sequence.plan or context_plan
        return self.settings.updated(
            game_pack=None,
            story_index=str(generation_input.story_index),
            voice_manifest=str(generation_input.voice_manifest),
            live_sequence_plan=str(reading_plan) if reading_plan is not None else None,
            live_sequence_mode=(
                "audio-auto"
                if sequence.plan is not None and self.settings.auto_advance_enabled
                else "off"
            ),
            live_speaker_corpus=None,
            generated_audio_manifest=str(state_path),
            audio_source_policy=self.playback_settings.audio_source_policy,
            speech_rate_percent=100,
            force_live_narrator=False,
        )

    def _sequence_handoff_result(self) -> PreparedSequenceResult:
        if self._prepared_sequence_result is not None:
            return self._prepared_sequence_result
        return PreparedSequenceResult(
            reason=(
                SequenceUnavailableReason.NOT_READY
                if self.sequence_runner.active
                else None
            )
        )

    def runtime_sequence_unavailable_reason(self) -> SequenceUnavailableReason | None:
        return self._sequence_handoff_result().reason

    def prioritize_line(self, line_id: str, text_sha256: str) -> bool:
        return self.recovery.prioritize_line(line_id, text_sha256)

    def _reading_line_observed(self, line_id: str, text_sha256: str) -> None:
        self.recovery.observe_reading_line(line_id, text_sha256)
        if line_id == self._reading_line_id:
            return
        self._reading_line_id = line_id
        self._refresh_story_statuses()

    def clear_reading_position(self) -> None:
        self.recovery.clear_reading_position()
        if self._reading_line_id is not None:
            self._reading_line_id = None
            self._refresh_story_statuses()

    def generation_result(self) -> OfflineGenerationResult | None:
        return self._generation_result

    def recovery_result(self) -> OfflineRecoveryResult | None:
        return self._recovery_result

    def pack_result(self) -> OfflinePackResult | None:
        return self._pack_result

    def _set_progress_visible(self, visible: bool) -> None:
        self.step.setVisible(not visible)
        self.progress_panel.setVisible(visible)
        self.progress_cancel_consequence.setVisible(
            visible and bool(self.progress_cancel_consequence.text())
        )
        if not visible:
            self.progress_change_selection.hide()
            self.play_ready_button.hide()
            self.cancel_button.setToolTip("")
            self.cancel_button.setAccessibleDescription("")

    def _set_progress_runtime(self, detail: str) -> None:
        self.progress_runtime.setText(compact_runtime_label(detail))
        self.progress_runtime.setToolTip(detail)
        self.progress_runtime.setVisible(bool(detail))

    def _show_phase(self, phase: str, detail: str, cancel_consequence: str) -> None:
        self._clear_resume_error()
        self.edit_story_voices.hide()
        self.voice_confirmation.hide()
        self.pocket_setup.hide()
        self.selection_panel.hide()
        self.content_scroll.show()
        self.content_scroll.verticalScrollBar().setValue(0)
        self._set_progress_visible(True)
        self.continue_button.setVisible(not self.has_pending_work())
        self.progress_phase.setText(phase)
        self.results_summary.hide()
        self.failures_panel.set_saved_fallbacks(None)
        self.progress_change_selection.hide()
        self.progress_bar.show()
        settings, narrator = (
            self._generation_configuration or self._narrator_configuration_values()
        )
        set_labeled_text(
            self.progress_configuration,
            speech_configuration_rows(settings, narrator=narrator),
        )
        self.progress_configuration.setToolTip(
            speech_configuration_label(settings, narrator=narrator)
        )
        self._set_phase_detail(detail)
        self.progress_cancel_consequence.setText(cancel_consequence)
        self.progress_cancel_consequence.setVisible(bool(cancel_consequence))
        self.cancel_button.setToolTip(cancel_consequence)
        self.cancel_button.setAccessibleDescription(cancel_consequence)
        content = self.current_content()
        selected = (
            self._job.selected_story_ids
            if self._job is not None
            else self.selected_story_ids()
        )
        selections = [
            selection
            for selection in (content.selections if content else ())
            if selection.selection_id in selected
        ]
        story_count = len(
            {
                (selection.kind, selection.parent_story_id or selection.selection_id)
                for selection in selections
            }
        )
        chapter_count = sum(
            selection.parent_story_id is not None for selection in selections
        )
        self.progress_game_title.setText(content.display_name if content else "")
        self.progress_game_title.setVisible(content is not None)
        self.progress_scope.setVisible(content is not None)
        self.progress_selected_stories.setText(
            f"{story_count} {'story' if story_count == 1 else 'stories'}"
        )
        self.progress_selected_chapters.setText(
            f"{chapter_count} {'chapter' if chapter_count == 1 else 'chapters'}"
        )
        self.progress_selected_chapters.setVisible(bool(chapter_count))
        self._refresh_story_statuses()
        self._emit_task_progress()

    def _set_selection_status(self, detail: str) -> None:
        self._selection_error = detail
        self._show_selection_notice(detail, error=bool(detail))

    def _show_selection_notice(self, detail: str, *, error: bool = False) -> None:
        if self.selection_status.text() != detail:
            self.selection_notice_scroll.verticalScrollBar().setValue(0)
        symbol = (
            QStyle.StandardPixmap.SP_MessageBoxCritical
            if error
            else QStyle.StandardPixmap.SP_MessageBoxWarning
        )
        self.selection_notice.show_message(detail, symbol)
        self.selection_notice_scroll.setVisible(bool(detail))

    def _show_source_status(self, detail: str) -> None:
        self.source_status.setText(detail)
        self.source_status.show()

    def _set_phase_detail(self, detail: str) -> None:
        self.resume_status.setText(detail)
        self.resume_status.setVisible(bool(detail))

    def _emit_task_progress(self) -> None:
        self.phaseChanged.emit(
            ". ".join(
                value
                for value in (
                    self.progress_phase.text(),
                    plain_label_text(self.progress_counts),
                    *(
                        f"{caption}: {count:,}"
                        for caption, count in self.results_summary.counts.items()
                        if self.results_summary.isVisibleTo(self) and count
                    ),
                    self.resume_status.text() if not self.has_pending_work() else "",
                )
                if value
            )
        )

    def _preparation_paused(self, phase: str, error: Exception | str | None) -> None:
        self.progress_phase.setText(phase)
        if not self.has_pending_work():
            self.progress_bar.hide()
            self._set_cancel_action(close=True)
            self.cancel_button.setToolTip("")
            self.cancel_button.setAccessibleDescription("")
        if self._generation_input is not None:
            self._reload_story_audio()
        self._refresh_story_statuses()
        self._selection_changed()
        if self._generation_configuration is not None and not self.has_pending_work():
            self.selection_panel.hide()
            self.edit_story_voices.hide()
            self.continue_button.setText("Resume generation")
            set_action_icon(self.continue_button, "wand-sparkles")
            self.progress_change_selection.show()
        QTimer.singleShot(0, self, self._emit_task_progress)

    def _set_resume_error(self, prefix: str, error: Exception | str) -> None:
        logging.getLogger(__name__).error(
            "%s: %s",
            prefix,
            error,
            exc_info=error if isinstance(error, Exception) else None,
        )
        self._resume_error_details = f"{prefix}: {error}"
        self._set_phase_detail(self._resume_error_details)
        self._set_selection_status(self._resume_error_details)
        self.copy_resume_error.show()
        from vntts.support import record_pregeneration_failure

        state_path = (
            generation_state_path(
                runtime_generation_state_path(self._generation_input).parent
            )
            if isinstance(self._generation_input, PregenerationInput)
            else None
        )
        record_pregeneration_failure(
            prefix,
            error,
            job=self._job,
            generation_input=self._generation_input,
            voice_plan=self._voice_plan,
            state_path=state_path,
        )

    def _clear_resume_error(self) -> None:
        self._resume_error_details = ""
        self.copy_resume_error.hide()
        self._set_selection_status("")

    def _show_waiting_phase(
        self, phase: str, detail: str, cancel_consequence: str
    ) -> None:
        self._clear_progress_counts()
        self._show_phase(phase, detail, cancel_consequence)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFormat("")
        self.progress_bar.setAccessibleName("Generation progress")
        self.progress_counts.setAccessibleName("Generation progress counts")
        self.progress_timing.clear()
        self.progress_timing.hide()
        self._set_progress_runtime("")
        self._render_progress_story_readiness()
        if self.workflow.matching_voices:
            self._voice_progress_started_at = monotonic()
            self._voice_progress_updated_at = self._voice_progress_started_at
            self._refresh_voice_progress_timing()
            self.progress_timer.start()
        self._emit_task_progress()

    def _show_generation_counts(self, progress: OfflineGenerationProgress) -> None:
        assert self._generation_input is not None
        changes = self._preparation_changes
        original = changes.original if changes is not None else 0
        skipped = max(
            changes.omissions if changes is not None else 0,
            progress.other_terminal - progress.live_fallbacks,
        )
        total = original + self._generation_input.progress_items
        queued = max(
            0,
            total
            - original
            - skipped
            - progress.generated
            - progress.live_fallbacks
            - progress.failed,
        )
        self.progress_bar.hide()
        self.progress_counts.setAccessibleName("Processed lines")
        self.progress_counts.setTextFormat(Qt.TextFormat.PlainText)
        self.progress_counts.setText(f"{total - queued:,} of {total:,} lines processed")
        self.progress_counts.show()
        self.results_summary.update_counts(
            total=total,
            original=original,
            skipped=skipped,
            generated=progress.generated,
            fallback=progress.live_fallbacks,
            failed=progress.failed,
            queued=queued,
        )

    def _clear_progress_counts(self) -> None:
        self.progress_counts.clear()
        self.progress_counts.hide()
        self.results_summary.hide()

    def _set_progress_timing(self, value: str) -> None:
        self.progress_timing.setText(value)
        self.progress_timing.setVisible(bool(value))

    def _start_generation_progress(self) -> None:
        assert self._generation_input is not None
        self.failures_panel.set_input(self._generation_input)
        self._failure_counts = None
        if self._generation_configuration is None:
            self._generation_configuration = self._narrator_configuration_values()
        self._stop_generation_progress()
        self._progress_baseline = None
        self._progress_snapshot = None
        self._progress_changed_at = monotonic()
        self._progress_error = None
        self._set_progress_runtime("Generation device: waiting for the worker.")
        self._clear_progress_counts()
        self._show_phase(
            "Generating offline audio",
            "",
            "Finished audio stays saved. Resume later to generate only unfinished lines.",
        )
        cancel_detail = (
            "Stop generation and close this window. Finished lines stay saved."
            if self.isWindow()
            else "Stop generation and return to stories. Finished lines stay saved."
        )
        self.cancel_button.setToolTip(cancel_detail)
        self.cancel_button.setAccessibleDescription(cancel_detail)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFormat("")
        if self._preparation_changes is not None:
            changes = self._preparation_changes
            self._show_generation_counts(
                OfflineGenerationProgress(
                    generated=changes.reused,
                    failed=changes.failed,
                    other_terminal=changes.live_fallbacks,
                    live_fallbacks=changes.live_fallbacks,
                )
            )
        self.play_ready_button.setAccessibleName("Start reading selected story")
        self.play_ready_button.setAccessibleDescription(
            "Start reading while audio is generated in the background"
        )
        self.play_ready_button.setToolTip(
            "Read while generation continues. Playback may pause for unfinished lines."
        )
        self.play_ready_button.show()
        self.play_ready_button.setEnabled(False)
        self._poll_generation_progress()
        self.progress_timer.start()

    def _poll_generation_progress(self) -> None:
        if self.workflow.matching_voices:
            self._refresh_voice_progress_timing()
            return
        if self._voice_progress_started_at is not None:
            self._voice_progress_started_at = None
            self.progress_timer.stop()
            self._set_progress_timing("")
        if self._generation_input is None or not self.workflow.audio_active:
            return
        self._refresh_progress_timing()
        if self._preparing_output.is_set() or self.progress_runner.active:
            return
        inspect = getattr(self.generator, "inspect_progress", None)
        if not callable(inspect):
            return
        self.progress_runner.start(inspect, self._generation_input)

    def _refresh_voice_progress_timing(self) -> None:
        if self._voice_progress_started_at is None:
            return
        now = monotonic()
        elapsed = max(0, int(now - self._voice_progress_started_at))
        age = max(0, int(now - self._voice_progress_updated_at))
        self._set_progress_timing(
            f"Voice matching: {elapsed}s elapsed. Last update {age}s ago."
        )

    def _progress_finished(self, progress: object, error: Exception | None) -> None:
        if not self.workflow.audio_active or self.workflow.stop_destination:
            return
        if error is not None or not isinstance(progress, OfflineGenerationProgress):
            self._progress_error = str(error or "Invalid progress response")
            self._last_confirmed_runtime_status = None
            self._set_progress_runtime("Generation device: report unavailable.")
        else:
            self._progress_error = None
            runtime = progress.runtime_status
            if (
                runtime
                and runtime.startswith(("Compute: ", "GPU:", "CPU:", "MOSS C++:"))
                and not any(
                    unknown in runtime.lower()
                    for unknown in (
                        "unconfirmed",
                        "unknown",
                        "not running",
                        "not loaded",
                        "still loading",
                    )
                )
            ):
                # Each line may use a new worker; report its last confirmed placement.
                self._last_confirmed_runtime_status = (
                    "Last confirmed compute: " + runtime.removeprefix("Compute: ")
                )
                runtime = self._last_confirmed_runtime_status
            self._set_progress_runtime(
                runtime
                or self._last_confirmed_runtime_status
                or "Generation device: waiting for the worker to confirm CPU/GPU use."
            )
            now = monotonic()
            if progress != self._progress_snapshot:
                self._progress_changed_at = now
            self._progress_snapshot = progress
            if progress.available and self._progress_baseline is None:
                self._progress_baseline = (now, progress.completed)
            if progress.available:
                self._render_generation_progress(progress)
            else:
                self.play_ready_button.setEnabled(False)
                self._render_progress_story_readiness()
        self._refresh_progress_timing()

    def _refresh_progress_timing(self) -> None:
        assert self._generation_input is not None
        self.progress_timing.setToolTip(
            self._progress_error
            or "Time since a line or stage changed, not a process-health check. "
            "Model loading and long lines may take time. The estimate excludes final checks."
        )
        if self._progress_error:
            self._set_progress_timing(
                "Progress unavailable; generation may still be running. Retrying..."
            )
            return
        age = max(0, int(monotonic() - self._progress_changed_at))
        progress = self._progress_snapshot
        if progress is None or not progress.available:
            self._set_progress_timing(
                f"Waiting for progress ({age}s). Model loading may take time."
            )
            return
        estimate = ""
        if (
            self.workflow.stage is not PreparationStage.RECOVERING
            and self._progress_baseline is not None
        ):
            started, baseline = self._progress_baseline
            completed = progress.completed - baseline
            remaining = max(
                0, self._generation_input.progress_items - progress.completed
            )
            if remaining == 0:
                estimate = "Generation processed; final checks may still be needed."
            elif completed >= 2:
                # ponytail: per-line average; weight by text length if ETA proves misleading.
                seconds = (monotonic() - started) * remaining / completed
                estimate = (
                    f"About {max(1, round(seconds / 60))} min of generation left."
                )
        self.progress_timing.setToolTip(
            f"Last progress change {age}s ago. " + self.progress_timing.toolTip()
        )
        self._set_progress_timing(
            f"Last progress change {age}s ago. {estimate}".rstrip()
            if age >= 30
            else estimate
        )

    def _stop_generation_progress(self) -> None:
        self._last_confirmed_runtime_status = None
        self.progress_timer.stop()
        self.progress_runner.cancel()
        self.progress_read_hint.hide()
        self.progress_timing.clear()
        self.progress_timing.hide()
        self._set_progress_runtime("")

    def _render_generation_progress(self, progress: OfflineGenerationProgress) -> None:
        assert self._generation_input is not None
        counts = (progress.failed, progress.other_terminal)
        if counts != self._failure_counts:
            self._failure_counts = counts
            if (
                progress.failed
                or progress.other_terminal
                or self.failures_panel.failures
            ):
                self.failures_panel.set_input(self._generation_input)
                self.failures_panel.refresh()
        if self.workflow.stage is PreparationStage.GENERATING:
            durable_phase = (
                {
                    "generating": "Generating offline audio",
                    "validating": "Checking generated audio",
                    "publishing": "Saving generated audio",
                }.get(progress.active_phase)
                if progress.active_phase is not None
                else None
            )
            if durable_phase is not None:
                self.progress_phase.setText(durable_phase)
        self._show_generation_counts(progress)
        ready = set(progress.ready_line_ids)
        selected = set(self._job.selected_story_ids) if self._job is not None else set()
        content = self.current_content()
        has_audio = any(
            line_id in ready
            for selection in (content.selections if content is not None else ())
            if not selected or selection.selection_id in selected
            for line_id in selection.line_ids
        )
        self.play_ready_button.setEnabled(
            has_audio and self.runtime_playback_settings() is not None
        )
        self._refresh_story_statuses()
        self._emit_task_progress()

    def _render_generation_result(self, result: OfflineGenerationResult) -> None:
        if self._generation_input is None:
            return
        self.failures_panel.set_input(self._generation_input)
        if (
            result.failed
            or result.other_terminal
            or self.failures_panel.failures
            or self.failures_panel.inspector.active
        ):
            self.failures_panel.refresh()
        self._render_generation_progress(
            OfflineGenerationProgress(
                result.generated,
                result.failed,
                result.other_terminal,
                live_fallbacks=result.live_fallbacks,
                ready_line_ids=(
                    self._progress_snapshot.ready_line_ids
                    if self._progress_snapshot is not None
                    else ()
                ),
            )
        )

    def _show_generation_results(self, pack: OfflinePackResult) -> None:
        self._pack_result = pack
        self.progress_timer.stop()
        self.step.setText("Generation results")
        self.selection_panel.hide()
        if self._generation_result is not None:
            self._render_generation_result(self._generation_result)
        self._clear_progress_counts()
        self._set_progress_runtime("")
        self.progress_timing.clear()
        self.progress_timing.hide()
        self._show_phase("Audio saved", "", "")
        self.progress_bar.hide()
        self._render_progress_story_readiness()
        self._update_result_counts(pack)
        self.continue_button.hide()
        self.play_ready_button.setVisible(self._pack_result is not None)
        self.play_ready_button.setEnabled(True)
        self.play_ready_button.setAccessibleName("Start reading")
        description = "Start Reading with your current settings."
        self.play_ready_button.setAccessibleDescription(description)
        self.play_ready_button.setToolTip(description)
        self._set_cancel_action(close=True)
        self.cancel_button.setEnabled(True)
        self.cancel_button.setDefault(True)
        self.cancel_button.setFocus()
        self._emit_task_progress()

    def _update_result_counts(self, pack: OfflinePackResult) -> None:
        # A cumulative pack can cover more chapters than the user selected.
        # Keep the whole pack for playback, publication and later reviews.
        selected = self._progress_story_selections
        if selected and pack.line_routes:
            lines = {line for story in selected for line in story.line_ids}
            routes = Counter(pack.line_routes.get(line) for line in lines)
            total = len(lines)
            original, skipped, generated = (
                routes["original"],
                routes["omitted"],
                routes["generated"],
            )
            fallbacks = pack.fallback_line_ids.intersection(lines)
        else:
            total = pack.story_lines or (
                self._job.estimate.selected_lines if self._job else 0
            )
            original, skipped, generated = (
                pack.original_audio_lines,
                pack.omissions,
                pack.approved,
            )
            fallbacks = pack.fallback_line_ids
        reviewed = len(self._accepted_result_lines & fallbacks)
        self.results_summary.update_counts(
            total=total,
            original=original,
            skipped=skipped,
            generated=generated + reviewed,
            fallback=(len(fallbacks) if pack.line_routes else pack.live_fallbacks)
            - reviewed,
        )
        self.failures_panel.set_saved_fallbacks(fallbacks)

    def _failure_location(self, line_id: str) -> str:
        for selection in self._progress_story_selections:
            if line_id in selection.line_ids:
                position = selection.line_ids.index(line_id) + 1
                return f"{_story_title(selection)} · Line {position}"
        return ""

    def _start_retakes(self, selected: tuple[PreparationFailure, ...]) -> None:
        source = self.failures_panel.generation_input
        if self.has_pending_work() or source is None or self._pack_result is None:
            return
        self.workflow.stage = PreparationStage.RETAKING
        self._retake_count = len(selected)
        self.voice_cancel_event.clear()
        self.failures_panel.set_retaking(True)
        self.play_ready_button.setEnabled(False)
        self._set_cancel_action("Cancel new takes")
        self._set_phase_detail("")
        self._retake_progress("Preparing new takes...")
        self.retake_runner.start_with_progress(
            generate_story_retakes,
            self.generator,
            self.voice_plan_store,
            self.failures_panel.review_sources,
            selected,
            self.voice_cancel_event,
        )

    def _retake_progress(self, message: str) -> None:
        if message and not self.voice_cancel_event.is_set():
            self.progress_phase.setText(message)
            self._emit_task_progress()

    def _retakes_finished(self, result: object, error: Exception | None) -> None:
        self.workflow.finish()
        total = self._retake_count
        self._retake_count = 0
        self.failures_panel.set_retaking(False)
        if self.workflow.stop_destination:
            self._finish_cancellation()
            return
        self._set_cancel_action(close=True)
        self.cancel_button.setEnabled(True)
        self.play_ready_button.setEnabled(True)
        if isinstance(error, OfflineGenerationCancelled):
            message = "New takes cancelled"
        elif error is not None or not isinstance(result, frozenset):
            message = "Could not generate new takes"
            self._set_phase_detail(
                str(error)
                if isinstance(error, StoryRetakeError)
                else "Check the saved voices and model, then try again."
            )
        elif not result:
            message = "No new takes passed the checks"
        else:
            self._add_result_recordings(result)
            self.failures_panel.remove_resolved(result)
            message = (
                "New take saved"
                if total == 1
                else f"Saved {len(result)} of {total} new takes"
            )
        self.progress_phase.setText(message)
        self.failures_panel.refresh()
        self._emit_task_progress()

    def _add_result_recordings(self, line_ids: frozenset[str]) -> None:
        pack = self._pack_result
        if pack is None:
            return
        self._accepted_result_lines |= line_ids & pack.fallback_line_ids
        content = self.current_content()
        source = self.failures_panel.generation_input
        if content is not None and source is not None and self._accepted_result_lines:
            record_publication(
                self.job_store,
                content,
                source.directory.parent.name,
                pack,
                reviewed=self._accepted_result_lines,
            )
            try:
                self._load_audio_index(content)
            except (OSError, ValueError, PregenerationSetupError) as failure:
                self._preparation_catalog_error = failure
            self._refresh_story_statuses()
        self._render_progress_story_readiness()
        self._update_result_counts(pack)

    def _source_changed(
        self,
        content: GameContent | None,
        *,
        refresh: bool = False,
        upgrade_portraits: bool = False,
    ) -> None:
        if not refresh and content is self._displayed_content:
            return
        self.step.setText("Story library")
        restoring_selection = (
            content is not None
            and content.story_index_sha256 not in self._story_selection_drafts
        )
        started = monotonic()
        self._record_story_stage("catalog-validation", outcome="started")
        self._populate_stories(content)
        role_portraits().set_source(content, upgrade=upgrade_portraits, refresh=refresh)
        self._record_story_stage(
            "catalog-validation",
            outcome="failed" if self._preparation_catalog_error else "complete",
            elapsed_ms=(monotonic() - started) * 1000,
        )
        self.game_source_menu.select(content)
        self.game_source_button.setText(
            content.display_name.replace("&", "&&") if content else "Choose game..."
        )
        self.source_summary.setText(
            _story_count_label(content.selections) if content else ""
        )
        self.source_summary.setVisible(content is not None)
        self.refresh_sources.setVisible(
            content is not None or not self.source_status.isHidden()
        )
        self.story_browser.setVisible(content is not None)
        if content is not None and not refresh:
            self.source_status.hide()
        if restoring_selection:
            self.stories.reveal_checked_story()

    def _update_viewed_selection(self, item: QTreeWidgetItem) -> None:
        checked = item.checkState(0) == Qt.CheckState.Checked
        self.viewed_selection.setText("Selected" if checked else "Not selected")
        self.viewed_selection.setAccessibleName(
            "Highlighted story is selected"
            if checked
            else "Highlighted story is not selected"
        )
        set_style_flag(self.viewed_selection, "included", checked)

    def _story_audio_changed(self, *_items: object) -> None:
        self.use_prepared_narrator.hide()
        self.story_audio_status.clear()
        self.story_audio_status.hide()
        self.story_audio_status.setToolTip("")
        item = self.stories.current_story_item()
        self.story_details.setVisible(item is not None)
        if item is None:
            return
        self.viewed_story.set_title(item.toolTip(0))
        self.viewed_story.setAccessibleName(f"Viewing {item.toolTip(0)}")
        self._update_viewed_selection(item)
        if self._preparation_catalog_error is not None:
            return
        selection_id = item.data(0, Qt.ItemDataRole.UserRole)
        checked = self._audio_index.entries.get(selection_id)
        if checked is not None:
            self._render_story_audio(*checked)
        elif item.checkState(0) == Qt.CheckState.Checked:
            self.story_audio_status.setText(item.toolTip(1))
            self.story_audio_status.show()

    def _cancel_audio_index(self) -> None:
        self._index_cancel.set()
        self.audio_index_runner.cancel()

    def _reload_story_audio(self) -> None:
        content = self.current_content()
        if content is not None:
            try:
                self._load_audio_index(content)
            except (OSError, ValueError, PregenerationSetupError) as failure:
                self._preparation_catalog_error = failure

    def _load_audio_index(
        self,
        content: GameContent,
        *,
        migration_errors: dict[str, Exception] | None = None,
    ) -> tuple[str, ...]:
        self._cancel_audio_index()
        jobs = self.job_store.catalog.story_jobs(content.catalog_story_index_sha256)
        self._stories_with_jobs = {
            key
            for job in jobs
            if job.status != "cleared"
            for key in job.selected_story_ids
        }
        index = StoryAudioIndex.read(
            content, self.job_store, jobs, self.playback_settings.game_pack
        )
        self._audio_index = index
        if migration_errors:
            for key, error in migration_errors.items():
                index.entries.setdefault(key, (None, None, error))
        if migration_errors is None and (index.pending_jobs or index.pending_active):
            self._index_cancel = Event()
            self.audio_index_runner.start(
                index.migrate, content, self.job_store, self._index_cancel
            )
        return jobs[-1].selected_story_ids if jobs else ()

    def _audio_index_finished(self, result: object, error: Exception | None) -> None:
        content = self.current_content()
        if content is None:
            return
        if error is not None:
            logging.getLogger(__name__).warning(
                "Unable to import saved audio: %s", error
            )
            self._set_selection_status(f"Unable to load saved audio: {error}")
        try:
            self._load_audio_index(
                content, migration_errors=result if isinstance(result, dict) else {}
            )
        except (OSError, ValueError, PregenerationSetupError) as failure:
            self._preparation_catalog_error = failure
        self._refresh_story_statuses()
        self._selection_changed()

    def _reading_override_reason(self, coverage: StoryAudioCoverage) -> str:
        settings = self.playback_settings
        if not coverage.generated:
            return ""
        if settings.audio_source_policy == "live-tts-only":
            return 'Select "Prepared audio, then live TTS" in Settings to use these recordings.'
        if settings.speech_rate_percent != 100:
            return "Reading skips prepared recordings at this speed. Set speech speed to 100% in Settings."
        if self._uses_live_narrator(coverage):
            return "Reading currently uses live speech for the narrator."
        return ""

    def _uses_live_narrator(self, coverage: StoryAudioCoverage) -> bool:
        return (
            self.playback_settings.force_live_narrator
            and coverage.has_prepared_narrator
        )

    def _render_story_audio(
        self,
        coverage: StoryAudioCoverage | None,
        active: StoryAudioCoverage | None,
        error: Exception | str | None,
    ) -> None:
        self.story_audio_status.show()
        self.use_prepared_narrator.hide()
        if error is not None:
            self.story_audio_status.setText("Saved audio needs attention.")
            self.story_audio_status.setToolTip(str(error))
            return
        if active is not None and not active.missing:
            coverage = active
        assert coverage is not None
        active_story = coverage is active
        playback = self.playback_settings
        self.use_prepared_narrator.setVisible(
            active_story
            and self._uses_live_narrator(coverage)
            and playback.audio_source_policy != "live-tts-only"
            and playback.speech_rate_percent == 100
        )
        self.use_prepared_narrator.setEnabled(not self._voice_editor_open)
        playback_warning = (
            self._reading_override_reason(coverage) if active_story else ""
        )
        counts = ", ".join(
            f"{count} {singular if count == 1 else plural}"
            for count, singular, plural in (
                (coverage.original, "line of game audio", "lines of game audio"),
                (coverage.generated, "saved recording", "saved recordings"),
                (coverage.live, "line uses live speech", "lines use live speech"),
                (coverage.missing, "line to generate", "lines to generate"),
            )
            if count
        )
        self.story_audio_status.setText(
            playback_warning or counts or "No speech needed."
        )
        if playback_warning and counts:
            self.story_audio_status.setToolTip(counts)

    def _ready_line_ids(self) -> set[str]:
        ready = set(
            self._pack_result.ready_line_ids
            if self._pack_result is not None
            else getattr(self._progress_snapshot, "ready_line_ids", ())
        )
        ready.update(self._accepted_result_lines)
        return ready

    def _story_readiness_counts(
        self, line_ids: Sequence[str], ready: set[str] | None = None
    ) -> tuple[int, int, int]:
        if ready is None:
            ready = self._ready_line_ids()
        ready_count = sum(line_id in ready for line_id in line_ids)
        ready_prefix = 0
        start = (
            line_ids.index(self._reading_line_id)
            if self._reading_line_id in line_ids
            else 0
        )
        for line_id in line_ids[start:]:
            if line_id not in ready:
                break
            ready_prefix += 1
        return ready_count, ready_prefix, start

    def _preparation_story_status(
        self, selection: StorySelection, counts: tuple[int, int, int]
    ) -> tuple[str, str]:
        ready_count, ready_prefix, start = counts
        remaining = selection.line_count - start
        if ready_count == selection.line_count:
            return "ready", "All lines are playable."
        if start and ready_prefix == remaining:
            return "preparing", "all remaining lines are playable from the current line"
        if ready_count:
            return (
                "preparing",
                f"{ready_count}/{selection.line_count} lines ready; "
                f"{ready_prefix} consecutive from "
                f"{'current line' if start else 'selection start'}",
            )
        if self._progress_snapshot is not None:
            return (
                "preparing",
                f"0/{selection.line_count} lines ready; waiting for the first "
                f"consecutive line from {'current line' if start else 'selection start'}",
            )
        return "preparing", self.progress_phase.text()

    def _refresh_story_statuses(self) -> None:
        content = self.current_content()
        if content is None:
            return
        selections = {value.selection_id: value for value in content.selections}
        ready = self._ready_line_ids()
        with QSignalBlocker(self.stories):
            for row in range(self.stories.count()):
                item = self.stories.item(row)
                selection_id = item.data(0, Qt.ItemDataRole.UserRole)
                selection = selections[selection_id]
                checked = self._audio_index.entries.get(selection_id)
                status, detail, coverage = self._saved_story_status(selection, checked)
                if (
                    self._job is not None
                    and self._job.catalog_story_index_sha256
                    == content.catalog_story_index_sha256
                    and selection_id in self._job.selected_story_ids
                    and self.has_pending_work()
                ):
                    status, detail = self._preparation_story_status(
                        selection,
                        self._story_readiness_counts(selection.line_ids, ready),
                    )
                label = {
                    "not_started": "Audio needed",
                    "preparing": "Preparing",
                    "in_progress": "Some audio saved",
                    "ready": "Ready",
                    "attention": "Needs attention",
                }[status]
                if (
                    status == "ready"
                    and checked is not None
                    and coverage is not None
                    and coverage.live
                ):
                    label = "Ready with live speech"
                item.setText(0, _story_title(selection, grouped=True))
                item.setText(1, label)
                self.stories.set_status_icon(item, status)
                item.setToolTip(0, _story_title(selection))
                item.setToolTip(1, detail)
                item.setData(0, Qt.ItemDataRole.UserRole + 4, detail)
                item.setData(0, Qt.ItemDataRole.UserRole + 5, selection.line_count)
        self._filter_stories()
        self._render_progress_story_readiness(ready)

    def _render_progress_story_readiness(self, ready: set[str] | None = None) -> None:
        content = self.current_content()
        selected = (
            set(self._job.selected_story_ids)
            if content is not None
            and self._job is not None
            and self._job.catalog_story_index_sha256
            == content.catalog_story_index_sha256
            else set(self.selected_story_ids())
        )
        selections = tuple(
            selection
            for selection in (content.selections if content else ())
            if selection.selection_id in selected
        )
        if selections != self._progress_story_selections:
            self._build_readiness_story_rows(selections)
        self.progress_story_readiness_label.setVisible(bool(selections))
        self.progress_story_readiness.setVisible(bool(selections))
        reported = self._pack_result is not None or (
            self._progress_snapshot is not None and self._progress_snapshot.available
        )
        self.progress_read_hint.setVisible(
            bool(selections)
            and reported
            and self.workflow.audio_active
            and not self.workflow.stop_destination
        )
        if not selections:
            return

        if ready is None:
            ready = self._ready_line_ids()
        complete = 0
        for selection in selections:
            item = self._progress_story_items[selection.selection_id]
            counts = (
                self._story_readiness_counts(selection.line_ids, ready)
                if reported
                else None
            )
            detail = (
                self._preparation_story_status(selection, counts)[1] if counts else ""
            )
            self._set_readiness_item(item, selection.line_count, counts, detail)
            if counts and counts[0] == selection.line_count:
                complete += 1
        for parent, line_ids in self._progress_story_groups:
            self._set_readiness_item(
                parent,
                len(line_ids),
                self._story_readiness_counts(line_ids, ready) if reported else None,
                "Readiness covers only the selected chapters. Expand to inspect each chapter.",
            )
        heading = "Reading availability"
        if reported:
            chapters = sum(
                selection.parent_story_id is not None for selection in selections
            )
            total = len(selections)
            if chapters == total:
                unit = "chapter" if total == 1 else "chapters"
            elif not chapters:
                unit = "story" if total == 1 else "stories"
            else:
                unit = "selections"
            heading = f"{complete} of {total} {unit} ready"
        self.progress_story_readiness_label.setText(heading)
        if self.progress_read_hint.isHidden():
            return
        if not self.play_ready_button.isEnabled():
            hint = "Preparing playback…" if complete else "Waiting for playable audio."
        elif self.playback_settings.audio_source_policy == "live-tts-only":
            hint = "Reading is set to live speech only."
        elif self._reading_line_id is not None:
            hint = (
                "Reading in progress."
                if self._reading_line_id in ready
                else "Waiting for the current line."
            )
        elif not complete:
            hint = "You can read now. Playback may pause for unfinished lines."
        else:
            hint = "You can read while generation continues."
        self.progress_read_hint.setText(hint)

    def _build_readiness_story_rows(
        self, selections: tuple[StorySelection, ...]
    ) -> None:
        self.progress_story_readiness.clear()
        self._progress_story_items.clear()
        groups: dict[tuple[str, str], tuple[QTreeWidgetItem, list[str]]] = {}
        for selection in selections:
            parent = None
            if (
                selection.parent_story_id is not None
                and selection.parent_story_title is not None
            ):
                key = (selection.kind, selection.parent_story_id)
                if key not in groups:
                    parent = QTreeWidgetItem(self.progress_story_readiness)
                    parent.setText(0, selection.parent_story_title)
                    parent.setToolTip(0, selection.parent_story_title)
                    font = parent.font(0)
                    font.setBold(True)
                    parent.setFont(0, font)
                    groups[key] = (parent, [])
                parent, lines = groups[key]
                lines.extend(selection.line_ids)
            item = QTreeWidgetItem(
                parent if parent is not None else self.progress_story_readiness
            )
            item.setText(0, _story_title(selection, grouped=True))
            item.setToolTip(0, _story_title(selection))
            self._progress_story_items[selection.selection_id] = item
        self._progress_story_selections = selections
        self._progress_story_groups = [
            (parent, tuple(dict.fromkeys(lines))) for parent, lines in groups.values()
        ]
        self.progress_story_readiness.setRootIsDecorated(bool(groups))
        if groups and self.progress_story_readiness.topLevelItemCount() == 1:
            only_story, _lines = self._progress_story_groups[0]
            only_story.setExpanded(True)

    def _set_readiness_item(
        self,
        item: QTreeWidgetItem,
        total: int,
        counts: tuple[int, int, int] | None,
        detail: str,
    ) -> None:
        if counts is None:
            count, continuity, status = "-", "", "unchecked"
            detail = "Readiness has not been reported yet. " + detail
        else:
            ready, consecutive, start = counts
            count = f"{ready}/{total}"
            continuity = _readiness_continuity(
                ready, total, consecutive, start, grouped=bool(item.childCount())
            )
            status = (
                "ready"
                if ready == total
                else "in_progress"
                if consecutive
                else "preparing"
            )
        self.progress_story_readiness.set_status_icon(item, status)
        item.setText(1, count)
        item.setText(2, continuity)
        for column in range(3):
            if column:
                item.setToolTip(column, detail)
            item.setData(column, Qt.ItemDataRole.AccessibleDescriptionRole, detail)

    def _saved_story_status(
        self,
        selection: StorySelection,
        checked: StoryAudioState | None,
    ) -> tuple[str, str, StoryAudioCoverage | None]:
        if self._preparation_catalog_error is not None:
            return "attention", str(self._preparation_catalog_error), None
        if checked is None:
            return (
                "not_started",
                f"{selection.generation_lines} lines need speech",
                None,
            )
        coverage, active, error = checked
        if error is not None:
            return "attention", str(error), coverage
        if active is not None and not active.missing:
            coverage = active
        assert coverage is not None
        status = (
            "in_progress" if coverage.missing or coverage.manifest is None else "ready"
        )
        if coverage.missing and not coverage.generated:
            status = "not_started"
        detail = ", ".join(
            f"{count} {label}"
            for label, count in (
                ("recordings", coverage.generated),
                ("original", coverage.original),
                ("live speech", coverage.live),
                ("missing", coverage.missing),
            )
            if count
        )
        if coverage is active:
            warning = self._reading_override_reason(coverage)
            if warning:
                return "attention", f"{detail}. {warning}", coverage
        return status, detail, coverage

    def _can_start_reading(self) -> bool:
        selected = self.selected_story_ids()
        return bool(selected) and all(
            checked is not None
            and checked[2] is None
            and checked[1] is not None
            and not checked[1].missing
            and not self._reading_override_reason(checked[1])
            for selection_id in selected
            for checked in (self._audio_index.entries.get(selection_id),)
        )

    def _saved_manifest_for_selection(self) -> Path | None:
        # Overlapping publications may give each chapter a different latest
        # pack, while an earlier cumulative pack still covers the full selection.
        common: list[Path] | None = None
        for selection_id in self.selected_story_ids():
            checked = self._audio_index.entries.get(selection_id)
            if not checked or checked[2] is not None:
                return None
            saved, active, _ = checked
            paths = list(self._audio_index.manifests.get(selection_id, ()))
            for coverage in (saved, active):
                if coverage and not coverage.missing and coverage.manifest:
                    paths.append(coverage.manifest)
            common = (
                paths if common is None else [path for path in common if path in paths]
            )
            if not common:
                return None
        return common[-1] if common else None

    def _load_saved_selection(
        self,
        content: GameContent,
        selected: tuple[str, ...],
        manifest: Path,
        cancel: Event,
        manifests: dict[str, Path],
    ) -> _SavedGenerationResults:
        result = load_saved_pack(manifest)
        inspector = StoryAudioInspector(
            content, self.job_store, selection_ids=selected, cancel_event=cancel
        )
        for selection_id in selected:
            coverage = inspector.inspect(selection_id, imported_pack=result.imported)
            if coverage.missing:
                raise OfflinePackError(
                    "Saved audio no longer covers this selection. Generate audio for the missing stories."
                )
        if not result.fallback_line_ids:
            return _SavedGenerationResults(result, ())
        wanted = set(selected)
        selected_fallbacks = result.fallback_line_ids.intersection(
            line
            for story in content.selections
            if story.selection_id in wanted
            for line in story.line_ids
        )
        sources, accepted = reopen_saved_reviews(
            result, selected_fallbacks, self.input_store, manifests, cancel
        )
        if sources and accepted and not cancel.is_set():
            record_publication(
                self.job_store,
                content,
                sources[0].generation_input.directory.parent.name,
                result,
                reviewed=accepted,
            )
        return _SavedGenerationResults(result, sources, accepted)

    def _saved_pack_finished(self, result: object, error: Exception | None) -> None:
        self.workflow.finish()
        if self.workflow.stop_destination:
            self._finish_cancellation()
            return
        self._set_cancel_action()
        self._set_import_controls(True)
        if error is not None or not isinstance(result, _SavedGenerationResults):
            for selection_id in self.selected_story_ids():
                self._audio_index.entries[selection_id] = (
                    None,
                    None,
                    error or OfflinePackError("Invalid saved pack"),
                )
            self.selection_panel.show()
            self._set_resume_error(
                "Unable to open generation results", error or "Invalid saved pack"
            )
            self._refresh_story_statuses()
            self._selection_changed()
            return
        self._accepted_result_lines = result.accepted_line_ids
        content = self.current_content()
        if result.accepted_line_ids and content is not None:
            try:
                self._load_audio_index(content)
            except (OSError, ValueError, PregenerationSetupError) as failure:
                self._preparation_catalog_error = failure
            self._refresh_story_statuses()
        self.failures_panel.set_review_sources(result.review_sources)
        self._show_generation_results(result.pack)
        self.failures_panel.refresh()

    def _story_type_group(
        self, content: GameContent, selection: StorySelection
    ) -> QTreeWidgetItem:
        group = self._story_groups.get(selection.kind)
        if group is None:
            group = QTreeWidgetItem(self.stories)
            group.setData(0, Qt.ItemDataRole.UserRole + 3, selection.kind)
            group.setFlags(group.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            group.setCheckState(0, Qt.CheckState.Unchecked)
            group_font = group.font(0)
            group_font.setBold(True)
            group.setFont(0, group_font)
            group.setToolTip(
                0,
                "Select or clear matching items in this category. Filters limit this selection.",
            )
            group.setExpanded(
                self._story_group_expansion.get(
                    (content.story_index_sha256, selection.kind), True
                )
            )
            self._story_groups[selection.kind] = group
        return group

    def _populate_stories(self, content: GameContent | None) -> None:
        self._cancel_audio_index()
        self._audio_index = StoryAudioIndex()
        self._stories_with_jobs.clear()
        self._displayed_content = content
        self._story_audio_changed()
        self.stories.blockSignals(True)
        self.stories.clear()
        self._story_groups.clear()
        story_parents: dict[tuple[str, str], QTreeWidgetItem] = {}
        ordered_selections = (
            sorted(
                content.selections,
                key=lambda value: (_story_type_order(value.kind), value.order),
            )
            if content is not None
            else ()
        )
        self._preparation_catalog_error = None
        if content is not None:
            resumed: tuple[str, ...] = ()
            saved = None
            try:
                resumed = self._load_audio_index(content)
                saved = (
                    self.job_store.selection_for_content(content)
                    if content.story_index_sha256 not in self._story_selection_drafts
                    else None
                )
            except (OSError, ValueError, PregenerationSetupError) as error:
                self._preparation_catalog_error = error
                record_game_import(
                    "preparation-catalog", outcome="failed", reason=str(error)
                )
            if saved is not None:
                self._story_selection_drafts[content.story_index_sha256] = set(saved)
            selected_ids = self._story_selection_drafts.get(
                content.story_index_sha256,
                set(resumed),
            )
            if self._preparation_catalog_error is None:
                self._story_selection_drafts[content.story_index_sha256] = set(
                    selected_ids
                )
            for selection in ordered_selections:
                group = self._story_type_group(content, selection)
                parent = group
                if (
                    selection.parent_story_id is not None
                    and selection.parent_story_title is not None
                ):
                    parent_key = (selection.kind, selection.parent_story_id)
                    story_parent = story_parents.get(parent_key)
                    if story_parent is None:
                        story_parent = QTreeWidgetItem(group)
                        story_parent.setText(0, selection.parent_story_title)
                        parent_font = story_parent.font(0)
                        parent_font.setBold(True)
                        story_parent.setFont(0, parent_font)
                        story_parent.setData(
                            0, Qt.ItemDataRole.UserRole + 3, selection.kind
                        )
                        story_parent.setData(
                            0,
                            Qt.ItemDataRole.UserRole + 6,
                            selection.parent_story_id,
                        )
                        story_parent.setFlags(
                            story_parent.flags() | Qt.ItemFlag.ItemIsUserCheckable
                        )
                        story_parent.setCheckState(0, Qt.CheckState.Unchecked)
                        story_parent.setExpanded(
                            self._story_group_expansion.get(
                                (
                                    content.story_index_sha256,
                                    f"story:{selection.kind}:{selection.parent_story_id}",
                                ),
                                False,
                            )
                        )
                        story_parent.setToolTip(
                            0,
                            "Check to select all episodes, including those hidden by filters.",
                        )
                        story_parents[parent_key] = story_parent
                    parent = story_parent
                item = QTreeWidgetItem()
                item.setText(0, _story_title(selection, grouped=True))
                item.setData(0, Qt.ItemDataRole.UserRole, selection.selection_id)
                item.setData(
                    0,
                    Qt.ItemDataRole.UserRole + 1,
                    " ".join(
                        (
                            selection.title,
                            *selection.character_names,
                            *selection.playback_speakers,
                            *selection.episode_titles,
                        )
                    ).casefold(),
                )
                item.setData(0, Qt.ItemDataRole.UserRole + 3, selection.kind)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(
                    0,
                    Qt.CheckState.Checked
                    if selection.selection_id in selected_ids
                    else Qt.CheckState.Unchecked,
                )
                self.stories.add_story(parent, item)
        self._set_selection_status("")
        self._set_phase_detail("")
        self.stories.blockSignals(False)
        self._refresh_story_statuses()
        self.stories.update_minimum_height()
        self._story_audio_changed()
        self._selection_changed()

    def _open_story_match(self) -> None:
        for row in range(self.stories.count()):
            item = self.stories.item(row)
            if not item.isHidden():
                self.stories.setCurrentItem(item)
                self.stories.scrollToItem(item)
                self.stories.setFocus()
                return

    def _story_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if column != 0:
            return
        if not isinstance(item.data(0, Qt.ItemDataRole.UserRole), str):
            state = (
                Qt.CheckState.Unchecked
                if item.checkState(0) == Qt.CheckState.Unchecked
                else Qt.CheckState.Checked
            )
            with QSignalBlocker(self.stories):
                for child in self.stories.story_descendants(item):
                    # Only an explicit whole-story check includes filtered episodes.
                    if item.parent() is not None or not child.isHidden():
                        child.setCheckState(0, state)
        self._selection_changed()

    def _story_group_expansion_changed(self, item: QTreeWidgetItem) -> None:
        self._update_story_expansion_toggle()
        content = self.current_content()
        if content is None:
            return
        kind = item.data(0, Qt.ItemDataRole.UserRole + 3)
        parent_id = item.data(0, Qt.ItemDataRole.UserRole + 6)
        if item.parent() is not None and not isinstance(parent_id, str):
            return
        expansion_key = (
            f"story:{kind}:{parent_id}" if isinstance(parent_id, str) else kind
        )
        if (
            self.story_search.text().strip()
            or self.story_filter.currentData() is not None
        ):
            self._filtered_story_group_expansion[expansion_key] = item.isExpanded()
        else:
            self._story_group_expansion[(content.story_index_sha256, expansion_key)] = (
                item.isExpanded()
            )
        current = self.stories.current_story_item()
        if (
            not item.isExpanded()
            and current is not None
            and current in self.stories.story_descendants(item)
        ):
            self.stories.setCurrentItem(item)

    def _story_expansion_groups(self) -> list[QTreeWidgetItem]:
        groups = []
        for category in self._story_groups.values():
            if category.isHidden():
                continue
            groups.append(category)
            for row in range(category.childCount()):
                child = category.child(row)
                assert child is not None
                if child.childCount() and not child.isHidden():
                    groups.append(child)
        return groups

    def _update_story_expansion_toggle(self) -> None:
        groups = self._story_expansion_groups()
        expanded = bool(groups) and all(group.isExpanded() for group in groups)
        self.expand_stories_button.setEnabled(bool(groups) and self.stories.isEnabled())
        self.expand_stories_button.setText("Collapse all" if expanded else "Expand all")
        set_action_icon(self.expand_stories_button, "shrink" if expanded else "expand")
        self.expand_stories_button.setToolTip(
            "Show only story types" if expanded else "Show every story and stage"
        )

    def _toggle_story_expansion(self) -> None:
        groups = self._story_expansion_groups()
        expanded = bool(groups) and all(group.isExpanded() for group in groups)
        for group in groups:
            group.setExpanded(not expanded)
        self._update_story_expansion_toggle()

    def _set_all_checked(self, checked: bool, *, include_hidden: bool = False) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        with QSignalBlocker(self.stories):
            for row in range(self.stories.count()):
                item = self.stories.item(row)
                if include_hidden or not item.isHidden():
                    item.setCheckState(0, state)
        self._selection_changed()

    def _show_selected_stories(self) -> None:
        with QSignalBlocker(self.story_search), QSignalBlocker(self.story_filter):
            self.story_search.clear()
            self.story_filter.setCurrentIndex(self.story_filter.findData("selected"))
        self._filter_stories()
        self.stories.setFocus()

    def _clear_story_filters(self) -> None:
        with QSignalBlocker(self.story_search), QSignalBlocker(self.story_filter):
            self.story_search.clear()
            self.story_filter.setCurrentIndex(0)
        self._filter_stories()
        self.story_search.setFocus()

    def _filter_stories(self, _value: object | None = None) -> None:
        query = self.story_search.text().strip().casefold()
        status = self.story_filter.currentData()
        filtered = bool(query) or status is not None
        content = self.current_content()
        filter_key = (content.story_index_sha256 if content else None, query, status)
        if filter_key != self._story_filter_key:
            self._filtered_story_group_expansion.clear()
            self._story_filter_key = filter_key
        shown = selected = hidden_selected = selected_episodes = 0
        episode_count = 0

        def update_group(
            item: QTreeWidgetItem,
            leaves: list[QTreeWidgetItem],
            expansion_key: str,
            unit: str,
        ) -> int:
            visible = [leaf for leaf in leaves if not leaf.isHidden()]
            matches = len(visible)
            scope = visible if item.parent() is None else leaves
            checked_count = sum(
                leaf.checkState(0) == Qt.CheckState.Checked for leaf in scope
            )
            ready = sum(
                leaf.data(0, Qt.ItemDataRole.UserRole + 2) == "ready" for leaf in scope
            )
            item.setHidden(matches == 0)
            expanded = (
                self._story_group_expansion.get(
                    (content.story_index_sha256, expansion_key), item.parent() is None
                )
                if content is not None
                else True
            )
            item.setExpanded(
                self._filtered_story_group_expansion.get(expansion_key, True)
                if filtered and matches
                else expanded
            )
            item.setCheckState(
                0,
                Qt.CheckState.Checked
                if scope and checked_count == len(scope)
                else Qt.CheckState.PartiallyChecked
                if checked_count
                else Qt.CheckState.Unchecked,
            )
            item.setText(1, f"{ready}/{len(scope)} ready")
            item.setToolTip(
                1,
                f"{ready} of {len(scope)} {unit} ready; {checked_count} selected"
                + (f"; {matches} match filters" if filtered else ""),
            )
            return checked_count

        with QSignalBlocker(self.stories):
            for row in range(self.stories.count()):
                item = self.stories.item(row)
                checked = item.checkState(0) == Qt.CheckState.Checked
                visible = query in item.data(0, Qt.ItemDataRole.UserRole + 1) and (
                    status is None
                    or (status == "selected" and checked)
                    or status == item.data(0, Qt.ItemDataRole.UserRole + 2)
                )
                item.setHidden(not visible)
                shown += visible
                selected += checked
                parent = item.parent()
                if checked and parent is not None and parent.parent() is not None:
                    selected_episodes += 1
                hidden_selected += checked and not visible
            for kind, group in self._story_groups.items():
                for row in range(group.childCount()):
                    child = group.child(row)
                    assert child is not None
                    parent_id = child.data(0, Qt.ItemDataRole.UserRole + 6)
                    if isinstance(parent_id, str):
                        checked_episodes = update_group(
                            child,
                            self.stories.story_descendants(child),
                            f"story:{kind}:{parent_id}",
                            "episodes",
                        )
                        if checked_episodes and checked_episodes == selected:
                            episode_count = child.childCount()
                update_group(
                    group,
                    self.stories.story_descendants(group),
                    kind,
                    "selections",
                )
                group.setText(0, _story_type_label(kind))
            current = self.stories.current_story_item()
            ancestor = current
            while ancestor is not None and not ancestor.isHidden():
                ancestor = ancestor.parent()
            if current is not None and ancestor is not None:
                self.stories.setCurrentIndex(QModelIndex())
        self._story_audio_changed()
        no_matches = not shown and bool(self.stories.count())
        loading = self.audio_index_runner.active
        self.no_matching_stories.setText(
            "Loading saved audio..." if loading else "No matching stories"
        )
        self.no_matching_stories.setVisible(no_matches)
        self.clear_story_filters.setVisible(no_matches and not loading)
        if not selected:
            summary = "Check a story to select all its episodes, or check individual episodes."
        elif episode_count > 1:
            summary = f"{selected} of {episode_count} episodes selected"
        elif selected_episodes:
            summary = f"{selected} {'episodes' if selected_episodes == selected else 'items'} selected"
        else:
            summary = f"{selected} selected"
        self.story_filter_status.setText(
            (f"{shown}/{self.stories.count()} shown · " if filtered else "") + summary
        )
        if selected_episodes and selected_episodes == selected:
            hidden_unit = "episode is" if hidden_selected == 1 else "episodes are"
        elif selected_episodes:
            hidden_unit = "item is" if hidden_selected == 1 else "items are"
        else:
            hidden_unit = "story is" if hidden_selected == 1 else "stories are"
        self.hidden_story_notice.setText(
            f"{hidden_selected} selected {hidden_unit} hidden by filters. Show selected"
        )
        self.hidden_story_notice.setVisible(bool(hidden_selected))
        shown_selected = selected - hidden_selected
        self.story_selection_header.checkbox.setCheckState(
            Qt.CheckState.Checked
            if shown and shown_selected == shown
            else Qt.CheckState.PartiallyChecked
            if shown_selected
            else Qt.CheckState.Unchecked
        )
        self.story_selection_header.checkbox.setEnabled(
            bool(shown) and self.stories.isEnabled()
        )
        self.clear_story_selection_button.setEnabled(
            bool(selected) and self.stories.isEnabled()
        )
        self.clear_story_selection_button.setVisible(bool(selected))
        self._update_story_expansion_toggle()

    def _selection_loading(self) -> bool:
        return self.discovery_runner.active or self.audio_index_runner.active

    def _selection_changed(self, _item: object | None = None) -> None:
        self.continue_button.setVisible(self._pack_result is None)
        self._filter_stories()
        if self._preparation_catalog_error is not None:
            message = f"Unable to restore generation progress: {self._preparation_catalog_error}"
            self._set_selection_status(message)
            self._set_phase_detail("")
            self.selection_line_count.clear()
            self.continue_button.setEnabled(False)
            self.edit_story_voices.setEnabled(False)
            self.edit_story_voices.hide()
            return
        content = self.current_content()
        selected = self.selected_story_ids()
        if content is not None:
            self._remember_story_selection(content, selected)
        if self._selection_loading():
            self.continue_button.setText(
                "Finding local stories..."
                if self.discovery_runner.active
                else "Loading saved audio..."
            )
            self.continue_button.setEnabled(False)
            self.edit_story_voices.hide()
            if content is not None:
                self._show_selection_context(content, selected)
            return
        can_read = self._can_start_reading()
        saved_manifest = self._saved_manifest_for_selection()
        has_story_progress = any(
            selection_id in self._stories_with_jobs
            or bool(checked and checked[0] and checked[0].generated)
            for selection_id in selected
            for checked in (self._audio_index.entries.get(selection_id),)
        )
        self.edit_story_voices.setVisible(
            content is not None
            and (can_read or saved_manifest is not None or has_story_progress)
            and not self.selection_panel.isHidden()
            and self._pack_result is None
            and not self.workflow.awaiting_confirmation
        )
        self.edit_story_voices.setEnabled(
            bool(selected)
            and not self._voice_editor_open
            and not self.has_pending_work()
            and self._generation_engine_available()
        )
        if self._pack_result is None and not self.workflow.awaiting_confirmation:
            self.continue_button.setText(
                self._selection_action_label(
                    selected, can_read, saved_manifest, has_story_progress
                )
            )
            set_action_icon(
                self.continue_button,
                "play" if can_read else "list" if saved_manifest else "wand-sparkles",
            )
        if content is not None:
            self._show_selection_context(content, selected)
        else:
            self.selection_line_count.clear()
        blocked = self._show_selection_blocker(
            content, selected, can_read, saved_manifest
        )
        self.continue_button.setEnabled(not blocked and not self._voice_editor_open)

    def _remember_story_selection(
        self, content: GameContent, selected: tuple[str, ...]
    ) -> None:
        if set(selected) != self._story_selection_drafts.get(
            content.story_index_sha256
        ):
            self._unsaved_story_selections[content.story_index_sha256] = (
                content,
                selected,
            )
        self._story_selection_drafts[content.story_index_sha256] = set(selected)

    def _selection_action_label(
        self,
        selected: tuple[str, ...],
        can_read: bool,
        saved_manifest: Path | None,
        has_story_progress: bool,
    ) -> str:
        if can_read:
            return "Start reading"
        if saved_manifest is not None:
            return "View results"
        if has_story_progress:
            return "Resume generation"
        if not selected:
            return "Choose a story"
        return "Choose voices"

    def _show_selection_blocker(
        self,
        content: GameContent | None,
        selected: tuple[str, ...],
        can_read: bool,
        saved_manifest: Path | None,
    ) -> bool:
        model_required = bool(
            selected
            and not can_read
            and saved_manifest is None
            and not self._generation_engine_available()
        )
        detail = self._selection_error
        error = bool(detail)
        if not detail and model_required:
            detail = (
                "Accept the XTTS model terms in Settings before generating story audio."
                if self.settings.offline_speech_backend == "coqui-xtts"
                and not self.settings.xtts_terms_accepted
                else "A speech model is required to generate story audio."
            )
        if not detail:
            for selection_id in selected:
                checked = self._audio_index.entries.get(selection_id)
                if checked is not None and checked[2] is not None:
                    detail = f"{checked[2]}. Generate audio for this story again."
                    error = True
                    break
        self._show_selection_notice(detail, error=error)
        self.continue_button.setVisible(
            content is not None and self._pack_result is None
        )
        return content is None or not selected or model_required

    def _show_selection_context(
        self, content: GameContent, selected: tuple[str, ...]
    ) -> None:
        selected_ids = set(selected)
        selections = [
            item for item in content.selections if item.selection_id in selected_ids
        ]
        line_count = sum(item.line_count for item in selections)
        self.selection_line_count.setText(
            f"{line_count} {'line' if line_count == 1 else 'lines'}" if selected else ""
        )
        self.selection_line_count.setVisible(bool(selected))
        titles = [_story_title(item) for item in selections]
        set_labeled_text(
            self.story_context,
            (
                ("Source", content.display_name),
                (
                    "Stories",
                    (
                        ", ".join(titles[:3])
                        + (f" and {len(titles) - 3} more" if len(titles) > 3 else "")
                        if titles
                        else "No stories selected."
                    ),
                ),
            ),
        )
        self.story_context.setToolTip("\n".join(titles))

    def _edit_story_voices_requested(self) -> None:
        self._story_action("edit-voices")
        if self._voice_editor_open or self._preparation_catalog_error is not None:
            return
        if self.has_pending_work() or self._selection_loading():
            return
        if not self._save_story_selection_drafts():
            return
        self._save_selection()

    def _continue_requested(self) -> None:
        self._story_action("continue")
        if self._voice_editor_open or self._preparation_catalog_error is not None:
            return
        if self.has_pending_work() or self._selection_loading():
            return
        if not self._save_story_selection_drafts():
            return
        if self._pack_result is None and self._can_start_reading():
            self.readingRequested.emit(False)
            return
        manifest = self._saved_manifest_for_selection()
        if (
            manifest is not None
            and self._pack_result is None
            and not self.workflow.awaiting_confirmation
        ):
            self._job = None
            self.workflow.stage = PreparationStage.LOADING_RESULTS
            self._set_import_controls(False)
            self._show_waiting_phase(
                "Opening generation results",
                "",
                "",
            )
            self._set_cancel_action("Cancel loading")
            self.cancel_button.setEnabled(True)
            self._saved_pack_cancel = Event()
            self.saved_pack_runner.start(
                self._load_saved_selection,
                self.current_content(),
                self.selected_story_ids(),
                manifest,
                self._saved_pack_cancel,
                {
                    path.parent.name: path
                    for paths in self._audio_index.manifests.values()
                    for path in paths
                },
            )
            return
        self._save_selection(reuse_confirmation=True)

    def _save_story_selection_drafts(self) -> bool:
        for checksum, (content, selected) in tuple(
            self._unsaved_story_selections.items()
        ):
            try:
                self.job_store.save_selection(content, selected)
            except (OSError, ValueError, PregenerationSetupError) as error:
                self._set_selection_status(
                    f"Unable to save story selection: {error}. Check write access and retry."
                )
                return False
            del self._unsaved_story_selections[checksum]
        return True

    def _save_selection(self, *, reuse_confirmation: bool = False) -> None:
        if self._pack_result is not None:
            return
        if self.workflow.awaiting_confirmation:
            self._confirm_voice_plan()
            return
        if not self._generation_engine_available():
            self._selection_changed()
            return
        content = self.current_content()
        if content is None:
            return
        started = monotonic()
        self._record_story_stage("preparation-preflight", outcome="started")
        try:
            self._job = self.job_store.create_or_resume(
                content,
                self.selected_story_ids(),
            )
        except (OSError, PregenerationSetupError) as error:
            self._record_story_stage(
                "preparation-preflight",
                outcome="failed",
                elapsed_ms=(monotonic() - started) * 1000,
            )
            self._set_resume_error("Unable to save preparation", error)
            return
        self.preparationRequested.emit()
        self._generation_configuration = None
        self._stories_with_jobs.update(self._job.selected_story_ids)
        self.workflow.begin_matching(reuse_confirmation=reuse_confirmation)
        self.step.setText("Choose voices")
        self.voice_cancel_event.clear()
        self._set_import_controls(False)
        self.selection_panel.setVisible(False)
        self._set_cancel_action("Cancel voice matching")
        self.cancel_button.setEnabled(True)
        self._show_waiting_phase(
            "Checking generation progress",
            "Checking saved story analysis and voice choices...",
            "You can cancel voice matching and keep the story selection.",
        )
        self._record_story_stage(
            "preparation-preflight",
            outcome="complete",
            elapsed_ms=(monotonic() - started) * 1000,
        )
        self._queue_voice_plan(
            self._job,
            semantic_enabled=content.provider_id == self.importer.provider_id
            and content.game == self.importer.display_name,
        )

    def _queue_voice_plan(
        self,
        job: PregenerationJob | None,
        ignore_decisions: bool = False,
        semantic_enabled: bool = False,
        *,
        review_changes_only: bool = False,
    ) -> None:
        queued_at = monotonic()
        self._record_story_stage("preparation-queued", outcome="queued")
        story_ids: frozenset[str] = frozenset()
        if job is not None and (
            self.workflow.reuse_confirmation or review_changes_only
        ):
            content = self.current_content()
            if (
                content
                and content.catalog_story_index_sha256 == job.catalog_story_index_sha256
            ):
                parents = {
                    item.selection_id: item.parent_story_id or item.selection_id
                    for item in content.selections
                }
                selected = {parents.get(key) for key in job.selected_story_ids}
                if len(selected) == 1 and None not in selected:
                    story_ids = frozenset(
                        key for key, parent in parents.items() if parent in selected
                    )
        self.voice_runner.start(
            self._create_voice_plan,
            job,
            ignore_decisions,
            semantic_enabled,
            queued_at=queued_at,
            story_ids=story_ids,
        )

    def _create_voice_plan(
        self,
        job: PregenerationJob,
        ignore_decisions: bool = False,
        semantic_enabled: bool = False,
        *,
        queued_at: float | None = None,
        story_ids: frozenset[str] = frozenset(),
    ) -> VoicePlan | _SemanticVoicePlan:
        self._record_story_stage(
            "preparation-worker",
            outcome="started",
            elapsed_ms=(monotonic() - queued_at) * 1000 if queued_at is not None else 0,
        )
        started, cpu_started = monotonic(), process_time()
        settings = resolve_pregeneration_settings(self.settings)
        # A replan starts with the final selected (possibly ASR-enriched) job.
        # VoicePlanStore still loads its verified story and checks the source.
        if semantic_enabled or self._prepared_voice_job != job.job_id:
            job = self._prepare_selected_voice_job(job, semantic_enabled)
        self.decoderProgress.emit("Matching character voices...")
        self.voice_plan_store.validate_saved_voice_access(job, settings)
        manifest = self._prepared_voice_manifest
        covering = None
        # A completed lookup with no game voices is also a result for this job.
        if self._prepared_voice_job != job.job_id or (
            manifest is not None
            and not player_voice_catalog_is_current(
                manifest,
                speech_backend=settings.speech_backend,
                prepared_by=self.voice_plan_store,
            )
        ):
            try:
                if semantic_enabled and len(story_ids) > len(job.selected_story_ids):
                    covering = self.importer.find_covering_voice_candidates(
                        job,
                        confirmed_covering_jobs(self.job_store, job, story_ids),
                        self.voice_cancel_event,
                        speech_backend=settings.speech_backend,
                    )
                if isinstance(covering, CoveringVoiceCatalog):
                    manifest = covering.manifest
                else:
                    covering = None
                    manifest = self.importer.prepare_voice_candidates(
                        job,
                        self.voice_cancel_event,
                        speech_backend=settings.speech_backend,
                        progress=self.decoderProgress.emit,
                        scan_progress=self.sourceAudioProgress.emit,
                    )
            except GameContentImportCancelled as error:
                raise PregenerationVoiceCancelled(
                    "Voice candidate preparation was cancelled"
                ) from error
            if covering is None:
                self._prepared_voice_job = job.job_id
                self._prepared_voice_manifest = manifest
        record_background_operation(
            "pregeneration-voice-plan-candidate-preparation",
            (monotonic() - started) * 1000,
            "complete",
            cpu_ms=(process_time() - cpu_started) * 1000,
        )
        started, cpu_started = monotonic(), process_time()
        self.decoderProgress.emit("Matching character voices...")
        plan = self.voice_plan_store.create(
            job,
            settings,
            manifest_path=(
                manifest
                or self.settings.voice_manifest
                or find_default_voice_manifest()
            ),
            managed_catalog=covering is not None
            or (
                manifest is not None
                and self.importer.owns_prepared_voice_catalog(Path(manifest)) is True
            ),
            covering_catalog=covering,
            cancellation=self.voice_cancel_event,
            ignore_decisions=ignore_decisions,
            reference_qualifier=self._qualify_story_references,
            progress=self.decoderProgress.emit,
        )
        record_background_operation(
            "pregeneration-voice-plan-store",
            (monotonic() - started) * 1000,
            "complete",
            cpu_ms=(process_time() - cpu_started) * 1000,
        )
        unconfirmed = (
            self.input_store.unconfirmed_voice_groups(job, plan, story_ids=story_ids)
            if story_ids
            else None
        )
        return _SemanticVoicePlan(plan, job, unconfirmed)

    def _prepare_selected_voice_job(
        self, job: PregenerationJob, semantic_enabled: bool
    ) -> PregenerationJob:
        self._record_story_stage("selected-job-preparation", outcome="started")
        started = monotonic()
        if self.voice_cancel_event.is_set():
            raise PregenerationVoiceCancelled("Voice matching was cancelled")
        content = self.job_store.selected_content(job)
        if self.voice_cancel_event.is_set():
            raise PregenerationVoiceCancelled("Voice matching was cancelled")
        if (
            content.story_index_sha256 != job.story_index_sha256
            or str(content.story_index) != job.story_index
        ):
            job = self.job_store.create_or_resume(content, job.selected_story_ids)
        self._record_story_stage(
            "selected-job-preparation",
            outcome="complete",
            elapsed_ms=(monotonic() - started) * 1000,
        )
        if not semantic_enabled and not source_audio_semantics_need_migration(
            content.story_index
        ):
            return job
        try:
            successor = self.importer.prepare_source_audio_semantics(
                job,
                self.voice_cancel_event,
                progress=self.decoderProgress.emit,
                provision_model=True,
                scan_progress=self.sourceAudioProgress.emit,
            )
        except GameContentImportCancelled as error:
            raise PregenerationVoiceCancelled(
                "Source-audio semantic preparation was cancelled"
            ) from error
        if successor is not None:
            return self.job_store.create_or_resume(successor, job.selected_story_ids)
        return job

    def _qualify_story_references(self, plan: VoicePlan) -> dict[str, str]:
        from vntts.pregeneration_audition import VoiceAuditionPreviewService
        from vntts.story_reference_qualification import (
            ReferencePreviewer,
            qualify_story_references,
        )

        previewer = self.audition_service
        new_session = getattr(previewer, "new_session", None)
        planning_previewer = None
        if getattr(previewer, "supports_prefetch", False) is True and callable(
            new_session
        ):
            planning_previewer = cast(ReferencePreviewer, new_session())
        elif isinstance(previewer, VoiceAuditionPreviewService):
            planning_previewer = VoiceAuditionPreviewService(
                previewer.root, backend_factory=previewer.backend_factory
            )
        try:
            return qualify_story_references(
                plan,
                preview_service=planning_previewer
                or cast(ReferencePreviewer, previewer),
                content_advisor=self.content_advisor,
                cancellation=self.voice_cancel_event,
                progress=self.decoderProgress.emit,
            )
        finally:
            if planning_previewer is not None:
                planning_previewer.close()

    def _decoder_progress(self, message: str) -> None:
        if self.workflow.matching_voices and not self.workflow.stop_destination:
            self.progress_phase.setText(message)
            self._set_phase_detail("")
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat("")
            self._clear_progress_counts()
            self._voice_progress_updated_at = monotonic()
            self._refresh_voice_progress_timing()
            self._emit_task_progress()

    def _source_audio_progress(self, value: object) -> None:
        if (
            not isinstance(value, SourceAudioProgress)
            or not self.workflow.matching_voices
            or self.workflow.stop_destination
        ):
            return
        phases = {
            "duration": ("Measuring selected game speech", "source-audio lines"),
            "semantics": ("Classifying selected game speech", "source-audio lines"),
            "references": ("Preparing character voices", "voice references"),
            "portraits": ("Finding character portraits", "game archives"),
        }
        phase, unit = phases[value.stage]
        self.progress_phase.setText(phase)
        self.progress_bar.setAccessibleName("Story scan progress")
        self.progress_counts.setAccessibleName("Story scan progress counts")
        self.progress_bar.setRange(0, max(1, value.total))
        self.progress_bar.setValue(value.processed)
        counts = f"{value.processed} of {value.total} {unit} checked"
        self.progress_bar.setFormat(counts)
        self.progress_counts.setText(counts)
        self.progress_counts.show()
        self._set_phase_detail(
            "Saving scanned story data..."
            if value.state == "publishing"
            else phase + "..."
        )
        self._voice_progress_updated_at = monotonic()
        self._refresh_voice_progress_timing()
        self._emit_task_progress()

    def _voice_plan_finished(self, plan: object, error: Exception | None) -> None:
        self.workflow.finish()
        self._voice_progress_started_at = None
        self.progress_timer.stop()
        self._set_progress_timing("")
        if self._recover_stale_voice_job(error):
            return
        self._unconfirmed_groups = None
        if isinstance(plan, _SemanticVoicePlan):
            self._unconfirmed_groups = plan.unconfirmed
            self._job = plan.job
            self._story_selection_drafts[plan.job.catalog_story_index_sha256] = set(
                plan.job.selected_story_ids
            )
            plan = plan.plan
        error = self._voice_plan_completion_error(plan, error)
        if self._show_voice_plan_error(error):
            return
        assert _is_voice_plan_result(plan)
        previous = self._voice_plan_before_edit
        self._voice_plan_before_edit = None
        self._voice_change_rows = ()
        if previous is not None:
            old_sources = {
                group.routing_role or group.character: group
                for group in previous.groups
            }
            self._voice_change_rows = tuple(
                (
                    f"{group.routing_role or group.character} voice",
                    f"{voice_source_label(old.source_character or old.source_speaker or 'Narrator')} -> "
                    f"{voice_source_label(group.source_character or group.source_speaker or 'Narrator')}",
                )
                for group in plan.groups
                if (old := old_sources.get(group.routing_role or group.character))
                is not None
                and old.source_id != group.source_id
            )
        self._voice_plan = plan
        if (
            plan.synthesis_backend not in {"pocket-tts", "zonos3-mini"}
            and self._needs_narrator()
            and self.voice_library.binding("Narrator") is None
        ):
            self._preparation_changes = None
            self._show_voice_confirmation(plan)
            self._set_confirmation_status(
                "Choose a narrator in Voices before generation."
                if self.game_narrator_chooser is not None
                else "Choose a narrator before generation."
            )
            return
        self._start_generation_input(plan)

    def _recover_stale_voice_job(self, error: Exception | None) -> bool:
        if (
            error is None
            or self._job is None
            or not _story_index_was_replaced(error)
            or not self.workflow.request_refresh()
        ):
            return False
        self._set_import_controls(False)
        self._show_waiting_phase(
            "Updating changed game stories",
            "The installed game content changed while choosing voices. "
            "Refreshing the same story selection...",
            "Cancel stops voice matching. Saved voice choices remain available.",
        )
        self.discovery_runner.start(self._refresh_stale_voice_job, self._job)
        return True

    def _voice_plan_completion_error(
        self, plan: object, error: Exception | None
    ) -> Exception | None:
        if error is None and not _is_voice_plan_result(plan):
            error = TypeError("Voice matching returned an invalid voice plan")
        if error is not None or self.workflow.stop_destination:
            restore_error = self._restore_provisional_bindings()
            if restore_error is not None:
                if self.workflow.consume_stop():
                    self.closeCancelled.emit()
                error = PregenerationVoiceError(
                    "Voice matching stopped, but the previous voice choices could "
                    f"not be restored: {restore_error}"
                )
        else:
            self._provisional_binding_rollback = None
        self.workflow.rematch = False
        return error

    def _show_voice_plan_error(self, error: Exception | None) -> bool:
        if self.workflow.stop_destination:
            self._finish_cancellation()
            return True
        if error is None:
            return False
        self._voice_plan_before_edit = None
        self.summary_voice_preview.cancel_preparation()
        self.workflow.awaiting_confirmation = False
        self._update_pocket_setup_visibility()
        self._set_cancel_action()
        self.cancel_button.setEnabled(True)
        self._set_progress_visible(False)
        self.content_scroll.hide()
        self.voice_confirmation.hide()
        self.selection_panel.setVisible(True)
        self.step.setText("Story library")
        self._set_import_controls(True)
        self._preparation_paused("Voice matching paused", error)
        self.progress_cancel_consequence.setText(
            "Change the selection or choose Continue to retry."
        )
        if isinstance(error, PregenerationVoiceCancelled):
            self._set_phase_detail("Voice matching cancelled.")
            return True
        self._set_resume_error("Unable to match character voices", error)
        if isinstance(error, DecoderSetupRequired) and confirm_decoder_setup(
            self, error
        ):
            self.importer.allow_decoder_homebrew = True
            self._save_selection()
        return True

    def _restore_provisional_bindings(self) -> Exception | None:
        rollback = self._provisional_binding_rollback
        self._provisional_binding_rollback = None
        if rollback is None:
            return None
        try:
            if not self.voice_library.rollback_bindings(rollback):
                return VoiceLibraryError(
                    "Voice bindings changed concurrently; rollback was skipped"
                )
            self._update_pocket_setup_visibility()
        except Exception as error:
            return error
        return None

    def _rematch_character_voices(self) -> None:
        if self._job is None or self.has_pending_work() or self._voice_editor_open:
            return
        confirmation = QMessageBox.question(
            self,
            "Rematch character voices?",
            "Reset saved character voice choices for the selected stories and match them again. "
            "The narrator and saved recordings are kept. Reading skips recordings made "
            "with a different voice. Changes to shared characters also apply in other stories.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirmation == QMessageBox.StandardButton.Yes:
            self._story_action("rematch-character-voices")
            self._replan_voice_choices(ignore_decisions=True)

    def _replan_voice_choices(self, *, ignore_decisions: bool = False) -> None:
        self.summary_voice_preview.pause_preparation()
        self.clear_reading_position()
        self._voice_plan_before_edit = self._voice_plan
        self._voice_plan = None
        self._generation_configuration = None
        self._generation_input = None
        self._preparation_changes = None
        self.failures_panel.set_input(None)
        self.workflow.begin_matching(rematch=ignore_decisions)
        self.voice_cancel_event.clear()
        self.continue_button.setEnabled(False)
        self.pocket_setup.setEnabled(False)
        self._set_cancel_action("Cancel voice matching")
        self.cancel_button.setEnabled(True)
        self._show_waiting_phase(
            "Rematching character voices"
            if ignore_decisions
            else "Applying voice choices",
            "Matching voices for these stories…"
            if ignore_decisions
            else "Applying your saved voice choices...",
            "You can cancel voice matching and keep your saved choices.",
        )
        # Keep the partial review while editing one of its voices. Editing
        # still needs a click to confirm, even if the new choice was used before.
        self._queue_voice_plan(
            self._job,
            ignore_decisions,
            review_changes_only=bool(self._unconfirmed_groups) and not ignore_decisions,
        )

    def _start_generation_input(self, plan: VoicePlan) -> None:
        job = self._job
        show_confirmation = self.workflow.begin_inputs(
            lambda: (
                not self._unconfirmed_groups
                if self._unconfirmed_groups is not None
                else job is not None and self.input_store.has_saved_confirmation(job)
            )
        )
        self.clear_reading_position()
        self._generation_input = None
        self._preparation_changes = None
        self.failures_panel.set_input(None)
        self.sequence_runner.cancel()
        self._prepared_sequence_result = None
        if self.stories.isEnabled():
            self._set_import_controls(False)
        self._set_cancel_action("Cancel preparation")
        if show_confirmation:
            self.progress_phase.setText("Checking saved audio")
            self._set_phase_detail("Checking recordings with the selected voices.")
        else:
            self._show_waiting_phase(
                "Checking saved audio",
                "Checking recordings with the selected voices. Saved audio is kept.",
                "If you cancel, your story selection and saved voice choices are kept.",
            )
        self.input_runner.start(
            self._prepare_input_with_changes,
            self._job,
            plan,
        )
        if (
            show_confirmation
            and self.workflow.stage is PreparationStage.PREPARING_INPUTS
        ):
            self._show_voice_confirmation(plan)

    def _prepare_input_with_changes(
        self, job: PregenerationJob, plan: VoicePlan
    ) -> tuple[PregenerationInput, OfflinePreparationChanges]:
        started, cpu_started = monotonic(), process_time()
        prepared = self.input_store.materialize(
            job, plan, cancellation=self.voice_cancel_event, defer_recordings=True
        )
        record_background_operation(
            "pregeneration-acceptance-materialize",
            (monotonic() - started) * 1000,
            "complete",
            cpu_ms=(process_time() - cpu_started) * 1000,
        )
        started, cpu_started = monotonic(), process_time()
        changes = self.publisher.inspect_changes(
            job, prepared, self.voice_cancel_event, prepared_by=self.input_store
        )
        record_background_operation(
            "pregeneration-acceptance-inspect-changes",
            (monotonic() - started) * 1000,
            "complete",
            cpu_ms=(process_time() - cpu_started) * 1000,
        )
        return prepared, changes

    def _generation_input_finished(
        self, prepared: object, error: Exception | None
    ) -> None:
        self.workflow.finish()
        if error is None and not _is_generation_input_result(prepared):
            error = TypeError("Offline preparation returned an invalid input")
        if self._finish_preparation_ui(enable_import=error is not None):
            return
        if self._recover_stale_voice_job(error):
            return
        if error is not None:
            self.workflow.awaiting_confirmation = False
            self.voice_confirmation.hide()
            self.selection_panel.setVisible(True)
            self._preparation_paused("Preparation paused", error)
            self.progress_cancel_consequence.setText(
                "Choose Continue to retry from the saved selection."
            )
            if isinstance(error, PregenerationQueueCancelled):
                self._set_phase_detail("Offline preparation cancelled.")
                return
            self._set_resume_error("Unable to prepare generation", error)
            return
        assert _is_generation_input_result(prepared)
        generation_input, self._preparation_changes = prepared
        self._generation_input = generation_input
        self._start_prepared_sequence(generation_input)
        assert self._job is not None
        assert self._voice_plan is not None
        if self.workflow.can_generate(
            lambda: (
                not self._unconfirmed_groups
                if self._unconfirmed_groups is not None
                else self.input_store.was_confirmed(generation_input)
            )
        ):
            self._start_generation()
            return
        if self.workflow.awaiting_confirmation:
            self._refresh_voice_confirmation()
        else:
            self._show_voice_confirmation(self._voice_plan)

    def _start_generation(self) -> None:
        assert self._generation_input is not None
        if (
            self.model_setup
            and self._voice_plan is not None
            and not self.model_setup.is_ready_for_use(
                self._voice_plan.synthesis_backend,
                model_name=self._voice_plan.synthesis_model,
            )
        ):
            self._show_voice_confirmation(self._voice_plan)
            self.model_setup.open_catalog()
            return
        try:
            self.input_store.confirm(self._generation_input)
            assert self._job is not None
            self.job_store.catalog.invalidate_job_progress(self._job.job_id)
        except (OSError, ValueError, PregenerationQueueError) as error:
            logging.getLogger(__name__).exception("Unable to save voice confirmation")
            assert self._voice_plan is not None
            self._show_voice_confirmation(self._voice_plan)
            self._set_confirmation_status(
                f"Unable to save voice confirmation: {error}", error=True
            )
            return
        self.step.setText("Generate audio")
        self.summary_voice_preview.close()
        self._stop_narrator_reference()
        self.workflow.stage = PreparationStage.GENERATING
        self._set_import_controls(False)
        self._set_cancel_action("Cancel generation")
        self.cancel_button.setEnabled(True)
        preparing_output = self._preparing_output
        preparing_output.set()
        self._start_generation_progress()
        job, content = self._job, self.current_content()
        assert content is not None and self._voice_plan is not None
        source, plan, cancel = (
            self._generation_input,
            self._voice_plan,
            self.voice_cancel_event,
        )
        recovery, store, inputs = self.recovery, self.job_store, self.input_store

        def generate() -> OfflineRecoveryResult:
            try:
                try:
                    inputs.prepare_output(source, cancellation=cancel)
                except PregenerationQueueCancelled as error:
                    raise OfflineGenerationCancelled(str(error)) from error
                preparing_output.clear()
                result = recovery.generate_and_recover(source, plan, cancel)
            except Exception:
                record_interruption(store, content, job)
                raise
            if isinstance(result, OfflineRecoveryResult) and result.remaining_failed:
                record_interruption(store, content, job)
            return result

        self.generation_runner.start(generate)

    def _start_prepared_sequence(self, generation_input: PregenerationInput) -> None:
        """Best-effort plan preparation never delays audio generation."""
        if self._job is None or self._job.provider_id != self.importer.provider_id:
            return
        self.sequence_runner.start(
            _prepare_runtime_sequence,
            generation_input,
            self.voice_cancel_event,
            self.input_store.sequence_preparation(generation_input),
        )

    def _prepared_sequence_finished(
        self, result: object, error: Exception | None
    ) -> None:
        if self.workflow.ready_to_finish_stop:
            self._finish_preparation_ui()
            return
        generation_input = self._generation_input
        if generation_input is None:
            return
        if error is None and not isinstance(result, PreparedSequenceResult):
            error = TypeError("Story-order preparation returned an invalid result")
        if error is not None:
            logging.getLogger(__name__).error(
                "Unable to prepare story order",
                exc_info=(type(error), error, error.__traceback__),
            )
            result = PreparedSequenceResult(
                reason=SequenceUnavailableReason.PREPARATION_FAILED
            )
        assert isinstance(result, PreparedSequenceResult)
        if result.plan is not None and result.plan.parent != generation_input.directory:
            return
        self._prepared_sequence_result = result

    def _generation_finished(self, result: object, error: Exception | None) -> None:
        self._stop_generation_progress()
        self._preparing_output.clear()
        self.workflow.finish()
        if self._finish_preparation_ui():
            return
        if error is None and not isinstance(
            result, (OfflineRecoveryResult, OfflineGenerationResult)
        ):
            error = TypeError("Offline generation returned an invalid result")
        if error is not None:
            self.failures_panel.set_input(self._generation_input)
            self.failures_panel.refresh()
            self.progress_timer.stop()
            self.selection_panel.setVisible(True)
            self._preparation_paused("Generation paused", error)
            self._set_progress_timing(
                "Stopped. Counts show the last available progress report."
            )
            self.progress_cancel_consequence.setText(
                "Finished lines remain saved. Choose Resume generation to generate only "
                "unfinished lines."
            )
            if isinstance(error, OfflineGenerationCancelled):
                self._set_phase_detail(
                    "Generation cancelled. Continue later to resume saved lines."
                )
                return
            self._set_resume_error("Unable to generate offline audio", error)
            return
        if isinstance(result, OfflineRecoveryResult):
            self._recovery_finished(result, None)
            return
        assert isinstance(result, OfflineGenerationResult)
        self._generation_result = result
        stage = self.workflow.audio_finished(result.failed, recovered=False)
        if stage is PreparationStage.PUBLISHING_PACK:
            self._render_generation_result(result)
            self.progress_timer.stop()
            self._start_publication(result)
            return
        self._set_import_controls(False)
        self._set_cancel_action("Cancel automatic recovery")
        self.cancel_button.setEnabled(True)
        self._show_waiting_phase(
            "Recovering failed lines",
            "",
            "Finished lines stay saved. Resume generation to retry unfinished lines.",
        )
        self._render_generation_result(result)
        self.progress_timer.start()
        self.recovery_runner.start(
            self.recovery.recover,
            self._generation_input,
            self._voice_plan,
            result,
            self.voice_cancel_event,
        )

    def _recovery_finished(self, result: object, error: Exception | None) -> None:
        self._stop_generation_progress()
        self.workflow.finish()
        self.progress_timer.stop()
        if self._finish_preparation_ui():
            return
        if error is None and not isinstance(result, OfflineRecoveryResult):
            error = TypeError("Automatic recovery returned an invalid result")
        if error is not None:
            self.failures_panel.set_input(self._generation_input)
            self.failures_panel.refresh()
            self.selection_panel.setVisible(True)
            self._preparation_paused("Automatic recovery paused", error)
            self.progress_cancel_consequence.setText(
                "Finished lines remain saved. Choose Resume generation to retry unfinished "
                "lines."
            )
            if isinstance(error, OfflineGenerationCancelled):
                self._set_phase_detail(
                    "Automatic recovery cancelled. Continue later to resume saved lines."
                )
                return
            self._set_resume_error("Unable to recover offline audio", error)
            return
        assert isinstance(result, OfflineRecoveryResult)
        assert self._generation_input is not None
        self._recovery_result = result
        self._generation_result = result.generation
        self._render_generation_result(result.generation)
        stage = self.workflow.audio_finished(result.remaining_failed, recovered=True)
        if stage is PreparationStage.IDLE:
            self.selection_panel.setVisible(True)
            self._preparation_paused(
                "Automatic recovery paused",
                "Some lines still need safe automatic repair. Choose Resume generation to retry.",
            )
            self.progress_cancel_consequence.setText(
                "Generated audio remains saved. Choose Resume generation to retry only the "
                "unfinished lines."
            )
            self._set_phase_detail(
                f"Offline audio is not complete: {result.remaining_failed} line"
                f"{'s' if result.remaining_failed != 1 else ''} still need a safe "
                "automatic repair."
            )
            return
        self._start_publication(result.generation)

    def _start_publication(self, generation_result: OfflineGenerationResult) -> None:
        sequence = self._sequence_handoff_result()
        self._set_import_controls(False)
        self._set_cancel_action("Cancel final save")
        self.cancel_button.setEnabled(True)
        self._show_waiting_phase(
            "Saving generated audio",
            "Checking and saving generated audio...",
            "Prepared lines stay saved. Resume generation to retry the final save.",
        )
        job, source, content = self._job, self._generation_input, self.current_content()
        assert job is not None and source is not None and content is not None
        publisher, store, cancel = (
            self.publisher,
            self.job_store,
            self.voice_cancel_event,
        )

        def publish() -> OfflinePackResult:
            try:
                result = publisher.publish(
                    job,
                    source,
                    generation_result,
                    cancel,
                    sequence.plan,
                    sequence.reason,
                )
            except Exception:
                record_interruption(store, content, job)
                raise
            if isinstance(result, OfflinePackResult):
                record_publication(store, content, job.job_id, result)
            return result

        self.publication_runner.start(publish)

    def _publication_finished(self, result: object, error: Exception | None) -> None:
        self.workflow.finish()
        if self._finish_preparation_ui():
            return
        if error is None and not isinstance(result, OfflinePackResult):
            error = TypeError("Offline pack save returned an invalid result")
        if error is not None:
            self.selection_panel.setVisible(True)
            self._preparation_paused("Final save paused", error)
            self.progress_cancel_consequence.setText(
                "Generated audio remains saved. Choose Resume generation to retry "
                "the final save."
            )
            if isinstance(error, OfflineGenerationCancelled):
                self._set_phase_detail(
                    "Final save cancelled. Continue later to reuse prepared lines."
                )
                return
            self._set_resume_error("Unable to save generated audio", error)
            return
        assert isinstance(result, OfflinePackResult)
        status_error = None
        try:
            assert self._job is not None
            self._job = self.job_store.mark_prepared(self._job)
            self._populate_stories(self.current_content())
        except (OSError, PregenerationSetupError) as error:
            status_error = error
        self._show_generation_results(result)
        if status_error is not None:
            logging.getLogger(__name__).error(
                "Saved audio status update failed: %s", status_error
            )
            self._set_phase_detail("Audio saved. Unable to update the story status.")

    def _import_finished(self, content: object, error: Exception | None) -> None:
        self._record_story_stage(
            "import-received", outcome="failed" if error else "complete"
        )
        self.workflow.finish()
        was_automatic = self._automatic_import
        self._automatic_import = False
        self._set_discovery_loading(False)
        self.discovery_progress.setRange(0, 0)
        self.discovery_progress.setAccessibleName("Finding local game content")
        self.discovery_message.setText("Finding local stories...")
        if self.workflow.stop_destination:
            self._show_source_status("Game import cancelled.")
            self._finish_cancellation()
            return
        self._set_cancel_action()
        self.cancel_button.setEnabled(True)
        self._set_import_controls(True)
        if error is None and not isinstance(content, GameContent):
            error = TypeError("Game import returned invalid content")
        if error is not None:
            self._show_source_status(
                "Game import cancelled."
                if isinstance(error, GameContentImportCancelled)
                else f"Unable to import the installed game: {error}"
            )
            return
        assert isinstance(content, GameContent)
        self._select_content(
            content,
            "Updated stories from the installed game."
            if was_automatic
            else "Installed game content imported successfully.",
        )
        self._wait_for_story_action()

    def _set_import_controls(self, enabled: bool) -> None:
        self._refresh_story_statuses()
        if enabled and not self.selection_panel.isHidden():
            self._update_pocket_setup_visibility()
        can_change = enabled and not self._voice_editor_open
        self.engine_controls.setEnabled(can_change)
        self.game_source_button.setEnabled(can_change)
        self.refresh_sources.setEnabled(can_change)
        self.import_index_action.setEnabled(can_change)
        available = can_change and self.importer.availability().available
        self.detect_game_action.setEnabled(available)
        self.import_game_folder_action.setEnabled(available)
        self.stories.setEnabled(enabled)
        self.story_search.setEnabled(enabled)
        self.story_filter.setEnabled(enabled)
        self._update_story_expansion_toggle()
        self.story_selection_header.checkbox.setEnabled(
            enabled
            and any(
                not self.stories.item(row).isHidden()
                for row in range(self.stories.count())
            )
        )
        self.clear_story_selection_button.setEnabled(
            enabled and bool(self.selected_story_ids())
        )
        self.edit_story_voices.setEnabled(
            can_change
            and bool(self.selected_story_ids())
            and self._generation_engine_available()
        )
        self.pocket_setup.setEnabled(can_change)
        self.continue_button.setEnabled(
            can_change
            and bool(self.selected_story_ids())
            and (self._can_start_reading() or self._generation_engine_available())
        )
        if (
            enabled
            and self._pack_result is None
            and not self.workflow.awaiting_confirmation
        ):
            self._selection_changed()

    def _finish_preparation_ui(self, *, enable_import: bool = True) -> bool:
        if self.workflow.stop_destination:
            self._finish_cancellation()
            return True
        self._set_cancel_action()
        self.cancel_button.setEnabled(True)
        if enable_import:
            self._set_import_controls(True)
        return False

    def _finish_cancellation(self) -> None:
        if self.workflow.stop_destination is StopDestination.CLOSE:
            self.cancel_button.setEnabled(True)
            self.reject()
            return
        self.workflow.consume_stop()
        # A late playback-sequence worker must retain its cancelled event
        # even if the user immediately starts a new job.
        self.sequence_runner.cancel()
        self.voice_cancel_event = Event()
        if self._generation_input is not None and self._pack_result is None:
            self._reload_story_audio()
        self._return_to_story_selection()

    def _cancel_button_clicked(self) -> None:
        self._cancel_or_reject(from_button=True)

    def _cancel_or_reject(self, *, from_button: bool = False) -> None:
        action = self.workflow.request_stop(
            sequence_active=self.sequence_runner.active,
            from_button=from_button,
            embedded=not self.isWindow(),
        )
        if action is StopAction.CANCEL_RETAKES:
            self.voice_cancel_event.set()
            self.cancel_button.setEnabled(False)
            self.progress_phase.setText("Cancelling new takes...")
            self._emit_task_progress()
            return

        self._stop_generation_progress()
        if action is StopAction.CANCEL_LOAD:
            self._saved_pack_cancel.set()
            self.saved_pack_runner.cancel()
        if action in (StopAction.FINISH, StopAction.CANCEL_LOAD):
            self._finish_cancellation()
            return
        self.cancel_button.setEnabled(False)
        if action is StopAction.CANCEL_IMPORT:
            self.import_cancel_event.set()
            self.discovery_message.setText("Cancelling game import...")
            self._show_source_status("Cancelling game import...")
            return
        self.voice_cancel_event.set()
        self.play_ready_button.setEnabled(False)
        stage = (
            "playback sequence preparation"
            if action is StopAction.CANCEL_SEQUENCE
            else self.workflow.stage.value
        )
        self.progress_phase.setText(f"Cancelling {stage}...")
        if self.workflow.awaiting_confirmation:
            self._set_confirmation_status(f"Cancelling {stage}...")
        self._set_phase_detail("")
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFormat("")
        self._emit_task_progress()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.failures_panel.stop()
        self.summary_voice_preview.close()
        self._stop_generation_progress()
        if self.has_pending_work() or self.sequence_runner.active:
            self._cancel_or_reject()
            event.ignore()
            return
        if not self._confirm_selection_close():
            event.ignore()
            return
        self.import_runner.cancel()
        self._cancel_audio_index()
        self.saved_pack_runner.cancel()
        self.discovery_runner.cancel()
        self.voice_runner.cancel()
        self.input_runner.cancel()
        self.sequence_runner.cancel()
        self.generation_runner.cancel()
        self.recovery_runner.cancel()
        self.publication_runner.cancel()
        self.progress_timer.stop()
        self._stop_narrator_reference()
        self.audition_service.close()
        if self._owns_importer:
            self.importer.close()
        super().closeEvent(event)

    def done(self, result: int) -> None:
        self.failures_panel.stop()
        self.summary_voice_preview.close()
        self._stop_narrator_reference()
        if self.has_pending_work():
            self._cancel_or_reject()
            return
        if not self._confirm_selection_close():
            return
        self._stop_generation_progress()
        self.discovery_runner.cancel()
        self._cancel_audio_index()
        self.saved_pack_runner.cancel()
        self.progress_timer.stop()
        self.audition_service.close()
        if self._owns_importer:
            self.importer.close()
        super().done(result)

    def _confirm_selection_close(self) -> bool:
        # Consume the pending close before the prompt can run a nested event loop.
        cancelled_work = self.workflow.consume_stop()
        if not self._save_story_selection_drafts():
            choice = QMessageBox.question(
                self,
                "Story selection was not saved",
                self.selection_status.text()
                + "\nDiscard the selection changes and close? Existing recordings and preparation progress are unchanged.",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if choice != QMessageBox.StandardButton.Discard:
                if cancelled_work:
                    self.cancel_button.setEnabled(True)
                    if self._pack_result is None and self.selection_panel.isHidden():
                        self._return_to_story_selection()
                self.closeCancelled.emit()
                return False
            self._unsaved_story_selections.clear()
        return True

    def has_pending_work(self) -> bool:
        return self.workflow.busy


def _readiness_continuity(
    ready: int, total: int, consecutive: int, start: int, *, grouped: bool = False
) -> str:
    if ready == total:
        return "All selected lines" if grouped else "All lines"
    location = "current line" if start else "selected start" if grouped else "start"
    return f"{consecutive} from {location}" if consecutive else f"Waiting at {location}"


def _story_title(selection: StorySelection, *, grouped: bool = False) -> str:
    stage = selection.title
    if selection.parent_story_title is not None:
        stage = stage.removeprefix(f"{selection.parent_story_title} - ")
    title = stage if grouped else selection.title
    known_titles = {stage.casefold(), selection.title.casefold()}
    episodes = []
    for episode in selection.episode_titles:
        if episode and episode.casefold() not in known_titles:
            episodes.append(episode)
            known_titles.add(episode.casefold())
    return f"{title}: {'; '.join(episodes)}" if episodes else title


def _story_count_label(selections: Sequence[StorySelection]) -> str:
    count = len(
        {
            (selection.kind, selection.parent_story_id or selection.selection_id)
            for selection in selections
        }
    )
    return f"{count} {'story' if count == 1 else 'stories'}"


def _story_type_order(kind: str) -> int:
    return {
        "main_story": 0,
        "chapter": 0,
        "anecdote": 1,
        "character_story": 2,
    }.get(kind.replace("-", "_"), 3)


def _story_type_label(kind: str) -> str:
    return {
        "main_story": "Main story",
        "chapter": "Chapters",
        "anecdote": "Anecdotes",
        "character_story": "Character stories",
    }.get(kind.replace("-", "_"), "Other stories")


def _voice_resolution_label(resolution: str) -> str:
    return {
        "ambiguous-voice-evidence": "Several plausible game voices; choose one to replace Narrator fallback",
        "automatic-narrator-fallback": "No usable character voice; using narrator",
        "linked-reference-needs-preview": "Only a reference under another name is available; preview it before use",
    }.get(resolution, "")


def _story_index_was_replaced(error: Exception) -> bool:
    current: BaseException | None = error
    while current is not None:
        if isinstance(current, StoryContentChanged):
            return True
        current = current.__cause__
    return False


__all__ = ["OfflineAudioPreparationDialog"]


def _is_generation_input_result(
    value: object,
) -> TypeGuard[tuple[PregenerationInput, OfflinePreparationChanges]]:
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], PregenerationInput)
        and isinstance(value[1], OfflinePreparationChanges)
    )


def _is_voice_plan_result(value: object) -> TypeGuard[VoicePlan]:
    return isinstance(value, VoicePlan)
