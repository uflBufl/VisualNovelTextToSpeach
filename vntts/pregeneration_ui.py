"""Guided player UI for selecting content to prepare for offline speech."""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import monotonic, process_time
from typing import TypeAlias, TypeGuard, cast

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
    QPixmap,
    QResizeEvent,
    QShowEvent,
    QStandardItemModel,
)
from PySide6.QtWidgets import (
    QAbstractButton,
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
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from vntts.action_icons import set_action_icon
from vntts.application_directories import get_local_data_directory
from vntts.async_ui import LatestTaskRunner
from vntts.document_identity import sha256_file
from vntts.game_audio_decoder import DecoderSetupRequired, confirm_decoder_setup
from vntts.game_content_importer import (
    GameContentImportCancelled,
    Reverse1999GameImporter,
)
from vntts.game_narrator import load_original_reference, narrator_preview_plan
from vntts.game_source_menu import GameSourceMenu
from vntts.generation_database import state_path as generation_state_path
from vntts.model_download_ui import ModelSetup
from vntts.model_picker_ui import InstalledModelPicker, ModelPickerRow
from vntts.person_link_suggestions import PersonLinkSuggestion
from vntts.playback_button import set_playback_button_state
from vntts.pocket_model import pocket_model_ready
from vntts.pocket_setup_ui import PocketSetupControl
from vntts.pregeneration_audition import COMPARISON_PREVIEW_TEXT
from vntts.pregeneration_audition_ui import (
    _preview_service_factory,
    _VoiceAuditionPreviewer,
    voice_preview_progress_label,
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
    inspect_story_audio,
    load_saved_pack,
)
from vntts.pregeneration_queue import (
    PregenerationInput,
    PregenerationInputStore,
    PregenerationQueueCancelled,
    PregenerationQueueError,
)
from vntts.pregeneration_recovery import OfflineRecoveryResult, OfflineRecoveryWorker
from vntts.pregeneration_setup import (
    ContentDiscovery,
    GameContent,
    GenerationResourceEstimate,
    PregenerationJob,
    PregenerationJobStore,
    PregenerationSetupError,
    StoryContentChanged,
    StorySelection,
    discover_game_content,
    estimate_generation_resources,
    estimate_preparation,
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
)
from vntts.prepared_sequence import (
    PreparedSequenceCancelled,
    PreparedSequenceError,
    prepare_sequence_for_prepared_story,
)
from vntts.prepared_sequence_status import (
    PreparedSequenceResult,
    SequenceUnavailableReason,
    reason_from_extension,
    sequence_unavailable_notice,
)
from vntts.preview_content_advisor import PreviewContentAdvisor
from vntts.qt_audio import QtPcmPlayer
from vntts.release_backends import speech_model_selection
from vntts.section_button import SectionButton
from vntts.settings import AppSettings, restart_required_setting_changes
from vntts.source_audio_progress import SourceAudioProgress
from vntts.source_audio_semantics import source_audio_semantics_need_migration
from vntts.speech_presentation import (
    compact_runtime_label,
    engine_model_label,
    speech_configuration_label,
    speech_configuration_rows,
    speech_model_label,
)
from vntts.story_voice_preview_ui import StoryVoicePreview
from vntts.support import record_background_operation, record_game_import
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

StoryAudioKey: TypeAlias = tuple[str | None, str, str | None]
StoryAudioCheck: TypeAlias = tuple[
    StoryAudioCoverage | None,
    StoryAudioCoverage | None,
    Exception | str | None,
]


@dataclass(frozen=True)
class _StoryAudioBatch:
    results: tuple[tuple[StoryAudioKey, object, Exception | None], ...]


@dataclass(frozen=True)
class _SemanticVoicePlan:
    plan: VoicePlan
    job: PregenerationJob
    content: GameContent


def _prepare_runtime_sequence(
    generation_input: PregenerationInput, cancellation: Event
) -> PreparedSequenceResult:
    """Worker-safe optional playback setup; never makes preparation fail."""
    try:
        plan = prepare_sequence_for_prepared_story(
            generation_input.story_index,
            generation_input.directory / "live-sequence.json",
            cancellation=cancellation,
        )
    except PreparedSequenceCancelled:
        return PreparedSequenceResult(reason=SequenceUnavailableReason.CANCELLED)
    except PreparedSequenceError as error:
        logging.getLogger(__name__).info("Story order is unavailable: %s", error)
        return PreparedSequenceResult(reason=error.reason)
    return PreparedSequenceResult(plan=Path(plan.path))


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


class _StoryTree(QTreeWidget):
    """Address selectable rows separately from category and story headings."""

    def __init__(self) -> None:
        super().__init__()
        self._stories: list[QTreeWidgetItem] = []

    def update_minimum_height(self) -> None:
        row_height = max(self.sizeHintForRow(0), self.fontMetrics().height() + 4)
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

    def reveal_checked_story(self) -> None:
        for item in self._stories:
            if item.checkState(0) != Qt.CheckState.Checked or item.isHidden():
                continue
            parent = item.parent()
            while parent is not None:
                parent.setExpanded(True)
                parent = parent.parent()
            self.setCurrentItem(item)
            self.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)
            return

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


class _VoiceRouteList(QListWidget):
    def __init__(self) -> None:
        super().__init__()
        self._row_resize_timer = QTimer(self)
        self._row_resize_timer.setSingleShot(True)
        self._row_resize_timer.timeout.connect(self.resize_rows)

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
        width = self.viewport().width()
        ordinary_height = self.fontMetrics().height()
        for row in range(self.count()):
            item = self.item(row)
            card = self.itemWidget(item)
            if card is not None and (layout := card.layout()) is not None:
                margins = layout.contentsMargins()
                button = card.findChild(QPushButton, "voice_preview_button")
                row_floor = max(
                    self.fontMetrics().height(),
                    button.sizeHint().height() if button is not None else 0,
                )
                height = layout.totalHeightForWidth(width)
                if not item.icon().isNull():
                    row_floor = max(row_floor, self.iconSize().height())
                    height = max(
                        height,
                        self.iconSize().height() + margins.top() + margins.bottom(),
                    )
                ordinary_height = max(
                    ordinary_height, row_floor + margins.top() + margins.bottom()
                )
                hint = QSize(width, height)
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
    packReady = Signal()
    readingRequested = Signal(bool)
    readingLineObserved = Signal(str, str)
    preparedNarratorRequested = Signal()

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
        automatic_activation: bool = False,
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
        self.automatic_activation = automatic_activation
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
        self._build_voice_confirmation(game_narrator_chooser)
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
        self.coverage_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.coverage_runner.finished.connect(self._story_audio_finished)
        self._story_check_timer = QTimer(self)
        self._story_check_timer.setSingleShot(True)
        self._story_check_timer.timeout.connect(self._queue_story_checks)
        self._story_audio_cancel_event = Event()
        self._checking_story_ids: tuple[str, ...] = ()
        self.saved_pack_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.saved_pack_runner.finished.connect(self._saved_pack_finished)
        self.import_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.import_runner.finished.connect(self._import_finished)
        self.importProgress.connect(self._import_progress)
        self.voice_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.decoderProgress.connect(self._decoder_progress)
        self.sourceAudioProgress.connect(self._source_audio_progress)
        self.voice_runner.finished.connect(self._voice_plan_finished)
        self.audition_service = audition_service or _preview_service_factory()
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
        self.importing = False
        self._automatic_import = False
        self.planning_voices = False
        self.replanning_voice_decisions = False
        self._semantic_preparation_enabled = False
        self._generate_after_input = False
        self._reuse_voice_confirmation = False
        self.preparing_inputs = False
        self.generating = False
        self.recovering = False
        self.publishing_pack = False
        self.activating_saved = False
        self._close_after_voice_cancel = False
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
        self._story_audio_checks: dict[StoryAudioKey, StoryAudioCheck] = {}
        self._checking_story: StoryAudioKey | None = None
        self._story_job_statuses: dict[str, str] = {}
        self._preparation_catalog_error: Exception | None = None
        self._job: PregenerationJob | None = None
        self._voice_plan: VoicePlan | None = None
        self._voice_plan_before_edit: VoicePlan | None = None
        self._voice_change_rows: tuple[tuple[str, str], ...] = ()
        self._prepared_voice_manifest: str | Path | None = None
        self._prepared_voice_job: str | None = None
        self._generation_input: PregenerationInput | None = None
        self._prepared_original_audio_lines = 0
        self._prepared_sequence_result: PreparedSequenceResult | None = None
        self._generation_result: OfflineGenerationResult | None = None
        self._recovery_result: OfflineRecoveryResult | None = None
        self._pack_result: OfflinePackResult | None = None
        self._awaiting_voice_confirmation = False
        self._generation_configuration: tuple[AppSettings, str | None] | None = None
        self._pending_voice_rematch = False
        self._stale_job_retry_attempted = False
        self._recovering_stale_job = False
        self._provisional_binding_rollback: VoiceBindingRollback | None = None
        self._changes_rows: tuple[tuple[str, str], ...] = ()
        self._resume_error_details = ""

    def _configure_window(self) -> None:
        self.setWindowTitle("Prepare offline audio")
        self.setMinimumSize(620, 440)
        self.resize(860, 720)
        self.step = QLabel("Step 1 of 4 - Choose stories")
        self.step.setStyleSheet("font-weight: 700;")
        self.step.setAccessibleName("Story preparation step")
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
        fields.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        fields.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        model_label = QLabel("Speech model")
        model_label.setBuddy(self.engine_controls)
        fields.addRow(model_label, self.engine_controls)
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
            and not self.importing
        ):
            button = self.game_source_button
            self.game_source_menu.popup(button.mapToGlobal(QPoint(0, button.height())))

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self, self._offer_first_game)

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
            "Expand a type and story with Left and Right. Check a type or story to "
            "select all its stages, or check an individual stage. Audio status is in "
            "the second column."
        )
        self.stories.update_minimum_height()
        self.stories.itemChanged.connect(self._story_item_changed)
        self.stories.currentItemChanged.connect(self._story_audio_changed)
        self.stories.itemExpanded.connect(self._story_group_expansion_changed)
        self.stories.itemCollapsed.connect(self._story_group_expansion_changed)
        self.check_story_audio = QPushButton("Check story audio")
        set_action_icon(self.check_story_audio, "audio-lines")
        self.check_story_audio.setEnabled(False)
        self.check_story_audio.clicked.connect(self._check_story_audio)
        self.story_audio_status = QLabel("Highlight a story to check its saved audio.")
        self.story_audio_status.setWordWrap(True)
        self.story_audio_status.setAccessibleName("Highlighted story audio coverage")
        self.use_prepared_narrator = QPushButton("Use prepared narration")
        self.use_prepared_narrator.clicked.connect(self.preparedNarratorRequested)
        self.use_prepared_narrator.hide()

    def _build_story_filters(self) -> QHBoxLayout:
        self.story_search = QLineEdit()
        self.story_search.setPlaceholderText("Search stories...")
        self.story_search.setAccessibleName(
            "Search stories by title, character, or episode"
        )
        self.story_search.setClearButtonEnabled(True)
        self.story_search.textChanged.connect(self._filter_stories)
        self.story_filter = QComboBox()
        self.story_filter.setAccessibleName("Filter stories by preparation status")
        for label, status in (
            ("All stories", None),
            ("Not prepared", "not_started"),
            ("Preparing", "preparing"),
            ("Not checked", "unchecked"),
            ("Partially prepared", "in_progress"),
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
        self.story_filter_status.setAccessibleName("Shown and selected story counts")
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
        self.change_voices = QCheckBox("Rematch character voices for selected stories")
        self.change_voices.setToolTip(
            "Replace saved character choices with automatic voice matching. "
            "Your narrator choice stays the same."
        )
        self.change_voices.toggled.connect(self._selection_changed)
        self.change_voices.setAccessibleDescription(
            "Clear saved non-narrator choices for characters in the selected stories "
            "and run automatic voice matching again"
        )
        selection_actions.addWidget(self.story_filter_status)
        selection_actions.addWidget(self.clear_story_selection_button)
        selection_actions.addStretch()
        return selection_actions

    def _build_story_selection_status(self) -> None:
        self.summary = QLabel("Select game content to continue.")
        self.summary.setWordWrap(True)
        self.summary.setAccessibleName("Offline preparation estimate")
        self.prepare_again = QPushButton("Prepare again")
        set_action_icon(self.prepare_again, "wand-sparkles")
        self.prepare_again.setAccessibleName("Prepare selected stories again")
        self.prepare_again.setAccessibleDescription(
            "Apply current voice defaults only to checked stories, reusing matching recordings and saved voice choices"
        )
        self.prepare_again.clicked.connect(self._prepare_again_requested)
        self.prepare_again.hide()
        self.selection_status = QLabel()
        self.selection_status.setWordWrap(True)
        self.selection_status.setTextFormat(Qt.TextFormat.PlainText)
        self.selection_status.setAccessibleName("Preparation error")
        self.selection_status.setStyleSheet("font-weight: 600;")
        self.selection_status.hide()
        self.resume_status = QLabel()
        self.resume_status.setTextFormat(Qt.TextFormat.PlainText)
        self.resume_status.setWordWrap(True)
        self.resume_status.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        self.resume_status.setAccessibleName("Offline preparation phase detail")
        self.copy_resume_error = copy_text_button(
            "Copy error details", lambda: self._resume_error_details, self
        )
        self.copy_resume_error.setAccessibleName("Copy full preparation error")
        self.copy_resume_error.hide()

    def _build_progress_panel(self) -> None:
        self.progress_panel = QWidget()
        self.progress_panel.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Maximum,
        )
        self.progress_phase = QLabel()
        self.progress_phase.setTextFormat(Qt.TextFormat.PlainText)
        self.progress_phase.setWordWrap(True)
        self.progress_phase.setAccessibleName("Offline preparation phase")
        phase_font = self.progress_phase.font()
        phase_font.setBold(True)
        phase_font.setPointSizeF(phase_font.pointSizeF() * 1.2)
        self.progress_phase.setFont(phase_font)
        self.progress_game_title = QLabel(wordWrap=True)
        self.progress_game_title.setTextFormat(Qt.TextFormat.PlainText)
        self.progress_game_title.setStyleSheet("font-weight: 600;")
        self.progress_scope = QWidget()
        scope_layout = QHBoxLayout(self.progress_scope)
        scope_layout.setContentsMargins(0, 0, 0, 0)
        scope_layout.setSpacing(12)
        scope_layout.addWidget(QLabel("Selected"))
        self.progress_selected_stories = QLabel()
        self.progress_selected_chapters = QLabel()
        for label, name in (
            (self.progress_selected_stories, "Selected stories"),
            (self.progress_selected_chapters, "Selected chapters"),
        ):
            label.setAccessibleName(name)
            scope_layout.addWidget(label)
        scope_layout.addStretch()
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
        self.progress_bar.setAccessibleName("Audio preparation progress")
        self.progress_bar.setTextVisible(True)
        self.progress_counts = QLabel()
        self.progress_counts.setAccessibleName("Processed lines")
        self.progress_counts.setWordWrap(True)
        self.progress_counts.setStyleSheet("font-weight: 600;")
        self.progress_timing = QLabel()
        self.progress_timing.setTextFormat(Qt.TextFormat.PlainText)
        self.progress_timing.setWordWrap(True)
        self.progress_timing.setAccessibleName("Progress freshness and remaining time")
        self.progress_runtime = QLabel()
        self.progress_runtime.setWordWrap(True)
        self.progress_runtime.setTextFormat(Qt.TextFormat.PlainText)
        self.progress_runtime.setAccessibleName("Offline generation device")
        self.progress_cancel_consequence = QLabel()
        self.progress_cancel_consequence.setAccessibleName(
            "Cancel and resume consequence"
        )
        self.progress_cancel_consequence.setWordWrap(True)
        self.progress_outcomes = QWidget()
        self.progress_outcomes_form = QFormLayout(self.progress_outcomes)
        self.progress_outcomes_form.setContentsMargins(0, 0, 0, 0)
        self.progress_outcomes_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.progress_outcomes_form.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapLongRows
        )
        self.progress_outcomes_form.setVerticalSpacing(3)
        self.progress_outcome_values: dict[str, QLabel] = {}
        for caption in (
            "Story lines",
            "Original game audio",
            "Prepared",
            "Failed",
            "Fallback or omitted",
            "Live fallback",
            "Omissions",
        ):
            value = QLabel()
            value.setAccessibleName(caption)
            self.progress_outcomes_form.addRow(caption, value)
            self.progress_outcome_values[caption] = value
        self._set_progress_outcomes({})
        self._build_progress_story_readiness()
        self.play_ready_button = QPushButton("Read")
        set_action_icon(self.play_ready_button, "play")
        self.play_ready_button.setAccessibleName("Start reading selected story")
        self.play_ready_button.setAccessibleDescription(
            "Start the selected story while preparation continues in the background"
        )
        self.play_ready_button.setToolTip("Start reading the selected story.")
        self.play_ready_button.clicked.connect(lambda: self.readingRequested.emit(True))
        self._layout_progress_panel()

    def set_reading_status(self, message: str) -> None:
        self.reading_status.setText(message)
        self.reading_status.setVisible(bool(message))

    def set_voice_editor_open(self, opened: bool) -> None:
        if self._voice_editor_open == opened:
            return
        self._voice_editor_open = opened
        if not self.has_pending_work():
            self._set_import_controls(True)
        if self._awaiting_voice_confirmation:
            self._refresh_voice_confirmation()

    def _build_progress_story_readiness(self) -> None:
        self.progress_story_readiness_label = QLabel("Ready to read")
        self.progress_story_readiness_label.setToolTip(
            "Includes original game audio and prepared speech. Read without waiting "
            "shows how many lines can be read in a row from the start or current "
            "position before more audio is needed."
        )
        self.progress_story_readiness_label.setStyleSheet("font-weight: 600;")
        self.progress_story_readiness = QTreeWidget()
        self.progress_story_readiness.setColumnCount(3)
        self.progress_story_readiness.setHeaderLabels(
            ["Story", "Ready lines", "Read without waiting"]
        )
        self.progress_story_readiness.setRootIsDecorated(False)
        self.progress_story_readiness.setItemsExpandable(True)
        self.progress_story_readiness.setIndentation(18)
        self._progress_story_selections: tuple[StorySelection, ...] = ()
        self._progress_story_items: dict[str, QTreeWidgetItem] = {}
        self._progress_story_groups: dict[tuple[str, str], QTreeWidgetItem] = {}
        self.progress_story_readiness.setAlternatingRowColors(True)
        self.progress_story_readiness.header().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        for column in (1, 2):
            self.progress_story_readiness.header().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        self.progress_story_readiness.setAccessibleName(
            "Selected story preparation readiness"
        )
        self.progress_story_readiness.setAccessibleDescription(
            "Story totals cover selected chapters. Use Left and Right to collapse "
            "or expand a story and inspect its chapters."
        )
        self.progress_story_readiness.setSelectionMode(
            QAbstractItemView.SelectionMode.NoSelection
        )
        self.progress_story_readiness.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.progress_story_readiness.setWordWrap(True)
        self.progress_story_readiness.setMinimumHeight(180)

    def _layout_progress_panel(self) -> None:
        progress_layout = QVBoxLayout(self.progress_panel)
        progress_layout.setContentsMargins(8, 8, 8, 8)
        progress_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        progress_layout.addWidget(self.progress_game_title)
        progress_layout.addWidget(self.progress_scope)
        progress_layout.addWidget(self.progress_phase)
        progress_layout.addWidget(self.resume_status)
        progress_layout.addWidget(self.progress_bar)
        progress_layout.addWidget(self.progress_counts)
        progress_layout.addWidget(self.progress_timing)
        progress_layout.addWidget(self.progress_outcomes)
        progress_layout.addWidget(self.progress_story_readiness_label)
        progress_layout.addWidget(self.progress_story_readiness)
        self.failures_panel = PreparationFailuresPanel(
            self, thread_pool=self.progress_runner.thread_pool
        )
        self._failure_counts: tuple[int, int] | None = None
        progress_layout.addWidget(self.failures_panel)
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

    def _build_voice_confirmation(
        self, game_narrator_chooser: Callable[..., AppSettings | None] | None
    ) -> None:
        self.voice_confirmation = QWidget()
        self.voice_confirmation.installEventFilter(self.summary_voice_preview)
        self.voice_confirmation.setVisible(False)
        self.voice_configuration = QLabel()
        self.voice_configuration.setWordWrap(True)
        self.confirmed_narrator = QLabel(
            wordWrap=True, textFormat=Qt.TextFormat.PlainText
        )
        self.confirmed_narrator.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.confirmed_narrator.setAccessibleName("Narrator for prepared audio")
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
        self.edit_confirmed_narrator.setVisible(game_narrator_chooser is not None)
        self.work_summary = QLabel()
        self.work_summary.setWordWrap(True)
        self.work_summary.setAccessibleName("Selected story preparation estimate")
        self.change_summary = QLabel()
        self.change_summary.setWordWrap(True)
        self.change_summary.setAccessibleName("Changes before generation")
        self.confirmed_narrator.setVisible(game_narrator_chooser is not None)
        self._build_preparation_details()
        self._build_narrator_confirmation_controls(game_narrator_chooser)
        self._build_voice_route_confirmation_controls()
        self.voice_confirmation_status = QLabel()
        self.voice_confirmation_status.setTextFormat(Qt.TextFormat.PlainText)
        self.voice_confirmation_status.setWordWrap(True)
        self.summary_voice_preview.statusChanged.connect(
            self._summary_preview_status_changed
        )
        self.summary_voice_preview.errorOccurred.connect(
            self.voice_confirmation_status.setText
        )
        self.summary_voice_preview.activeChanged.connect(self._summary_preview_changed)
        self.summary_voice_preview.stateChanged.connect(
            lambda _state: self._summary_preview_changed(
                self.summary_voice_preview.active
            )
        )
        self._layout_voice_confirmation()

    def _build_preparation_details(self) -> None:
        self._preparation_changes: OfflinePreparationChanges | None = None
        self.preparation_details_toggle = SectionButton("Preparation details")
        self.preparation_details = QWidget()
        self.voice_engine_details = QLabel()
        self.voice_engine_details.setTextFormat(Qt.TextFormat.PlainText)
        self.voice_engine_details.setWordWrap(True)
        details = QVBoxLayout(self.preparation_details)
        details.setContentsMargins(8, 4, 8, 4)
        details.addWidget(self.work_summary)
        details.addWidget(self.voice_engine_details)
        details.addWidget(self.voice_configuration)
        self.preparation_details.hide()
        self.preparation_change_details = QLabel()
        self.preparation_change_details.setWordWrap(True)
        details.addWidget(self.preparation_change_details)
        self.preparation_details_toggle.toggled.connect(
            self._update_confirmation_options
        )

    def _build_narrator_confirmation_controls(
        self, game_narrator_chooser: Callable[..., AppSettings | None] | None
    ) -> None:
        self.narrator_choice = QComboBox()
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
        self.narrator_controls.setVisible(game_narrator_chooser is None)

    def _build_voice_route_confirmation_controls(self) -> None:
        self.voice_routes = _VoiceRouteList()
        self.voice_routes.setIconSize(QSize(64, 64))
        self.voice_routes.setAccessibleName("Character voices for selected stories")
        self._summary_preview_rows: dict[str, QPushButton] = {}
        self.voice_routes.setAlternatingRowColors(True)
        self.voice_routes.setVerticalScrollMode(
            QAbstractItemView.ScrollMode.ScrollPerPixel
        )
        self._build_voice_route_header()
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
        self.voice_routes_empty = QLabel(
            "No character voices need to be chosen for these stories."
        )
        self.voice_routes_empty.setWordWrap(True)
        self.voice_routes_empty.setAccessibleName("Character voice list status")
        self.voice_routes_empty.hide()
        self.inspect_character_voice = QPushButton("Listen or change voice...")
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

    def _build_voice_route_header(self) -> None:
        self.voice_routes_header = QWidget()
        header = QGridLayout(self.voice_routes_header)
        self.voice_routes_header_layout = header
        header.setContentsMargins(8, 0, 8, 0)
        for column, title in enumerate(("Character", "Voice", "Selected by", "Lines")):
            label = QLabel(title)
            font = label.font()
            font.setBold(True)
            label.setFont(font)
            label.setWordWrap(True)
            policy = label.sizePolicy()
            policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
            label.setSizePolicy(policy)
            if column == 3:
                label.setWordWrap(False)
                label.setSizePolicy(
                    QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Preferred
                )
                label.setAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
            header.addWidget(label, 0, column)
        for column, stretch in enumerate((3, 3, 2, 1)):
            header.setColumnStretch(column, stretch)

    def _build_more_voice_actions(self) -> None:
        self.more_voice_actions_toggle = SectionButton("More actions")
        self.more_voice_actions = QWidget()
        actions = QVBoxLayout(self.more_voice_actions)
        actions.setContentsMargins(8, 4, 8, 4)
        actions.addWidget(self.identity_suggestion)
        buttons = QVBoxLayout()
        buttons.addWidget(self.link_identity, alignment=Qt.AlignmentFlag.AlignLeft)
        buttons.addWidget(self.unlink_identity, alignment=Qt.AlignmentFlag.AlignLeft)
        buttons.addStretch()
        actions.addLayout(buttons)
        self.more_voice_actions.hide()
        self.more_voice_actions_toggle.toggled.connect(
            self._update_confirmation_options
        )

    def _layout_voice_confirmation(self) -> None:
        confirmation_layout = QVBoxLayout(self.voice_confirmation)
        self.narrator_panel = QGroupBox("Narrator")
        narrator_row = QHBoxLayout(self.narrator_panel)
        narrator_row.addWidget(self.confirmed_narrator, 1)
        narrator_row.addWidget(self.narrator_controls, 1)
        narrator_row.addWidget(self.play_summary_narrator)
        narrator_row.addWidget(self.edit_confirmed_narrator)
        confirmation_layout.addWidget(self.narrator_panel)
        confirmation_layout.addWidget(self.change_summary)
        characters = QLabel("Character voices")
        heading = characters.font()
        heading.setBold(True)
        characters.setFont(heading)
        confirmation_layout.addWidget(characters)
        confirmation_layout.addWidget(self.voice_route_summary)
        confirmation_layout.addWidget(self.voice_routes_header)
        confirmation_layout.addWidget(self.voice_routes, 1)
        confirmation_layout.addWidget(self.voice_routes_empty)
        actions = QHBoxLayout()
        actions.addWidget(self.back_to_story_selection)
        self.summary_preview_progress = voice_preview_progress_label()
        actions.addWidget(self.summary_preview_progress, 1)
        self.summary_voice_preview.runner.progressChanged.connect(
            self.summary_preview_progress.setText
        )
        actions.addWidget(self.inspect_character_voice)
        confirmation_layout.addLayout(actions)
        options_row = QHBoxLayout()
        options_row.addWidget(self.more_voice_actions_toggle)
        options_row.addWidget(self.preparation_details_toggle)
        options_row.addStretch()
        confirmation_layout.addLayout(options_row)
        details_layout = self.preparation_details.layout()
        assert details_layout is not None
        details_layout.addWidget(self.voice_route_details)
        options = QWidget()
        options_layout = QVBoxLayout(options)
        options_layout.setContentsMargins(0, 0, 0, 0)
        options_layout.addWidget(self.more_voice_actions)
        options_layout.addWidget(self.preparation_details)
        self.confirmation_options_scroll = QScrollArea()
        self.confirmation_options_scroll.setWidgetResizable(True)
        self.confirmation_options_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.confirmation_options_scroll.setWidget(options)
        confirmation_layout.addWidget(self.confirmation_options_scroll)
        confirmation_layout.addWidget(self.voice_confirmation_status)
        self._update_confirmation_options()

    def _update_confirmation_options(self) -> None:
        details_open = self.preparation_details_toggle.isChecked()
        actions_open = (
            self.voice_routes.currentItem() is not None
            and self.more_voice_actions_toggle.isChecked()
        )
        self.preparation_details.setVisible(details_open)
        self.more_voice_actions.setVisible(actions_open)
        self.confirmation_options_scroll.setVisible(details_open or actions_open)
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
            self.prepare_again, QDialogButtonBox.ButtonRole.ActionRole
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
        set_action_icon(self.continue_button, "chevron-right")
        self.continue_button.setDefault(True)
        self.continue_button.setAccessibleDescription(
            "Save this selection and continue or resume offline audio preparation"
        )
        self.continue_button.clicked.connect(self._continue_requested)
        self.cancel_button.clicked.connect(self._cancel_or_reject)

    def _build_selection_options(self) -> None:
        self.selection_details = QWidget()
        details_layout = QVBoxLayout(self.selection_details)
        details_layout.setContentsMargins(8, 8, 8, 8)
        details_layout.addWidget(self.selection_status)
        details_layout.addWidget(self.summary)
        story_audio_row = QHBoxLayout()
        story_audio_row.addWidget(self.story_audio_status, 1)
        story_audio_row.addWidget(self.check_story_audio)
        details_layout.addLayout(story_audio_row)
        details_layout.addWidget(
            self.use_prepared_narrator, alignment=Qt.AlignmentFlag.AlignLeft
        )
        details_layout.addWidget(self.change_voices)
        selection_content = QWidget()
        options_layout = QVBoxLayout(selection_content)
        options_layout.setContentsMargins(0, 0, 0, 0)
        options_layout.addWidget(self.selection_details)
        options_layout.addStretch()
        self.selection_options_scroll = QScrollArea()
        self.selection_options_scroll.setWidgetResizable(True)
        self.selection_options_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.selection_options_scroll.setWidget(selection_content)
        self.selection_details_toggle.toggled.connect(self._update_selection_options)
        self._update_selection_options()

    def _build_layout(
        self,
        model_controls: QWidget,
        story_filters: QHBoxLayout,
        selection_actions: QHBoxLayout,
    ) -> None:
        self.selection_details_toggle = SectionButton("Preparation details")
        options_row = QHBoxLayout()
        options_row.addWidget(self.selection_details_toggle)
        options_row.addStretch()

        self._build_selection_options()
        self.selection_panel = QWidget()
        selection_layout = QVBoxLayout(self.selection_panel)
        selection_layout.setContentsMargins(0, 0, 0, 0)
        selection_layout.setSpacing(4)
        selection_layout.addWidget(self.source_controls)
        selection_layout.addWidget(self.source_status)
        selection_layout.addWidget(model_controls)
        selection_layout.addLayout(options_row)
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
        story_layout.addLayout(selection_actions)
        self.selection_splitter = QSplitter(Qt.Orientation.Vertical)
        self.selection_splitter.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding
        )
        self.selection_splitter.setChildrenCollapsible(False)
        self.selection_splitter.addWidget(self.selection_options_scroll)
        self.selection_splitter.addWidget(story_browser)
        self.selection_splitter.setStretchFactor(0, 1)
        self.selection_splitter.setStretchFactor(1, 2)
        self._selection_splitter_adjusted = False
        self.selection_splitter.splitterMoved.connect(self._selection_splitter_moved)
        selection_layout.addWidget(self.selection_splitter, 1)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.setSpacing(4)
        layout.addWidget(self.discovery_panel)
        layout.addWidget(self.progress_panel)
        layout.addStretch()
        self.content_scroll = QScrollArea()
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

    def _update_selection_options(self) -> None:
        was_visible = not self.selection_options_scroll.isHidden()
        details_applicable = bool(
            self.selected_story_ids()
            or self.stories.current_story_item() is not None
            or not self.selection_status.isHidden()
        )
        self.selection_details_toggle.setVisible(details_applicable)
        details_open = details_applicable and self.selection_details_toggle.isChecked()
        self.selection_details.setVisible(details_open)
        self.selection_options_scroll.setVisible(details_open)
        self.selection_options_scroll.setMinimumHeight(3 * self.fontMetrics().height())
        if details_open and not was_visible and hasattr(self, "selection_splitter"):
            QTimer.singleShot(0, self, self._fit_selection_options)

    def _selection_splitter_moved(self, _position: int, _index: int) -> None:
        self._selection_splitter_adjusted = True

    def _fit_selection_options(self) -> None:
        if (
            self._selection_splitter_adjusted
            or self.selection_options_scroll.isHidden()
        ):
            return
        content = self.selection_options_scroll.widget()
        assert content is not None
        available = self.selection_splitter.height()
        desired = min(content.sizeHint().height(), available * 3 // 5)
        self.selection_splitter.setSizes([desired, available - desired])

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            if hasattr(self, "selection_options_scroll"):
                self._update_selection_options()
            if hasattr(self, "confirmation_options_scroll"):
                self._update_confirmation_options()

    def _reveal_selection_option(
        self, toggle: QAbstractButton, widget: QWidget
    ) -> None:
        toggle.setChecked(True)
        content = self.selection_options_scroll.widget()
        assert content is not None
        # Scroll after Qt has laid out newly expanded content, including long errors.
        QTimer.singleShot(
            0,
            self,
            lambda: self.selection_options_scroll.verticalScrollBar().setValue(
                widget.mapTo(content, QPoint(0, 0)).y()
            ),
        )

    def _configure_text_accessibility(self) -> None:
        make_text_copyable(self)
        self.story_filter_status.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred
        )
        self.setTabOrder(self.story_search, self.story_filter)
        self.setTabOrder(self.story_filter, self.expand_stories_button)
        self.setTabOrder(
            self.expand_stories_button, self.story_selection_header.checkbox
        )
        self.setTabOrder(self.story_selection_header.checkbox, self.stories)
        self.setTabOrder(self.stories, self.clear_story_selection_button)
        self.voice_route_details.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setTabOrder(self.voice_routes, self.voice_route_details)
        self.setTabOrder(self.voice_route_details, self.back_to_story_selection)
        self.setTabOrder(self.back_to_story_selection, self.inspect_character_voice)
        self.setTabOrder(self.inspect_character_voice, self.more_voice_actions_toggle)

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
        self._cancel_story_audio_check()
        self._story_audio_checks.clear()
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
        set_playback_button_state(
            self.play_summary_narrator,
            state if self._summary_preview_target == "narrator" else "idle",
            label="narrator preview",
        )
        self.play_summary_narrator.setAccessibleDescription("")
        if unavailable is not None:
            self.play_summary_narrator.setToolTip(unavailable)
        for group_id, button in self._summary_preview_rows.items():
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
            button.setToolTip(f"{button.accessibleName()}.\n{message}")
            button.setAccessibleDescription(message)

    def _stop_summary_preview(self) -> None:
        self.summary_voice_preview.stop()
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
            settings, plan.voice_manifest, source, COMPARISON_PREVIEW_TEXT
        )
        return preview, preview.groups[0], source

    def _play_summary_narrator(self) -> None:
        self._play_summary_voice("narrator")

    def _play_summary_voice(self, target: str) -> None:
        if self._summary_preview_target == target and self.summary_voice_preview.active:
            self._stop_summary_preview()
            return
        if (
            not self._awaiting_voice_confirmation
            or self._voice_editor_open
            or self._voice_plan is None
            or self.has_pending_work()
            or self._voice_plan_needs_update()
        ):
            return
        self._stop_summary_preview()
        self.voice_confirmation_status.clear()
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
        except (OSError, ValueError) as error:
            logging.getLogger(__name__).exception("Unable to preview story voice")
            self.voice_confirmation_status.setText(
                f"Unable to preview this voice: {error}"
            )

    def _selected_routing_role(self) -> str | None:
        item = self.voice_routes.currentItem()
        role = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        return role if isinstance(role, str) and role else None

    def _update_voice_route_actions(self) -> None:
        role = self._selected_routing_role()
        library = self._read_voice_routes_library()
        unchanged = not self._voice_plan_needs_update(library=library)
        available = unchanged and not self.has_pending_work()
        ready = role is not None and available
        can_change = ready and not self._voice_editor_open
        self.inspect_character_voice.setEnabled(ready)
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
            "More actions (possible same person)" if suggestions else "More actions"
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
            self.voice_confirmation_status.setText(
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
            self.voice_confirmation_status.setText(f"Unable to link names: {error}")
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
            self.voice_confirmation_status.setText(f"Unable to unlink name: {error}")
            return
        self._replan_voice_choices()

    def _return_to_story_selection(self) -> None:
        if self.has_pending_work():
            return
        self._stop_narrator_reference()
        self._awaiting_voice_confirmation = False
        self._voice_plan = None
        self._generation_configuration = None
        self._prepared_voice_manifest = None
        self._prepared_voice_job = None
        self._generation_input = None
        self.failures_panel.set_input(None)
        self._changes_rows = ()
        self._update_pocket_setup_visibility()
        self.voice_confirmation.hide()
        self._set_progress_visible(False)
        self.content_scroll.hide()
        self.selection_panel.show()
        self.step.setText("Step 1 of 4 - Choose stories")
        self.continue_button.show()
        self.continue_button.setText("Continue")
        set_action_icon(self.continue_button, "chevron-right")
        self.cancel_button.setText("Cancel")
        self._set_import_controls(True)
        self._selection_changed()

    @property
    def playback_settings(self) -> AppSettings:
        return self._playback_settings or self.settings

    def apply_playback_settings(self, settings: AppSettings) -> None:
        previous = self.playback_settings
        self._playback_settings = settings
        if settings == previous:
            return
        if settings.game_pack != previous.game_pack:
            self._cancel_story_audio_check()
            self._story_audio_checks.clear()
        self._refresh_story_statuses()
        if not self.has_pending_work() and not self.selection_panel.isHidden():
            self._selection_changed()

    def apply_narrator_settings(
        self, settings: AppSettings, *, voice_changed: bool = False
    ) -> None:
        if self.has_pending_work():
            return
        self.pocket_setup.refresh()
        previous = resolve_pregeneration_settings(self.settings)
        selected = resolve_pregeneration_settings(settings)
        if not voice_changed and (
            not restart_required_setting_changes(previous, selected)
            and selected.tts_profile == previous.tts_profile
            and selected.xtts_terms_accepted == previous.xtts_terms_accepted
        ):
            self.settings = settings
            self._update_pocket_setup_visibility()
            return
        return_to_confirmation = (
            self._awaiting_voice_confirmation and self._job is not None
        )
        previous_counts = self._changes_rows
        if voice_changed:
            self._voice_plan_before_edit = self._voice_plan
        self.settings = settings
        self._refresh_engine_choices()
        self._cancel_story_audio_check()
        self._story_audio_changed()
        self._voice_plan = None
        self._generation_configuration = None
        self._prepared_voice_manifest = None
        self._prepared_voice_job = None
        self._generation_input = None
        self.failures_panel.set_input(None)
        self._generation_result = None
        self._recovery_result = None
        self._pack_result = None
        self._changes_rows = previous_counts if return_to_confirmation else ()
        self._awaiting_voice_confirmation = False
        self.voice_confirmation.hide()
        self._set_progress_visible(False)
        self.selection_panel.show()
        self._set_import_controls(True)
        self.step.setText("Step 1 of 4 - Choose stories")
        self.continue_button.show()
        self.continue_button.setText("Continue")
        set_action_icon(self.continue_button, "chevron-right")
        self.cancel_button.setText("Cancel")
        self._update_pocket_setup_visibility()
        self._selection_changed()
        if return_to_confirmation:
            self._save_selection()

    def _engine_changed(self) -> None:
        backend = self.engine_choice.currentData()
        if backend is None:
            return
        backend, model = speech_model_selection(backend)
        self.settings = self.settings.updated(
            offline_speech_backend=backend,
            offline_tts_model=model,
            offline_tts_profile="default" if backend == "pocket-tts" else "stable",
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
            if self._awaiting_voice_confirmation
            else None
        )
        self._update_pocket_setup_visibility()
        if self._awaiting_voice_confirmation and self._voice_plan is not None:
            self._show_voice_confirmation(self._voice_plan)
            if not self._awaiting_voice_confirmation:
                return
            selected_index = self.narrator_choice.findData(selected_narrator)
            if selected_narrator is not None and selected_index >= 0:
                self.narrator_choice.setCurrentIndex(selected_index)
            elif selected_narrator is not None:
                self.voice_confirmation_status.setText(
                    "The previous narrator is unavailable with this model. "
                    "Choose another narrator before generation."
                )
        else:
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
        custom_reference = bool(settings.tts_speaker_wav) or any(
            binding.route == "voice" and binding.source_sha256s
            for binding in self.voice_library.bindings()
        )
        self.pocket_setup.setVisible(
            self.engine_choice.currentData() is not None
            and settings.speech_backend == "pocket-tts"
            and bool(custom_reference)
            and not self.pocket_setup.is_ready
        )

    def _narrator_configuration_values(self) -> tuple[AppSettings, str | None]:
        settings = resolve_pregeneration_settings(self.settings)
        narrator = voice_binding_label(
            compatible_voice_binding(
                self.voice_library.binding("Narrator"), settings.speech_backend
            )
        )
        if narrator is not None:
            narrator = voice_source_label(narrator)
        if self._awaiting_voice_confirmation and self._voice_plan is not None:
            plan = self._voice_plan
            if isinstance(plan.synthesis_backend, str):
                settings = settings.updated(
                    speech_backend=plan.synthesis_backend,
                    tts_model=plan.synthesis_model,
                )
            narrator = (
                self.narrator_choice.currentText()
                if self.narrator_choice.currentData() is not None
                else "Not selected for this preparation"
            )
        return settings, narrator

    def _narrator_configuration(self) -> str:
        settings, narrator = self._narrator_configuration_values()
        return speech_configuration_label(settings, narrator=narrator)

    def _update_confirmed_narrator(self) -> None:
        settings, narrator = self._narrator_configuration_values()
        self.confirmed_narrator.setText(
            speech_configuration_rows(settings, narrator=narrator)[0][1]
        )
        self.confirmed_narrator.setToolTip(self._full_narrator_configuration())
        self.voice_engine_details.setText(
            engine_model_label(
                settings.speech_backend,
                settings.tts_model,
                pocket_cloning=settings.speech_backend == "pocket-tts"
                and pocket_model_ready(settings.effective_tts_model),
            )
        )

    def _full_narrator_configuration(self) -> str:
        return "Settings for this audio preparation\n" + self._narrator_configuration()

    def _full_generation_details(self) -> str:
        content = self.current_content()
        runtime = self.progress_runtime.toolTip() or self.progress_runtime.text()
        settings, narrator = (
            self._generation_configuration or self._narrator_configuration_values()
        )
        return (
            "Settings for this audio preparation\n"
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
            registry = CharacterVoiceRegistry.from_file(plan.voice_manifest)
            choices.extend(registry.choices())
        return tuple(choices)

    def _populate_narrator_choices(self, choices: tuple[VoiceChoice, ...]) -> None:
        self.narrator_choice.blockSignals(True)
        self.narrator_choice.clear()
        self.narrator_choice.addItem("Choose voice...", None)
        for choice in choices:
            self.narrator_choice.addItem(voice_source_label(choice.label), choice.id)
            self.narrator_choice.setItemData(
                self.narrator_choice.count() - 1,
                choice.description,
                Qt.ItemDataRole.ToolTipRole,
            )
        current = pregeneration_narrator_source_id(
            resolve_pregeneration_settings(self.settings),
            voice_library=self.voice_library,
        )
        selected = self.narrator_choice.findData(current)
        self.narrator_choice.setCurrentIndex(max(0, selected))
        model = self.narrator_choice.model()
        if isinstance(model, QStandardItemModel):
            model.item(0).setEnabled(False)
        self.narrator_choice.blockSignals(False)

    def _show_voice_confirmation(self, plan: VoicePlan) -> None:
        self._voice_plan = plan
        self._reuse_voice_confirmation = False
        self.continue_button.setDefault(True)
        self.cancel_button.setAutoDefault(True)
        self.step.setText("Step 2 of 4 - Choose and confirm voices")
        self._update_pocket_setup_visibility()
        self.content_scroll.verticalScrollBar().setValue(0)
        try:
            choices = self._voice_choices(plan)
        except (OSError, ValueError) as error:
            self._awaiting_voice_confirmation = False
            self.voice_confirmation.hide()
            self._set_progress_visible(False)
            self.content_scroll.hide()
            self.selection_panel.show()
            self._set_import_controls(not self.preparing_inputs)
            self.continue_button.setText("Retry voice matching")
            set_action_icon(self.continue_button, "refresh-cw")
            self._set_selection_status(f"Unable to show character voices: {error}")
            return
        self._awaiting_voice_confirmation = True
        self.content_scroll.hide()
        self.continue_button.show()
        self.pocket_setup.setEnabled(True)
        self.selection_panel.hide()
        self._set_progress_visible(False)
        self.prepare_again.hide()
        self.voice_confirmation.show()
        self.work_summary.setTextFormat(Qt.TextFormat.RichText)
        self.work_summary.setText(self.summary.text())
        self.voice_configuration.setText(
            "Original game audio stays unchanged. Voice or model changes may require "
            "new recordings. Narrator changes are shared with future preparation and "
            "live speech."
            + (
                " After preparation, VNTTS activates saved audio for Reading if the "
                "current settings still match; playback does not start automatically."
                if self.automatic_activation
                else ""
            )
        )
        self.voice_configuration.setToolTip(
            "These voices apply to generated lines in the selected stories. "
            "Matching saved work can be resumed. Other prepared stories remain unchanged."
        )
        self._populate_narrator_choices(choices)
        self.continue_button.setText("Generate with these voices")
        set_action_icon(self.continue_button, "wand-sparkles")
        self.continue_button.setAccessibleDescription(
            "Generate the selected stories with the voices shown"
        )
        self.cancel_button.setText(
            "Cancel preparation" if self.preparing_inputs else "Cancel"
        )
        self.cancel_button.setEnabled(True)
        self._prepare_summary_previews(plan)
        self._wait_for_story_action()

    def _prepare_summary_previews(self, plan: VoicePlan) -> None:
        self._narrator_choice_changed()
        if self.model_setup and not self.model_setup.is_ready_for_use(
            plan.synthesis_backend, model_name=plan.synthesis_model
        ):
            return
        labels = self._voice_selection_labels(plan.groups)
        requests: list[tuple[VoicePlan, VoiceGroup, str, str]] = []
        narrator_requests: list[tuple[VoicePlan, VoiceGroup, str, str]] = []
        for group in sorted(
            plan.groups,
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
                except OSError, ValueError:
                    continue
                text = (
                    COMPARISON_PREVIEW_TEXT
                    if narrator_plan.synthesis_language in {None, "en", "English"}
                    else narrator_group.sample_text
                )
                narrator_requests.append((narrator_plan, narrator_group, source, text))
        try:
            narrator_plan, narrator_group, source = self._summary_narrator_request()
        except OSError, ValueError:
            pass
        else:
            text = (
                COMPARISON_PREVIEW_TEXT
                if narrator_plan.synthesis_language in {None, "en", "English"}
                else narrator_group.sample_text
            )
            narrator_requests.append((narrator_plan, narrator_group, source, text))
        self.summary_voice_preview.prepare(requests + narrator_requests)

    def _render_voice_routes(self, plan: VoicePlan | None) -> None:
        self._stop_summary_preview()
        self._summary_preview_rows.clear()
        previous = self.voice_routes.currentItem()
        selected_character = (
            previous.data(int(Qt.ItemDataRole.UserRole) + 1) if previous else None
        )
        with QSignalBlocker(self.voice_routes):
            self.voice_routes.clear()
        plan_groups = plan.groups if plan is not None else ()
        groups = tuple(
            group
            for group in (plan_groups if isinstance(plan_groups, (tuple, list)) else ())
            if normalize_character_name(group.character) != "narrator"
        )
        library = self._read_voice_routes_library()
        suggested_roles = {
            normalize_character_name(group.routing_role or group.character)
            for group in groups
            if self._suggested_person_links(
                group.routing_role or group.character, plan=plan, library=library
            )
        }
        needs_review = sum(group.route == "needs-audition" for group in groups)
        self.voice_route_summary.setText(
            f"Optional voice review: {needs_review} assignment{'s' if needs_review != 1 else ''}. "
            "Continuing uses the narrator."
            if needs_review
            else ""
        )
        self.voice_route_summary.setVisible(bool(needs_review))
        summary_font = self.voice_route_summary.font()
        summary_font.setBold(bool(needs_review))
        self.voice_route_summary.setFont(summary_font)
        show_portraits = bool(groups) and all(
            group.portrait_image and group.portrait_image_sha256 for group in groups
        )
        self.voice_routes_header_layout.setContentsMargins(
            8 + (self.voice_routes.iconSize().width() + 6 if show_portraits else 0),
            0,
            8,
            0,
        )
        labels = self._voice_selection_labels(groups, library=library)
        for group in sorted(
            groups,
            key=lambda value: (
                value.route != "needs-audition",
                -len(value.line_ids),
                value.character.casefold(),
                value.group_id,
            ),
        ):
            suggested_link = (
                normalize_character_name(group.routing_role or group.character)
                in suggested_roles
            )
            item = self._voice_route_item(
                group,
                status=labels[group.group_id],
                show_portraits=show_portraits,
                suggested_link=suggested_link,
                library=library,
            )
            self.voice_routes.addItem(item)
            self._set_voice_route_card(item)
            if item.data(int(Qt.ItemDataRole.UserRole) + 1) == selected_character:
                with QSignalBlocker(self.voice_routes):
                    self.voice_routes.setCurrentItem(item)
        self.voice_routes.resize_rows()
        if groups and self.voice_routes.currentItem() is None:
            with QSignalBlocker(self.voice_routes):
                self.voice_routes.setCurrentRow(0)
        self.voice_routes.setVisible(bool(groups))
        self.voice_routes_header.setVisible(bool(groups))
        self.voice_routes_empty.setVisible(not groups)
        self.inspect_character_voice.setVisible(bool(groups))
        self.more_voice_actions_toggle.setVisible(bool(groups))
        self._show_voice_route_details(self.voice_routes.currentItem())
        self._update_voice_route_actions()
        self._update_confirmation_options()

    def _voice_route_item(
        self,
        group: VoiceGroup,
        *,
        status: str,
        show_portraits: bool,
        suggested_link: bool,
        library: VoiceLibrary,
    ) -> QListWidgetItem:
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
        attention = group.route == "needs-audition"
        prefix = (
            "REVIEW VOICE: "
            if attention
            else "POSSIBLE SAME PERSON: "
            if suggested_link
            else ""
        )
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
        item = QListWidgetItem(
            f"{prefix}{display_role} -> {route} | {status} | {lines} "
            f"line{'s' if lines != 1 else ''}\n{reference_details}"
        )
        if prefix:
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            action = (
                "Select this role and click Listen or change voice to choose a "
                "character voice. Continuing without a choice uses Narrator."
                if attention
                else "Optional: open More actions and choose Link same person."
            )
            item.setToolTip(action)
            item.setData(Qt.ItemDataRole.AccessibleTextRole, item.text())
            item.setData(Qt.ItemDataRole.AccessibleDescriptionRole, action)
        item.setData(Qt.ItemDataRole.UserRole, routing_role)
        item.setData(int(Qt.ItemDataRole.UserRole) + 1, group.group_id)
        item.setData(
            int(Qt.ItemDataRole.UserRole) + 2,
            (
                display_role,
                route,
                status,
                str(lines),
                explanation,
            ),
        )
        item.setData(int(Qt.ItemDataRole.UserRole) + 3, reference_details)
        if show_portraits and group.portrait_image and group.portrait_image_sha256:
            try:
                if sha256_file(group.portrait_image) == group.portrait_image_sha256:
                    pixmap = QPixmap(group.portrait_image)
                    if not pixmap.isNull():
                        item.setIcon(QIcon(pixmap))
            except OSError:
                pass
        return item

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
        layout = QGridLayout(card)
        layout.setContentsMargins(8, 6, 8, 6)
        for column, value in enumerate((role, voice, status, coverage)):
            label = QLabel(value)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            policy = label.sizePolicy()
            policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
            label.setSizePolicy(policy)
            if column == 3:
                label.setAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
            if column == 0:
                font = label.font()
                font.setBold(True)
                label.setFont(font)
            label.setProperty("voice_group_id", group_id)
            label.installEventFilter(self.voice_routes)
            cell = (
                self._voice_route_preview(item, role, label) if column == 1 else label
            )
            layout.addWidget(cell, 0, column)
        for column, stretch in enumerate((3, 3, 2, 1)):
            layout.setColumnStretch(column, stretch)
        item.setSizeHint(card.sizeHint())
        summary = item.text()
        item.setData(Qt.ItemDataRole.AccessibleTextRole, summary)
        item.setToolTip(summary)
        item.setText("")
        self.voice_routes.setItemWidget(item, card)

    def _voice_route_preview(
        self, item: QListWidgetItem, role: str, voice: QLabel
    ) -> QWidget:
        group_id = item.data(int(Qt.ItemDataRole.UserRole) + 1)
        controls = QWidget()
        controls.setProperty("voice_group_id", group_id)
        controls.installEventFilter(self.voice_routes)
        layout = QHBoxLayout(controls)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(voice, 1)
        button = QPushButton("Play")
        button.setObjectName("voice_preview_button")
        button.setProperty("voice_group_id", group_id)
        button.setProperty("voice_role", role)
        set_playback_button_state(button, "idle", label=f"voice for {role}")
        button.clicked.connect(lambda: self._play_voice_route(item, group_id))
        layout.addWidget(button)
        self._summary_preview_rows[group_id] = button
        return controls

    def _play_voice_route(self, item: QListWidgetItem, group_id: str) -> None:
        self.voice_routes.setCurrentItem(item)
        self._play_summary_voice(group_id)

    def _narrator_choice_changed(self, _index: int | None = None) -> None:
        self._stop_summary_preview()
        source_id = self.narrator_choice.currentData()
        self.narrator_choice.setToolTip(self.narrator_choice.currentText())
        self._update_confirmed_narrator()
        self._stop_narrator_reference()
        self.play_narrator_reference.setEnabled(
            isinstance(source_id, str) and source_id.startswith("character:")
        )
        if self._voice_plan is not None:
            self._render_voice_routes(self._voice_plan)
        self._refresh_voice_confirmation()

    def _refresh_voice_confirmation(self) -> None:
        source_id = self.narrator_choice.currentData()
        needs_narrator = bool(
            self._voice_plan
            and isinstance(self._voice_plan.groups, (tuple, list))
            and any(
                group.route in {"narrator", "needs-audition"}
                for group in self._voice_plan.groups
            )
        )
        ready = source_id is not None or not needs_narrator
        changed = self._voice_plan_needs_update()
        if self.preparing_inputs:
            set_labeled_text(
                self.change_summary,
                (*self._voice_change_rows, ("Status", "Checking saved audio...")),
            )
        elif changed:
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
            set_labeled_text(self.change_summary, self._confirmation_change_rows())
        set_labeled_text(self.preparation_change_details, self._changes_rows)
        self.change_summary.setVisible(bool(self.change_summary.text()))
        self.continue_button.setText(
            "Apply voice changes" if changed else "Generate with these voices"
        )
        set_action_icon(self.continue_button, "check" if changed else "wand-sparkles")
        can_change = not self.preparing_inputs and not self._voice_editor_open
        self.continue_button.setEnabled(ready and can_change)
        self.narrator_choice.setEnabled(can_change)
        self.pocket_setup.setEnabled(can_change)
        self.back_to_story_selection.setEnabled(not self.preparing_inputs)
        self.edit_confirmed_narrator.setEnabled(not self.preparing_inputs)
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
        self._update_voice_route_actions()
        self.voice_confirmation_status.setText(
            "Checking saved audio before generation..."
            if self.preparing_inputs
            else "Choose a narrator before generation."
            if not ready
            else ""
        )

    def _confirmation_change_rows(self) -> tuple[tuple[str, str], ...]:
        changes = self._preparation_changes
        if not self._changes_rows or changes is None:
            return self._changes_rows
        details = {"Reuse", "To generate", "Existing live fallback", "On activation"}
        rows = tuple(row for row in self._changes_rows if row[0] not in details)
        rows += (
            ("Reuse", f"{changes.reused} saved recordings"),
            ("To generate", f"{changes.new + changes.failed} lines"),
        )
        if changes.replacement_candidates:
            rows += (
                (
                    "On activation",
                    f"{changes.replacement_candidates} recordings may be replaced",
                ),
            )
        if changes.switches_pack:
            rows += (("Story pack", "Activation switches to a different story pack."),)
        return rows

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
            self.voice_confirmation_status.setText(
                "Choose an imported narrator voice before listening."
            )
            return
        set_playback_button_state(
            self.play_narrator_reference, "preparing", label="original game reference"
        )
        try:
            reference = load_original_reference(
                self._voice_plan.voice_manifest, source_id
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
            self.voice_confirmation_status.setText(
                f"Unable to play the original game voice: {message}"
            )

    def _confirm_voice_plan(self) -> None:
        self._story_action("confirm-voices")
        if self.preparing_inputs:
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
                registry = (
                    CharacterVoiceRegistry.from_file(self._voice_plan.voice_manifest)
                    if self._voice_plan.voice_manifest
                    else CharacterVoiceRegistry()
                )
                try:
                    if source_id.startswith("preset:") and source_id.removeprefix(
                        "preset:"
                    ) not in built_in_speakers(
                        self._voice_plan.synthesis_backend,
                        self._voice_plan.synthesis_model,
                    ):
                        raise ValueError(
                            "This built-in voice is unavailable with the selected model."
                        )
                    remember_voice_binding(
                        self.voice_library,
                        registry,
                        "Narrator",
                        source_id,
                        method="manual",
                        evidence={"selected_in": "story-preparation"},
                        algorithm="story-preparation-v1",
                        rollback=rollback,
                    )
                except Exception as error:
                    self.voice_confirmation_status.setText(
                        f"Unable to save the narrator choice: {error}"
                    )
                    return
                self._provisional_binding_rollback = rollback
                self._update_pocket_setup_visibility()
            self._awaiting_voice_confirmation = False
            self.pocket_setup.setEnabled(False)
            self.voice_confirmation.hide()
            self.planning_voices = True
            self.replanning_voice_decisions = False
            self._show_waiting_phase(
                "Applying narrator voice",
                "Applying your voice choices before generation...",
                "Cancel stops voice matching. Nothing has been generated yet.",
            )
            self._queue_voice_plan(self._job)
            return
        self._generation_configuration = self._narrator_configuration_values()
        self._awaiting_voice_confirmation = False
        self.pocket_setup.setEnabled(False)
        self.voice_confirmation.hide()
        if self._generation_input is None:
            self._generate_after_input = True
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
        if self._recovering_stale_job:
            self._recovering_stale_job = False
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
        self._apply_discovery(discovery)
        if self._background_discovery and changed:
            self._start_import(None, automatic=True)
        else:
            self._wait_for_story_action()

    def _stale_voice_job_finished(
        self, result: object, error: Exception | None
    ) -> None:
        if self._close_after_voice_cancel:
            self.planning_voices = False
            self.reject()
            return
        if error is not None or not (
            isinstance(result, tuple)
            and len(result) == 4
            and isinstance(result[0], ContentDiscovery)
        ):
            reason = error or PregenerationVoiceError("Invalid story refresh result")
            self.planning_voices = False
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
            self.planning_voices = False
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
        self.step.setText("Step 2 of 4 - Choose and confirm voices")
        self._show_waiting_phase(
            "Matching updated game stories",
            "The game content changed while choosing voices. Reusing your saved "
            "voice choice with the updated stories...",
            "Cancel stops voice matching. Your saved voice choice remains available.",
        )
        self._queue_voice_plan(job, self._pending_voice_rematch)

    def _set_discovery_loading(self, loading: bool) -> None:
        if loading and (not self._content or self.importing):
            self.discovery_layout.addWidget(self.source_controls)
            self.source_controls.setVisible(not self.importing)
        else:
            layout = self.selection_panel.layout()
            assert isinstance(layout, QVBoxLayout)
            layout.insertWidget(0, self.source_controls)
            self.source_controls.show()
        self.refresh_sources.setEnabled(not loading)
        self.game_source_button.setEnabled(
            not loading or (not self._content and not self.importing)
        )
        if loading and self._content and not self.importing:
            self.prepare_again.hide()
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
            self.prepare_again.hide()
            self.continue_button.setEnabled(False)
        else:
            self._selection_changed()

    def _apply_discovery(self, discovery: ContentDiscovery) -> None:
        started = monotonic()
        self._record_story_stage("catalog-application", outcome="started")
        previous = self.current_content()
        previous_sha = previous.story_index_sha256 if previous else None
        preserve_navigation = (
            previous is not None and self._preparation_catalog_error is None
        )
        options_scroll_position = (
            self.selection_options_scroll.verticalScrollBar().value()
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
        self._source_changed(current, refresh=True)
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
                self.selection_options_scroll.verticalScrollBar().setValue(
                    options_scroll_position
                )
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
        if self.importing:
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
        self.importing = True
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
        self.cancel_button.setText("Cancel import")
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
            or not self.importing
            or self.import_cancel_event.is_set()
        ):
            return
        phases = {
            "configuration": ("Loading game configuration", ""),
            "banks": ("Indexing game audio", "audio bank files"),
            "story-assets": ("Extracting story dialogue", "story assets"),
            "artifacts": ("Saving game indexes", ""),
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
        if generation_input is None:
            return None
        state_path = runtime_generation_state_path(generation_input)
        if not state_path.is_file():
            return None
        sequence = self._sequence_handoff_result()
        return self.settings.updated(
            game_pack=None,
            story_index=str(generation_input.story_index),
            voice_manifest=str(generation_input.voice_manifest),
            live_sequence_plan=(
                str(sequence.plan) if sequence.plan is not None else None
            ),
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

    def _reading_line_observed(self, line_id: str, _text_sha256: str) -> None:
        if line_id == self._reading_line_id:
            return
        self._reading_line_id = line_id
        self._refresh_story_statuses()

    def generation_result(self) -> OfflineGenerationResult | None:
        return self._generation_result

    def recovery_result(self) -> OfflineRecoveryResult | None:
        return self._recovery_result

    def pack_result(self) -> OfflinePackResult | None:
        return self._pack_result

    def _set_progress_visible(self, visible: bool) -> None:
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
        self.prepare_again.hide()
        self.voice_confirmation.hide()
        self.pocket_setup.hide()
        self.selection_panel.hide()
        self.content_scroll.show()
        self.content_scroll.verticalScrollBar().setValue(0)
        self._set_progress_visible(True)
        self.continue_button.setVisible(not self.has_pending_work())
        self.progress_phase.setText(phase)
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

    def _set_selection_status(self, detail: str, *, visible: bool = True) -> None:
        self.selection_status.setText(detail)
        self.selection_status.setVisible(visible and bool(detail))
        if visible and detail:
            self._reveal_selection_option(
                self.selection_details_toggle, self.selection_status
            )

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
                        f"{caption}: {label.text()}"
                        for caption, label in self.progress_outcome_values.items()
                        if label.text()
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
            self.cancel_button.setText("Close")
            self.cancel_button.setToolTip("")
            self.cancel_button.setAccessibleDescription("")
        self._refresh_story_statuses()
        self._selection_changed()
        if self._generation_configuration is not None and not self.has_pending_work():
            self.selection_panel.hide()
            self.prepare_again.hide()
            self.continue_button.setText("Continue preparation")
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
        self.selection_status.hide()

    def _show_waiting_phase(
        self, phase: str, detail: str, cancel_consequence: str
    ) -> None:
        self._clear_progress_counts()
        self._show_phase(phase, detail, cancel_consequence)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFormat("")
        self.progress_bar.setAccessibleName("Preparation progress")
        self.progress_counts.setAccessibleName("Preparation progress counts")
        self.progress_timing.clear()
        self.progress_timing.hide()
        self._set_progress_runtime("")
        self._render_progress_story_readiness()
        if self.planning_voices:
            self._voice_progress_started_at = monotonic()
            self._voice_progress_updated_at = self._voice_progress_started_at
            self._refresh_voice_progress_timing()
            self.progress_timer.start()
        self._emit_task_progress()

    def _set_progress_counts(
        self,
        completed: int,
        total: int,
        generated: int = 0,
        failed: int = 0,
        other: int = 0,
    ) -> None:
        outcomes: dict[str, int] = {}
        if failed or other:
            outcomes["Prepared"] = generated
            if failed:
                outcomes["Failed"] = failed
            if other:
                outcomes["Fallback or omitted"] = other
        self._set_progress_outcomes(outcomes)
        self.progress_counts.setTextFormat(Qt.TextFormat.PlainText)
        self.progress_counts.setText(f"{completed} of {total} lines processed")
        self.progress_counts.show()

    def _set_progress_outcomes(self, values: dict[str, int]) -> None:
        for caption, label in self.progress_outcome_values.items():
            present = caption in values
            label.setText(str(values[caption]) if present else "")
            self.progress_outcomes_form.setRowVisible(label, present)
        self.progress_outcomes.setVisible(bool(values))

    def _clear_progress_counts(self) -> None:
        self.progress_counts.clear()
        self.progress_counts.hide()
        self._set_progress_outcomes({})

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
            "Finished lines are saved. Reopen this window to continue only unfinished lines.",
        )
        cancel_detail = "Stop generation and close this window after the worker stops. Finished lines are saved; reopen to continue."
        self.cancel_button.setToolTip(cancel_detail)
        self.cancel_button.setAccessibleDescription(cancel_detail)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFormat("")
        self.play_ready_button.show()
        self.play_ready_button.setEnabled(False)
        self._poll_generation_progress()
        self.progress_timer.start()

    def _poll_generation_progress(self) -> None:
        if self.planning_voices:
            self._refresh_voice_progress_timing()
            return
        if self._voice_progress_started_at is not None:
            self._voice_progress_started_at = None
            self.progress_timer.stop()
            self._set_progress_timing("")
        if self._generation_input is None or not (self.generating or self.recovering):
            return
        self._refresh_progress_timing()
        if self.progress_runner.active:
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
            f"Voice preparation: {elapsed}s elapsed. Last update {age}s ago."
        )

    def _progress_finished(self, progress: object, error: Exception | None) -> None:
        if not (self.generating or self.recovering) or self._close_after_voice_cancel:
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
        if not self.recovering and self._progress_baseline is not None:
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
        total = self._generation_input.progress_items
        self.progress_bar.setAccessibleName("Audio preparation progress")
        self.progress_counts.setAccessibleName("Processed lines")
        completed = min(progress.completed, total)
        if self.generating:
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
        if self.recovering:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat("")
        else:
            self.progress_bar.setRange(0, max(1, total))
            self.progress_bar.setValue(completed)
            self.progress_bar.setFormat("%p%")
        self._set_progress_counts(
            completed,
            total,
            progress.generated,
            progress.failed,
            progress.other_terminal,
        )
        ready = set(progress.ready_line_ids)
        selected = set(self._job.selected_story_ids) if self._job is not None else set()
        content = self.current_content()
        ready_count = sum(
            line_id in ready
            for selection in (content.selections if content is not None else ())
            if not selected or selection.selection_id in selected
            for line_id in selection.line_ids
        )
        self.play_ready_button.setEnabled(
            ready_count > 0 and self.runtime_playback_settings() is not None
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
                ready_line_ids=(
                    self._progress_snapshot.ready_line_ids
                    if self._progress_snapshot is not None
                    else ()
                ),
            )
        )

    def _saved_sequence_notice(self) -> str:
        if self._pack_result is None:
            return ""
        return sequence_unavailable_notice(
            reason_from_extension(
                self._pack_result.imported.pack.extensions.get("vntts.self-service")
            )
        )

    def _show_final_handoff(
        self,
        *,
        original: int,
        approved: int,
        live_fallbacks: int,
        story_lines: int,
        omissions: int,
    ) -> None:
        assert self._job is not None
        auto_activate = self.automatic_activation and not live_fallbacks
        self.progress_timer.stop()
        self.step.setText("Step 4 of 4 - Activate and read")
        self.selection_panel.hide()
        if self._generation_result is not None:
            self._render_generation_result(self._generation_result)
        self._clear_progress_counts()
        self._set_progress_runtime("")
        self.progress_timing.clear()
        self.progress_timing.hide()
        self.play_ready_button.hide()
        self._show_phase(
            "Ready with live speech for remaining lines"
            if live_fallbacks
            else "Offline audio is ready",
            (
                "Your story audio is saved and validated. VNTTS is checking that "
                "Reading settings are unchanged before activating it. Playback will "
                "not start automatically."
                if auto_activate
                else "Your story audio is saved, but not active yet. Click Use "
                "prepared audio. This also replaces live voice overrides for these "
                "story roles. Playback will not start automatically."
            ),
            "Close leaves the current audio setup unchanged; the saved pack can be "
            "activated by reopening this preparation later.",
        )
        notice = self._saved_sequence_notice()
        if notice:
            self._set_phase_detail(self.resume_status.text() + " " + notice)
        self.progress_bar.hide()
        self._render_progress_story_readiness()
        coverage = {
            "Original game audio": original,
            "Prepared": approved,
            "Story lines": story_lines or self._job.estimate.selected_lines,
        }
        if live_fallbacks:
            coverage["Live fallback"] = live_fallbacks
        if omissions:
            coverage["Omissions"] = omissions
        self._set_progress_outcomes(coverage)
        self.continue_button.setText("Use prepared audio")
        set_action_icon(self.continue_button, "check")
        self.continue_button.setAccessibleDescription(
            "Close this preparation and activate the saved offline audio pack"
        )
        self.continue_button.setEnabled(not self._voice_editor_open)
        self.continue_button.setDefault(True)
        self.continue_button.setFocus()
        self.cancel_button.setText("Close")
        self.cancel_button.setEnabled(True)
        if auto_activate:
            self.progress_phase.setText("Audio saved; connecting it to Reading")
            self.continue_button.hide()
            self.packReady.emit()

    def defer_activation(self, reason: str) -> None:
        self.progress_phase.setText("Audio saved; not active")
        notice = self._saved_sequence_notice()
        self._set_phase_detail(
            reason + " The saved pack stays inactive until you click Use prepared "
            "audio. This replaces "
            "live voice overrides for these story roles. Playback will not start automatically."
            + (" " + notice if notice else "")
        )
        self.continue_button.show()
        self.continue_button.setEnabled(True)
        self._emit_task_progress()

    def _source_changed(
        self, content: GameContent | None, *, refresh: bool = False
    ) -> None:
        if not refresh and content is self._displayed_content:
            return
        self._cancel_story_audio_check()
        self.step.setText("Step 1 of 4 - Choose stories")
        restoring_selection = (
            content is not None
            and content.story_index_sha256 not in self._story_selection_drafts
        )
        started = monotonic()
        self._record_story_stage("catalog-validation", outcome="started")
        self._populate_stories(content)
        self._record_story_stage(
            "catalog-validation",
            outcome="failed" if self._preparation_catalog_error else "complete",
            elapsed_ms=(monotonic() - started) * 1000,
        )
        self.game_source_menu.select(content)
        self.game_source_button.setText(
            content.display_name.replace("&", "&&") if content else "Choose game..."
        )
        self.source_summary.setText(_story_count_label(content) if content else "")
        self.source_summary.setVisible(content is not None)
        self.refresh_sources.setVisible(
            content is not None or not self.source_status.isHidden()
        )
        self.story_browser.setVisible(content is not None)
        if content is not None and not refresh:
            self.source_status.hide()
        if restoring_selection:
            self.stories.reveal_checked_story()

    def _story_audio_changed(self, *_items: object) -> None:
        self.use_prepared_narrator.hide()
        self.story_audio_status.setToolTip("")
        item = self.stories.current_story_item()
        self.check_story_audio.setVisible(item is not None)
        self.check_story_audio.setEnabled(
            item is not None
            and self._preparation_catalog_error is None
            and not self.coverage_runner.active
        )
        self._update_selection_options()
        if self._preparation_catalog_error is not None:
            self.story_audio_status.clear()
            self.story_audio_status.hide()
            return
        self.story_audio_status.setVisible(item is not None)
        if item is not None:
            self.story_audio_status.setText(
                f"Story details: {item.toolTip(0)} "
                f"({item.data(0, Qt.ItemDataRole.UserRole + 5)} lines)\n"
                f"{item.text(1)}: {item.data(0, Qt.ItemDataRole.UserRole + 4)}\n"
                "Saved audio checks run in the background. You can continue preparation now "
                "or use Check story audio."
            )
        if item is not None:
            checked = self._story_audio_checks.get(
                self._story_audio_key(item.data(0, Qt.ItemDataRole.UserRole))
            )
            if checked is not None:
                self._render_story_audio_check(*checked)

    def _story_audio_key(self, selection_id: str) -> StoryAudioKey:
        content = self.current_content()
        return (
            content.story_index_sha256 if content is not None else None,
            selection_id,
            self.playback_settings.game_pack,
        )

    def _cancel_story_audio_check(self) -> None:
        self._story_check_timer.stop()
        self._story_audio_cancel_event.set()
        self.coverage_runner.cancel()
        self._checking_story = None
        self._checking_story_ids = ()

    def _inspect_story_audio(
        self,
        content: GameContent,
        selection_id: str,
        active_manifest: Path | None,
        cancel_event: Event | None = None,
        inspector: StoryAudioInspector | None = None,
    ) -> tuple[StoryAudioCoverage | None, StoryAudioCoverage | None]:
        def inspect(manifest: Path | None = None) -> StoryAudioCoverage:
            if inspector is not None:
                return inspector.inspect(selection_id, manifest=manifest)
            return inspect_story_audio(
                content,
                selection_id,
                self.job_store,
                manifest=manifest,
                cancel_event=cancel_event,
            )

        active = inspect(active_manifest) if active_manifest else None
        saved = active if active is not None and not active.missing else inspect()
        return saved, active

    def _inspect_story_audio_batch(
        self,
        content: GameContent,
        keys: tuple[StoryAudioKey, ...],
        active_manifest: Path | None,
        cancel_event: Event,
    ) -> _StoryAudioBatch:
        inspector = StoryAudioInspector(
            content,
            self.job_store,
            cancel_event=cancel_event,
            selection_ids=(key[1] for key in keys),
        )
        results: list[tuple[StoryAudioKey, object, Exception | None]] = []
        for key in keys:
            if cancel_event.is_set():
                raise OfflineGenerationCancelled("Saved audio check was cancelled")
            try:
                result = self._inspect_story_audio(
                    content, key[1], active_manifest, cancel_event, inspector
                )
            except Exception as error:
                results.append((key, None, error))
            else:
                results.append((key, result, None))
        return _StoryAudioBatch(tuple(results))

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

    def _check_story_audio(self) -> None:
        if self._preparation_catalog_error is not None:
            return
        item = self.stories.current_story_item()
        content = self.current_content()
        if item is None or content is None:
            return
        selection_id = item.data(0, Qt.ItemDataRole.UserRole)
        self._cancel_story_audio_check()
        self._story_audio_cancel_event = Event()
        self._checking_story = self._story_audio_key(selection_id)
        self._checking_story_ids = (selection_id,)
        self._story_audio_checks.pop(self._checking_story, None)
        self.check_story_audio.setEnabled(False)
        self.story_audio_status.setText(
            "Checking saved pack and recordings in the background..."
        )
        self._reveal_selection_option(
            self.selection_details_toggle, self.story_audio_status
        )
        self.coverage_runner.start(
            self._inspect_story_audio,
            content,
            selection_id,
            self.playback_settings.game_pack,
            self._story_audio_cancel_event,
        )
        self._refresh_story_statuses()
        self._selection_changed()

    def _queue_story_checks(self) -> None:
        if (
            self._preparation_catalog_error is not None
            or self.coverage_runner.active
            or self.has_pending_work()
            or self._awaiting_voice_confirmation
            or self._pack_result is not None
            or self.selection_panel.isHidden()
        ):
            return
        content = self.current_content()
        if content is None:
            return
        keys = tuple(
            self._story_audio_key(selection_id)
            for selection_id in self.selected_story_ids()
            if self._story_audio_key(selection_id) not in self._story_audio_checks
        )
        if not keys:
            return
        self._story_audio_cancel_event = Event()
        self._checking_story = keys[0]
        self._checking_story_ids = tuple(key[1] for key in keys)
        self.check_story_audio.setEnabled(False)
        self.coverage_runner.start(
            self._inspect_story_audio
            if len(keys) == 1
            else self._inspect_story_audio_batch,
            content,
            keys[0][1] if len(keys) == 1 else keys,
            self.playback_settings.game_pack,
            self._story_audio_cancel_event,
        )

    def _story_audio_finished(self, result: object, error: Exception | None) -> None:
        self.check_story_audio.setEnabled(
            self.stories.current_story_item() is not None
            and self._preparation_catalog_error is None
            and not self.has_pending_work()
        )
        if self._checking_story is None:
            return
        results = (
            result.results
            if isinstance(result, _StoryAudioBatch) and error is None
            else ((self._checking_story, result, error),)
        )
        for key, result, error in results:
            if error is None and not _is_story_audio_result(result):
                error = TypeError("Story audio check returned an invalid result")
            if error is None:
                assert _is_story_audio_result(result)
                saved, active = result
            else:
                logging.getLogger(__name__).error(
                    "Story audio check failed for %s", key[1], exc_info=error
                )
                saved, active = None, None
            self._story_audio_checks[key] = (saved, active, error)
        self._checking_story = None
        self._checking_story_ids = ()
        self._refresh_story_statuses()
        self._selection_changed()
        item = self.stories.current_story_item()
        if item is not None:
            checked = self._story_audio_checks.get(
                self._story_audio_key(item.data(0, Qt.ItemDataRole.UserRole))
            )
            if checked is not None:
                self._render_story_audio_check(*checked)

    def _render_story_audio_check(
        self,
        coverage: StoryAudioCoverage | None,
        active: StoryAudioCoverage | None,
        error: Exception | str | None,
    ) -> None:
        self.story_audio_status.show()
        self.use_prepared_narrator.hide()
        if error is not None:
            self.story_audio_status.setText(f"Audio needs attention: {error}")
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
        state = (
            "Saved audio checked; Reading needs attention. " + playback_warning
            if playback_warning
            else "Preparation needed"
            if coverage.missing
            else "Ready with live speech for remaining lines"
            if coverage.live
            else "No live speech needed for indexed dialogue"
        )
        counts = "; ".join(
            f"{label}: {count}"
            for label, count in (
                ("Original game audio (indexed)", coverage.original),
                ("verified recordings", coverage.generated),
                ("live speech", coverage.live),
                ("omitted sounds", coverage.omitted),
                ("non-spoken", coverage.non_spoken),
                ("not prepared", coverage.missing),
            )
            if count
        )
        self.story_audio_status.setText(
            f"{coverage.title}: {state}.\n{counts or 'No indexed dialogue lines.'}\n"
            + (
                "Checked the active Reading pack."
                if active_story
                else "Checked saved audio; choose Use prepared audio to activate it."
                if coverage.manifest
                else "No saved preparation pack found for this story."
            )
            + (
                f" Reading currently has {active.generated} recordings, {active.original} original lines, "
                f"{active.live} live-speech lines and {active.missing} missing lines."
                if active is not None and not active_story
                else ""
            )
        )
        self.story_audio_status.setToolTip(str(coverage.manifest or ""))

    def _story_readiness_counts(self, line_ids: Sequence[str]) -> tuple[int, int, int]:
        ready = set(
            self._pack_result.ready_line_ids
            if self._pack_result is not None
            else getattr(self._progress_snapshot, "ready_line_ids", ())
        )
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

    def _preparation_story_status(self, selection: StorySelection) -> tuple[str, str]:
        ready_count, ready_prefix, start = self._story_readiness_counts(
            selection.line_ids
        )
        remaining = selection.line_count - start
        if ready_prefix == selection.line_count:
            return "ready", "all lines are playable while other selections prepare"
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
        with QSignalBlocker(self.stories):
            for row in range(self.stories.count()):
                item = self.stories.item(row)
                selection_id = item.data(0, Qt.ItemDataRole.UserRole)
                selection = selections[selection_id]
                saved_status = self._story_job_statuses.get(selection_id)
                checked = self._story_audio_checks.get(
                    self._story_audio_key(selection_id)
                )
                status, detail, coverage = self._saved_story_status(
                    selection_id, selection, saved_status, checked
                )
                if (
                    self._job is not None
                    and self._job.catalog_story_index_sha256
                    == content.catalog_story_index_sha256
                    and selection_id in self._job.selected_story_ids
                    and self.has_pending_work()
                ):
                    status, detail = self._preparation_story_status(selection)
                label = {
                    "not_started": "Not prepared",
                    "unchecked": "Not checked",
                    "preparing": "Preparing",
                    "in_progress": "Partially prepared",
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
                item.setToolTip(0, _story_title(selection))
                item.setToolTip(1, detail)
                item.setData(0, Qt.ItemDataRole.UserRole + 2, status)
                item.setData(0, Qt.ItemDataRole.UserRole + 4, detail)
                item.setData(0, Qt.ItemDataRole.UserRole + 5, selection.line_count)
        self._filter_stories()
        if self.stories.current_story_item() is not None:
            self._story_audio_changed()
        self._render_progress_story_readiness()

    def _render_progress_story_readiness(self) -> None:
        content = self.current_content()
        if content is None:
            self._set_story_readiness_rows([])
            return
        selected = (
            set(self._job.selected_story_ids)
            if self._job is not None
            and self._job.catalog_story_index_sha256
            == content.catalog_story_index_sha256
            else set(self.selected_story_ids())
        )
        rows = []
        for selection in content.selections:
            if selection.selection_id not in selected:
                continue
            if self._job is not None and (
                self._pack_result is not None or self._progress_snapshot is not None
            ):
                _status, detail = self._preparation_story_status(selection)
                ready, consecutive, start = self._story_readiness_counts(
                    selection.line_ids
                )
                continuity = _readiness_continuity(
                    ready, selection.line_count, consecutive, start
                )
                rows.append(
                    (
                        selection,
                        f"{ready}/{selection.line_count}",
                        continuity,
                        detail,
                    )
                )
            else:
                item = next(
                    (
                        self.stories.item(row)
                        for row in range(self.stories.count())
                        if self.stories.item(row).data(0, Qt.ItemDataRole.UserRole)
                        == selection.selection_id
                    ),
                    None,
                )
                if item is not None:
                    rows.append(
                        (
                            selection,
                            "-",
                            "",
                            "Readiness has not been reported yet. "
                            + str(item.data(0, Qt.ItemDataRole.UserRole + 4)),
                        )
                    )
        self._set_story_readiness_rows(rows)

    def _set_story_readiness_rows(
        self,
        rows: list[tuple[StorySelection, str, str, str]],
    ) -> None:
        selections = tuple(row[0] for row in rows)
        if selections != self._progress_story_selections:
            self._build_readiness_story_rows(selections)
        groups: dict[tuple[str, str], list[StorySelection]] = {}
        for selection, ready, continuity, detail in rows:
            item = self._progress_story_items[selection.selection_id]
            if (
                selection.parent_story_id is not None
                and selection.parent_story_title is not None
            ):
                groups.setdefault(
                    (selection.kind, selection.parent_story_id), []
                ).append(selection)
            self._set_readiness_item(
                item, _story_title(selection, grouped=True), ready, continuity, detail
            )
            item.setToolTip(0, _story_title(selection))
        for key, chapters in groups.items():
            self._update_readiness_story_group(
                self._progress_story_groups[key], chapters
            )
        visible = bool(rows)
        self.progress_story_readiness_label.setVisible(visible)
        self.progress_story_readiness.setVisible(visible)

    def _build_readiness_story_rows(
        self, selections: tuple[StorySelection, ...]
    ) -> None:
        self.progress_story_readiness.clear()
        self._progress_story_items.clear()
        self._progress_story_groups.clear()
        for selection in selections:
            parent = None
            if (
                selection.parent_story_id is not None
                and selection.parent_story_title is not None
            ):
                key = (selection.kind, selection.parent_story_id)
                parent = self._progress_story_groups.get(key)
                if parent is None:
                    parent = QTreeWidgetItem(self.progress_story_readiness)
                    parent.setText(0, selection.parent_story_title)
                    font = parent.font(0)
                    font.setBold(True)
                    parent.setFont(0, font)
                    self._progress_story_groups[key] = parent
            item = QTreeWidgetItem(
                parent if parent is not None else self.progress_story_readiness
            )
            self._progress_story_items[selection.selection_id] = item
        self._progress_story_selections = selections
        self.progress_story_readiness.setRootIsDecorated(
            bool(self._progress_story_groups)
        )

    def _update_readiness_story_group(
        self, item: QTreeWidgetItem, chapters: list[StorySelection]
    ) -> None:
        line_ids = tuple(
            dict.fromkeys(
                line_id for chapter in chapters for line_id in chapter.line_ids
            )
        )
        detail = "Readiness covers only the selected chapters. Expand to inspect each chapter."
        if self._pack_result is not None or self._progress_snapshot is not None:
            ready, consecutive, start = self._story_readiness_counts(line_ids)
            count = f"{ready}/{len(line_ids)}"
            continuity = _readiness_continuity(
                ready, len(line_ids), consecutive, start, grouped=True
            )
        else:
            count, continuity = "-", ""
            detail += " Readiness has not been reported yet."
        self._set_readiness_item(item, item.text(0), count, continuity, detail)

    @staticmethod
    def _set_readiness_item(
        item: QTreeWidgetItem, title: str, ready: str, continuity: str, detail: str
    ) -> None:
        for column, value in enumerate((title, ready, continuity)):
            item.setText(column, value)
            item.setToolTip(column, title if column == 0 else detail)
            item.setData(column, Qt.ItemDataRole.AccessibleDescriptionRole, detail)

    def _saved_story_status(
        self,
        selection_id: str,
        selection: StorySelection,
        saved_status: str | None,
        checked: StoryAudioCheck | None,
    ) -> tuple[str, str, StoryAudioCoverage | None]:
        if self._preparation_catalog_error is not None:
            return "attention", str(self._preparation_catalog_error), None
        status = "unchecked" if saved_status else "not_started"
        detail = (
            "saved preparation found; audio has not been checked yet"
            if saved_status
            else f"{selection.generation_lines} lines need speech"
        )
        if checked is None:
            return status, detail, None
        coverage, active, error = checked
        if error is not None:
            return "attention", str(error), coverage
        if active is not None and not active.missing:
            coverage = active
        assert coverage is not None
        status = "in_progress" if coverage.missing else "ready"
        if coverage.missing and not (coverage.generated or coverage.original):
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
            detail += "; active in Reading"
            warning = self._reading_override_reason(coverage)
            if warning:
                return "attention", detail + "; " + warning, coverage
        elif coverage.manifest:
            detail += "; not active in Reading"
        return status, detail, coverage

    def _can_start_reading(self) -> bool:
        if self.change_voices.isChecked():
            return False
        selected = self.selected_story_ids()
        return bool(selected) and all(
            checked is not None
            and checked[2] is None
            and checked[1] is not None
            and not checked[1].missing
            and not self._reading_override_reason(checked[1])
            for selection_id in selected
            for checked in (
                self._story_audio_checks.get(self._story_audio_key(selection_id)),
            )
        )

    def _saved_manifest_for_selection(self) -> Path | None:
        if self.change_voices.isChecked():
            return None
        manifests = set()
        for selection_id in self.selected_story_ids():
            checked = self._story_audio_checks.get(self._story_audio_key(selection_id))
            if (
                checked is None
                or checked[2] is not None
                or checked[0] is None
                or checked[0].missing
                or checked[0].manifest is None
            ):
                return None
            manifests.add(checked[0].manifest)
        return next(iter(manifests)) if len(manifests) == 1 else None

    def _load_saved_selection(
        self, content: GameContent, selected: tuple[str, ...], manifest: Path
    ) -> OfflinePackResult:
        result = load_saved_pack(manifest)
        inspector = StoryAudioInspector(content, self.job_store)
        for selection_id in selected:
            coverage = inspector.inspect(selection_id, imported_pack=result.imported)
            if coverage.missing:
                raise OfflinePackError(
                    "Saved audio no longer covers this selection. Prepare the missing stories again."
                )
        return result

    def _saved_pack_finished(self, result: object, error: Exception | None) -> None:
        self.activating_saved = False
        if self._close_after_voice_cancel:
            self.reject()
            return
        self._set_import_controls(True)
        if error is not None or not isinstance(result, OfflinePackResult):
            for selection_id in self.selected_story_ids():
                self._story_audio_checks[self._story_audio_key(selection_id)] = (
                    None,
                    None,
                    error or OfflinePackError("Invalid saved pack"),
                )
            self.selection_panel.show()
            self._set_resume_error(
                "Unable to use saved audio", error or "Invalid saved pack"
            )
            self._refresh_story_statuses()
            self._selection_changed()
            return
        self._pack_result = result
        self.accept()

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
                "Expand or collapse this type. Its checkbox selects every story "
                "in the type, including stories hidden by a filter.",
            )
            group.setExpanded(
                self._story_group_expansion.get(
                    (content.story_index_sha256, selection.kind), True
                )
            )
            self._story_groups[selection.kind] = group
        return group

    def _populate_stories(self, content: GameContent | None) -> None:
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
            resumed = None
            saved = None
            story_statuses = {}
            try:
                resumed = self.job_store.latest_for_content(content)
                story_statuses = self.job_store.story_statuses(content)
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
                set(resumed.selected_story_ids) if resumed else set(),
            )
            if self._preparation_catalog_error is None:
                self._story_selection_drafts[content.story_index_sha256] = set(
                    selected_ids
                )
            self._story_job_statuses = story_statuses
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
                            "Expand or collapse this story. Its checkbox selects all "
                            "stages, including stages hidden by a filter.",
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
            ready = sum(status == "ready" for status in story_statuses.values())
            message = (
                "Saved offline audio found. Story selection is remembered when you continue or close."
                if ready
                else "Previous selection restored. Continue resumes the same preparation."
                if resumed
                else "Your story selection is remembered when you continue or close."
            )
            self._set_selection_status(message, visible=False)
            self._set_phase_detail(message)
        else:
            self.selection_status.clear()
            self.resume_status.clear()
        self.stories.blockSignals(False)
        self._refresh_story_statuses()
        self._story_audio_changed()
        self._selection_changed()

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

    def _filter_stories(self, _value: object | None = None) -> None:
        query = self.story_search.text().strip().casefold()
        status = self.story_filter.currentData()
        filtered = bool(query) or status is not None
        content = self.current_content()
        filter_key = (content.story_index_sha256 if content else None, query, status)
        if filter_key != self._story_filter_key:
            self._filtered_story_group_expansion.clear()
            self._story_filter_key = filter_key
        shown = selected = hidden_selected = 0
        current_was_hidden = False

        def update_group(
            item: QTreeWidgetItem,
            leaves: list[QTreeWidgetItem],
            expansion_key: str,
            unit: str,
        ) -> None:
            matches = sum(not leaf.isHidden() for leaf in leaves)
            checked_count = sum(
                leaf.checkState(0) == Qt.CheckState.Checked for leaf in leaves
            )
            ready = sum(
                leaf.data(0, Qt.ItemDataRole.UserRole + 2) == "ready" for leaf in leaves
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
                if checked_count == len(leaves)
                else Qt.CheckState.PartiallyChecked
                if checked_count
                else Qt.CheckState.Unchecked,
            )
            item.setText(1, f"{ready}/{len(leaves)} ready")
            item.setToolTip(
                1,
                f"{ready} of {len(leaves)} {unit} ready; {checked_count} selected"
                + (f"; {matches} match filters" if filtered else ""),
            )

        with QSignalBlocker(self.stories):
            for row in range(self.stories.count()):
                item = self.stories.item(row)
                visible = query in item.data(0, Qt.ItemDataRole.UserRole + 1) and (
                    status is None
                    or status == item.data(0, Qt.ItemDataRole.UserRole + 2)
                )
                item.setHidden(not visible)
                checked = item.checkState(0) == Qt.CheckState.Checked
                shown += visible
                selected += checked
                hidden_selected += checked and not visible
            for kind, group in self._story_groups.items():
                for row in range(group.childCount()):
                    child = group.child(row)
                    assert child is not None
                    parent_id = child.data(0, Qt.ItemDataRole.UserRole + 6)
                    if isinstance(parent_id, str):
                        update_group(
                            child,
                            self.stories.story_descendants(child),
                            f"story:{kind}:{parent_id}",
                            "stages",
                        )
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
                current_was_hidden = True
        if current_was_hidden:
            self._story_audio_changed()
        self.story_filter_status.setText(
            (f"{shown}/{self.stories.count()} shown; " if filtered else "")
            + f"{selected} selected"
            + (f"; {hidden_selected} hidden by filters." if hidden_selected else ".")
            + (
                " Clear filters to see other stories."
                if not shown and self.stories.count()
                else ""
            )
        )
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
        self._update_story_expansion_toggle()

    def _selection_changed(self, _item: object | None = None) -> None:
        self.continue_button.show()
        if self._preparation_catalog_error is not None:
            message = f"Unable to restore offline preparation: {self._preparation_catalog_error}"
            self._set_selection_status(message)
            self._set_phase_detail("")
            self.summary.clear()
            self.continue_button.setEnabled(False)
            self.prepare_again.setEnabled(False)
            self._story_check_timer.stop()
            return
        content = self.current_content()
        selected = self.selected_story_ids()
        self.change_voices.setVisible(bool(selected))
        self._update_selection_options()
        previously_selected = (
            self._story_selection_drafts.get(content.story_index_sha256, set())
            if content is not None
            else set()
        )
        if content is not None:
            self._remember_story_selection(content, selected)
        self._filter_stories()
        if self._checking_story is not None and any(
            value in previously_selected and value not in selected
            for value in self._checking_story_ids
        ):
            self._cancel_story_audio_check()
        self._story_check_timer.start(0)
        can_read = self._can_start_reading()
        saved_manifest = self._saved_manifest_for_selection()
        self.prepare_again.setVisible(
            can_read
            and not self.selection_panel.isHidden()
            and self._pack_result is None
            and not self._awaiting_voice_confirmation
        )
        self.prepare_again.setEnabled(
            bool(selected)
            and not self._voice_editor_open
            and not self.has_pending_work()
            and self._generation_engine_available()
        )
        if self._pack_result is None and not self._awaiting_voice_confirmation:
            self.continue_button.setText(
                self._selection_action_label(selected, can_read, saved_manifest)
            )
            set_action_icon(
                self.continue_button,
                "play" if can_read else "check" if saved_manifest else "wand-sparkles",
            )
        if self._show_selection_blocker(content, selected, can_read, saved_manifest):
            return
        assert content is not None
        self._show_selection_summary(content, selected, can_read, saved_manifest)
        self.continue_button.setEnabled(not self._voice_editor_open)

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
    ) -> str:
        if can_read:
            return "Start reading"
        if saved_manifest is not None:
            return "Use prepared audio"
        if any(
            self.stories.item(row).checkState(0) == Qt.CheckState.Checked
            and self.stories.item(row).data(0, Qt.ItemDataRole.UserRole + 2)
            != "not_started"
            for row in range(self.stories.count())
        ):
            return "Continue preparation"
        if not selected:
            return "Choose a story"
        return (
            "Prepare selected story"
            if len(selected) == 1
            else f"Prepare {len(selected)} stories"
        )

    def _show_selection_blocker(
        self,
        content: GameContent | None,
        selected: tuple[str, ...],
        can_read: bool,
        saved_manifest: Path | None,
    ) -> bool:
        if content is None:
            self.continue_button.hide()
            set_labeled_text(
                self.story_context,
                (("Stories", "Select the stories you want to read."),),
            )
            self.story_context.setToolTip("")
            set_labeled_text(
                self.summary,
                (("Preparation", "Choose or import game content to continue."),),
            )
            self.continue_button.setEnabled(False)
            return True
        if not selected:
            set_labeled_text(self.story_context, (("Stories", "No stories selected."),))
            self.story_context.setToolTip("")
            set_labeled_text(
                self.summary,
                (("Preparation", "Select at least one story, stage, or chapter."),),
            )
            self.continue_button.setEnabled(False)
            return True
        if (
            not can_read
            and saved_manifest is None
            and not self._generation_engine_available()
        ):
            set_labeled_text(
                self.summary,
                (
                    (
                        "Preparation",
                        "A speech model is required to generate story audio."
                        if self.settings.offline_speech_backend != "coqui-xtts"
                        or self.settings.xtts_terms_accepted
                        else "Accept the XTTS model terms in Settings before preparing stories.",
                    ),
                ),
            )
            self._reveal_selection_option(self.selection_details_toggle, self.summary)
            self.continue_button.setEnabled(False)
            return True
        return False

    def _append_saved_audio_summary(
        self, selected: tuple[str, ...], summary_rows: list[tuple[str, str]]
    ) -> None:
        saved = original = remaining = checked_count = 0
        for selection_id in selected:
            result = self._story_audio_checks.get(self._story_audio_key(selection_id))
            if result is None or result[2] is not None:
                continue
            coverage = result[0]
            if coverage is None:
                continue
            saved += coverage.generated
            original += coverage.original
            remaining += coverage.missing + coverage.live
            checked_count += 1
        if checked_count:
            summary_rows.insert(
                1,
                ("Saved audio", f"{saved} recordings; {original} original game lines"),
            )
            summary_rows.insert(
                2,
                (
                    "To prepare" if checked_count == len(selected) else "Audio check",
                    f"{remaining} lines; selected voices are checked before generation"
                    if checked_count == len(selected)
                    else f"{checked_count} of {len(selected)} stories checked; checking the rest...",
                ),
            )
        elif self._checking_story is not None:
            summary_rows[1] = (
                "Audio check",
                "Checking saved recordings; remaining work is not known yet",
            )

    def _show_selection_summary(
        self,
        content: GameContent,
        selected: tuple[str, ...],
        can_read: bool,
        saved_manifest: Path | None,
    ) -> None:
        estimate = estimate_preparation(content, selected)
        titles = [
            _story_title(item)
            for item in content.selections
            if item.selection_id in selected
        ]
        set_labeled_text(
            self.story_context,
            (
                ("Source", content.display_name),
                (
                    "Stories",
                    ", ".join(titles[:3])
                    + (f" and {len(titles) - 3} more" if len(titles) > 3 else ""),
                ),
            ),
        )
        self.story_context.setToolTip("\n".join(titles))
        disk_megabytes = max(1, round(estimate.estimated_disk_bytes / 1_000_000))
        summary_rows = [
            (
                "Selected",
                f"{len(selected)} stor{'y' if len(selected) == 1 else 'ies'}; "
                f"{estimate.selected_lines} dialogue lines",
            ),
            (
                "Audio",
                f"{estimate.original_audio_lines} original game lines; "
                f"{estimate.generation_lines} spoken lines across about "
                f"{estimate.speaker_count} voices. Saved recordings are checked in the background",
            ),
            (
                "Storage",
                f"About {disk_megabytes} MB for the full selection; saved recordings can be reused",
            ),
        ]
        self._append_saved_audio_summary(selected, summary_rows)
        if self.change_voices.isChecked():
            summary_rows.append(
                (
                    "Voice re-match",
                    "Continuing once clears saved character choices for these "
                    "selected stories and runs automatic matching again. The "
                    "Narrator and characters used only by other stories stay unchanged. "
                    "A character shared with another story gets the same new default "
                    "there for future preparation; existing recordings stay unchanged.",
                )
            )
        if can_read:
            live_count = sum(
                cast(
                    StoryAudioCoverage,
                    self._story_audio_checks[self._story_audio_key(value)][1],
                ).live
                for value in selected
            )
            summary_rows = [
                (
                    "Ready",
                    "Selected stories are ready in the active Reading pack. "
                    + (
                        f"{live_count} lines use live speech; reading setup checks that voice. "
                        if live_count
                        else ""
                    )
                    + "Start reading to open the game reading setup.",
                )
            ]
        elif saved_manifest is not None:
            summary_rows = [
                (
                    "Ready",
                    "Use the saved recordings for these stories without generating them again. This restores the recorded voice routes for these roles. Reading setup will check any required live voice.",
                )
            ]
        for selection_id in selected:
            checked = self._story_audio_checks.get(self._story_audio_key(selection_id))
            if checked is not None and checked[2] is not None:
                summary_rows.append(
                    (
                        "Saved audio needs attention",
                        f"{checked[2]}. Prepare this story again to repair its audio.",
                    )
                )
                break
        if not self.prepare_again.isHidden():
            summary_rows.append(
                (
                    "Prepare again",
                    "Existing recordings keep their recorded voice and model. Current "
                    "defaults apply only to checked stories; matching recordings and "
                    "other stories are kept.",
                )
            )
        set_labeled_text(self.summary, summary_rows)
        if self.change_voices.isChecked() or any(
            label == "Saved audio needs attention" for label, _detail in summary_rows
        ):
            self.selection_details_toggle.setChecked(True)
        self.prepare_again.setToolTip("Prepare again: " + ", ".join(titles))

    def _prepare_again_requested(self) -> None:
        self._story_action("prepare-again")
        if self._voice_editor_open or self._preparation_catalog_error is not None:
            return
        if self.has_pending_work() or not self._save_story_selection_drafts():
            return
        self._save_selection()

    def _continue_requested(self) -> None:
        self._story_action("continue")
        if self._voice_editor_open or self._preparation_catalog_error is not None:
            return
        if not self._save_story_selection_drafts():
            return
        if self.has_pending_work():
            return
        self._cancel_story_audio_check()
        if self._pack_result is None and self._can_start_reading():
            self.readingRequested.emit(False)
            return
        manifest = self._saved_manifest_for_selection()
        if (
            manifest is not None
            and self._pack_result is None
            and not self._awaiting_voice_confirmation
        ):
            self.activating_saved = True
            self._close_after_voice_cancel = False
            self._set_import_controls(False)
            self._show_waiting_phase(
                "Checking saved audio",
                "Validating the saved pack before activation...",
                "Cancellation leaves the saved audio and current reading setup unchanged.",
            )
            self.cancel_button.setEnabled(True)
            self.saved_pack_runner.start(
                self._load_saved_selection,
                self.current_content(),
                self.selected_story_ids(),
                manifest,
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
            self.accept()
            return
        if self._awaiting_voice_confirmation:
            self._confirm_voice_plan()
            return
        if not self._generation_engine_available():
            self._selection_changed()
            return
        self._reuse_voice_confirmation = (
            reuse_confirmation and not self.change_voices.isChecked()
        )
        self._stale_job_retry_attempted = False
        self._cancel_story_audio_check()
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
        self._story_job_statuses = self.job_store.story_statuses(content)
        for selection_id in self._job.selected_story_ids:
            self._story_audio_checks.pop(self._story_audio_key(selection_id), None)
        self.planning_voices = True
        self._pending_voice_rematch = self.change_voices.isChecked()
        self._semantic_preparation_enabled = (
            content.provider_id == self.importer.provider_id
            and content.game == self.importer.display_name
        )
        self.step.setText("Step 2 of 4 - Choose and confirm voices")
        self.replanning_voice_decisions = False
        self._close_after_voice_cancel = False
        self.voice_cancel_event.clear()
        self._set_import_controls(False)
        self.selection_panel.setVisible(False)
        self.cancel_button.setText("Cancel voice matching")
        self.cancel_button.setEnabled(True)
        self._show_waiting_phase(
            "Checking saved preparation",
            "Checking saved story analysis and voice choices...",
            "Cancel stops voice matching and closes this window. Reopen it to "
            "reuse the saved story selection.",
        )
        self._record_story_stage(
            "preparation-preflight",
            outcome="complete",
            elapsed_ms=(monotonic() - started) * 1000,
        )
        self._queue_voice_plan(
            self._job, self._pending_voice_rematch, self._semantic_preparation_enabled
        )

    def _queue_voice_plan(
        self,
        job: PregenerationJob | None,
        ignore_decisions: bool = False,
        semantic_enabled: bool = False,
    ) -> None:
        queued_at = monotonic()
        self._record_story_stage("preparation-queued", outcome="queued")
        self.voice_runner.start(
            self._create_voice_plan,
            job,
            ignore_decisions,
            semantic_enabled,
            queued_at=queued_at,
        )

    def _create_voice_plan(
        self,
        job: PregenerationJob,
        ignore_decisions: bool = False,
        semantic_enabled: bool = False,
        *,
        queued_at: float | None = None,
    ) -> VoicePlan | _SemanticVoicePlan:
        self._record_story_stage(
            "preparation-worker",
            outcome="started",
            elapsed_ms=(monotonic() - queued_at) * 1000 if queued_at is not None else 0,
        )
        self._record_story_stage("selected-job-preparation", outcome="started")
        selected_started = monotonic()
        started, cpu_started = monotonic(), process_time()
        settings = resolve_pregeneration_settings(self.settings)
        job, selected_content = self._prepare_selected_voice_job(job)
        self._record_story_stage(
            "selected-job-preparation",
            outcome="complete",
            elapsed_ms=(monotonic() - selected_started) * 1000,
        )
        if semantic_enabled or source_audio_semantics_need_migration(
            selected_content.story_index
        ):
            try:
                semantic_content = self.importer.prepare_source_audio_semantics(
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
            if semantic_content is not None:
                selected_content = semantic_content
                job = self.job_store.create_or_resume(
                    semantic_content, job.selected_story_ids
                )
        self.decoderProgress.emit("Matching character voices...")
        self.voice_plan_store.validate_saved_voice_access(job, settings)
        if self._prepared_voice_job != job.job_id:
            self._prepared_voice_manifest = None
            self._prepared_voice_job = job.job_id
        manifest = self._prepared_voice_manifest
        if manifest is not None and not player_voice_catalog_is_current(
            manifest, speech_backend=settings.speech_backend
        ):
            manifest = None
            self._prepared_voice_manifest = None
        if manifest is None:
            try:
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
            manifest = (
                manifest
                or self.settings.voice_manifest
                or find_default_voice_manifest()
            )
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
            manifest_path=manifest,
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
        return _SemanticVoicePlan(plan, job, selected_content)

    def _prepare_selected_voice_job(
        self, job: PregenerationJob
    ) -> tuple[PregenerationJob, GameContent]:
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
        return job, content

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
        if self.planning_voices and not self._close_after_voice_cancel:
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
            or not self.planning_voices
            or self._close_after_voice_cancel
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
        self.planning_voices = False
        self._voice_progress_started_at = None
        self.progress_timer.stop()
        self._set_progress_timing("")
        if self._recover_stale_voice_job(error):
            return
        if isinstance(plan, _SemanticVoicePlan):
            self._job = plan.job
            self._story_selection_drafts[plan.job.catalog_story_index_sha256] = set(
                plan.job.selected_story_ids
            )
            plan = plan.plan
        error = self._voice_plan_completion_error(plan, error)
        if self._show_voice_plan_error(error):
            return
        assert _is_voice_plan_result(plan)
        self._stale_job_retry_attempted = False
        previous = self._voice_plan_before_edit or self._voice_plan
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
        self.replanning_voice_decisions = False
        if (
            plan.synthesis_backend not in {"pocket-tts", "zonos3-mini"}
            and any(group.route == "narrator" for group in plan.groups)
            and self.voice_library.binding("Narrator") is None
        ):
            self._changes_rows = ()
            self._show_voice_confirmation(plan)
            self.voice_confirmation_status.setText(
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
            or self._close_after_voice_cancel
            or self._stale_job_retry_attempted
            or not _story_index_was_replaced(error)
        ):
            return False
        self._stale_job_retry_attempted = True
        self._recovering_stale_job = True
        self.planning_voices = True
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
        if error is not None or self._close_after_voice_cancel:
            restore_error = self._restore_provisional_bindings()
            if restore_error is not None:
                self._close_after_voice_cancel = False
                error = PregenerationVoiceError(
                    "Voice matching stopped, but the previous voice choices could "
                    f"not be restored: {restore_error}"
                )
        else:
            self._provisional_binding_rollback = None
            if self._pending_voice_rematch:
                with QSignalBlocker(self.change_voices):
                    self.change_voices.setChecked(False)
        self._pending_voice_rematch = False
        return error

    def _show_voice_plan_error(self, error: Exception | None) -> bool:
        if self._close_after_voice_cancel:
            self.reject()
            return True
        if error is None:
            return False
        self._awaiting_voice_confirmation = False
        self._update_pocket_setup_visibility()
        self.cancel_button.setText("Cancel")
        self.cancel_button.setEnabled(True)
        self._set_progress_visible(False)
        self.content_scroll.hide()
        self.voice_confirmation.hide()
        self.selection_panel.setVisible(True)
        self.step.setText("Step 1 of 4 - Choose stories")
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

    def _replan_voice_choices(self) -> None:
        self.replanning_voice_decisions = True
        self.planning_voices = True
        self.voice_confirmation.hide()
        self.cancel_button.setText("Cancel voice matching")
        self.cancel_button.setEnabled(True)
        self._show_waiting_phase(
            "Applying voice choices",
            "Applying your saved voice choices...",
            "Cancel stops voice matching and closes this window. Reopen it to "
            "reuse the saved choices.",
        )
        self._queue_voice_plan(self._job)

    def _start_generation_input(self, plan: VoicePlan) -> None:
        self.preparing_inputs = True
        self._generation_input = None
        self.failures_panel.set_input(None)
        self.sequence_runner.cancel()
        self._prepared_sequence_result = None
        self._set_import_controls(False)
        self.cancel_button.setText("Cancel preparation")
        show_confirmation = not self._generate_after_input and not (
            self._reuse_voice_confirmation
            and self._job is not None
            and self.input_store.has_saved_confirmation(self._job)
        )
        if show_confirmation:
            self._changes_rows = self._voice_change_rows
            self._preparation_changes = None
            self.progress_phase.setText("Checking saved audio")
            self._set_phase_detail("Checking recordings with the selected voices.")
        else:
            self._show_waiting_phase(
                "Checking saved audio",
                "Checking recordings with the selected voices. Saved audio is kept.",
                "Cancel stops preparation and closes this window. Reopen it and choose "
                "Continue to resume from the saved selection and voice choices.",
            )
            if self._changes_rows:
                set_labeled_text(
                    self.progress_counts,
                    (
                        *self._changes_rows,
                        ("Status", "Rechecking for the selected voices..."),
                    ),
                )
                self.progress_counts.show()
        self.input_runner.start(
            self._prepare_input_with_changes,
            self._job,
            plan,
        )
        if show_confirmation and self.preparing_inputs:
            self._show_voice_confirmation(plan)

    def _prepare_input_with_changes(
        self, job: PregenerationJob, plan: VoicePlan
    ) -> tuple[
        PregenerationInput, OfflinePreparationChanges, GenerationResourceEstimate | None
    ]:
        started, cpu_started = monotonic(), process_time()
        prepared = self.input_store.materialize(
            job, plan, cancellation=self.voice_cancel_event
        )
        record_background_operation(
            "pregeneration-acceptance-materialize",
            (monotonic() - started) * 1000,
            "complete",
            cpu_ms=(process_time() - cpu_started) * 1000,
        )
        started, cpu_started = monotonic(), process_time()
        changes = self.publisher.inspect_changes(job, prepared, self.voice_cancel_event)
        record_background_operation(
            "pregeneration-acceptance-inspect-changes",
            (monotonic() - started) * 1000,
            "complete",
            cpu_ms=(process_time() - cpu_started) * 1000,
        )
        started, cpu_started = monotonic(), process_time()
        resources = (
            estimate_generation_resources(prepared)
            if isinstance(prepared, PregenerationInput)
            else None
        )
        record_background_operation(
            "pregeneration-acceptance-resource-estimate",
            (monotonic() - started) * 1000,
            "complete",
            cpu_ms=(process_time() - cpu_started) * 1000,
        )
        return prepared, changes, resources

    def _generation_input_finished(
        self, prepared: object, error: Exception | None
    ) -> None:
        generate_after_input = self._generate_after_input
        self._generate_after_input = False
        self.preparing_inputs = False
        if self._finish_preparation_ui():
            return
        if error is None and not _is_generation_input_result(prepared):
            error = TypeError("Offline preparation returned an invalid input")
        if self._recover_stale_voice_job(error):
            return
        if error is not None:
            self._awaiting_voice_confirmation = False
            self.voice_confirmation.hide()
            self.selection_panel.setVisible(True)
            self._preparation_paused("Preparation paused", error)
            self.progress_cancel_consequence.setText(
                "Choose Continue to retry from the saved selection."
            )
            if isinstance(error, PregenerationQueueCancelled):
                if self._close_after_voice_cancel:
                    self.reject()
                else:
                    self._set_phase_detail("Offline preparation cancelled.")
                return
            self._set_resume_error("Unable to prepare generation", error)
            return
        assert _is_generation_input_result(prepared)
        self._generation_input, changes, resources = prepared
        self._preparation_changes = changes
        self._prepared_original_audio_lines = changes.original
        self._start_prepared_sequence(self._generation_input)
        assert self._job is not None
        self._changes_rows = (
            *self._voice_change_rows,
            (
                "Reuse",
                f"{changes.reused} saved recordings; {changes.original} original game lines",
            ),
            (
                "To generate",
                f"{changes.new + changes.failed} lines "
                f"({changes.failed} previously failed)",
            ),
            (
                "Existing live fallback",
                f"{changes.live_fallbacks} lines; {changes.omissions} omissions",
            ),
            (
                "On activation",
                f"{changes.replacement_candidates} recordings may be replaced; "
                f"{changes.preserved} in other stories stay."
                + (
                    " This switches to a different story pack."
                    if changes.switches_pack
                    else ""
                ),
            ),
        )
        if resources is not None:
            set_labeled_text(
                self.summary,
                (
                    ("Selected", f"{self._job.estimate.selected_lines} dialogue lines"),
                    (
                        "Remaining work",
                        f"{resources.remaining_items} lines; saved results are reused",
                    ),
                    (
                        "Additional WAV storage",
                        f"roughly {max(1, (resources.remaining_disk_bytes + 999_999) // 1_000_000)} MB; saved recordings are shared with the final pack"
                        if resources.remaining_items
                        else "No new speech to generate; final publication may still need temporary space",
                    ),
                    (
                        "Time",
                        "Estimated after generation starts; first-time model setup and final checks take additional time.",
                    ),
                ),
            )
        self.change_summary.setToolTip(
            "New work may hit the synthesis cache. Final fallback counts depend on generation. "
            "Replacement counts identify existing recordings not proven reusable with these choices."
        )
        self._set_import_controls(False)
        assert self._voice_plan is not None
        if generate_after_input or (
            self._reuse_voice_confirmation
            and self.input_store.was_confirmed(self._generation_input)
        ):
            self._start_generation()
            return
        if self._awaiting_voice_confirmation:
            self.work_summary.setText(self.summary.text())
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
        except (OSError, ValueError, PregenerationQueueError) as error:
            logging.getLogger(__name__).exception("Unable to save voice confirmation")
            assert self._voice_plan is not None
            self._show_voice_confirmation(self._voice_plan)
            self.voice_confirmation_status.setText(
                f"Unable to save voice confirmation: {error}"
            )
            return
        self.step.setText("Step 3 of 4 - Generate and check audio")
        self.summary_voice_preview.close()
        self._stop_narrator_reference()
        self.generating = True
        self._set_import_controls(False)
        self.cancel_button.setText("Cancel generation")
        self.cancel_button.setEnabled(True)
        self._start_generation_progress()
        self.generation_runner.start(
            self.recovery.generate_and_recover,
            self._generation_input,
            self._voice_plan,
            self.voice_cancel_event,
        )

    def _start_prepared_sequence(self, generation_input: PregenerationInput) -> None:
        """Best-effort plan preparation never delays audio generation."""
        if self._job is None or self._job.provider_id != self.importer.provider_id:
            return
        self.sequence_runner.start(
            _prepare_runtime_sequence,
            generation_input,
            self.voice_cancel_event,
        )

    def _prepared_sequence_finished(
        self, result: object, error: Exception | None
    ) -> None:
        if self._close_after_voice_cancel and not self.has_pending_work():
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
        self.generating = False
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
                "Finished lines remain saved. Choose Continue to generate only "
                "unfinished lines, or Close to resume later."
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
        self._render_generation_result(result)
        if result.failed < 1:
            self.progress_timer.stop()
            self._start_publication(result)
            return
        self.recovering = True
        self._set_import_controls(False)
        self.cancel_button.setText("Cancel automatic recovery")
        self.cancel_button.setEnabled(True)
        self._show_waiting_phase(
            "Recovering failed lines",
            "",
            "Cancel stops recovery and closes this window. Finished lines remain "
            "saved; reopen and choose Continue to retry unfinished lines.",
        )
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
        self.recovering = False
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
                "Finished lines remain saved. Choose Continue to retry unfinished "
                "lines, or Close to resume later."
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
        if result.remaining_failed:
            ready = max(0, self._generation_input.ready_items - result.remaining_failed)
            self.progress_bar.setValue(ready)
            self.progress_bar.setFormat(
                f"{ready} of {self._generation_input.ready_items} ready"
            )
            self.selection_panel.setVisible(True)
            self._preparation_paused(
                "Automatic recovery paused",
                "Some lines still need safe automatic repair. Continue preparation to retry.",
            )
            self.progress_cancel_consequence.setText(
                "Prepared lines remain saved. Choose Continue to retry only the "
                "unfinished lines, or Close to resume later."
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
        self.publishing_pack = True
        self._set_import_controls(False)
        self.cancel_button.setText("Cancel final save")
        self.cancel_button.setEnabled(True)
        self._show_waiting_phase(
            "Saving offline pack",
            "Creating and checking your offline game pack...",
            "Cancel stops the final save and closes this window. Prepared lines stay "
            "saved; reopen and choose Continue to retry the pack save.",
        )
        self.publication_runner.start(
            self.publisher.publish,
            self._job,
            self._generation_input,
            generation_result,
            self.voice_cancel_event,
            sequence.plan,
            sequence.reason,
        )

    def _publication_finished(self, result: object, error: Exception | None) -> None:
        self.publishing_pack = False
        if self._finish_preparation_ui():
            return
        if error is None and not isinstance(result, OfflinePackResult):
            error = TypeError("Offline pack save returned an invalid result")
        if error is not None:
            self.selection_panel.setVisible(True)
            self._preparation_paused("Final save paused", error)
            self.progress_cancel_consequence.setText(
                "Prepared lines remain saved. Choose Continue preparation to retry "
                "the final save, or Close to resume later."
            )
            if isinstance(error, OfflineGenerationCancelled):
                self._set_phase_detail(
                    "Final save cancelled. Continue later to reuse prepared lines."
                )
                return
            self._set_resume_error("Unable to create offline game pack", error)
            return
        assert isinstance(result, OfflinePackResult)
        self._pack_result = result
        status_error = None
        try:
            assert self._job is not None
            self._job = self.job_store.mark_prepared(self._job)
            self._populate_stories(self.current_content())
        except (OSError, PregenerationSetupError) as error:
            status_error = error
        self._show_final_handoff(
            original=self._prepared_original_audio_lines,
            approved=result.approved,
            live_fallbacks=result.live_fallbacks,
            story_lines=result.story_lines,
            omissions=result.omissions,
        )
        if status_error is not None:
            notice = self._saved_sequence_notice()
            self._set_phase_detail(
                "Offline audio was saved, but its story status could not be updated: "
                f"{status_error}" + (" " + notice if notice else "")
            )

    def _import_finished(self, content: object, error: Exception | None) -> None:
        self._record_story_stage(
            "import-received", outcome="failed" if error else "complete"
        )
        self.importing = False
        was_automatic = self._automatic_import
        self._automatic_import = False
        self._set_discovery_loading(False)
        self.discovery_progress.setRange(0, 0)
        self.discovery_progress.setAccessibleName("Finding local game content")
        self.discovery_message.setText("Finding local stories...")
        if self._close_after_voice_cancel:
            self._show_source_status("Game import cancelled.")
            self.reject()
            return
        self.cancel_button.setText("Cancel")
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
        self.check_story_audio.setEnabled(
            enabled
            and self._preparation_catalog_error is None
            and self.stories.current_story_item() is not None
            and not self.coverage_runner.active
        )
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
        self.change_voices.setEnabled(can_change)
        self.prepare_again.setEnabled(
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
            and not self._awaiting_voice_confirmation
        ):
            self._selection_changed()

    def _pending_preparation_stage(
        self, *, include_sequence: bool = False
    ) -> str | None:
        for active, label in (
            (self.recovering, "automatic recovery"),
            (self.publishing_pack, "final save"),
            (self.generating, "generation"),
            (self.preparing_inputs, "offline preparation"),
            (
                include_sequence and self.sequence_runner.active,
                "playback sequence preparation",
            ),
            (self.planning_voices, "voice matching"),
        ):
            if active:
                return label
        return None

    def _finish_preparation_ui(self) -> bool:
        self.cancel_button.setText("Cancel")
        self.cancel_button.setEnabled(True)
        self._set_import_controls(True)
        if self._close_after_voice_cancel:
            self.reject()
            return True
        return False

    def _cancel_or_reject(self) -> None:
        self._stop_generation_progress()
        if self.activating_saved:
            self.saved_pack_runner.cancel()
            self.activating_saved = False
            self.reject()
            return
        stage = self._pending_preparation_stage(include_sequence=True)
        if stage is not None:
            self._close_after_voice_cancel = True
            self.voice_cancel_event.set()
            self.cancel_button.setEnabled(False)
            self.play_ready_button.setEnabled(False)
            self.progress_phase.setText(f"Cancelling {stage}...")
            if self._awaiting_voice_confirmation:
                self.voice_confirmation_status.setText(f"Cancelling {stage}...")
            self._set_phase_detail("")
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat("")
            self._emit_task_progress()
            return
        if not self.importing:
            self.reject()
            return
        self.import_cancel_event.set()
        self._close_after_voice_cancel = True
        self.cancel_button.setEnabled(False)
        self.discovery_message.setText("Cancelling game import...")
        self._show_source_status("Cancelling game import...")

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
        self._cancel_story_audio_check()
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
        self._close_after_voice_cancel = False
        if not self._confirm_selection_close():
            return
        self._stop_generation_progress()
        self.discovery_runner.cancel()
        self._cancel_story_audio_check()
        self.saved_pack_runner.cancel()
        self.progress_timer.stop()
        self.audition_service.close()
        if self._owns_importer:
            self.importer.close()
        super().done(result)

    def _confirm_selection_close(self) -> bool:
        if not self._save_story_selection_drafts():
            choice = QMessageBox.question(
                self,
                "Story selection was not saved",
                self.selection_status.text()
                + "\nDiscard these checkbox changes and close? Existing recordings and preparation progress are unchanged.",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if choice != QMessageBox.StandardButton.Discard:
                return False
            self._unsaved_story_selections.clear()
        return True

    def has_pending_work(self) -> bool:
        return (
            self.importing
            or self.activating_saved
            or self._pending_preparation_stage() is not None
        )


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


def _story_count_label(content: GameContent) -> str:
    count = len(
        {
            (selection.kind, selection.parent_story_id or selection.selection_id)
            for selection in content.selections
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


def _is_story_audio_result(
    value: object,
) -> TypeGuard[tuple[StoryAudioCoverage | None, StoryAudioCoverage | None]]:
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and any(isinstance(item, StoryAudioCoverage) for item in value)
        and all(item is None or isinstance(item, StoryAudioCoverage) for item in value)
    )


def _is_generation_input_result(
    value: object,
) -> TypeGuard[
    tuple[
        PregenerationInput,
        OfflinePreparationChanges,
        GenerationResourceEstimate | None,
    ]
]:
    return (
        isinstance(value, tuple)
        and len(value) == 3
        and isinstance(value[0], PregenerationInput)
        and isinstance(value[1], OfflinePreparationChanges)
        and (value[2] is None or isinstance(value[2], GenerationResourceEstimate))
    )


def _is_voice_plan_result(value: object) -> TypeGuard[VoicePlan]:
    return isinstance(value, VoicePlan)
