"""Guided player UI for selecting content to prepare for offline speech."""

import logging
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from threading import Event
from time import monotonic
from typing import TypeGuard, cast

from PySide6.QtCore import QPoint, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QKeyEvent, QShowEvent
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGroupBox,
    QInputDialog,
    QLabel,
    QLayout,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from vntts.action_icons import set_action_icon
from vntts.application_directories import get_local_data_directory
from vntts.async_ui import LatestTaskRunner
from vntts.audio.ui.button import set_playback_button_state
from vntts.audio.ui.player import QtPcmPlayer
from vntts.content_revision import reusable_file_signature
from vntts.document_identity import sha256_file
from vntts.game_audio_decoder import DecoderSetupRequired, confirm_decoder_setup
from vntts.game_content_importer import (
    GameContentImportCancelled,
    Reverse1999GameImporter,
)
from vntts.game_narrator import load_original_reference, narrator_preview_plan
from vntts.generation_database import state_path as generation_state_path
from vntts.model_download_ui import ModelSetup
from vntts.person_link_suggestions import PersonLinkSuggestion
from vntts.pregeneration.contract import (
    OfflineGenerationCancelled,
    OfflineGenerationResult,
)
from vntts.pregeneration.jobs.audio_index import (
    StoryAudioIndex,
    StoryAudioState,
    record_publication,
)
from vntts.pregeneration.jobs.failures import PreparationFailure
from vntts.pregeneration.jobs.generation import (
    OfflineGenerationProgress,
    OfflineGenerationWorker,
    runtime_generation_state_path,
)
from vntts.pregeneration.jobs.pack import (
    OfflinePackError,
    OfflinePackPublisher,
    OfflinePackResult,
    OfflinePreparationChanges,
    StoryAudioCoverage,
)
from vntts.pregeneration.jobs.pipeline import GenerationPipeline
from vntts.pregeneration.jobs.planning import PlannedVoices, VoicePlanner, review_scope
from vntts.pregeneration.jobs.queue import (
    PregenerationInput,
    PregenerationInputStore,
    PregenerationQueueCancelled,
    PregenerationQueueError,
)
from vntts.pregeneration.jobs.recovery import (
    OfflineRecoveryResult,
    OfflineRecoveryWorker,
)
from vntts.pregeneration.jobs.restoration import (
    SavedGenerationResults,
    StorySelections,
    load_saved_selection,
    refresh_story_job,
)
from vntts.pregeneration.jobs.retakes import StoryRetakeError, generate_story_retakes
from vntts.pregeneration.jobs.sequence import prepare_runtime_sequence
from vntts.pregeneration.jobs.setup import (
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
from vntts.pregeneration.jobs.voices import (
    PregenerationVoiceCancelled,
    PregenerationVoiceError,
    VoiceCandidate,
    VoiceDecisionStore,
    VoiceGroup,
    VoicePlan,
    VoicePlanStore,
    pregeneration_narrator_source_id,
    resolve_pregeneration_settings,
    voice_catalog_for_manifest,
)
from vntts.pregeneration.playback.audition import COMPARISON_PREVIEW_TEXT
from vntts.pregeneration.playback.reference_qualification import (
    ReferencePreviewer,
    qualify_for_planning,
)
from vntts.pregeneration.state import (
    PreparationStage,
    PreparationState,
    StopAction,
    StopDestination,
)
from vntts.pregeneration.ui.audition import (
    _preview_service_factory,
    _VoiceAuditionPreviewer,
)
from vntts.pregeneration.ui.confirmation import VoiceConfirmationPanel
from vntts.pregeneration.ui.library import StorySelectionPanel
from vntts.pregeneration.ui.progress import GenerationProgressPanel, StoryReadiness
from vntts.pregeneration.ui.selection import story_count_label, story_title
from vntts.pregeneration.ui.voice_preview import StoryVoicePreview
from vntts.pregeneration.ui.voice_routes import VoiceRouteRow
from vntts.preview_content_advisor import PreviewContentAdvisor
from vntts.reading.sequence.status import (
    PreparedSequenceResult,
    SequenceUnavailableReason,
)
from vntts.release_backends import speech_model_profile, speech_model_selection
from vntts.role_portrait import role_portraits
from vntts.settings import AppSettings, restart_required_setting_changes
from vntts.source_audio_progress import SourceAudioProgress
from vntts.speech.backends.pocket.model import pocket_model_ready
from vntts.speech.presentation import (
    speech_configuration_label,
    speech_configuration_rows,
    speech_model_label,
)
from vntts.support import record_game_import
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
    is_narrator,
    normalize_character_name,
    remember_voice_binding,
    voice_binding_label,
    voice_binding_matches_references,
    voice_binding_source_id,
    voice_source_label,
)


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
        self.publisher = publisher or OfflinePackPublisher(
            base_pack=base_pack or settings.game_pack
        )
        self.generation = GenerationPipeline(
            self.job_store,
            self.input_store,
            recovery or OfflineRecoveryWorker(self.generator),
            self.publisher,
        )
        self._owns_importer = importer is None
        self.importer = importer or Reverse1999GameImporter()
        self.game_narrator_chooser = game_narrator_chooser
        self._initialize_task_runners(audition_service, preview_player, thread_pool)
        self._initialize_state()
        self.readingLineObserved.connect(self._reading_line_observed)
        self._configure_window()
        self.selection_panel = StorySelectionPanel(self.model_setup)
        self._connect_story_selection()
        self.progress_panel = GenerationProgressPanel(
            self.progress_runner.thread_pool, self._full_generation_details
        )
        self._connect_progress()
        self.voice_confirmation = VoiceConfirmationPanel(
            uses_chooser=self.game_narrator_chooser is not None
        )
        self._connect_voice_confirmation()
        self._build_shared_actions()
        self._build_discovery_panel()
        self._build_buttons()
        self._build_layout()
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
        advisor = PreviewContentAdvisor(
            preview_root if isinstance(preview_root, (str, Path)) else None
        )
        self.voice_planner = VoicePlanner(
            self.job_store,
            self.voice_plan_store,
            self.input_store,
            self.importer,
            progress=self.decoderProgress.emit,
            scan_progress=self.sourceAudioProgress.emit,
            qualify=partial(
                qualify_for_planning,
                preview_service=cast(ReferencePreviewer, self.audition_service),
                content_advisor=advisor,
                progress=self.decoderProgress.emit,
            ),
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
        self.workflow = PreparationState()
        self._automatic_import = False
        self._content: tuple[GameContent, ...] = ()
        self.selections = StorySelections(self.job_store)
        self._offer_game_source: bool | None = None
        self._failure_counts: tuple[int, int] | None = None
        self._stories_with_jobs: set[str] = set()
        self._preparation_catalog_error: Exception | None = None
        self._job: PregenerationJob | None = None
        self._selection_error = ""
        self._voice_plan: VoicePlan | None = None
        self._unconfirmed_groups: frozenset[str] | None = None
        self._voice_plan_before_edit: VoicePlan | None = None
        self._voice_change_rows: tuple[tuple[str, str], ...] = ()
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

    def _connect_story_selection(self) -> None:
        panel = self.selection_panel
        panel.engine_choice.opening.connect(
            lambda: self._models_changed(only_if_selection_changed=True)
        )
        self._refresh_engine_choices()
        panel.engine_choice.currentIndexChanged.connect(self._engine_changed)
        panel.pocket_setup.readyChanged.connect(self._pocket_ready_changed)
        self._update_pocket_setup_visibility()
        panel.game_source_menu.source_selected.connect(self._source_changed)
        panel.game_source_menu.aboutToShow.connect(self._game_source_menu_opened)
        panel.detect_game_action.triggered.connect(self.import_installed_game)
        panel.import_game_folder_action.triggered.connect(self.choose_game_folder)
        panel.import_index_action.triggered.connect(self.browse)
        panel.refresh_sources.clicked.connect(self.refresh)
        panel.use_prepared_narrator.clicked.connect(self.preparedNarratorRequested)
        panel.selectionChanged.connect(self._selection_changed)
        panel.viewedStoryChanged.connect(self._story_audio_changed)
        self.audio_index_runner.activeChanged.connect(panel.set_loading)

    def _game_source_menu_opened(self) -> None:
        self._offer_game_source = False

    def _offer_first_game(self) -> None:
        if (
            self._offer_game_source
            and not self._content
            and self.selection_panel.game_source_button.isVisible()
            and self.selection_panel.game_source_button.isEnabled()
            and self.workflow.stage is not PreparationStage.IMPORTING
        ):
            button = self.selection_panel.game_source_button
            self.selection_panel.game_source_menu.popup(
                button.mapToGlobal(QPoint(0, button.height()))
            )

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
                self.voice_confirmation.back_to_story_selection.click()
            elif not self.progress_panel.change_selection.isHidden():
                self.progress_panel.change_selection.click()
            event.accept()
            return
        super().keyPressEvent(event)

    def _build_shared_actions(self) -> None:
        self.edit_story_voices = QPushButton("Edit voices…")
        set_action_icon(self.edit_story_voices, "settings")
        self.edit_story_voices.setAccessibleName("Edit voices for selected stories")
        self.edit_story_voices.setToolTip(
            "Review voices and see how many lines need new audio for the selected stories."
        )
        self.edit_story_voices.clicked.connect(self._edit_story_voices_requested)
        self.edit_story_voices.hide()
        self.copy_resume_error = copy_text_button(
            "Copy error details", lambda: self._resume_error_details, self
        )
        self.copy_resume_error.setAccessibleName("Copy generation error details")
        self.copy_resume_error.hide()
        self.progress_cancel_consequence = QLabel()
        self.progress_cancel_consequence.setAccessibleName(
            "Cancel and resume consequence"
        )
        self.progress_cancel_consequence.setWordWrap(True)
        self.play_ready_button = QPushButton("Read")
        self.play_ready_button.setProperty("mainAction", True)
        set_action_icon(self.play_ready_button, "play")
        self.play_ready_button.clicked.connect(self._request_progress_reading)

    def _connect_progress(self) -> None:
        self.progress_panel.failures.recordingAccepted.connect(
            lambda line_id: self._add_result_recordings(frozenset({line_id}))
        )
        self.progress_panel.failures.retakesRequested.connect(self._start_retakes)
        self.progress_panel.change_selection.clicked.connect(
            self._return_to_story_selection
        )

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

    def _connect_voice_confirmation(self) -> None:
        panel = self.voice_confirmation
        panel.installEventFilter(self.summary_voice_preview)
        panel.play_summary_narrator.clicked.connect(self._play_summary_narrator)
        panel.edit_confirmed_narrator.clicked.connect(self._choose_game_narrator)
        self.summary_voice_preview.statusChanged.connect(
            self._summary_preview_status_changed
        )
        self.summary_voice_preview.errorOccurred.connect(
            lambda message: panel.set_status(message, error=True)
        )
        self.summary_voice_preview.activeChanged.connect(self._summary_preview_changed)
        self.summary_voice_preview.stateChanged.connect(
            lambda _state: self._summary_preview_changed(
                self.summary_voice_preview.active
            )
        )
        panel.narrator_choice.currentIndexChanged.connect(self._narrator_choice_changed)
        panel.play_narrator_reference.clicked.connect(self._play_narrator_reference)
        panel.routes.itemDoubleClicked.connect(
            lambda _item: self._choose_character_voice()
        )
        panel.inspect_character_voice.clicked.connect(self._choose_character_voice)
        panel.link_identity.clicked.connect(self._link_selected_person)
        panel.unlink_identity.clicked.connect(self._unlink_selected_person)
        panel.back_to_story_selection.clicked.connect(self._return_to_story_selection)
        panel.rematch_voices.clicked.connect(self._rematch_character_voices)
        self.summary_voice_preview.runner.progressChanged.connect(
            panel.show_preview_progress
        )
        panel.previewStopRequested.connect(self._stop_summary_preview)
        panel.routeChanged.connect(self._update_voice_route_actions)
        panel.previewRequested.connect(
            lambda group_id: self._play_summary_voice(group_id)
        )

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

    def _build_layout(self) -> None:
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
        make_text_copyable(self)
        # These labels share a row with a stretching sibling. Keep their text
        # width when make_text_copyable relaxes the width of wrapping labels.
        for label in (
            self.selection_panel.filter_status,
            self.progress_panel.game_title,
        ):
            policy = label.sizePolicy()
            policy.setHorizontalPolicy(QSizePolicy.Policy.Preferred)
            label.setSizePolicy(policy)
        self.selection_panel.configure_tab_order()
        self.voice_confirmation.configure_tab_order()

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
        for action in (
            self.selection_panel.detect_game_action,
            self.selection_panel.import_game_folder_action,
        ):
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
        self.voice_planner.cached = None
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
        item = self.voice_confirmation.routes.currentItem()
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
        self.voice_confirmation.show_preview_state(
            self._summary_preview_target,
            active,
            self.summary_voice_preview.state if active else "idle",
        )

    def _summary_preview_status_changed(self, message: str) -> None:
        self.voice_confirmation.show_preview_status(
            self._summary_preview_target, message
        )

    def _stop_summary_preview(self, *, explicit: bool = False) -> None:
        self.summary_voice_preview.stop(explicit=explicit)
        self._summary_preview_changed(False)
        self._summary_preview_target = None

    def _summary_narrator_request(
        self, role: VoiceGroup | None = None
    ) -> tuple[VoicePlan, VoiceGroup, str]:
        plan = self._voice_plan
        source = self.voice_confirmation.narrator_choice.currentData()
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
        self.voice_confirmation.set_status("")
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
            self.voice_confirmation.set_status(
                f"Unable to preview this voice: {error}", error=True
            )

    def _update_voice_route_actions(
        self, *, library: VoiceLibrary | None = None, changed: bool | None = None
    ) -> None:
        panel = self.voice_confirmation
        role = panel.selected_routing_role()
        if library is None:
            library = self._read_voice_routes_library()
        if changed is None:
            changed = self._voice_plan_needs_update(library=library)
        available = not changed and not self.has_pending_work()
        ready = role is not None and available
        can_change = ready and not self._voice_editor_open
        panel.inspect_character_voice.setEnabled(can_change)
        for button in panel.preview_buttons.values():
            button.setEnabled(available and not self._voice_editor_open)
        if role and normalize_character_name(role) == "narrator":
            role = None
        linked = bool(role and library.linked_variant_key(role))
        aliases = self._linked_person_aliases(role, library=library)
        panel.link_identity.setEnabled(
            can_change and bool(role) and not linked and not aliases
        )
        panel.unlink_identity.setEnabled(can_change and (linked or bool(aliases)))
        suggestions = (
            self._suggested_person_links(role, library=library) if not linked else ()
        )
        panel.show_identity_suggestions(aliases, suggestions)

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
        role = self.voice_confirmation.selected_routing_role()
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
            self.voice_confirmation.set_status(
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
                story_title(selection)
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
            self.voice_confirmation.set_status(
                f"Unable to link names: {error}", error=True
            )
            return
        self._replan_voice_choices()

    def _unlink_selected_person(self) -> None:
        role = self.voice_confirmation.selected_routing_role()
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
            self.voice_confirmation.set_status(
                f"Unable to unlink name: {error}", error=True
            )
            return
        self._replan_voice_choices()

    def _return_to_story_selection(self) -> None:
        if self.has_pending_work():
            return
        self.clear_reading_position()
        self._stop_narrator_reference()
        self.progress_panel.failures.stop()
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
        self.voice_planner.cached = None
        self._generation_input = None
        self.progress_panel.failures.set_input(None)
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
            self._reload_story_audio()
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
        self.selection_panel.pocket_setup.refresh()
        self._refresh_engine_choices()
        self._return_to_story_selection()
        if current_job is not None:
            self._save_selection()

    def _engine_changed(self) -> None:
        backend = self.selection_panel.engine_choice.currentData()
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
        self.selection_panel.engine_choice.set_models(
            ready, self.settings.offline_model_choice
        )

    def _models_changed(self, *, only_if_selection_changed: bool = False) -> None:
        previous = self.selection_panel.engine_choice.currentData()
        self._refresh_engine_choices()
        selected = self.selection_panel.engine_choice.currentData()
        if only_if_selection_changed and selected == previous:
            return
        self.selection_panel.pocket_setup.refresh()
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
            self.voice_confirmation.narrator_choice.currentData()
            if self.workflow.awaiting_confirmation
            else None
        )
        if self.workflow.awaiting_confirmation and self._voice_plan is not None:
            self._show_voice_confirmation(self._voice_plan)
            if not self.workflow.awaiting_confirmation:
                return
            selected_index = self.voice_confirmation.narrator_choice.findData(
                selected_narrator
            )
            if selected_narrator is not None and selected_index >= 0:
                self.voice_confirmation.narrator_choice.setCurrentIndex(selected_index)
            elif selected_narrator is not None:
                self.voice_confirmation.set_status(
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
        if self.selection_panel.pocket_setup.model_name != model:
            self.selection_panel.pocket_setup.model_name = model
            self.selection_panel.pocket_setup.refresh()
        self.selection_panel.pocket_setup.setVisible(
            self.selection_panel.engine_choice.currentData() is not None
            and settings.speech_backend == "pocket-tts"
            and not self.selection_panel.pocket_setup.is_ready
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
                self.voice_confirmation.narrator_choice.currentText()
                if self.voice_confirmation.narrator_choice.currentData() is not None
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
        self.voice_confirmation.confirmed_narrator.setText(
            speech_configuration_rows(settings, narrator=narrator)[0][1]
        )
        self.voice_confirmation.confirmed_narrator.setToolTip(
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
        runtime = (
            self.progress_panel.runtime.toolTip() or self.progress_panel.runtime.text()
        )
        settings, narrator = (
            self._generation_configuration or self._narrator_configuration_values()
        )
        return (
            "Settings for this generation\n"
            + speech_configuration_label(settings, narrator=narrator)
            + (
                f"\nSource story index: {content.story_index}\n"
                f"{plain_label_text(self.progress_panel.story_context)}"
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
        self.voice_confirmation.set_narrator_choices(choices, current)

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
        self.selection_panel.pocket_setup.setEnabled(True)
        self.selection_panel.hide()
        self._set_progress_visible(False)
        self.edit_story_voices.hide()
        self.voice_confirmation.show()
        self._populate_narrator_choices(choices)
        self.voice_confirmation.narrator_panel.setVisible(
            self._unconfirmed_groups is None
            or (
                self._needs_narrator()
                and self.voice_confirmation.narrator_choice.currentData() is None
            )
            or any(
                is_narrator(group.character)
                or group.route in {"narrator", "needs-audition"}
                for group in self._review_groups(plan)
            )
        )
        self.voice_confirmation.character_heading.setText(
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
            scope = story_title(stories[0])
        elif (
            stories
            and stories[0].parent_story_title
            and len({story.parent_story_id for story in stories}) == 1
        ):
            scope = f"{stories[0].parent_story_title} · {len(stories)} episodes"
        elif stories:
            scope = story_count_label(stories)
        else:
            scope = ""
        self.voice_confirmation.scope.set_title(scope)
        self.voice_confirmation.scope.setAccessibleName(scope)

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
        if not self.voice_confirmation.narrator_panel.isHidden():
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
        self.voice_confirmation.set_routes(job_id, rows)

    def _voice_route_row(
        self,
        group: VoiceGroup,
        *,
        status: str,
        suggested_link: bool,
        library: VoiceLibrary,
    ) -> VoiceRouteRow:
        routing_role = group.routing_role or group.character
        display_role = (
            f"{routing_role} (same person as {group.character})"
            if normalize_character_name(routing_role)
            != normalize_character_name(group.character)
            else group.character
        )
        lines = len(group.line_ids)
        narrator_missing = self.voice_confirmation.narrator_choice.currentData() is None
        if group.route in {"needs-audition", "narrator"}:
            source = self.voice_confirmation.narrator_choice.currentText()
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
        return VoiceRouteRow(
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
            if self.voice_confirmation.narrator_choice.currentData() is None:
                return ""
            if (
                self.voice_confirmation.narrator_choice.currentData()
                != pregeneration_narrator_source_id(
                    resolve_pregeneration_settings(self.settings),
                    voice_library=library,
                )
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

    def _narrator_choice_changed(
        self,
        _index: int | None = None,
        *,
        library: VoiceLibrary | None = None,
        labels: dict[str, str] | None = None,
    ) -> None:
        self._stop_summary_preview()
        source_id = self.voice_confirmation.narrator_choice.currentData()
        self.voice_confirmation.narrator_choice.setToolTip(
            self.voice_confirmation.narrator_choice.currentText()
        )
        self._update_confirmed_narrator()
        self._stop_narrator_reference()
        self.voice_confirmation.play_narrator_reference.setEnabled(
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
        panel = self.voice_confirmation
        source_id = panel.narrator_choice.currentData()
        ready = source_id is not None or not self._needs_narrator()
        if library is None:
            library = self._read_voice_routes_library()
        changed = self._voice_plan_needs_update(library=library)
        if changed and self.workflow.stage is not PreparationStage.PREPARING_INPUTS:
            set_labeled_text(
                panel.change_summary,
                (
                    (
                        "Voice changes",
                        "Apply these changes to review character voices or start generation. Existing recordings stay unchanged.",
                    ),
                ),
            )
        else:
            set_labeled_text(
                panel.change_summary,
                self._confirmation_change_rows()
                if self.workflow.stage is not PreparationStage.PREPARING_INPUTS
                else (),
            )
        panel.show_estimate(
            self._preparation_changes
            if not (changed or self.workflow.stage is PreparationStage.PREPARING_INPUTS)
            else None
        )
        panel.change_summary.setVisible(bool(panel.change_summary.text()))
        self.continue_button.setText(
            "Apply voice changes" if changed else "Generate audio"
        )
        set_action_icon(self.continue_button, "check" if changed else "wand-sparkles")
        can_change = (
            self.workflow.stage is not PreparationStage.PREPARING_INPUTS
            and not self._voice_editor_open
        )
        self.continue_button.setEnabled(ready and can_change)
        panel.narrator_choice.setEnabled(can_change)
        self.selection_panel.pocket_setup.setEnabled(can_change)
        panel.back_to_story_selection.setEnabled(
            self.workflow.stage is not PreparationStage.PREPARING_INPUTS
        )
        panel.edit_confirmed_narrator.setEnabled(
            self.workflow.stage is not PreparationStage.PREPARING_INPUTS
        )
        panel.rematch_voices.setEnabled(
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
        panel.play_summary_narrator.setEnabled(
            can_preview and not changed and can_change
        )
        panel.play_summary_narrator.setToolTip(
            "Play the narrator preview shown here."
            if can_preview
            else "Choose a narrator voice in Voices."
        )
        self._update_voice_route_actions(library=library, changed=changed)
        panel.set_status(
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

    def _voice_plan_needs_update(self, *, library: VoiceLibrary | None = None) -> bool:
        source_id = self.voice_confirmation.narrator_choice.currentData()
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
        if (
            self.voice_confirmation.play_narrator_reference.property("playbackState")
            != "idle"
        ):
            self._stop_narrator_reference()
            return
        self._stop_summary_preview()
        source_id = self.voice_confirmation.narrator_choice.currentData()
        if not (
            self._voice_plan is not None
            and self._voice_plan.voice_manifest
            and isinstance(source_id, str)
            and source_id.startswith("character:")
        ):
            self.voice_confirmation.set_status(
                "Choose an imported narrator voice before listening."
            )
            return
        set_playback_button_state(
            self.voice_confirmation.play_narrator_reference,
            "preparing",
            label="original game reference",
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
        current = self.voice_confirmation.play_narrator_reference.property(
            "playbackState"
        )
        if current == "preparing" and getattr(state, "name", "") == "PlayingState":
            set_playback_button_state(
                self.voice_confirmation.play_narrator_reference,
                "playing",
                label="original game reference",
            )
        elif current == "playing" and getattr(state, "name", "") == "StoppedState":
            self._stop_narrator_reference()

    def _stop_narrator_reference(self) -> None:
        set_playback_button_state(
            self.voice_confirmation.play_narrator_reference,
            "idle",
            label="original game reference",
        )
        if self._narrator_player is not None:
            self._narrator_player.stop()

    def _narrator_reference_failed(self, message: str) -> None:
        if (
            self.voice_confirmation.play_narrator_reference.property("playbackState")
            != "idle"
        ):
            self._stop_narrator_reference()
            self.voice_confirmation.set_status(
                f"Unable to play the original game voice: {message}", error=True
            )

    def _confirm_voice_plan(self) -> None:
        self._story_action("confirm-voices")
        if self.workflow.stage is PreparationStage.PREPARING_INPUTS:
            return
        self._stop_narrator_reference()
        source_id = self.voice_confirmation.narrator_choice.currentData()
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
                    self.voice_confirmation.set_status(
                        f"Unable to save the narrator choice: {error}", error=True
                    )
                    return
                self._provisional_binding_rollback = rollback
                self._update_pocket_setup_visibility()
            self._replan_voice_choices()
            return
        self._generation_configuration = self._narrator_configuration_values()
        self.workflow.confirm_voices()
        self.selection_panel.pocket_setup.setEnabled(False)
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
            self.selections.adopt(content.story_index_sha256, job.selected_story_ids)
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
        self.voice_planner.cached = None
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
        panel = self.selection_panel
        slot = panel.source_slot
        if loading and (
            not self._content or self.workflow.stage is PreparationStage.IMPORTING
        ):
            if self.discovery_layout.indexOf(panel.source_controls) < 0:
                slot.removeWidget(panel.source_controls)
                self.discovery_layout.addWidget(panel.source_controls)
            panel.source_controls.setVisible(
                self.workflow.stage is not PreparationStage.IMPORTING
            )
        else:
            if slot.indexOf(panel.source_controls) < 0:
                self.discovery_layout.removeWidget(panel.source_controls)
                slot.addWidget(panel.source_controls)
            panel.source_controls.show()
        panel.refresh_sources.setEnabled(not loading)
        panel.game_source_button.setEnabled(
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
        panel.pocket_setup.setEnabled(not loading)
        self.discovery_panel.setVisible(loading)
        panel.setVisible(not loading)
        self.content_scroll.setVisible(loading)
        panel.setEnabled(not loading)
        self.continue_button.show()
        if loading:
            self.edit_story_voices.hide()
            self.continue_button.setEnabled(False)
        else:
            self._selection_changed()

    def _apply_discovery(
        self, discovery: ContentDiscovery, *, upgrade_portraits: bool = False
    ) -> None:
        panel = self.selection_panel
        started = monotonic()
        self._record_story_stage("catalog-application", outcome="started")
        previous = self.current_content()
        previous_sha = previous.story_index_sha256 if previous else None
        preserve_navigation = (
            previous is not None and self._preparation_catalog_error is None
        )
        focused = self._refresh_focus or self.focusWidget()
        self._refresh_focus = None
        current_story = panel.stories.current_story_item()
        current_story_id = (
            current_story.data(0, Qt.ItemDataRole.UserRole) if current_story else None
        )
        scroll_position = panel.stories.verticalScrollBar().value()
        for content in discovery.content:
            self.selections.carry(content, self._content)
        self._content = discovery.content
        panel.game_source_menu.set_sources(self._content)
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
        panel.source_status.setText(
            discovery.errors[0] if not current and discovery.errors else ""
        )
        panel.source_status.setVisible(bool(panel.source_status.text()))
        self._source_changed(current, refresh=True, upgrade_portraits=upgrade_portraits)
        if self._offer_game_source is None:
            self._offer_game_source = not self._content and not discovery.errors
        if self._offer_game_source:
            QTimer.singleShot(0, self, self._offer_first_game)
        self.content_scroll.hide()
        self.voice_confirmation.hide()
        panel.show()
        self._selection_changed()
        current = self.current_content()
        if (
            preserve_navigation
            and current is not None
            and current.story_index_sha256 == previous_sha
        ):
            if current_story_id is not None:
                for row in range(panel.stories.count()):
                    item = panel.stories.item(row)
                    if item.data(0, Qt.ItemDataRole.UserRole) == current_story_id:
                        if not item.isHidden():
                            panel.stories.setCurrentItem(item)
                        break
            panel.stories.doItemsLayout()
            panel.stories.verticalScrollBar().setValue(scroll_position)
        if preserve_navigation:

            def restore_navigation() -> None:
                if current is not None and current.story_index_sha256 == previous_sha:
                    panel.stories.verticalScrollBar().setValue(scroll_position)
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
            self.selection_panel.show_source_status(str(error))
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
        self.voice_planner.cached = None
        removed_selections = self.selections.carry(content, self._content)
        self._content = tuple(
            value
            for value in self._content
            if value.story_index != content.story_index
            and value.story_index_sha256 != content.story_index_sha256
        ) + (content,)
        self.selection_panel.game_source_menu.set_sources(self._content)
        self._source_changed(content, refresh=True)
        if removed_selections:
            status += (
                f" {len(removed_selections)} previously selected stories are no "
                "longer available; review the selection before continuing."
            )
        self.selection_panel.show_source_status(status)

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
            self.selection_panel.show_source_status(availability.message)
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
        self.selection_panel.show_source_status(
            "Updating stories from the installed game..."
            if automatic
            else "Finding the installed game and importing story content..."
        )
        protected = tuple(
            path
            for path in (
                self.voice_planner.prepared_manifest,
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
        return self.selection_panel.content

    def selected_story_ids(self) -> tuple[str, ...]:
        return self.selection_panel.selected_story_ids()

    def job(self) -> PregenerationJob | None:
        return self._job

    def voice_plan(self) -> VoicePlan | None:
        return self._voice_plan

    def generation_input(self) -> PregenerationInput | None:
        return self._generation_input

    def runtime_playback_settings(self) -> AppSettings | None:
        generation_input = self._generation_input
        if generation_input is None or self.generation.preparing_output.is_set():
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
        return self.generation.recovery.prioritize_line(line_id, text_sha256)

    def _reading_line_observed(self, line_id: str, text_sha256: str) -> None:
        self.generation.recovery.observe_reading_line(line_id, text_sha256)
        if line_id == self._reading_line_id:
            return
        self._reading_line_id = line_id
        self._refresh_story_statuses()

    def clear_reading_position(self) -> None:
        self.generation.recovery.clear_reading_position()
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
            self.progress_panel.change_selection.hide()
            self.play_ready_button.hide()
            self.cancel_button.setToolTip("")
            self.cancel_button.setAccessibleDescription("")

    def _show_phase(self, phase: str, detail: str, cancel_consequence: str) -> None:
        self._clear_resume_error()
        self.edit_story_voices.hide()
        self.voice_confirmation.hide()
        self.selection_panel.pocket_setup.hide()
        self.selection_panel.hide()
        self.content_scroll.show()
        self.content_scroll.verticalScrollBar().setValue(0)
        self._set_progress_visible(True)
        self.continue_button.setVisible(not self.has_pending_work())
        settings, narrator = (
            self._generation_configuration or self._narrator_configuration_values()
        )
        self.progress_panel.show_phase(phase, detail, settings, narrator)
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
        self.progress_panel.show_scope(content, selected)
        self._refresh_story_statuses()
        self._emit_task_progress()

    def _set_selection_status(self, detail: str) -> None:
        self._selection_error = detail
        self.selection_panel.show_notice(detail, error=bool(detail))

    def _emit_task_progress(self) -> None:
        self.phaseChanged.emit(
            ". ".join(
                value
                for value in (
                    self.progress_panel.phase.text(),
                    plain_label_text(self.progress_panel.counts),
                    *(
                        f"{caption}: {count:,}"
                        for caption, count in self.progress_panel.results_summary.counts.items()
                        if self.progress_panel.results_summary.isVisibleTo(self)
                        and count
                    ),
                    self.progress_panel.resume_status.text()
                    if not self.has_pending_work()
                    else "",
                )
                if value
            )
        )

    def _preparation_paused(self, phase: str, error: Exception | str | None) -> None:
        self.progress_panel.phase.setText(phase)
        if not self.has_pending_work():
            self.progress_panel.bar.hide()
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
            self.progress_panel.change_selection.show()
        QTimer.singleShot(0, self, self._emit_task_progress)

    def _set_resume_error(self, prefix: str, error: Exception | str) -> None:
        logging.getLogger(__name__).error(
            "%s: %s",
            prefix,
            error,
            exc_info=error if isinstance(error, Exception) else None,
        )
        self._resume_error_details = f"{prefix}: {error}"
        self.progress_panel.set_detail(self._resume_error_details)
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
        self.progress_panel.clear_counts()
        self._show_phase(phase, detail, cancel_consequence)
        self.progress_panel.show_waiting()
        self._render_progress_story_readiness()
        if self.workflow.matching_voices:
            self._voice_progress_started_at = monotonic()
            self._voice_progress_updated_at = self._voice_progress_started_at
            self._refresh_voice_progress_timing()
            self.progress_timer.start()
        self._emit_task_progress()

    def _start_generation_progress(self) -> None:
        assert self._generation_input is not None
        self.progress_panel.failures.set_input(self._generation_input)
        self._failure_counts = None
        if self._generation_configuration is None:
            self._generation_configuration = self._narrator_configuration_values()
        self._stop_generation_progress()
        self._progress_baseline = None
        self._progress_snapshot = None
        self._progress_changed_at = monotonic()
        self._progress_error = None
        self.progress_panel.set_runtime("Generation device: waiting for the worker.")
        self.progress_panel.clear_counts()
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
        self.progress_panel.bar.setRange(0, 0)
        self.progress_panel.bar.setFormat("")
        if self._preparation_changes is not None:
            changes = self._preparation_changes
            self.progress_panel.show_counts(
                OfflineGenerationProgress(
                    generated=changes.reused,
                    failed=changes.failed,
                    other_terminal=changes.live_fallbacks,
                    live_fallbacks=changes.live_fallbacks,
                ),
                self._generation_input.progress_items,
                changes,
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
            self.progress_panel.set_timing("")
        if self._generation_input is None or not self.workflow.audio_active:
            return
        self._refresh_progress_timing()
        if self.generation.preparing_output.is_set() or self.progress_runner.active:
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
        self.progress_panel.set_timing(
            f"Voice matching: {elapsed}s elapsed. Last update {age}s ago."
        )

    def _progress_finished(self, progress: object, error: Exception | None) -> None:
        if not self.workflow.audio_active or self.workflow.stop_destination:
            return
        if error is not None or not isinstance(progress, OfflineGenerationProgress):
            self._progress_error = str(error or "Invalid progress response")
            self._last_confirmed_runtime_status = None
            self.progress_panel.set_runtime("Generation device: report unavailable.")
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
            self.progress_panel.set_runtime(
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
        self.progress_panel.timing.setToolTip(
            self._progress_error
            or "Time since a line or stage changed, not a process-health check. "
            "Model loading and long lines may take time. The estimate excludes final checks."
        )
        if self._progress_error:
            self.progress_panel.set_timing(
                "Progress unavailable; generation may still be running. Retrying..."
            )
            return
        age = max(0, int(monotonic() - self._progress_changed_at))
        progress = self._progress_snapshot
        if progress is None or not progress.available:
            self.progress_panel.set_timing(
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
        self.progress_panel.timing.setToolTip(
            f"Last progress change {age}s ago. " + self.progress_panel.timing.toolTip()
        )
        self.progress_panel.set_timing(
            f"Last progress change {age}s ago. {estimate}".rstrip()
            if age >= 30
            else estimate
        )

    def _stop_generation_progress(self) -> None:
        self._last_confirmed_runtime_status = None
        self.progress_timer.stop()
        self.progress_runner.cancel()
        self.progress_panel.read_hint.hide()
        self.progress_panel.timing.clear()
        self.progress_panel.timing.hide()
        self.progress_panel.set_runtime("")

    def _render_generation_progress(self, progress: OfflineGenerationProgress) -> None:
        assert self._generation_input is not None
        counts = (progress.failed, progress.other_terminal)
        if counts != self._failure_counts:
            self._failure_counts = counts
            if (
                progress.failed
                or progress.other_terminal
                or self.progress_panel.failures.failures
            ):
                self.progress_panel.failures.set_input(self._generation_input)
                self.progress_panel.failures.refresh()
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
                self.progress_panel.phase.setText(durable_phase)
        self.progress_panel.show_counts(
            progress, self._generation_input.progress_items, self._preparation_changes
        )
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
        self.progress_panel.failures.set_input(self._generation_input)
        if (
            result.failed
            or result.other_terminal
            or self.progress_panel.failures.failures
            or self.progress_panel.failures.inspector.active
        ):
            self.progress_panel.failures.refresh()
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
        self.progress_panel.clear_counts()
        self.progress_panel.set_runtime("")
        self.progress_panel.timing.clear()
        self.progress_panel.timing.hide()
        self._show_phase("Audio saved", "", "")
        self.progress_panel.bar.hide()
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
        self.progress_panel.show_results(
            pack,
            self._accepted_result_lines,
            self._job.estimate.selected_lines if self._job else 0,
        )

    def _start_retakes(self, selected: tuple[PreparationFailure, ...]) -> None:
        source = self.progress_panel.failures.generation_input
        if self.has_pending_work() or source is None or self._pack_result is None:
            return
        self.workflow.stage = PreparationStage.RETAKING
        self._retake_count = len(selected)
        self.voice_cancel_event.clear()
        self.progress_panel.failures.set_retaking(True)
        self.play_ready_button.setEnabled(False)
        self._set_cancel_action("Cancel new takes")
        self.progress_panel.set_detail("")
        self._retake_progress("Preparing new takes...")
        self.retake_runner.start_with_progress(
            generate_story_retakes,
            self.generator,
            self.voice_plan_store,
            self.progress_panel.failures.review_sources,
            selected,
            self.voice_cancel_event,
        )

    def _retake_progress(self, message: str) -> None:
        if message and not self.voice_cancel_event.is_set():
            self.progress_panel.phase.setText(message)
            self._emit_task_progress()

    def _retakes_finished(self, result: object, error: Exception | None) -> None:
        self.workflow.finish()
        total = self._retake_count
        self._retake_count = 0
        self.progress_panel.failures.set_retaking(False)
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
            self.progress_panel.set_detail(
                str(error)
                if isinstance(error, StoryRetakeError)
                else "Check the saved voices and model, then try again."
            )
        elif not result:
            message = "No new takes passed the checks"
        else:
            self._add_result_recordings(result)
            self.progress_panel.failures.remove_resolved(result)
            message = (
                "New take saved"
                if total == 1
                else f"Saved {len(result)} of {total} new takes"
            )
        self.progress_panel.phase.setText(message)
        self.progress_panel.failures.refresh()
        self._emit_task_progress()

    def _add_result_recordings(self, line_ids: frozenset[str]) -> None:
        pack = self._pack_result
        if pack is None:
            return
        self._accepted_result_lines |= line_ids & pack.fallback_line_ids
        content = self.current_content()
        source = self.progress_panel.failures.generation_input
        if content is not None and source is not None and self._accepted_result_lines:
            record_publication(
                self.job_store,
                content,
                source.directory.parent.name,
                pack,
                reviewed=self._accepted_result_lines,
            )
            self._reload_story_audio()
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
        if not refresh and content is self.current_content():
            return
        self.step.setText("Story library")
        restoring_selection = content is not None and not self.selections.has_draft(
            content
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
        self.selection_panel.show_source(
            refresh=refresh, restoring_selection=restoring_selection
        )

    def _story_audio_changed(self) -> None:
        item = self.selection_panel.show_current_story()
        if item is None or self._preparation_catalog_error is not None:
            return
        selection_id = item.data(0, Qt.ItemDataRole.UserRole)
        checked = self._audio_index.entries.get(selection_id)
        if checked is not None:
            self._render_story_audio(*checked)
        elif item.checkState(0) == Qt.CheckState.Checked:
            self.selection_panel.story_audio_status.setText(item.toolTip(1))
            self.selection_panel.story_audio_status.show()

    def _cancel_audio_index(self) -> None:
        self._index_cancel.set()
        self.audio_index_runner.cancel()

    def _reload_story_audio(self) -> None:
        content = self.current_content()
        if content is None:
            return
        try:
            self._read_audio_index(content)
        except (OSError, ValueError, PregenerationSetupError) as failure:
            self._preparation_catalog_error = failure
        else:
            self._start_audio_migration(content)

    def _read_audio_index(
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
        return jobs[-1].selected_story_ids if jobs else ()

    def _start_audio_migration(self, content: GameContent) -> None:
        index = self._audio_index
        if index.pending_jobs or index.pending_active:
            self._index_cancel = Event()
            self.audio_index_runner.start(
                index.migrate, content, self.job_store, self._index_cancel
            )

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
            self._read_audio_index(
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
        panel = self.selection_panel
        panel.story_audio_status.show()
        panel.use_prepared_narrator.hide()
        if error is not None:
            panel.story_audio_status.setText("Saved audio needs attention.")
            panel.story_audio_status.setToolTip(str(error))
            return
        if active is not None and not active.missing:
            coverage = active
        assert coverage is not None
        active_story = coverage is active
        playback = self.playback_settings
        panel.use_prepared_narrator.setVisible(
            active_story
            and self._uses_live_narrator(coverage)
            and playback.audio_source_policy != "live-tts-only"
            and playback.speech_rate_percent == 100
        )
        panel.use_prepared_narrator.setEnabled(not self._voice_editor_open)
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
        panel.story_audio_status.setText(
            playback_warning or counts or "No speech needed."
        )
        if playback_warning and counts:
            panel.story_audio_status.setToolTip(counts)

    def _story_readiness(self) -> StoryReadiness:
        ready = set(
            self._pack_result.ready_line_ids
            if self._pack_result is not None
            else getattr(self._progress_snapshot, "ready_line_ids", ())
        )
        ready.update(self._accepted_result_lines)
        snapshot = self._progress_snapshot
        return StoryReadiness(
            ready=ready,
            reading_line_id=self._reading_line_id,
            reported=self._pack_result is not None
            or (snapshot is not None and snapshot.available),
            has_snapshot=snapshot is not None,
            phase=self.progress_panel.phase.text(),
        )

    def _refresh_story_statuses(self) -> None:
        content = self.current_content()
        if content is None:
            return
        readiness = self._story_readiness()

        def status_for(selection: StorySelection) -> tuple[str, str, bool]:
            selection_id = selection.selection_id
            checked = self._audio_index.entries.get(selection_id)
            status, detail, coverage = self._saved_story_status(selection, checked)
            if (
                self._job is not None
                and self._job.catalog_story_index_sha256
                == content.catalog_story_index_sha256
                and selection_id in self._job.selected_story_ids
                and self.has_pending_work()
            ):
                status, detail = readiness.status(
                    selection, readiness.counts(selection.line_ids)
                )
            return (
                status,
                detail,
                checked is not None and coverage is not None and bool(coverage.live),
            )

        self.selection_panel.update_statuses(status_for)
        self._render_progress_story_readiness(readiness)

    def _render_progress_story_readiness(
        self, readiness: StoryReadiness | None = None
    ) -> None:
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
        self.progress_panel.show_readiness(
            selections,
            readiness or self._story_readiness(),
            active=self.workflow.audio_active and not self.workflow.stop_destination,
            can_read=self.play_ready_button.isEnabled(),
            live_only=self.playback_settings.audio_source_policy == "live-tts-only",
        )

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

    def _saved_pack_finished(self, result: object, error: Exception | None) -> None:
        self.workflow.finish()
        if self.workflow.stop_destination:
            self._finish_cancellation()
            return
        self._set_cancel_action()
        self._set_import_controls(True)
        if error is not None or not isinstance(result, SavedGenerationResults):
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
            self._reload_story_audio()
            self._refresh_story_statuses()
        self.progress_panel.failures.set_review_sources(result.review_sources)
        self._show_generation_results(result.pack)
        self.progress_panel.failures.refresh()

    def _populate_stories(self, content: GameContent | None) -> None:
        self._cancel_audio_index()
        self._audio_index = StoryAudioIndex()
        self._stories_with_jobs.clear()
        selected_ids: set[str] = set()
        self._preparation_catalog_error = None
        if content is not None:
            resumed: tuple[str, ...] = ()
            try:
                resumed = self._read_audio_index(content)
                selected_ids = self.selections.restore(content, resumed)
            except (OSError, ValueError, PregenerationSetupError) as error:
                self._preparation_catalog_error = error
                record_game_import(
                    "preparation-catalog", outcome="failed", reason=str(error)
                )
                selected_ids = self.selections.fallback(content, resumed)
        self.selection_panel.set_stories(content, selected_ids)
        self._set_selection_status("")
        self.progress_panel.set_detail("")
        # A rejected task can finish synchronously. Its callback needs the new tree.
        if content is not None:
            self._start_audio_migration(content)
        self._refresh_story_statuses()
        self.selection_panel.stories.update_minimum_height()
        self._story_audio_changed()
        self._selection_changed()

    def _selection_loading(self) -> bool:
        return self.discovery_runner.active or self.audio_index_runner.active

    def _selection_changed(self, _item: object | None = None) -> None:
        self.continue_button.setVisible(self._pack_result is None)
        self.selection_panel.filter_stories()
        if self._preparation_catalog_error is not None:
            message = f"Unable to restore generation progress: {self._preparation_catalog_error}"
            self._set_selection_status(message)
            self.progress_panel.set_detail("")
            self.selection_panel.line_count.clear()
            self.continue_button.setEnabled(False)
            self.edit_story_voices.setEnabled(False)
            self.edit_story_voices.hide()
            return
        content = self.current_content()
        selected = self.selected_story_ids()
        if content is not None:
            self.selections.remember(content, selected)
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
        saved_manifest = self._audio_index.manifest_for_selection(selected)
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
            self.selection_panel.line_count.clear()
        blocked = self._show_selection_blocker(
            content, selected, can_read, saved_manifest
        )
        self.continue_button.setEnabled(not blocked and not self._voice_editor_open)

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
        self.selection_panel.show_notice(detail, error=error)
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
        self.selection_panel.line_count.setText(
            f"{line_count} {'line' if line_count == 1 else 'lines'}" if selected else ""
        )
        self.selection_panel.line_count.setVisible(bool(selected))
        titles = [story_title(item) for item in selections]
        set_labeled_text(
            self.progress_panel.story_context,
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
        self.progress_panel.story_context.setToolTip("\n".join(titles))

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
        selected = self.selected_story_ids()
        manifest = self._audio_index.manifest_for_selection(selected)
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
                load_saved_selection,
                self.job_store,
                self.input_store,
                self.current_content(),
                selected,
                manifest,
                self._saved_pack_cancel,
                self._audio_index.manifests_by_pack(),
            )
            return
        self._save_selection(reuse_confirmation=True)

    def _save_story_selection_drafts(self) -> bool:
        try:
            self.selections.save()
        except (OSError, ValueError, PregenerationSetupError) as error:
            self._set_selection_status(
                f"Unable to save story selection: {error}. Check write access and retry."
            )
            return False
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
        story_ids = (
            review_scope(self.current_content(), job)
            if self.workflow.reuse_confirmation or review_changes_only
            else frozenset()
        )
        self.voice_runner.start(
            self.voice_planner.create,
            job,
            self.settings,
            self.voice_cancel_event,
            ignore_decisions=ignore_decisions,
            semantic_enabled=semantic_enabled,
            queued_at=queued_at,
            story_ids=story_ids,
        )

    def _decoder_progress(self, message: str) -> None:
        if self.workflow.matching_voices and not self.workflow.stop_destination:
            self.progress_panel.phase.setText(message)
            self.progress_panel.set_detail("")
            self.progress_panel.bar.setRange(0, 0)
            self.progress_panel.bar.setFormat("")
            self.progress_panel.clear_counts()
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
        self.progress_panel.show_source_audio_progress(value)
        self._voice_progress_updated_at = monotonic()
        self._refresh_voice_progress_timing()
        self._emit_task_progress()

    def _voice_plan_finished(self, plan: object, error: Exception | None) -> None:
        self.workflow.finish()
        self._voice_progress_started_at = None
        self.progress_timer.stop()
        self.progress_panel.set_timing("")
        if self._recover_stale_voice_job(error):
            return
        self._unconfirmed_groups = None
        if isinstance(plan, PlannedVoices):
            self._unconfirmed_groups = plan.unconfirmed
            self._job = plan.job
            self.selections.adopt(
                plan.job.catalog_story_index_sha256, plan.job.selected_story_ids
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
            self.voice_confirmation.set_status(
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
        self.discovery_runner.start(
            refresh_story_job, self._job, self.job_store, self._discover_content
        )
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
            self.progress_panel.set_detail("Voice matching cancelled.")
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
        self.progress_panel.failures.set_input(None)
        self.workflow.begin_matching(rematch=ignore_decisions)
        self.voice_cancel_event.clear()
        self.continue_button.setEnabled(False)
        self.selection_panel.pocket_setup.setEnabled(False)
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
        self.progress_panel.failures.set_input(None)
        self.sequence_runner.cancel()
        self._prepared_sequence_result = None
        if self.selection_panel.stories.isEnabled():
            self._set_import_controls(False)
        self._set_cancel_action("Cancel preparation")
        if show_confirmation:
            self.progress_panel.phase.setText("Checking saved audio")
            self.progress_panel.set_detail(
                "Checking recordings with the selected voices."
            )
        else:
            self._show_waiting_phase(
                "Checking saved audio",
                "Checking recordings with the selected voices. Saved audio is kept.",
                "If you cancel, your story selection and saved voice choices are kept.",
            )
        self.input_runner.start(
            self.generation.prepare,
            job,
            plan,
            self.voice_cancel_event,
        )
        if (
            show_confirmation
            and self.workflow.stage is PreparationStage.PREPARING_INPUTS
        ):
            self._show_voice_confirmation(plan)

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
                self.progress_panel.set_detail("Offline preparation cancelled.")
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
            assert self._job is not None
            self.generation.confirm(self._job, self._generation_input)
        except (OSError, ValueError, PregenerationQueueError) as error:
            logging.getLogger(__name__).exception("Unable to save voice confirmation")
            assert self._voice_plan is not None
            self._show_voice_confirmation(self._voice_plan)
            self.voice_confirmation.set_status(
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
        self.generation.preparing_output.set()
        self._start_generation_progress()
        content = self.current_content()
        assert content is not None and self._voice_plan is not None
        self.generation_runner.start(
            self.generation.generate,
            self._job,
            content,
            self._generation_input,
            self._voice_plan,
            self.voice_cancel_event,
        )

    def _start_prepared_sequence(self, generation_input: PregenerationInput) -> None:
        """Best-effort plan preparation never delays audio generation."""
        if self._job is None or self._job.provider_id != self.importer.provider_id:
            return
        self.sequence_runner.start(
            prepare_runtime_sequence,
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
        self.generation.preparing_output.clear()
        self.workflow.finish()
        if self._finish_preparation_ui():
            return
        if error is None and not isinstance(
            result, (OfflineRecoveryResult, OfflineGenerationResult)
        ):
            error = TypeError("Offline generation returned an invalid result")
        if error is not None:
            self.progress_panel.failures.set_input(self._generation_input)
            self.progress_panel.failures.refresh()
            self.progress_timer.stop()
            self.selection_panel.setVisible(True)
            self._preparation_paused("Generation paused", error)
            self.progress_panel.set_timing(
                "Stopped. Counts show the last available progress report."
            )
            self.progress_cancel_consequence.setText(
                "Finished lines remain saved. Choose Resume generation to generate only "
                "unfinished lines."
            )
            if isinstance(error, OfflineGenerationCancelled):
                self.progress_panel.set_detail(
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
            self.generation.recovery.recover,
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
            self.progress_panel.failures.set_input(self._generation_input)
            self.progress_panel.failures.refresh()
            self.selection_panel.setVisible(True)
            self._preparation_paused("Automatic recovery paused", error)
            self.progress_cancel_consequence.setText(
                "Finished lines remain saved. Choose Resume generation to retry unfinished "
                "lines."
            )
            if isinstance(error, OfflineGenerationCancelled):
                self.progress_panel.set_detail(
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
            self.progress_panel.set_detail(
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
        self.publication_runner.start(
            self.generation.publish,
            job,
            content,
            source,
            generation_result,
            self.voice_cancel_event,
            sequence,
        )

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
                self.progress_panel.set_detail(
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
            self.progress_panel.set_detail(
                "Audio saved. Unable to update the story status."
            )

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
            self.selection_panel.show_source_status("Game import cancelled.")
            self._finish_cancellation()
            return
        self._set_cancel_action()
        self.cancel_button.setEnabled(True)
        self._set_import_controls(True)
        if error is None and not isinstance(content, GameContent):
            error = TypeError("Game import returned invalid content")
        if error is not None:
            self.selection_panel.show_source_status(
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
        self.selection_panel.set_controls_enabled(
            enabled,
            can_change=can_change,
            can_import=can_change and self.importer.availability().available,
        )
        has_selection = bool(self.selected_story_ids())
        self.edit_story_voices.setEnabled(
            can_change and has_selection and self._generation_engine_available()
        )
        self.continue_button.setEnabled(
            can_change
            and has_selection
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
            self.progress_panel.phase.setText("Cancelling new takes...")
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
            self.selection_panel.show_source_status("Cancelling game import...")
            return
        self.voice_cancel_event.set()
        self.play_ready_button.setEnabled(False)
        stage = (
            "playback sequence preparation"
            if action is StopAction.CANCEL_SEQUENCE
            else self.workflow.stage.value
        )
        self.progress_panel.phase.setText(f"Cancelling {stage}...")
        if self.workflow.awaiting_confirmation:
            self.voice_confirmation.set_status(f"Cancelling {stage}...")
        self.progress_panel.set_detail("")
        self.progress_panel.bar.setRange(0, 0)
        self.progress_panel.bar.setFormat("")
        self._emit_task_progress()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.progress_panel.failures.stop()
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
        self.progress_panel.failures.stop()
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
                self.selection_panel.status.text()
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
            self.selections.discard_pending()
        return True

    def has_pending_work(self) -> bool:
        return self.workflow.busy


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
