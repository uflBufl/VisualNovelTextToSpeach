"""Coordinate the Stories source menu, discovery, import and library navigation."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from threading import Event
from time import monotonic

from PySide6.QtCore import QObject, QPoint, Qt, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QLabel,
    QProgressBar,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from vntts.async_ui import LatestTaskRunner
from vntts.games import GameContentImportCancelled
from vntts.pregeneration.jobs.restoration import refresh_story_job
from vntts.pregeneration.jobs.setup import ContentDiscovery, PregenerationJob
from vntts.pregeneration.jobs.sources import GameSourceLoader, SourceScan
from vntts.pregeneration.state import PreparationStage, PreparationState
from vntts.pregeneration.ui.library import StorySelectionPanel
from vntts.pregeneration.ui.story_selection import StorySelectionController
from vntts.prepared_audio import PregenerationSetupError
from vntts.reading.content.story_content import GameContent
from vntts.reading.content.story_index import inspect_story_index
from vntts.role_portrait import role_portraits
from vntts.settings import AppSettings
from vntts.source_audio_progress import SourceAudioProgress


class GameSourceController(QObject):
    activityChanged = Signal(bool)
    loadingChanged = Signal(bool)
    sourceSelected = Signal(object)
    catalogImported = Signal(object)
    catalogInvalidated = Signal()
    jobRefreshed = Signal(object, object)
    importProgress = Signal(object)
    importFinished = Signal()

    def __init__(
        self,
        owner: QWidget,
        panel: StorySelectionPanel,
        selection: StorySelectionController,
        workflow: PreparationState,
        loader: GameSourceLoader,
        *,
        settings: Callable[[], AppSettings],
        protected_manifests: Callable[[], tuple[str | Path, ...]],
        thread_pool: QThreadPool,
    ) -> None:
        super().__init__(owner)
        self._owner = owner
        self._panel = panel
        self._selection = selection
        self._workflow = workflow
        self.loader = loader
        self._timing = loader.timing
        self._settings = settings
        self._protected_manifests = protected_manifests
        self.content: tuple[GameContent, ...] = ()
        self._refresh_focus: QWidget | None = None
        self._offer_game_source: bool | None = None
        self._automatic_import = False
        self._loading = False
        self._can_change = True
        self._availability = loader.importer.availability()
        self._choosing = False
        self._pending_scan: SourceScan | None = None
        self._index_choice_error = ""
        self._initial_refresh = QTimer(self)
        self._initial_refresh.setSingleShot(True)
        self._initial_refresh.timeout.connect(self.refresh)
        self._import_cancel = Event()
        self.discovery_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.discovery_runner.finished.connect(self._discovery_finished)
        self.import_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.import_runner.finished.connect(self._import_finished)
        self.importProgress.connect(self._import_progress)
        for runner in (self.discovery_runner, self.import_runner):
            runner.activeChanged.connect(self.activityChanged.emit)
        self._build_discovery_panel()
        panel.game_source_menu.source_selected.connect(self._source_changed)
        panel.game_source_menu.aboutToShow.connect(self._game_source_menu_opened)
        panel.detect_game_action.triggered.connect(self.import_installed_game)
        panel.import_game_folder_action.triggered.connect(self.choose_game_folder)
        panel.import_index_action.triggered.connect(self.browse)
        panel.refresh_sources.clicked.connect(self.refresh)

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

    def _game_source_menu_opened(self) -> None:
        self._offer_game_source = False

    def offer_first_game(self) -> None:
        if (
            self._offer_game_source
            and not self.content
            and self._panel.game_source_button.isVisible()
            and self._panel.game_source_button.isEnabled()
            and self._workflow.stage is not PreparationStage.IMPORTING
        ):
            button = self._panel.game_source_button
            self._panel.game_source_menu.popup(
                button.mapToGlobal(QPoint(0, button.height()))
            )

    def start(self) -> None:
        if self.loader.discovery is None:
            self._set_loading(True)
            self._initial_refresh.start(0)
        else:
            self._update_source_controls()
            self.refresh()

    @property
    def discovering(self) -> bool:
        return self.discovery_runner.active or (
            self._loading and self._workflow.stage is not PreparationStage.IMPORTING
        )

    def close(self) -> None:
        self._initial_refresh.stop()
        self._pending_scan = None
        self._loading = False
        self.discovery_runner.cancel()
        self.import_runner.cancel()

    def refresh(self) -> None:
        self._initial_refresh.stop()
        self._timing.action("refresh")
        self._refresh_focus = self._owner.focusWidget()
        self.discovery_message.setText("Finding local stories...")
        self._selection.clear_index()
        self.catalogInvalidated.emit()
        self._selection.update_viewed_story()
        if self.loader.discovery is None:
            self._set_loading(True)
            queued_at = monotonic()
            self._timing.record("discovery-queued", outcome="queued")
            self.discovery_runner.start(self.loader.scan, self._settings(), queued_at)
            return
        self.apply_discovery(self.loader.discover(self._settings()))
        self._timing.wait_for_action()

    def refresh_job(self, job: PregenerationJob) -> None:
        self.discovery_runner.start(
            refresh_story_job,
            job,
            self.loader.job_store,
            partial(self.loader.discover, self._settings()),
        )

    def _discovery_finished(self, result: object, error: Exception | None) -> None:
        self._timing.record(
            "discovery-received", outcome="failed" if error else "complete"
        )
        if self._workflow.stage is PreparationStage.REFRESHING_STORY:
            self.jobRefreshed.emit(result, error)
            return
        if error is not None or not isinstance(result, SourceScan):
            reason = (
                str(error)
                if error is not None
                else "Content discovery returned an invalid result"
            )
            result = SourceScan(ContentDiscovery((), (reason,)))
        if self._choosing:
            # Native file pickers may run a nested event loop. Wait for the
            # user's choice before starting any automatic import.
            self._pending_scan = result
            return
        self._accept_scan(result)

    def _accept_scan(self, scan: SourceScan) -> None:
        # A failed manual selection still needs the discovered library for retry.
        choice_error, self._index_choice_error = self._index_choice_error, ""
        update = scan.update_required and not choice_error
        self._set_loading(False)
        self.apply_discovery(
            scan.discovery,
            upgrade_portraits=not update,
            warning=choice_error or scan.warning,
        )
        if update:
            self._start_import(None, automatic=True)
        else:
            self._timing.wait_for_action()

    def set_enabled(self, enabled: bool) -> None:
        self._can_change = enabled
        if enabled:
            self._availability = self.loader.importer.availability()
        self._update_source_controls()

    def _update_source_controls(self) -> None:
        can_choose = self._can_change and (
            not self._loading or (not self.content and self.discovering)
        )
        self._panel.refresh_sources.setEnabled(self._can_change and not self._loading)
        self._panel.game_source_button.setEnabled(can_choose)
        self._panel.import_index_action.setEnabled(can_choose)
        for action in (
            self._panel.detect_game_action,
            self._panel.import_game_folder_action,
        ):
            action.setEnabled(can_choose and self._availability.available)
            action.setToolTip(
                "" if self._availability.available else self._availability.message
            )

    def _set_loading(self, loading: bool) -> None:
        self._loading = loading
        panel = self._panel
        importing = self._workflow.stage is PreparationStage.IMPORTING
        show_progress = loading and (not self.content or importing)
        target = self.discovery_layout if show_progress else panel.source_slot
        if target.indexOf(panel.source_controls) < 0:
            target.addWidget(panel.source_controls)
        panel.source_controls.setVisible(not importing)
        self._update_source_controls()
        if not loading or show_progress:
            panel.pocket_setup.setEnabled(not loading and self._can_change)
            self.discovery_panel.setVisible(show_progress)
            panel.setVisible(not show_progress)
            panel.setEnabled(not show_progress)
        self.loadingChanged.emit(loading)

    def apply_discovery(
        self,
        discovery: ContentDiscovery,
        *,
        preferred: GameContent | None = None,
        upgrade_portraits: bool = False,
        warning: str = "",
    ) -> None:
        panel = self._panel
        started = monotonic()
        self._timing.record("catalog-application", outcome="started")
        previous = self._panel.content
        previous_sha = previous.story_index_sha256 if previous else None
        preserve_navigation = (
            previous is not None and self._selection.catalog_error is None
        )
        focused = self._refresh_focus or self._owner.focusWidget()
        self._refresh_focus = None
        current_story = panel.stories.current_story_item()
        current_story_id = (
            current_story.data(0, Qt.ItemDataRole.UserRole) if current_story else None
        )
        scroll_position = panel.stories.verticalScrollBar().value()
        removed = {
            content.story_index_sha256: self._selection.drafts.carry(
                content, self.content
            )
            for content in discovery.content
        }
        self.content = discovery.content
        panel.game_source_menu.set_sources(self.content)
        current = preferred or _choose_source(self.content, previous)
        notices = [warning] if warning else []
        if not current and discovery.errors:
            notices.append(discovery.errors[0])
        if current and removed[current.story_index_sha256]:
            notices.append(_removed_stories_notice(removed[current.story_index_sha256]))
        panel.source_status.setText(" ".join(notices))
        panel.source_status.setVisible(bool(notices))
        self._source_changed(current, refresh=True, upgrade_portraits=upgrade_portraits)
        if self._offer_game_source is None:
            self._offer_game_source = not self.content and not discovery.errors
        if self._offer_game_source:
            QTimer.singleShot(0, self, self.offer_first_game)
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
                if panel.content is not current:
                    return
                if current is not None and current.story_index_sha256 == previous_sha:
                    panel.stories.verticalScrollBar().setValue(scroll_position)
                if (
                    focused is not None
                    and isValid(focused)
                    and focused.isVisibleTo(self._owner)
                ):
                    focused.setFocus(Qt.FocusReason.OtherFocusReason)

            QTimer.singleShot(0, self, restore_navigation)
        self._timing.record(
            "catalog-application",
            outcome="complete",
            elapsed_ms=(monotonic() - started) * 1000,
        )

    def _source_changed(
        self,
        content: GameContent | None,
        *,
        refresh: bool = False,
        upgrade_portraits: bool = False,
    ) -> None:
        if not refresh and content is self._panel.content:
            return
        self.sourceSelected.emit(content)
        restoring_selection = (
            content is not None and not self._selection.drafts.has_draft(content)
        )
        started = monotonic()
        self._timing.record("catalog-validation", outcome="started")
        self._selection.populate(content)
        role_portraits().set_source(content, upgrade=upgrade_portraits, refresh=refresh)
        self._timing.record(
            "catalog-validation",
            outcome="failed" if self._selection.catalog_error else "complete",
            elapsed_ms=(monotonic() - started) * 1000,
        )
        self._panel.show_source(
            refresh=refresh, restoring_selection=restoring_selection
        )

    @contextmanager
    def _manual_choice(self) -> Iterator[None]:
        self._choosing = True
        try:
            yield
        finally:
            self._choosing = False
            if self._pending_scan is not None:
                scan, self._pending_scan = self._pending_scan, None
                self._accept_scan(scan)

    def browse(self) -> None:
        with self._manual_choice():
            path, _selected_filter = QFileDialog.getOpenFileName(
                self._owner,
                "Choose extracted story content",
                "",
                "VNTTS story indexes (*.jsonl);;All files (*)",
            )
            if not path:
                return
            try:
                content = inspect_story_index(path, provider_id="selected-story-index")
            except PregenerationSetupError as error:
                if self.discovering:
                    self._index_choice_error = str(error)
                else:
                    self._panel.show_source_status(str(error))
                return
            self._stop_discovery_for_manual_source()
        status = "Selected extracted game content is ready."
        try:
            self.loader.job_store.remember_story_source(content.story_index)
        except (OSError, ValueError, PregenerationSetupError) as error:
            status += (
                f" Unable to remember this source: {error}. It is available in "
                "this window; select it again after refreshing or reopening."
            )
        self.select_content(content, status)

    def select_content(self, content: GameContent, status: str) -> None:
        self.catalogInvalidated.emit()
        removed_selections = self._selection.drafts.carry(content, self.content)
        self.content = tuple(
            value
            for value in self.content
            if value.story_index != content.story_index
            and value.story_index_sha256 != content.story_index_sha256
        ) + (content,)
        self._panel.game_source_menu.set_sources(self.content)
        self._source_changed(content, refresh=True)
        if removed_selections:
            status += " " + _removed_stories_notice(removed_selections)
        self._panel.show_source_status(status)

    def import_installed_game(self) -> None:
        self._stop_discovery_for_manual_source()
        self._start_import(None)

    def choose_game_folder(self) -> None:
        self._timing.action("choose-game-folder")
        self._timing.record("folder-dialog", outcome="waiting")
        started = monotonic()
        with self._manual_choice():
            path = QFileDialog.getExistingDirectory(
                self._owner,
                "Choose the Reverse: 1999 installation folder",
            )
            self._timing.record(
                "folder-dialog",
                outcome="selected" if path else "cancelled",
                elapsed_ms=(monotonic() - started) * 1000,
            )
            if path:
                self._stop_discovery_for_manual_source()
        if path:
            self._start_import(path)

    def _stop_discovery_for_manual_source(self) -> None:
        self._initial_refresh.stop()
        self._pending_scan = None
        self._index_choice_error = ""
        self.discovery_runner.cancel()
        self._refresh_focus = None
        if self._loading:
            self._set_loading(False)

    def _start_import(
        self, installation_root: str | None, *, automatic: bool = False
    ) -> None:
        self._timing.action("automatic-import" if automatic else "manual-import")
        if self._workflow.stage is PreparationStage.IMPORTING:
            return
        preflight_started = monotonic()
        self._timing.record("import-preflight", outcome="started")
        availability = self.loader.importer.availability()
        if not availability.available:
            self._timing.record(
                "import-preflight",
                outcome="unavailable",
                elapsed_ms=(monotonic() - preflight_started) * 1000,
            )
            self._panel.show_source_status(availability.message)
            return
        self._workflow.stage = PreparationStage.IMPORTING
        self._automatic_import = automatic
        self.discovery_message.setText(
            "Updating the story list. Previous recordings remain saved. "
            "You can cancel this update."
            if automatic
            else "Finding the installed game and importing story content..."
        )
        self.discovery_progress.setRange(0, 0)
        self.discovery_progress.setAccessibleName("Story import progress")
        self._import_cancel = Event()
        self._set_loading(True)
        self._panel.show_source_status(
            "Updating stories from the installed game..."
            if automatic
            else "Finding the installed game and importing story content..."
        )
        protected = self._protected_manifests()
        self._timing.record(
            "import-preflight",
            outcome="complete",
            elapsed_ms=(monotonic() - preflight_started) * 1000,
        )
        queued_at = monotonic()
        self._timing.record("import-queued", outcome="queued")
        self.import_runner.start(
            self.loader.import_game,
            self._import_cancel,
            installation_root,
            protected,
            progress=self.importProgress.emit,
            queued_at=queued_at,
        )

    def cancel_import(self) -> None:
        self._import_cancel.set()
        self.discovery_message.setText("Cancelling game import...")
        self._panel.show_source_status("Cancelling game import...")

    def _import_progress(self, value: object) -> None:
        if (
            not isinstance(value, SourceAudioProgress)
            or self._workflow.stage is not PreparationStage.IMPORTING
            or self._import_cancel.is_set()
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

    def _import_finished(self, content: object, error: Exception | None) -> None:
        self._timing.record(
            "import-received", outcome="failed" if error else "complete"
        )
        self._workflow.finish()
        was_automatic = self._automatic_import
        self._automatic_import = False
        self._set_loading(False)
        self.discovery_progress.setRange(0, 0)
        self.discovery_progress.setAccessibleName("Finding local game content")
        self.discovery_message.setText("Finding local stories...")
        if error is None and isinstance(content, GameContent):
            # A late stop can arrive after the importer has committed the new index.
            self.catalogImported.emit(content)
            self.select_content(
                content,
                "Updated stories from the installed game."
                if was_automatic
                else "Installed game content imported successfully.",
            )
            self._timing.wait_for_action()
        elif isinstance(error, GameContentImportCancelled):
            self._panel.show_source_status("Game import cancelled.")
        else:
            reason = (
                str(error)
                if error is not None
                else "Game import returned invalid content"
            )
            self._panel.show_source_status(
                f"Unable to import the installed game: {reason}"
            )
        self.importFinished.emit()


def _choose_source(
    sources: tuple[GameContent, ...], previous: GameContent | None
) -> GameContent | None:
    if previous is not None:
        for item in sources:
            if item.story_index == previous.story_index:
                return item
        for item in sources:
            if item.story_index_sha256 == previous.story_index_sha256:
                return item
    return sources[0] if sources else None


def _removed_stories_notice(removed: set[str]) -> str:
    subject = (
        "1 previously selected story is"
        if len(removed) == 1
        else f"{len(removed)} previously selected stories are"
    )
    return f"{subject} no longer available. Review the selection before continuing."
