"""Coordinate the Stories library, selected chapters and saved audio statuses."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, Qt, QThreadPool, Signal
from PySide6.QtWidgets import QPushButton

from vntts.action_icons import set_action_icon
from vntts.async_ui import LatestTaskRunner
from vntts.pregeneration.jobs.audio_index import StoryAudioIndex, StoryAudioState
from vntts.pregeneration.jobs.pack import StoryAudioCoverage
from vntts.pregeneration.jobs.restoration import StorySelections
from vntts.pregeneration.jobs.setup import PregenerationJob, PregenerationJobStore
from vntts.pregeneration.ui.library import StorySelectionPanel
from vntts.pregeneration.ui.progress import GenerationProgressPanel, StoryReadiness
from vntts.pregeneration.ui.selection import story_title
from vntts.prepared_audio import PregenerationSetupError
from vntts.reading.content.story_content import GameContent
from vntts.reading.content.story_selections import StorySelection
from vntts.settings import AppSettings
from vntts.support import record_game_import
from vntts.ui_text import set_labeled_text


@dataclass(frozen=True)
class SelectionState:
    settings: AppSettings
    playback: AppSettings
    editor_open: bool
    discovering: bool
    busy: bool
    awaiting_confirmation: bool
    has_results: bool


class StorySelectionController(QObject):
    statusRefreshRequested = Signal()

    def __init__(
        self,
        panel: StorySelectionPanel,
        progress: GenerationProgressPanel,
        *,
        continue_button: QPushButton,
        edit_voices: QPushButton,
        job_store: PregenerationJobStore,
        current_state: Callable[[], SelectionState],
        engine_available: Callable[[], bool],
        thread_pool: QThreadPool,
    ) -> None:
        super().__init__(panel)
        self._panel = panel
        self._progress = progress
        self._continue = continue_button
        self._edit_voices = edit_voices
        self._job_store = job_store
        self._current_state = current_state
        self._engine_available = engine_available
        self.drafts = StorySelections(job_store)
        self.stories_with_jobs: set[str] = set()
        self.catalog_error: Exception | None = None
        self._selection_error = ""
        self._index_error = ""
        self.audio_index = StoryAudioIndex()
        self._index_cancel = Event()
        self.index_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.index_runner.finished.connect(self._audio_index_finished)
        self.index_runner.activeChanged.connect(panel.set_loading)
        panel.selectionChanged.connect(self.update_selection)
        panel.viewedStoryChanged.connect(self.update_viewed_story)

    def clear_index(self) -> None:
        self.cancel_index()
        self.audio_index = StoryAudioIndex()
        self._index_error = ""

    def populate(self, content: GameContent | None) -> None:
        self.clear_index()
        self.stories_with_jobs.clear()
        selected_ids: set[str] = set()
        self.catalog_error = None
        if content is not None:
            resumed: tuple[str, ...] = ()
            try:
                resumed = self._read_audio_index(content)
                selected_ids = self.drafts.restore(content, resumed)
            except (OSError, ValueError, PregenerationSetupError) as error:
                self.catalog_error = error
                record_game_import(
                    "preparation-catalog", outcome="failed", reason=str(error)
                )
                selected_ids = self.drafts.fallback(content, resumed)
        self._panel.set_stories(content, selected_ids)
        self.set_status("")
        self._progress.set_detail("")
        # A rejected task can finish synchronously. Its callback needs the new tree.
        if content is not None:
            self._start_audio_migration(content)
        self.statusRefreshRequested.emit()
        self._panel.stories.update_minimum_height()
        self.update_viewed_story()
        self.update_selection()

    def save(self) -> bool:
        try:
            self.drafts.save()
        except (OSError, ValueError, PregenerationSetupError) as error:
            self.set_status(
                f"Unable to save story selection: {error}. Check write access and retry."
            )
            return False
        return True

    def set_status(self, detail: str) -> None:
        self._selection_error = detail
        self._panel.show_notice(detail, error=bool(detail))

    def update_viewed_story(self) -> None:
        item = self._panel.show_current_story()
        if item is None or self.catalog_error is not None:
            return
        selection_id = item.data(0, Qt.ItemDataRole.UserRole)
        checked = self.audio_index.entries.get(selection_id)
        if checked is not None:
            self.render_audio(*checked)
        elif item.checkState(0) == Qt.CheckState.Checked:
            self._panel.story_audio_status.setText(item.toolTip(1))
            self._panel.story_audio_status.show()

    def cancel_index(self) -> None:
        self._index_cancel.set()
        self.index_runner.cancel()

    def reload_audio(self) -> None:
        content = self._panel.content
        if content is None:
            return
        self._index_error = ""
        try:
            self._read_audio_index(content)
        except (OSError, ValueError, PregenerationSetupError) as failure:
            self.catalog_error = failure
        else:
            self._start_audio_migration(content)

    def _read_audio_index(
        self,
        content: GameContent,
        *,
        migration_errors: dict[str, Exception] | None = None,
    ) -> tuple[str, ...]:
        self.cancel_index()
        jobs = tuple(
            job
            for job in self._job_store.catalog.story_jobs(
                content.catalog_story_index_sha256
            )
            if content.shares_audio_policy(job.game_id)
        )
        self.stories_with_jobs = {
            key
            for job in jobs
            if job.status != "cleared"
            for key in job.selected_story_ids
        }
        index = StoryAudioIndex.read(
            content, self._job_store, jobs, self._current_state().playback.game_pack
        )
        self.audio_index = index
        if migration_errors:
            for key, error in migration_errors.items():
                index.entries.setdefault(key, (None, None, error))
        return jobs[-1].selected_story_ids if jobs else ()

    def _start_audio_migration(self, content: GameContent) -> None:
        index = self.audio_index
        if index.pending_jobs or index.pending_active:
            self._index_cancel = Event()
            self.index_runner.start(
                index.migrate, content, self._job_store, self._index_cancel
            )

    def _audio_index_finished(self, result: object, error: Exception | None) -> None:
        content = self._panel.content
        if content is None:
            return
        if error is not None:
            logging.getLogger(__name__).warning(
                "Unable to import saved audio: %s", error
            )
            self._index_error = f"Unable to load saved audio: {error}"
        try:
            self._read_audio_index(
                content, migration_errors=result if isinstance(result, dict) else {}
            )
        except (OSError, ValueError, PregenerationSetupError) as failure:
            self.catalog_error = failure
        self.statusRefreshRequested.emit()
        self.refresh_actions()

    def refresh_actions(self) -> None:
        # Indexing can finish after the shared button has passed to another screen.
        state = self._current_state()
        if state.busy or state.awaiting_confirmation or state.has_results:
            return
        if self.showing_resume or not self._panel.isHidden():
            self.update_selection()

    @property
    def showing_resume(self) -> bool:
        return not self._progress.change_selection.isHidden()

    def render_audio(
        self,
        coverage: StoryAudioCoverage | None,
        active: StoryAudioCoverage | None,
        error: Exception | str | None,
    ) -> None:
        panel = self._panel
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
        state = self._current_state()
        playback = state.playback
        panel.use_prepared_narrator.setVisible(
            active_story
            and playback.force_live_narrator
            and coverage.has_prepared_narrator
            and playback.audio_source_policy != "live-tts-only"
            and playback.speech_rate_percent == 100
        )
        panel.use_prepared_narrator.setEnabled(not state.editor_open)
        playback_warning = (
            _reading_override_reason(coverage, playback) if active_story else ""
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

    def update_statuses(
        self, readiness: StoryReadiness, active_job: PregenerationJob | None
    ) -> None:
        content = self._panel.content
        if content is None:
            return
        selected = (
            set(active_job.selected_story_ids)
            if active_job is not None
            and active_job.catalog_story_index_sha256
            == content.catalog_story_index_sha256
            else set()
        )
        playback = self._current_state().playback

        def status_for(selection: StorySelection) -> tuple[str, str, bool]:
            selection_id = selection.selection_id
            checked = self.audio_index.entries.get(selection_id)
            status, detail, coverage = self._saved_story_status(
                selection, checked, playback
            )
            if selection_id in selected:
                status, detail = readiness.status(
                    selection, readiness.counts(selection.line_ids)
                )
            return (
                status,
                detail,
                checked is not None and coverage is not None and bool(coverage.live),
            )

        self._panel.update_statuses(status_for)

    def _saved_story_status(
        self,
        selection: StorySelection,
        checked: StoryAudioState | None,
        playback: AppSettings,
    ) -> tuple[str, str, StoryAudioCoverage | None]:
        if self.catalog_error is not None:
            return "attention", str(self.catalog_error), None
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
            warning = _reading_override_reason(coverage, playback)
            if warning:
                return "attention", f"{detail}. {warning}", coverage
        return status, detail, coverage

    def can_start_reading(self, selected: tuple[str, ...] | None = None) -> bool:
        if selected is None:
            selected = self._panel.selected_story_ids()
        playback = self._current_state().playback
        return bool(selected) and all(
            checked is not None
            and checked[2] is None
            and checked[1] is not None
            and not checked[1].missing
            and not _reading_override_reason(checked[1], playback)
            for selection_id in selected
            for checked in (self.audio_index.entries.get(selection_id),)
        )

    def prepare_action(self) -> bool:
        state = self._current_state()
        if state.editor_open or state.busy or self.catalog_error is not None:
            return False
        if state.discovering or self.index_runner.active:
            return False
        return self.save()

    def update_selection(self) -> None:
        state = self._current_state()
        self._continue.setVisible(not state.has_results)
        if self.showing_resume:
            self._edit_voices.hide()
            self._continue.setText("Resume generation")
            set_action_icon(self._continue, "wand-sparkles")
            self._continue.setEnabled(
                not state.busy
                and not state.editor_open
                and not state.discovering
                and not self.index_runner.active
                and self.catalog_error is None
                and self._engine_available()
            )
            return
        self._panel.filter_stories()
        if self.catalog_error is not None:
            message = f"Unable to restore generation progress: {self.catalog_error}"
            self.set_status(message)
            self._progress.set_detail("")
            self._panel.line_count.clear()
            self._continue.setEnabled(False)
            self._edit_voices.setEnabled(False)
            self._edit_voices.hide()
            return
        content = self._panel.content
        selected = self._panel.selected_story_ids()
        if content is not None:
            self.drafts.remember(content, selected)
        if state.discovering or self.index_runner.active:
            self._continue.setText(
                "Finding local stories..."
                if state.discovering
                else "Loading saved audio..."
            )
            self._continue.setEnabled(False)
            self._edit_voices.hide()
            if content is not None:
                self._show_selection_context(content, selected)
            return
        can_read = self.can_start_reading(selected)
        saved_manifest = self.audio_index.manifest_for_selection(selected)
        has_story_progress = any(
            selection_id in self.stories_with_jobs
            or bool(checked and checked[0] and checked[0].generated)
            for selection_id in selected
            for checked in (self.audio_index.entries.get(selection_id),)
        )
        self._edit_voices.setVisible(
            content is not None
            and (can_read or saved_manifest is not None or has_story_progress)
            and not self._panel.isHidden()
            and not state.has_results
            and not state.awaiting_confirmation
        )
        engine_ready = bool(selected) and self._engine_available()
        self._edit_voices.setEnabled(
            engine_ready and not state.editor_open and not state.busy
        )
        if not state.has_results and not state.awaiting_confirmation:
            self._continue.setText(
                self._selection_action_label(
                    selected, can_read, saved_manifest, has_story_progress
                )
            )
            set_action_icon(
                self._continue,
                "play" if can_read else "list" if saved_manifest else "wand-sparkles",
            )
        if content is not None:
            self._show_selection_context(content, selected)
        else:
            self._panel.line_count.clear()
        model_required = bool(
            selected and not can_read and saved_manifest is None and not engine_ready
        )
        self._show_selection_blocker(selected, model_required, state.settings)
        self._continue.setVisible(content is not None and not state.has_results)
        self._continue.setEnabled(
            content is not None
            and bool(selected)
            and not model_required
            and not state.editor_open
        )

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
        selected: tuple[str, ...],
        model_required: bool,
        settings: AppSettings,
    ) -> None:
        detail = self._selection_error or self._index_error
        error = bool(detail)
        if not detail and model_required:
            detail = (
                "Accept the XTTS model terms in Settings before generating story audio."
                if settings.offline_speech_backend == "coqui-xtts"
                and not settings.xtts_terms_accepted
                else "A speech model is required to generate story audio."
            )
        if not detail:
            for selection_id in selected:
                checked = self.audio_index.entries.get(selection_id)
                if checked is not None and checked[2] is not None:
                    detail = f"{checked[2]}. Generate audio for this story again."
                    error = True
                    break
        self._panel.show_notice(detail, error=error)

    def _show_selection_context(
        self, content: GameContent, selected: tuple[str, ...]
    ) -> None:
        selected_ids = set(selected)
        selections = [
            item for item in content.selections if item.selection_id in selected_ids
        ]
        line_count = sum(item.line_count for item in selections)
        self._panel.line_count.setText(
            f"{line_count} {'line' if line_count == 1 else 'lines'}" if selected else ""
        )
        self._panel.line_count.setVisible(bool(selected))
        titles = [story_title(item) for item in selections]
        set_labeled_text(
            self._progress.story_context,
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
        self._progress.story_context.setToolTip("\n".join(titles))


def _reading_override_reason(
    coverage: StoryAudioCoverage, settings: AppSettings
) -> str:
    if not coverage.generated:
        return ""
    if settings.audio_source_policy == "live-tts-only":
        return 'Select "Prepared audio, then live TTS" in Settings to use these recordings.'
    if settings.speech_rate_percent != 100:
        return "Reading skips prepared recordings at this speed. Set speech speed to 100% in Settings."
    if settings.force_live_narrator and coverage.has_prepared_narrator:
        return "Reading currently uses live speech for the narrator."
    return ""
