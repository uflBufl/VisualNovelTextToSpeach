"""Generation details, results and playable chapter status."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vntts.action_icons import set_action_icon
from vntts.pregeneration.jobs.generation import OfflineGenerationProgress
from vntts.pregeneration.jobs.pack import OfflinePackResult, OfflinePreparationChanges
from vntts.pregeneration.ui.failures import PreparationFailuresPanel
from vntts.pregeneration.ui.results import StoryGenerationSummary
from vntts.pregeneration.ui.selection import (
    StoryStatusTree,
    story_count_label,
    story_title,
)
from vntts.reading.content.story_content import GameContent
from vntts.reading.content.story_selections import StorySelection
from vntts.section_button import SectionButton
from vntts.settings import AppSettings
from vntts.source_audio_progress import SourceAudioProgress
from vntts.speech.presentation import (
    compact_runtime_label,
    speech_configuration_label,
    speech_configuration_rows,
)
from vntts.ui_text import copy_text_button, set_labeled_text


@dataclass(frozen=True)
class StoryReadiness:
    """Playback availability shared by the library and generation views."""

    ready: set[str]
    reading_line_id: str | None
    reported: bool
    has_snapshot: bool
    phase: str

    def counts(self, line_ids: Sequence[str]) -> tuple[int, int, int]:
        ready_count = sum(line_id in self.ready for line_id in line_ids)
        ready_prefix = 0
        start = (
            line_ids.index(self.reading_line_id)
            if self.reading_line_id in line_ids
            else 0
        )
        for line_id in line_ids[start:]:
            if line_id not in self.ready:
                break
            ready_prefix += 1
        return ready_count, ready_prefix, start

    def status(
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
        if self.has_snapshot:
            return (
                "preparing",
                f"0/{selection.line_count} lines ready; waiting for the first "
                f"consecutive line from {'current line' if start else 'selection start'}",
            )
        return "preparing", self.phase


class GenerationProgressPanel(QWidget):
    def __init__(
        self, thread_pool: QThreadPool, configuration_details: Callable[[], str]
    ) -> None:
        super().__init__()
        self.story_context = QLabel("Select the stories you want to read.")
        self.story_context.setWordWrap(True)
        self.story_context.setAccessibleName("Selected stories")
        self.story_context.hide()
        self.resume_status = QLabel()
        self.resume_status.setTextFormat(Qt.TextFormat.PlainText)
        self.resume_status.setWordWrap(True)
        self.resume_status.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        self.resume_status.setAccessibleName("Story generation status detail")
        self.phase = QLabel()
        self.phase.setTextFormat(Qt.TextFormat.PlainText)
        self.phase.setWordWrap(True)
        self.phase.setProperty("heading", True)
        self.phase.setAccessibleName("Story generation stage")
        phase_font = self.phase.font()
        phase_font.setBold(True)
        phase_font.setPointSizeF(phase_font.pointSizeF() * 1.2)
        self.phase.setFont(phase_font)
        self.game_title = QLabel(wordWrap=True)
        self.game_title.setTextFormat(Qt.TextFormat.PlainText)
        self.game_title.setProperty("heading", True)
        self.scope = QWidget()
        scope_layout = QHBoxLayout(self.scope)
        scope_layout.setContentsMargins(0, 0, 0, 0)
        scope_layout.setSpacing(12)
        scope_layout.addWidget(self.game_title)
        self.selected_stories = QLabel()
        self.selected_chapters = QLabel()
        for label, name in (
            (self.selected_stories, "Selected stories"),
            (self.selected_chapters, "Selected chapters"),
        ):
            label.setAccessibleName(name)
            scope_layout.addWidget(label)
        self.configuration = QLabel()
        self.configuration.setWordWrap(True)
        self.configuration.setAccessibleName("Locked generation configuration")
        self.copy_configuration = copy_text_button(
            "Copy config details", configuration_details, self
        )
        self.copy_configuration.setAccessibleName(
            "Copy locked generation configuration"
        )
        self.bar = QProgressBar()
        self.bar.setAccessibleName("Audio generation progress")
        self.bar.setTextVisible(True)
        self.counts = QLabel()
        self.counts.setAccessibleName("Processed lines")
        self.counts.setWordWrap(True)
        self.counts.setProperty("roleCaption", True)
        self.timing = QLabel()
        self.timing.setTextFormat(Qt.TextFormat.PlainText)
        self.timing.setWordWrap(True)
        self.timing.setAccessibleName("Progress freshness and remaining time")
        self.timing.setProperty("step", True)
        self.timing.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.runtime = QLabel()
        self.runtime.setWordWrap(True)
        self.runtime.setTextFormat(Qt.TextFormat.PlainText)
        self.runtime.setAccessibleName("Offline generation device")
        self.results_summary = StoryGenerationSummary()
        self._build_progress_story_readiness()
        self._layout_progress_panel(thread_pool)

    def _build_progress_story_readiness(self) -> None:
        self.story_readiness_label = QLabel("Reading availability")
        self.story_readiness_label.setToolTip(
            "Includes original game audio and prepared speech. Read without waiting "
            "shows how many lines can be read in a row from the start or current "
            "position before more audio is needed."
        )
        self.story_readiness_label.setProperty("roleCaption", True)
        self.read_hint = QLabel(wordWrap=True)
        self.read_hint.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.read_hint.hide()
        self.story_readiness = StoryStatusTree()
        self.story_readiness.setColumnCount(3)
        self.story_readiness.setHeaderLabels(
            ["Story", "Ready lines", "Read without waiting"]
        )
        self.story_readiness.setRootIsDecorated(False)
        self.story_readiness.setItemsExpandable(True)
        self.story_readiness.setIndentation(18)
        self.story_selections: tuple[StorySelection, ...] = ()
        self._story_items: dict[str, QTreeWidgetItem] = {}
        self._story_groups: list[tuple[QTreeWidgetItem, tuple[str, ...]]] = []
        self.story_readiness.setAlternatingRowColors(True)
        self.story_readiness.header().setStretchLastSection(False)
        self.story_readiness.header().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        for column in (1, 2):
            self.story_readiness.header().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        self.story_readiness.setAccessibleName("Audio availability by story")
        self.story_readiness.setAccessibleDescription(
            "Story totals cover selected items. Use Left and Right to collapse "
            "or expand a story."
        )
        self.story_readiness.setSelectionMode(
            QAbstractItemView.SelectionMode.NoSelection
        )
        self.story_readiness.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.story_readiness.setWordWrap(True)
        self.story_readiness.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored
        )
        self.story_readiness.setMinimumHeight(134)

    def _layout_progress_panel(self, thread_pool: QThreadPool) -> None:
        progress_layout = QVBoxLayout(self)
        progress_layout.setContentsMargins(0, 0, 0, 0)
        title = QHBoxLayout()
        title.addWidget(self.phase, 1)
        title.addWidget(self.scope)
        progress_layout.addLayout(title)
        progress_layout.addWidget(self.resume_status)
        progress_layout.addWidget(self.bar)
        line = QHBoxLayout()
        line.addWidget(self.counts, 2)
        line.addWidget(self.timing, 3)
        progress_layout.addLayout(line)
        progress_layout.addWidget(self.results_summary)
        self.failures = PreparationFailuresPanel(self, thread_pool=thread_pool)
        self.failures.line_location = self._failure_location
        progress_layout.addWidget(self.failures)
        self.readiness_panel = QWidget()
        chapters = QVBoxLayout(self.readiness_panel)
        chapters.setContentsMargins(0, 0, 0, 0)
        readiness = QHBoxLayout()
        readiness.addWidget(self.story_readiness_label)
        readiness.addWidget(self.read_hint, 1)
        chapters.addLayout(readiness)
        chapters.addWidget(self.story_readiness, 1)
        progress_layout.addWidget(self.readiness_panel, 1)
        self.failures.toggle.toggled.connect(self.readiness_panel.setHidden)
        self.change_selection = QPushButton("Change stories or voices...")
        set_action_icon(self.change_selection, "pencil")
        self.change_selection.hide()
        progress_layout.addWidget(
            self.change_selection, alignment=Qt.AlignmentFlag.AlignLeft
        )
        self.details_toggle = SectionButton("Generation details")
        self.details_toggle.setAccessibleDescription(
            "Show device, locked voice and model configuration, and source details"
        )
        progress_layout.addWidget(
            self.details_toggle, alignment=Qt.AlignmentFlag.AlignLeft
        )
        self.details = QWidget()
        details_layout = QVBoxLayout(self.details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        configuration_row = QHBoxLayout()
        configuration_row.addWidget(self.configuration, 1)
        configuration_row.addWidget(self.copy_configuration)
        details_layout.addWidget(self.runtime)
        details_layout.addLayout(configuration_row)
        details_layout.addWidget(self.story_context)
        progress_layout.addWidget(self.details)
        self.details.hide()
        self.details_toggle.toggled.connect(self.details.setVisible)
        self.hide()

    def show_phase(
        self, phase: str, detail: str, settings: AppSettings, narrator: str | None
    ) -> None:
        self.phase.setText(phase)
        self.results_summary.hide()
        self.failures.set_saved_fallbacks(None)
        self.change_selection.hide()
        self.bar.show()
        set_labeled_text(
            self.configuration,
            speech_configuration_rows(settings, narrator=narrator),
        )
        self.configuration.setToolTip(
            speech_configuration_label(settings, narrator=narrator)
        )
        self.set_detail(detail)

    def show_scope(
        self, content: GameContent | None, selected: tuple[str, ...]
    ) -> None:
        selections = [
            selection
            for selection in (content.selections if content else ())
            if selection.selection_id in selected
        ]
        chapter_count = sum(
            selection.parent_story_id is not None for selection in selections
        )
        self.game_title.setText(content.display_name if content else "")
        self.game_title.setVisible(content is not None)
        self.scope.setVisible(content is not None)
        self.selected_stories.setText(story_count_label(selections))
        self.selected_chapters.setText(
            f"{chapter_count} {'chapter' if chapter_count == 1 else 'chapters'}"
        )
        self.selected_chapters.setVisible(bool(chapter_count))

    def show_waiting(self) -> None:
        self.bar.setRange(0, 0)
        self.bar.setFormat("")
        self.bar.setAccessibleName("Generation progress")
        self.counts.setAccessibleName("Generation progress counts")
        self.set_timing("")
        self.set_runtime("")

    def show_source_audio_progress(self, value: SourceAudioProgress) -> None:
        phases = {
            "duration": ("Measuring selected game speech", "source-audio lines"),
            "semantics": ("Classifying selected game speech", "source-audio lines"),
            "references": ("Preparing character voices", "voice references"),
            "portraits": ("Finding character portraits", "game archives"),
        }
        phase, unit = phases[value.stage]
        self.phase.setText(phase)
        self.bar.setAccessibleName("Story scan progress")
        self.counts.setAccessibleName("Story scan progress counts")
        self.bar.setRange(0, max(1, value.total))
        self.bar.setValue(value.processed)
        counts = f"{value.processed} of {value.total} {unit} checked"
        self.bar.setFormat(counts)
        self.counts.setText(counts)
        self.counts.show()
        self.set_detail(
            "Saving scanned story data..."
            if value.state == "publishing"
            else phase + "..."
        )

    def set_runtime(self, detail: str) -> None:
        self.runtime.setText(compact_runtime_label(detail))
        self.runtime.setToolTip(detail)
        self.runtime.setVisible(bool(detail))

    def set_detail(self, detail: str) -> None:
        self.resume_status.setText(detail)
        self.resume_status.setVisible(bool(detail))

    def show_counts(
        self,
        progress: OfflineGenerationProgress,
        progress_items: int,
        changes: OfflinePreparationChanges | None,
    ) -> None:
        original = changes.original if changes is not None else 0
        skipped = max(
            changes.omissions if changes is not None else 0,
            progress.other_terminal - progress.live_fallbacks,
        )
        total = original + progress_items
        queued = max(
            0,
            total
            - original
            - skipped
            - progress.generated
            - progress.live_fallbacks
            - progress.failed,
        )
        self.bar.hide()
        self.counts.setAccessibleName("Processed lines")
        self.counts.setTextFormat(Qt.TextFormat.PlainText)
        self.counts.setText(f"{total - queued:,} of {total:,} lines processed")
        self.counts.show()
        self.results_summary.update_counts(
            total=total,
            original=original,
            skipped=skipped,
            generated=progress.generated,
            fallback=progress.live_fallbacks,
            failed=progress.failed,
            queued=queued,
        )

    def clear_counts(self) -> None:
        self.counts.clear()
        self.counts.hide()
        self.results_summary.hide()

    def set_timing(self, value: str) -> None:
        self.timing.setText(value)
        self.timing.setVisible(bool(value))

    def show_results(
        self, pack: OfflinePackResult, accepted: frozenset[str], selected_lines: int
    ) -> None:
        # A cumulative pack can cover more chapters than the user selected.
        # Keep the whole pack for playback, publication and later reviews.
        selected = self.story_selections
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
            total = pack.story_lines or selected_lines
            original, skipped, generated = (
                pack.original_audio_lines,
                pack.omissions,
                pack.approved,
            )
            fallbacks = pack.fallback_line_ids
        reviewed = len(accepted & fallbacks)
        self.results_summary.update_counts(
            total=total,
            original=original,
            skipped=skipped,
            generated=generated + reviewed,
            fallback=(len(fallbacks) if pack.line_routes else pack.live_fallbacks)
            - reviewed,
        )
        self.failures.set_saved_fallbacks(fallbacks)

    def _failure_location(self, line_id: str) -> str:
        for selection in self.story_selections:
            if line_id in selection.line_ids:
                position = selection.line_ids.index(line_id) + 1
                return f"{story_title(selection)} · Line {position}"
        return ""

    def show_readiness(
        self,
        selections: tuple[StorySelection, ...],
        readiness: StoryReadiness,
        *,
        active: bool,
        can_read: bool,
        live_only: bool,
    ) -> None:
        reported = readiness.reported
        if selections != self.story_selections:
            self._build_readiness_story_rows(selections)
        self.story_readiness_label.setVisible(bool(selections))
        self.story_readiness.setVisible(bool(selections))
        self.read_hint.setVisible(bool(selections) and reported and active)
        if not selections:
            return

        chapters_only = all(
            selection.is_stage for selection in selections if selection.parent_story_id
        )
        group_detail = (
            "Readiness covers only the selected chapters. Expand to inspect each chapter."
            if chapters_only
            else "Expand to see readiness for each selected item."
        )
        complete = 0
        for selection in selections:
            item = self._story_items[selection.selection_id]
            counts = readiness.counts(selection.line_ids) if reported else None
            detail = readiness.status(selection, counts)[1] if counts else ""
            self._set_readiness_item(item, selection.line_count, counts, detail)
            if counts and counts[0] == selection.line_count:
                complete += 1
        for parent, line_ids in self._story_groups:
            self._set_readiness_item(
                parent,
                len(line_ids),
                readiness.counts(line_ids) if reported else None,
                group_detail,
            )
        heading = "Reading availability"
        if reported:
            chapters = sum(selection.is_stage for selection in selections)
            total = len(selections)
            if chapters == total:
                unit = "chapter" if total == 1 else "chapters"
            elif any(selection.is_map_content for selection in selections) or chapters:
                unit = "selection" if total == 1 else "selections"
            else:
                unit = "story" if total == 1 else "stories"
            heading = f"{complete} of {total} {unit} ready"
        self.story_readiness_label.setText(heading)
        if self.read_hint.isHidden():
            return
        if not can_read:
            hint = "Preparing playback…" if complete else "Waiting for playable audio."
        elif live_only:
            hint = "Reading is set to live speech only."
        elif readiness.reading_line_id is not None:
            hint = (
                "Reading in progress."
                if readiness.reading_line_id in readiness.ready
                else "Waiting for the current line."
            )
        elif not complete:
            hint = "You can read now. Playback may pause for unfinished lines."
        else:
            hint = "You can read while generation continues."
        self.read_hint.setText(hint)

    def _build_readiness_story_rows(
        self, selections: tuple[StorySelection, ...]
    ) -> None:
        self.story_readiness.clear()
        self._story_items.clear()
        groups: dict[tuple[str, str], tuple[QTreeWidgetItem, list[str]]] = {}
        for selection in selections:
            parent = None
            if (
                selection.parent_story_id is not None
                and selection.parent_story_title is not None
            ):
                key = (selection.kind, selection.parent_story_id)
                if key not in groups:
                    parent = QTreeWidgetItem(self.story_readiness)
                    parent.setText(0, selection.parent_story_title)
                    parent.setToolTip(0, selection.parent_story_title)
                    font = parent.font(0)
                    font.setBold(True)
                    parent.setFont(0, font)
                    groups[key] = (parent, [])
                parent, lines = groups[key]
                lines.extend(selection.line_ids)
            item = QTreeWidgetItem(
                parent if parent is not None else self.story_readiness
            )
            item.setText(0, story_title(selection, grouped=True))
            item.setToolTip(0, story_title(selection))
            self._story_items[selection.selection_id] = item
        self.story_selections = selections
        self._story_groups = [
            (parent, tuple(dict.fromkeys(lines))) for parent, lines in groups.values()
        ]
        self.story_readiness.setRootIsDecorated(bool(groups))
        if groups and self.story_readiness.topLevelItemCount() == 1:
            only_story, _lines = self._story_groups[0]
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
        self.story_readiness.set_status_icon(item, status)
        item.setText(1, count)
        item.setText(2, continuity)
        for column in range(3):
            if column:
                item.setToolTip(column, detail)
            item.setData(column, Qt.ItemDataRole.AccessibleDescriptionRole, detail)


def _readiness_continuity(
    ready: int, total: int, consecutive: int, start: int, *, grouped: bool = False
) -> str:
    if ready == total:
        return "All selected lines" if grouped else "All lines"
    location = "current line" if start else "selected start" if grouped else "start"
    return f"{consecutive} from {location}" if consecutive else f"Waiting at {location}"
