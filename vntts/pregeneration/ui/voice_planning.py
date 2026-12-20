"""Match the selected cast and review voice choices before preparing audio."""

from collections.abc import Callable
from threading import Event
from time import monotonic

from PySide6.QtCore import QObject, QThreadPool, Signal
from PySide6.QtWidgets import QPushButton

from vntts.action_icons import set_action_icon
from vntts.async_ui import LatestTaskRunner
from vntts.pregeneration.jobs.pack import OfflinePreparationChanges
from vntts.pregeneration.jobs.planning import PlannedVoices, VoicePlanner, review_scope
from vntts.pregeneration.jobs.queue import PregenerationInput
from vntts.pregeneration.jobs.sources import StoryTiming
from vntts.pregeneration.jobs.voices import VoicePlan
from vntts.pregeneration.state import PreparationStage, PreparationState
from vntts.pregeneration.ui.character_voices import CharacterVoiceController
from vntts.pregeneration.ui.confirmation import VoiceConfirmationPanel
from vntts.pregeneration.ui.confirmation_preview import ConfirmationPreview
from vntts.pregeneration.ui.narrator import NarratorController
from vntts.pregeneration.ui.selection import story_count_label, story_title
from vntts.pregeneration.ui.voice_review import VoiceReview
from vntts.reading.content.story_source import StoryContentChanged
from vntts.speech.voice_candidate import PregenerationVoiceError
from vntts.ui_text import set_labeled_text
from vntts.voice_library import VoiceLibrary
from vntts.voices import voice_source_label


class VoicePlanningController(QObject):
    presenting = Signal()
    unavailable = Signal(object)
    controlsEnabled = Signal(bool)
    closeCancelled = Signal()
    replanRequested = Signal()

    def __init__(
        self,
        panel: VoiceConfirmationPanel,
        workflow: PreparationState,
        *,
        planner: VoicePlanner,
        timing: StoryTiming,
        current_review: Callable[[], VoiceReview],
        narrator: NarratorController,
        characters: CharacterVoiceController,
        previews: ConfirmationPreview,
        continue_button: QPushButton,
        thread_pool: QThreadPool,
    ) -> None:
        super().__init__(panel)
        self._panel = panel
        self._workflow = workflow
        self._planner = planner
        self._timing = timing
        self._review = current_review
        self._narrator = narrator
        self._characters = characters
        self._previews = previews
        self._continue = continue_button
        self.runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.plan: VoicePlan | None = None
        self.unconfirmed_groups: frozenset[str] | None = None
        self.changes: OfflinePreparationChanges | None = None
        self._previous: VoicePlan | None = None
        self.change_rows: tuple[tuple[str, str], ...] = ()
        self._review_changes_only = False
        panel.narrator_choice.currentIndexChanged.connect(self.narrator_changed)
        characters.bindingsChanged.connect(self.replanRequested.emit)

    def reset(self) -> None:
        self._workflow.awaiting_confirmation = False
        self._planner.cached = None
        self.plan = self._previous = None
        self.unconfirmed_groups = None
        self.changes = None
        self.change_rows = ()
        self._review_changes_only = False
        self._panel.hide()

    def begin(
        self,
        *,
        reuse_confirmation: bool = False,
        editing: bool = False,
        rematch: bool = False,
    ) -> None:
        # Keep a partial review when editing one of its voices. Editing still
        # requires a click, even if the new choice was confirmed before.
        self._review_changes_only = reuse_confirmation or (
            editing and bool(self.unconfirmed_groups) and not rematch
        )
        self._previous = self.plan if editing else None
        self.plan = None
        self.unconfirmed_groups = None
        self.changes = None
        self._workflow.begin_matching(
            reuse_confirmation=reuse_confirmation, rematch=rematch
        )

    def queue(self, cancel: Event, *, fresh_job: bool = False) -> None:
        queued_at = monotonic()
        self._timing.record("preparation-queued", outcome="queued")
        review = self._review()
        content = review.content
        importer = self._planner.importer
        self.runner.start(
            self._planner.create,
            review.job,
            review.settings,
            cancel,
            ignore_decisions=self._workflow.rematch,
            semantic_enabled=fresh_job
            and content is not None
            and content.provider_id == importer.provider_id
            and content.game == importer.display_name,
            queued_at=queued_at,
            story_ids=review_scope(content, review.job)
            if self._review_changes_only
            else frozenset(),
        )

    def request_refresh(self, error: Exception | None) -> bool:
        current: BaseException | None = error
        while current is not None:
            if isinstance(current, StoryContentChanged):
                if not self._workflow.request_refresh():
                    return False
                self._previews.summary.cancel_preparation()
                self._panel.hide()
                self.plan = None
                self.changes = None
                self._planner.cached = None
                return True
            current = current.__cause__
        return False

    def complete(self, result: object, error: Exception | None) -> Exception | None:
        plan = result.plan if isinstance(result, PlannedVoices) else result
        if error is None and not isinstance(plan, VoicePlan):
            error = TypeError("Voice matching returned an invalid voice plan")
        if error is not None or self._workflow.stop_destination:
            self._workflow.finish()
            self._previous = None
            restore_error = self._narrator.rollback_choice()
            if restore_error is not None:
                if self._workflow.consume_stop():
                    self.closeCancelled.emit()
                return PregenerationVoiceError(
                    "Voice matching stopped, but the previous voice choices could "
                    f"not be restored: {restore_error}"
                )
            return error
        assert isinstance(plan, VoicePlan)
        self._narrator.keep_choice()
        self.unconfirmed_groups = (
            result.unconfirmed if isinstance(result, PlannedVoices) else None
        )
        previous = self._previous
        self._previous = None
        self.change_rows = ()
        if previous is not None:
            old_sources = {
                group.routing_role or group.character: group
                for group in previous.groups
            }
            self.change_rows = tuple(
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
        self.plan = plan
        return None

    def _confirmed(self, source: PregenerationInput | None = None) -> bool:
        # A scoped cast review already checked the individual roles. Otherwise
        # the job is only a hint until the exact generation input is available.
        if self.unconfirmed_groups is not None:
            return not self.unconfirmed_groups
        if source is not None:
            return self._planner.input_store.was_confirmed(source)
        job = self._review().job
        return job is not None and self._planner.input_store.has_saved_confirmation(job)

    def begin_inputs(self) -> bool:
        self.changes = None
        return self._workflow.begin_inputs(self._confirmed)

    def can_generate(self, source: PregenerationInput) -> bool:
        return self._workflow.can_generate(lambda: self._confirmed(source))

    def show(self, plan: VoicePlan) -> None:
        self.plan = plan
        if not self.unconfirmed_groups:
            # A missing narrator or model can still require the full editor.
            self.unconfirmed_groups = None
        try:
            choices = self._narrator.choices(plan)
        except (OSError, ValueError, PregenerationVoiceError) as error:
            self._previews.summary.cancel_preparation()
            self._workflow.awaiting_confirmation = False
            self._panel.hide()
            self.unavailable.emit(error)
            return
        self._workflow.show_confirmation()
        self.presenting.emit()
        self._panel.show()
        self._narrator.set_choices(choices)
        self._panel.character_heading.setText(
            "New or changed voices" if self.unconfirmed_groups else "Character voices"
        )
        self._show_voice_scope()
        self.prepare_previews()
        self._timing.wait_for_action()

    def _show_voice_scope(self) -> None:
        review = self._review()
        content = review.content
        selected = set(review.job.selected_story_ids) if review.job else set()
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
            unit = "episodes" if all(story.is_stage for story in stories) else "items"
            scope = f"{stories[0].parent_story_title} · {len(stories)} {unit}"
        elif stories:
            scope = story_count_label(stories)
        else:
            scope = ""
        self._panel.scope.set_title(scope)
        self._panel.scope.setAccessibleName(scope)

    def prepare_previews(self) -> None:
        review = self._review()
        library = self._characters.read_library()
        groups = review.groups()
        labels = self._characters.selection_labels(groups, library=library)
        self.narrator_changed(library=library, labels=labels)
        self._previews.prepare(review, groups, labels)

    def narrator_changed(
        self,
        _index: int | None = None,
        *,
        library: VoiceLibrary | None = None,
        labels: dict[str, str] | None = None,
    ) -> None:
        self._previews.stop_summary()
        self._previews.stop_reference()
        self._narrator.refresh_choice()
        if library is None:
            library = self._characters.read_library()
        if self.plan is not None:
            self._characters.render_routes(library=library, labels=labels)
        self.refresh(library=library)

    def refresh(self, *, library: VoiceLibrary | None = None) -> None:
        panel = self._panel
        review = self._review()
        ready = review.narrator_source is not None or not review.needs_narrator()
        if library is None:
            library = self._characters.read_library()
        changed = review.needs_update(library)
        preparing = self._workflow.stage is PreparationStage.PREPARING_INPUTS
        if changed and not preparing:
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
                self._confirmation_change_rows() if not preparing else (),
            )
        panel.show_estimate(self.changes if not (changed or preparing) else None)
        panel.change_summary.setVisible(bool(panel.change_summary.text()))
        self._continue.setText("Apply voice changes" if changed else "Generate audio")
        set_action_icon(self._continue, "check" if changed else "wand-sparkles")
        self._continue.setAccessibleDescription(
            "Apply the selected voices and review the updated choices"
            if changed
            else "Generate the selected stories with the voices shown"
        )
        can_change = review.editable
        self._continue.setEnabled(ready and can_change)
        self.controlsEnabled.emit(can_change)
        panel.back_to_story_selection.setEnabled(not preparing)
        self._narrator.update_controls(
            review, can_change=can_change, changed=changed, preparing=preparing
        )
        self._characters.update_actions(library=library, changed=changed)
        panel.set_status(
            "Checking saved audio before generation..."
            if preparing
            else "Choose a narrator before generation."
            if not ready
            else ""
        )

    def _confirmation_change_rows(self) -> tuple[tuple[str, str], ...]:
        rows = self.change_rows
        if len(rows) > 1:
            rows = (("Voice changes", f"{len(rows)} character voices updated"),)
        return rows

    def confirm(self) -> bool:
        self._timing.action("confirm-voices")
        review = self._review()
        if not review.editable:
            return False
        self._previews.stop_reference()
        assert self.plan is not None
        try:
            needs_replan = self._narrator.apply_choice(review)
        except Exception as error:
            self._panel.set_status(
                f"Unable to save the narrator choice: {error}", error=True
            )
            return False
        if needs_replan:
            self.replanRequested.emit()
            return False
        self._workflow.confirm_voices()
        self.controlsEnabled.emit(False)
        self._panel.hide()
        return True
