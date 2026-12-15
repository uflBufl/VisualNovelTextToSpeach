"""Coordinate the character voices shown during Stories confirmation."""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QDialog, QInputDialog, QMessageBox

from vntts.person_link_suggestions import PersonLinkSuggestion
from vntts.pregeneration.jobs.setup import GameContent, PregenerationJob
from vntts.pregeneration.jobs.voices import (
    VoiceGroup,
    VoicePlan,
    pregeneration_narrator_source_id,
    resolve_pregeneration_settings,
)
from vntts.pregeneration.ui.confirmation import VoiceConfirmationPanel
from vntts.pregeneration.ui.selection import story_title
from vntts.pregeneration.ui.voice_routes import voice_route_row
from vntts.settings import AppSettings
from vntts.speech.backends.pocket.model import pocket_model_ready
from vntts.voice_library import (
    VoiceLibrary,
    VoiceLibraryError,
    VoiceLibraryReadSnapshot,
)
from vntts.voices import (
    is_narrator,
    normalize_character_name,
    voice_binding_matches_references,
    voice_binding_source_id,
)


@dataclass(frozen=True)
class CharacterVoiceReview:
    plan: VoicePlan | None
    job: PregenerationJob | None
    content: GameContent | None
    settings: AppSettings
    unconfirmed_groups: frozenset[str] | None
    editable: bool

    def groups(self) -> tuple[VoiceGroup, ...]:
        plan = self.plan
        if plan is None or not isinstance(plan.groups, (tuple, list)):
            return ()
        if self.unconfirmed_groups is None:
            return plan.groups
        return tuple(
            group for group in plan.groups if group.group_id in self.unconfirmed_groups
        )


class CharacterVoiceController(QObject):
    editRequested = Signal(str)
    bindingsChanged = Signal()
    rematchRequested = Signal()

    def __init__(
        self,
        owner: QDialog,
        panel: VoiceConfirmationPanel,
        library: VoiceLibrary,
        current_review: Callable[[], CharacterVoiceReview],
    ) -> None:
        super().__init__(owner)
        self._owner = owner
        self._panel = panel
        self._library = library
        self._current_review = current_review
        self._snapshot: VoiceLibraryReadSnapshot | None = None

        panel.routeChanged.connect(self.update_actions)
        panel.routes.itemDoubleClicked.connect(lambda _item: self.choose_voice())
        panel.inspect_character_voice.clicked.connect(self.choose_voice)
        panel.link_identity.clicked.connect(self.link_person)
        panel.unlink_identity.clicked.connect(self.unlink_person)
        panel.rematch_voices.clicked.connect(self._confirm_rematch)

    def read_library(self) -> VoiceLibraryReadSnapshot:
        self._snapshot = self._library.read_snapshot(self._snapshot)
        return self._snapshot

    def plan_needs_update(
        self,
        *,
        review: CharacterVoiceReview | None = None,
        library: VoiceLibrary | None = None,
    ) -> bool:
        review = review or self._current_review()
        plan = review.plan
        source_id = self._panel.narrator_choice.currentData()
        return (
            source_id is not None
            and source_id
            != pregeneration_narrator_source_id(
                resolve_pregeneration_settings(review.settings),
                voice_library=library or self._library,
            )
        ) or (
            plan is not None
            and plan.synthesis_backend == "pocket-tts"
            and plan.pocket_voice_cloning != pocket_model_ready(plan.synthesis_model)
        )

    def _editable_role(self, review: CharacterVoiceReview) -> str | None:
        role = self._panel.selected_routing_role()
        if not role or not review.editable or self.plan_needs_update(review=review):
            return None
        return role

    def choose_voice(self) -> None:
        role = self._editable_role(self._current_review())
        if role:
            self.editRequested.emit(role)

    def update_actions(
        self, *, library: VoiceLibrary | None = None, changed: bool | None = None
    ) -> None:
        panel = self._panel
        role = panel.selected_routing_role()
        review = self._current_review()
        if library is None:
            library = self.read_library()
        if changed is None:
            changed = self.plan_needs_update(review=review, library=library)
        available = review.editable and not changed
        can_change = role is not None and available
        panel.rematch_voices.setEnabled(
            review.editable
            and review.job is not None
            and review.plan is not None
            and any(not is_narrator(group.character) for group in review.plan.groups)
        )
        panel.inspect_character_voice.setEnabled(can_change)
        for button in panel.preview_buttons.values():
            button.setEnabled(available)
        if role and normalize_character_name(role) == "narrator":
            role = None
        linked = bool(role and library.linked_variant_key(role))
        aliases = _linked_aliases(role, library)
        panel.link_identity.setEnabled(
            can_change and bool(role) and not linked and not aliases
        )
        panel.unlink_identity.setEnabled(can_change and (linked or bool(aliases)))
        suggestions = _suggested_links(role, review.plan, review.job, library)
        panel.show_identity_suggestions(aliases, suggestions)

    def link_person(self) -> None:
        review = self._current_review()
        role = self._editable_role(review)
        plan = review.plan
        if not role or normalize_character_name(role) == "narrator" or plan is None:
            return
        try:
            library = self.read_library()
            suggestions = _suggested_links(role, plan, review.job, library)
            target = self._choose_target(role, plan, suggestions, library)
            if not target or not self._confirm_link(review, role, target):
                return
            self._library.link_person(target, role)
        except (OSError, VoiceLibraryError) as error:
            logging.getLogger(__name__).exception("Unable to link character names")
            self._panel.set_status(f"Unable to link names: {error}", error=True)
            return
        self.bindingsChanged.emit()

    def _choose_target(
        self,
        role: str,
        plan: VoicePlan,
        suggestions: tuple[tuple[str, PersonLinkSuggestion], ...],
        library: VoiceLibrary,
    ) -> str | None:
        role_key = normalize_character_name(role)
        names = [name for name, _ in suggestions]
        known = {role_key, *(normalize_character_name(name) for name in names)}
        other_names = set()
        for group in plan.groups:
            candidate = group.routing_role or group.character
            if (
                normalize_character_name(candidate) == role_key
                or normalize_character_name(group.character) == "narrator"
            ):
                continue
            canonical = library.canonical_role(candidate)
            if normalize_character_name(canonical) not in known:
                other_names.add(canonical)
        names.extend(sorted(other_names, key=str.casefold))
        if len(suggestions) != 1:
            names.insert(0, "")
        prompt = f"Treat {role} as another name for:"
        if len(suggestions) == 1:
            prompt = (
                f"Game evidence suggests {suggestions[0][0]}. "
                "Confirm the identity, or choose another name:"
            )
        target, accepted = QInputDialog.getItem(
            self._owner,
            "Link character names",
            prompt,
            names,
            0,
            True,
        )
        if not accepted:
            return None
        target = target.strip()
        if not target or normalize_character_name(target) == role_key:
            self._panel.set_status(
                "Enter a different character name to share its voice."
            )
            return None
        return target

    def _confirm_link(
        self, review: CharacterVoiceReview, role: str, target: str
    ) -> bool:
        plan = review.plan
        assert plan is not None
        affected_line_ids = {
            line_id
            for group in plan.groups
            if normalize_character_name(group.routing_role or group.character)
            == normalize_character_name(role)
            for line_id in group.line_ids
        }
        content = review.content
        stories = (
            [
                story_title(selection)
                for selection in content.selections
                if review.job is not None
                and selection.selection_id in review.job.selected_story_ids
                and affected_line_ids.intersection(selection.line_ids)
            ]
            if content is not None
            else []
        )
        story_preview = ", ".join(stories[:4]) or "selected stories"
        if len(stories) > 4:
            story_preview += f" and {len(stories) - 4} more"
        return (
            QMessageBox.question(
                self._owner,
                "Link character names",
                f"Treat {role} as another name for {target}? This affects "
                f"{len(affected_line_ids)} lines in {story_preview}, plus future stories. "
                "Both names will share one voice choice and reference list. "
                "The earlier separate choice can be restored by unlinking.",
            )
            == QMessageBox.StandardButton.Yes
        )

    def unlink_person(self) -> None:
        role = self._editable_role(self._current_review())
        if not role or normalize_character_name(role) == "narrator":
            return
        try:
            library = self.read_library()
            if not library.linked_variant_key(role):
                aliases = _linked_aliases(role, library)
                if not aliases:
                    return
                role = aliases[0]
                if len(aliases) > 1:
                    role, accepted = QInputDialog.getItem(
                        self._owner,
                        "Unlink character name",
                        "Name to separate from this character:",
                        aliases,
                        0,
                        False,
                    )
                    if not accepted:
                        return
            if not self._library.unlink_person(role):
                return
        except (OSError, VoiceLibraryError) as error:
            logging.getLogger(__name__).exception("Unable to unlink character name")
            self._panel.set_status(f"Unable to unlink name: {error}", error=True)
            return
        self.bindingsChanged.emit()

    def _confirm_rematch(self) -> None:
        review = self._current_review()
        if review.job is None or not review.editable:
            return
        confirmation = QMessageBox.question(
            self._owner,
            "Rematch character voices?",
            "Reset saved character voice choices for the selected stories and match them again. "
            "The narrator and saved recordings are kept. Reading skips recordings made "
            "with a different voice. Changes to shared characters also apply in other stories.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirmation == QMessageBox.StandardButton.Yes:
            self.rematchRequested.emit()

    def render_routes(
        self,
        *,
        library: VoiceLibrary | None = None,
        labels: dict[str, str] | None = None,
    ) -> None:
        review = self._current_review()
        plan = review.plan
        job_id = plan.job_id if plan is not None else None
        groups = tuple(
            group
            for group in review.groups()
            if normalize_character_name(group.character) != "narrator"
        )
        if library is None:
            library = self.read_library()
        narrator_choice = self._panel.narrator_choice
        source = narrator_choice.currentData()
        narrator = narrator_choice.currentText() if source is not None else None
        saved_narrator = (
            source is not None
            and any(group.route in {"needs-audition", "narrator"} for group in groups)
            and source
            == pregeneration_narrator_source_id(
                resolve_pregeneration_settings(review.settings), voice_library=library
            )
        )
        if labels is None:
            labels = self.selection_labels(groups, library=library)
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
            voice_route_row(
                group,
                status=labels[group.group_id],
                suggested_link=bool(
                    _suggested_links(
                        group.routing_role or group.character, plan, review.job, library
                    )
                ),
                narrator=narrator,
                saved_narrator=saved_narrator,
            )
            for group in ordered
        )
        self._panel.set_routes(job_id, rows)

    def selection_labels(
        self, groups: Sequence[VoiceGroup], *, library: VoiceLibrary | None = None
    ) -> dict[str, str]:
        if library is None:
            library = (
                self.read_library()
                if any(group.resolution.startswith("saved-") for group in groups)
                else self._library
            )
        return {
            group.group_id: self._selection_label(group, library) for group in groups
        }

    @staticmethod
    def _selection_label(group: VoiceGroup, library: VoiceLibrary) -> str:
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


def _linked_aliases(role: str | None, library: VoiceLibrary) -> tuple[str, ...]:
    if role is None:
        return ()
    role_key = normalize_character_name(role)
    aliases = library.person_aliases()
    return tuple(
        sorted(
            alias
            for alias, canonical in aliases.items()
            if normalize_character_name(canonical) == role_key
        )
    )


def _suggested_links(
    role: str | None,
    plan: VoicePlan | None,
    job: PregenerationJob | None,
    library: VoiceLibrary,
) -> tuple[tuple[str, PersonLinkSuggestion], ...]:
    if role is None or plan is None or not plan.person_link_suggestions:
        return ()
    if job is not None and (
        plan.job_id != job.job_id or plan.story_index_sha256 != job.story_index_sha256
    ):
        return ()
    key = normalize_character_name(role)
    relevant = tuple(
        suggestion
        for suggestion in plan.person_link_suggestions
        if key == normalize_character_name(suggestion.left_role)
        or key == normalize_character_name(suggestion.right_role)
    )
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
