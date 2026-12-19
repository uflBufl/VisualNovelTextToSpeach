"""Manage narrator choices and provisional bindings during Stories confirmation."""

from collections.abc import Callable

from PySide6.QtCore import QObject, Signal

from vntts.pregeneration.jobs.voices import (
    VoicePlan,
    pregeneration_narrator_source_id,
    voice_catalog_for_manifest,
)
from vntts.pregeneration.ui.confirmation import VoiceConfirmationPanel
from vntts.pregeneration.ui.voice_review import VoiceReview
from vntts.settings import AppSettings
from vntts.speech.backends.pocket import model as pocket_model
from vntts.speech.offline_settings import resolve_pregeneration_settings
from vntts.speech.presentation import (
    speech_configuration_label,
    speech_configuration_rows,
)
from vntts.voice_library import (
    VoiceBindingRollback,
    VoiceLibrary,
    VoiceLibraryError,
)
from vntts.voices import (
    CharacterVoiceRegistry,
    VoiceChoice,
    built_in_speaker_label,
    built_in_speakers,
    compatible_voice_binding,
    default_voice_choice_id,
    is_narrator,
    remember_voice_binding,
    voice_binding_label,
    voice_source_label,
)


class NarratorController(QObject):
    bindingChanged = Signal()

    def __init__(
        self,
        panel: VoiceConfirmationPanel,
        library: VoiceLibrary,
        current_review: Callable[[], VoiceReview],
    ) -> None:
        super().__init__(panel)
        self._panel = panel
        self._library = library
        self._current_review = current_review
        self._rollback: VoiceBindingRollback | None = None

    def configuration(self) -> tuple[AppSettings, str | None]:
        review = self._current_review()
        settings = resolve_pregeneration_settings(review.settings)
        if review.awaiting_confirmation and review.plan is not None:
            plan = review.plan
            if isinstance(plan.synthesis_backend, str):
                settings = settings.updated(
                    speech_backend=plan.synthesis_backend,
                    tts_model=plan.synthesis_model,
                )
            narrator = (
                self._panel.narrator_choice.currentText()
                if review.narrator_source is not None
                else "Not selected for generation"
            )
            return settings, narrator
        binding = compatible_voice_binding(
            self._library.binding("Narrator"), settings.speech_backend
        )
        label = voice_binding_label(binding)
        return settings, voice_source_label(label) if label is not None else None

    def refresh_label(self) -> None:
        settings, narrator = self.configuration()
        self._panel.confirmed_narrator.setText(
            speech_configuration_rows(settings, narrator=narrator)[0][1]
        )
        self._panel.confirmed_narrator.setToolTip(
            self.configuration_label((settings, narrator))
        )

    def configuration_label(
        self, configuration: tuple[AppSettings, str | None] | None = None
    ) -> str:
        settings, narrator = configuration or self.configuration()
        return "Settings for this generation\n" + speech_configuration_label(
            settings, narrator=narrator
        )

    def choices(self, plan: VoicePlan) -> tuple[VoiceChoice, ...]:
        choices: list[VoiceChoice] = []
        if isinstance(plan.synthesis_backend, str):
            backend, model = plan.synthesis_backend, plan.synthesis_model
        else:
            settings = resolve_pregeneration_settings(self._current_review().settings)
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
            backend != "pocket-tts" or pocket_model.pocket_model_ready(model)
        ):
            catalog = voice_catalog_for_manifest(
                plan.voice_manifest, plan if isinstance(plan, VoicePlan) else None
            )
            choices.extend(catalog.narrator_choices(backend))
        return tuple(choices)

    def set_choices(self, choices: tuple[VoiceChoice, ...]) -> None:
        current = pregeneration_narrator_source_id(
            resolve_pregeneration_settings(self._current_review().settings),
            voice_library=self._library,
        )
        self._panel.set_narrator_choices(choices, current)

        review = self._current_review()
        self._panel.narrator_panel.setVisible(
            review.unconfirmed_groups is None
            or (review.needs_narrator() and review.narrator_source is None)
            or any(
                is_narrator(group.character)
                or group.route in {"narrator", "needs-audition"}
                for group in review.groups()
            )
        )

    def restore_selection(self, source: str | None) -> None:
        if source is None:
            return
        choice = self._panel.narrator_choice
        index = choice.findData(source)
        if index >= 0:
            choice.setCurrentIndex(index)
        else:
            self._panel.set_status(
                "The previous narrator is unavailable with this model. "
                "Choose another narrator before generation."
            )

    def refresh_choice(self) -> None:
        choice = self._panel.narrator_choice
        source_id = choice.currentData()
        choice.setToolTip(choice.currentText())
        self.refresh_label()
        self._panel.play_narrator_reference.setEnabled(
            isinstance(source_id, str) and source_id.startswith("character:")
        )

    def update_controls(
        self, review: VoiceReview, *, can_change: bool, changed: bool, preparing: bool
    ) -> None:
        panel = self._panel
        source_id = review.narrator_source
        panel.narrator_choice.setEnabled(can_change)
        panel.edit_confirmed_narrator.setEnabled(not preparing)
        can_preview = isinstance(source_id, str) and (
            source_id.startswith("character:")
            or source_id == default_voice_choice_id
            and review.plan is not None
            and review.plan.synthesis_backend == "zonos3-mini"
            or source_id.startswith("preset:")
            and review.plan is not None
            and review.plan.synthesis_backend == "pocket-tts"
        )
        panel.play_summary_narrator.setEnabled(
            can_preview and not changed and can_change
        )
        panel.play_summary_narrator.setToolTip(
            "Play the narrator preview shown here."
            if can_preview
            else "Choose a narrator voice in Voices."
        )

    def apply_choice(self, review: VoiceReview) -> bool:
        """Save an inline choice pending a new plan. Return whether to rematch."""
        if not review.narrator_changed(self._library):
            return review.cloning_changed()
        source_id = review.narrator_source
        plan = review.plan
        assert source_id is not None and plan is not None
        rollback = self._library.binding_rollback()
        manifest = plan.voice_manifest
        catalog = (
            voice_catalog_for_manifest(manifest, plan)
            if manifest and source_id.startswith("character:")
            else None
        )
        registry = catalog.registry if catalog else CharacterVoiceRegistry()
        if source_id.startswith("preset:") and source_id.removeprefix(
            "preset:"
        ) not in built_in_speakers(
            plan.synthesis_backend,
            plan.synthesis_model,
        ):
            raise ValueError(
                "This built-in voice is unavailable with the selected model."
            )
        expected = None
        if catalog:
            reason = catalog.narrator_duration_rejection_reason(
                source_id, plan.synthesis_backend
            )
            if reason:
                raise ValueError(reason)
            selected = registry.resolve_source(source_id)
            if selected:
                expected = catalog.published_hashes(selected)
        remember_voice_binding(
            self._library,
            registry,
            "Narrator",
            source_id,
            method="manual",
            evidence={"selected_in": "story-preparation"},
            algorithm="story-preparation-v1",
            rollback=rollback,
            expected_reference_sha256s=expected,
        )

        self._rollback = rollback
        self.bindingChanged.emit()
        return True

    def keep_choice(self) -> None:
        self._rollback = None

    def rollback_choice(self) -> Exception | None:
        rollback = self._rollback
        self._rollback = None
        if rollback is None:
            return None
        try:
            if not self._library.rollback_bindings(rollback):
                return VoiceLibraryError(
                    "Voice bindings changed concurrently; rollback was skipped"
                )
            self.bindingChanged.emit()
        except Exception as error:
            return error
        return None
