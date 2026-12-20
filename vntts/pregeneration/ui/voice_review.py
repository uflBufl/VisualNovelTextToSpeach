"""Current Stories voice choices shared by the confirmation controls."""

from dataclasses import dataclass

from vntts.pregeneration.jobs.setup import PregenerationJob
from vntts.pregeneration.jobs.voices import (
    VoiceGroup,
    VoicePlan,
    pregeneration_narrator_source_id,
)
from vntts.reading.content.story_content import GameContent
from vntts.settings import AppSettings
from vntts.speech.backends.pocket import model as pocket_model
from vntts.speech.offline_settings import resolve_pregeneration_settings
from vntts.voice_library import VoiceLibrary


@dataclass(frozen=True)
class VoiceReview:
    plan: VoicePlan | None
    job: PregenerationJob | None
    content: GameContent | None
    settings: AppSettings
    unconfirmed_groups: frozenset[str] | None
    editable: bool
    awaiting_confirmation: bool
    narrator_source: str | None

    def groups(self) -> tuple[VoiceGroup, ...]:
        plan = self.plan
        if plan is None or not isinstance(plan.groups, (tuple, list)):
            return ()
        if self.unconfirmed_groups is None:
            return plan.groups
        return tuple(
            group for group in plan.groups if group.group_id in self.unconfirmed_groups
        )

    def needs_narrator(self) -> bool:
        plan = self.plan
        if not plan or not isinstance(plan.groups, (tuple, list)) or not plan.groups:
            return False
        # These engines require a narrator reference even for a dedicated cast.
        return plan.synthesis_backend in {"moss-tts", "fish-s2-pro", "qwen-tts"} or any(
            group.route in {"narrator", "needs-audition"} for group in plan.groups
        )

    def narrator_changed(self, library: VoiceLibrary) -> bool:
        return (
            self.narrator_source is not None
            and self.narrator_source
            != pregeneration_narrator_source_id(
                resolve_pregeneration_settings(self.settings), voice_library=library
            )
        )

    def cloning_changed(self) -> bool:
        plan = self.plan
        return (
            plan is not None
            and plan.synthesis_backend == "pocket-tts"
            and isinstance(plan.pocket_voice_cloning, bool)
            and plan.pocket_voice_cloning
            != pocket_model.pocket_model_ready(plan.synthesis_model)
        )

    def needs_update(self, library: VoiceLibrary) -> bool:
        return self.narrator_changed(library) or self.cloning_changed()
