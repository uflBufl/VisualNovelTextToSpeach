"""Coordinate generated voice previews and original recordings in Stories."""

import logging
from collections.abc import Callable

from PySide6.QtCore import QEvent, QObject

from vntts.audio.ui.button import set_playback_button_state
from vntts.audio.ui.player import QtPcmPlayer
from vntts.game_narrator import load_original_reference, narrator_preview_plan
from vntts.model_download_ui import ModelSetup
from vntts.pregeneration.jobs.voices import VoiceGroup, VoicePlan
from vntts.pregeneration.playback.audition import COMPARISON_PREVIEW_TEXT
from vntts.pregeneration.ui.confirmation import VoiceConfirmationPanel
from vntts.pregeneration.ui.voice_preview import StoryVoicePreview
from vntts.pregeneration.ui.voice_review import VoiceReview
from vntts.speech.offline_settings import resolve_pregeneration_settings
from vntts.speech.voice_candidate import PregenerationVoiceError
from vntts.voice_library import VoiceLibrary
from vntts.voices import is_narrator


def _sample_text(plan: VoicePlan, group: VoiceGroup) -> str:
    if plan.synthesis_language in {None, "en", "English"}:
        return COMPARISON_PREVIEW_TEXT
    return group.sample_text


class ConfirmationPreview(QObject):
    def __init__(
        self,
        panel: VoiceConfirmationPanel,
        summary: StoryVoicePreview,
        model_setup: ModelSetup,
        library: VoiceLibrary,
        current_review: Callable[[], VoiceReview],
        reference_player: QtPcmPlayer | None,
    ) -> None:
        super().__init__(panel)
        self._panel = panel
        self.summary = summary
        self._model_setup = model_setup
        self._library = library
        self._current_review = current_review
        self.reference_player = reference_player
        self._reference_connected = False
        self.target: str | None = None

        panel.installEventFilter(self)
        panel.installEventFilter(summary)
        panel.play_summary_narrator.clicked.connect(lambda: self.play("narrator"))
        self.summary.statusChanged.connect(self.show_status)
        self.summary.errorOccurred.connect(
            lambda message: panel.set_status(message, error=True)
        )
        self.summary.activeChanged.connect(self._show_state)
        self.summary.stateChanged.connect(
            lambda _state: self._show_state(self.summary.active)
        )
        panel.play_narrator_reference.clicked.connect(self.play_reference)
        self.summary.runner.progressChanged.connect(panel.show_preview_progress)
        panel.previewStopRequested.connect(self.stop_summary)
        panel.previewRequested.connect(lambda group_id: self.play(group_id))

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.Hide
            and self._panel.play_narrator_reference.property("playbackState") != "idle"
        ):
            self.stop_reference()
        return super().eventFilter(watched, event)

    def close(self) -> None:
        self.summary.close()
        self.stop_reference()

    def _show_state(self, active: bool) -> None:
        self._panel.show_preview_state(
            self.target,
            active,
            self.summary.state if active else "idle",
        )

    def show_status(self, message: str) -> None:
        self._panel.show_preview_status(self.target, message)

    def stop_summary(self, *, explicit: bool = False) -> None:
        self.summary.stop(explicit=explicit)
        self._show_state(False)
        self.target = None

    def narrator_request(
        self, review: VoiceReview, role: VoiceGroup | None = None
    ) -> tuple[VoicePlan, VoiceGroup, str]:
        plan = review.plan
        source = review.narrator_source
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
        settings = resolve_pregeneration_settings(review.settings).updated(
            speech_backend=plan.synthesis_backend,
            tts_model=plan.synthesis_model,
            tts_language=plan.synthesis_language,
            tts_profile=plan.synthesis_profile,
        )
        preview = narrator_preview_plan(
            settings, plan.voice_manifest, source, COMPARISON_PREVIEW_TEXT, plan=plan
        )
        return preview, preview.groups[0], source

    def play(self, target: str) -> None:
        if self.target == target and self.summary.active:
            self.stop_summary(explicit=True)
            return

        review = self._current_review()
        if (
            not review.awaiting_confirmation
            or not review.editable
            or review.plan is None
            or review.needs_update(self._library)
        ):
            return
        self.stop_summary()
        self._panel.set_status("")
        self.stop_reference()
        self.target = target
        try:
            if target == "narrator":
                plan, group, source = self.narrator_request(review)
            else:
                selected_group = next(
                    (value for value in review.plan.groups if value.group_id == target),
                    None,
                )
                if selected_group is None:
                    raise ValueError("Select a voice role first.")
                group = selected_group
                if group.route in {"narrator", "needs-audition"}:
                    plan, group, source = self.narrator_request(review, group)
                elif group.route == "voice":
                    plan, source = review.plan, group.source_id
                else:
                    raise ValueError(
                        "Inspect this role and choose a supported voice first."
                    )
            if not self._model_setup.is_ready_for_use(
                plan.synthesis_backend, model_name=plan.synthesis_model
            ):
                self._model_setup.open_catalog()
                return
            self.summary.play(plan, group, source, _sample_text(plan, group))
        except (OSError, ValueError, PregenerationVoiceError) as error:
            logging.getLogger(__name__).exception("Unable to preview story voice")
            self._panel.set_status(f"Unable to preview this voice: {error}", error=True)

    def prepare(
        self,
        review: VoiceReview,
        groups: tuple[VoiceGroup, ...],
        labels: dict[str, str],
    ) -> None:
        plan = review.plan
        assert plan is not None
        if not self._model_setup.is_ready_for_use(
            plan.synthesis_backend, model_name=plan.synthesis_model
        ):
            self.summary.cancel_preparation()
            return
        requests: list[tuple[VoicePlan, VoiceGroup, str, str]] = []

        fallback_roles: list[VoiceGroup | None] = []
        for group in sorted(
            groups,
            key=lambda group: (
                not labels[group.group_id].startswith("automatic"),
                -len(group.line_ids),
                group.character.casefold(),
            ),
        ):
            if group.route == "voice" and not is_narrator(group.character):
                requests.append(
                    (plan, group, group.source_id, _sample_text(plan, group))
                )
            elif group.route in {"narrator", "needs-audition"}:
                fallback_roles.append(group)
        if not self._panel.narrator_panel.isHidden():
            fallback_roles.append(None)
        for role in fallback_roles:
            try:
                request_plan, narrator, source = self.narrator_request(review, role)
            except OSError, ValueError, PregenerationVoiceError:
                continue
            requests.append(
                (request_plan, narrator, source, _sample_text(request_plan, narrator))
            )
        self.summary.prepare(requests)

    def play_reference(self) -> None:
        if self._panel.play_narrator_reference.property("playbackState") != "idle":
            self.stop_reference()
            return
        self.stop_summary()
        review = self._current_review()
        source_id = review.narrator_source
        plan = review.plan
        if not (
            plan is not None
            and plan.voice_manifest
            and isinstance(source_id, str)
            and source_id.startswith("character:")
        ):
            self._panel.set_status(
                "Choose an imported narrator voice before listening."
            )
            return
        set_playback_button_state(
            self._panel.play_narrator_reference,
            "preparing",
            label="original game reference",
        )
        try:
            reference = load_original_reference(
                plan.voice_manifest, source_id, plan=plan
            )
            if self.reference_player is None:
                self.reference_player = QtPcmPlayer(self)
            if not self._reference_connected:
                self._reference_connected = True
                self.reference_player.errorOccurred.connect(
                    lambda _code, message: self._reference_failed(message)
                )
                self.reference_player.playbackStateChanged.connect(
                    self._reference_changed
                )
            self.reference_player.stop()
            clip = self.reference_player.play_bytes(
                reference.payload, source=str(reference.path)
            )
            if clip is None:
                self.stop_reference()
                return
        except Exception as error:
            logging.getLogger(__name__).exception("Unable to play original game voice")
            self._reference_failed(str(error))

    def _reference_changed(self, state: object) -> None:
        current = self._panel.play_narrator_reference.property("playbackState")
        if current == "preparing" and getattr(state, "name", "") == "PlayingState":
            set_playback_button_state(
                self._panel.play_narrator_reference,
                "playing",
                label="original game reference",
            )
        elif current == "playing" and getattr(state, "name", "") == "StoppedState":
            self.stop_reference()

    def stop_reference(self) -> None:
        set_playback_button_state(
            self._panel.play_narrator_reference,
            "idle",
            label="original game reference",
        )
        if self.reference_player is not None:
            self.reference_player.stop()

    def _reference_failed(self, message: str) -> None:
        if self._panel.play_narrator_reference.property("playbackState") != "idle":
            self.stop_reference()
            self._panel.set_status(
                f"Unable to play the original game voice: {message}", error=True
            )
