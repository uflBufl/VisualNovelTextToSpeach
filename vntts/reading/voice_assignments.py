"""Live voice assignments, library refresh and previews for the active reading model."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextvars import copy_context
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from vntts.audio.observer import playback_started_context
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.dialogue import ChapterDialogue
from vntts.speech.backends.pocket import model as pocket_model
from vntts.speech.lifecycle import clear_voice_memory_caches
from vntts.voice_library import VoiceLibraryReadSnapshot
from vntts.voices import (
    VOICE_PREVIEW_CHARACTER,
    CharacterVoice,
    CharacterVoiceRegistry,
    VoiceChoice,
    default_voice_choice_id,
    is_narrator,
    normalize_character_name,
    pocket_tts_preset_voices,
    registry_with_voice_library,
    remember_voice_binding,
    voice_binding_source_id,
)

if TYPE_CHECKING:
    from vntts.controller import AppController, _ExecutorFuture
    from vntts.settings import AppSettings


class ReadingVoiceAssignments:
    def __init__(self, controller: AppController) -> None:
        self.controller = controller
        self._pocket_cloning: bool | None = None

    def configure_model(self) -> None:
        """Capture the active Pocket model's capabilities once per startup."""
        settings = self.controller.settings
        self._pocket_cloning = (
            pocket_model.pocket_model_ready(settings.effective_tts_model)
            if settings.speech_backend == "pocket-tts"
            else None
        )

    def _supported(self, voice: CharacterVoice) -> bool:
        if self._pocket_cloning is None:
            return True
        if voice.references:
            return self._pocket_cloning
        return voice.speaker in pocket_tts_preset_voices

    def _filter_voices(self, registry: CharacterVoiceRegistry) -> None:
        if self._pocket_cloning is None:
            return
        # Hide unusable sources only in the live routing table. An explicit
        # preset must still win over an unavailable manifest recording.
        for key, voice in registry.voices.items():
            if key not in registry.assignments and not self._supported(voice):
                registry.assignments[key] = None
        for key, assigned in registry.assignments.items():
            if assigned is not None and not self._supported(assigned):
                registry.assignments[key] = None

    def _narrator_fallback(self) -> str | Path | None:
        settings = self.controller.settings
        reference = settings.tts_speaker_wav
        if self._pocket_cloning is None:
            return reference
        if reference and (
            self._pocket_cloning or reference in pocket_tts_preset_voices
        ):
            return reference
        for speaker in (settings.narrator_speaker, settings.tts_speaker):
            if speaker in pocket_tts_preset_voices:
                return speaker
        # Leave an unconfigured narrator to the worker's default.
        return "alba" if reference else None

    def prepare_worker_voices(
        self, registry: CharacterVoiceRegistry
    ) -> str | Path | None:
        """Apply the same binding rules before worker startup and on refresh."""
        self._filter_voices(registry)
        narrator = registry.resolve("Narrator")
        if narrator is not None:
            if narrator.references:
                return narrator.references[0]
            if self._pocket_cloning is not None:
                return narrator.speaker
        return self._narrator_fallback()

    def _characters(self) -> list[CharacterVoice]:
        router = self.controller.voice_router
        if router is None:
            return []
        return sorted(
            router.registry.unique_voices(),
            key=lambda voice: voice.character.casefold(),
        )

    def available_characters(self) -> list[str]:
        return [
            "Narrator",
            *(
                voice.character
                for voice in self._characters()
                if not is_narrator(voice.character)
            ),
        ]

    def available_choices(self) -> list[VoiceChoice]:
        controller = self.controller
        if controller.voice_router is None:
            return []
        choices = [
            VoiceChoice(
                default_voice_choice_id,
                "Backend default live voice",
                "Use the speech backend's default live voice",
            )
        ]
        if controller.settings.speech_backend == "pocket-tts":
            choices.extend(
                VoiceChoice(
                    f"preset:{name}",
                    name.replace("_", " ").title(),
                    "Pocket TTS built-in voice",
                )
                for name in pocket_tts_preset_voices
            )
        elif controller.settings.speech_backend == "coqui-xtts":
            speakers = getattr(getattr(controller.tts, "tts", None), "speakers", None)
            choices.extend(
                VoiceChoice(
                    f"preset:{speaker}",
                    str(speaker),
                    "XTTS model speaker",
                )
                for speaker in (speakers or ())
            )
        choices.extend(
            voice.choice() for voice in self._characters() if self._supported(voice)
        )
        seen: set[str] = set()
        unique_choices: list[VoiceChoice] = []
        for choice in choices:
            if choice.id in seen:
                continue
            seen.add(choice.id)
            unique_choices.append(choice)
        return unique_choices

    def _choice(self, source_id: str) -> VoiceChoice:
        for choice in self.available_choices():
            if choice.id == source_id:
                return choice
        raise ValueError("The selected voice is no longer available")

    def assignment_for(self, character: str) -> str | None:
        controller = self.controller
        binding = controller.voice_library.binding(character)
        return str(voice_binding_source_id(binding)) if binding is not None else None

    def preview_choice(self, source_id: str, text: str) -> _ExecutorFuture:
        controller = self.controller
        if not controller.is_ready:
            raise RuntimeError("The speech engine is not ready")
        if controller.is_live_running:
            raise RuntimeError("Stop live reading before previewing a voice")
        if not text or not text.strip():
            raise ValueError("Enter preview text")
        choice = self._choice(source_id)
        controller.status_handler(f"Previewing {choice.label} voice")
        executor = controller.speech_executor
        if executor is None:
            raise RuntimeError("The speech engine is not ready")
        return executor.submit(
            self._preview_voice_choice,
            choice,
            text.strip(),
        )

    def stop_preview(self) -> bool:
        controller = self.controller
        if controller.is_live_running:
            raise RuntimeError("Stop live reading before stopping a voice preview")
        backend = controller.speech_backend
        if isinstance(backend, GeneratedAudioFallbackBackend):
            backend = backend.live_backend
        stop = getattr(backend, "stop", None)
        if callable(stop):
            stop()
            return True
        return False

    def assign(
        self,
        character: str,
        source_id: str,
        *,
        commit_settings: Callable[[AppSettings], object] | None = None,
    ) -> AppSettings:
        character = (character or "").strip()
        if not character:
            raise ValueError("Enter a narrator or character name")
        controller = self.controller
        if controller.is_live_running:
            raise RuntimeError("Stop live reading before changing a voice")
        voice_router = controller.voice_router
        if voice_router is None:
            raise RuntimeError("The speech engine is not ready")
        choice = self._choice(source_id)
        character_key = normalize_character_name(character)
        updated_settings = controller.settings
        if commit_settings is not None:
            commit_settings(updated_settings)
        remember_voice_binding(
            controller.voice_library,
            voice_router.registry,
            character,
            source_id,
            method="manual",
            evidence={"selected_in": "live-voice-controls"},
            algorithm="live-voice-controls-v1",
        )
        self._refresh_saved_assignments(voice_router.registry, character)
        controller.settings = updated_settings
        if character_key == "narrator":
            self._apply_narrator_voice(voice_router.registry.resolve_source(source_id))
        self._clear_voice_runtime_cache()
        controller.reported_unknown_speakers.discard(character_key)
        controller.pending_unknown_speakers.discard(character_key)
        controller.narrator_fallback_speakers.discard(character_key)
        controller.status_handler(f"{choice.label} assigned to {character}")
        return controller.settings

    def project_current_voices(
        self, snapshot: VoiceLibraryReadSnapshot
    ) -> CharacterVoiceRegistry | None:
        """Build CURRENT routing before entering a controller commit lock."""
        router = self.controller.voice_router
        if router is None:
            return None
        return self._project_registry(router.registry, snapshot)

    def _project_registry(
        self,
        registry: CharacterVoiceRegistry,
        snapshot: VoiceLibraryReadSnapshot,
        *,
        role: str | None = None,
    ) -> CharacterVoiceRegistry:
        settings = self.controller.settings
        projected = registry_with_voice_library(
            registry,
            snapshot,
            role=role,
            backend=settings.speech_backend,
            model_name=settings.effective_tts_model,
        )
        if role is None:
            # A cleared CURRENT binding must not reveal an older implicit game voice.
            for key, name in registry.assignment_names.items():
                if key not in projected.assignments:
                    projected.assignments[key] = None
                    projected.assignment_names[key] = name
        self._filter_voices(projected)
        return projected

    def refresh_current_voices(
        self,
        snapshot: VoiceLibraryReadSnapshot,
        *,
        projection: CharacterVoiceRegistry | None = None,
    ) -> None:
        """Commit CURRENT routing without rereading prepared voice references."""
        controller = self.controller
        router = controller.voice_router
        if router is None:
            return
        projected = (
            projection
            if projection is not None
            else self.project_current_voices(snapshot)
        )
        if projected is None:
            return
        registry = router.registry
        registry.voices = projected.voices
        registry.voice_names = projected.voice_names
        registry.assignments = projected.assignments
        registry.assignment_names = projected.assignment_names
        self._apply_narrator_voice(
            registry.resolve("Narrator")
            if snapshot.binding("Narrator") is not None
            else None
        )
        clear_voice_memory_caches(router)

    def _refresh_saved_assignments(
        self, registry: CharacterVoiceRegistry, character: str
    ) -> None:
        snapshot = self.controller.voice_library.read_snapshot()
        canonical = snapshot.canonical_role(character)
        canonical_key = normalize_character_name(canonical)
        roles = [canonical]
        if canonical_key == "narrator":
            roles.extend(
                binding.role
                for binding in snapshot.bindings()
                if binding.route == "narrator"
            )
        canonical_keys = {normalize_character_name(role) for role in roles}
        roles.extend(
            alias
            for alias, role in snapshot.person_aliases().items()
            if normalize_character_name(role) in canonical_keys
        )
        projected = self._project_registry(registry, snapshot, role=canonical)
        registry.voices = projected.voices
        registry.voice_names = projected.voice_names
        for role in roles:
            key = normalize_character_name(role)
            registry.assignments.pop(key, None)
            registry.assignment_names.pop(key, None)
            if key in projected.assignments:
                registry.assignments[key] = projected.assignments[key]
            if key in projected.assignment_names:
                registry.assignment_names[key] = projected.assignment_names[key]

    def clear(
        self,
        character: str,
        *,
        commit_settings: Callable[[AppSettings], object] | None = None,
    ) -> AppSettings:
        character = (character or "").strip()
        if not character:
            raise ValueError("Enter a narrator or character name")
        controller = self.controller
        if controller.is_live_running:
            raise RuntimeError("Stop live reading before changing a voice")
        voice_router = controller.voice_router
        if voice_router is None:
            raise RuntimeError("The speech engine is not ready")
        character_key = normalize_character_name(character)
        if character_key == "narrator":
            updated_settings = controller.settings.updated(
                force_live_narrator=False,
            )
        else:
            updated_settings = controller.settings
        if commit_settings is not None:
            commit_settings(updated_settings)
        controller.voice_library.clear(character)
        self._refresh_saved_assignments(voice_router.registry, character)
        controller.settings = updated_settings
        if character_key == "narrator":
            self._apply_narrator_voice(None)
        self._clear_voice_runtime_cache()
        controller.status_handler(
            "Pregenerated narrator tracks enabled when available"
            if character_key == "narrator"
            else f"Automatic voice routing restored for {character}"
        )
        return controller.settings

    def set_force_live_narrator(
        self,
        enabled: bool,
        *,
        commit_settings: Callable[[AppSettings], object] | None = None,
    ) -> AppSettings:
        controller = self.controller
        if controller.is_live_running:
            raise RuntimeError("Stop live reading before changing Narrator routing")
        enabled = bool(enabled)
        if enabled and self.assignment_for("Narrator") is None:
            raise ValueError("Choose a Narrator voice before forcing live TTS")
        updated_settings = controller.settings.updated(force_live_narrator=enabled)
        if commit_settings is not None:
            commit_settings(updated_settings)
        controller.settings = updated_settings
        controller.status_handler(
            "Narrator will always use live TTS"
            if enabled
            else "Pregenerated Narrator tracks enabled with live voice fallback"
        )
        return controller.settings

    def allow_narrator_fallback(self, character: str) -> bool:
        controller = self.controller
        character = (character or "").strip()
        key = normalize_character_name(character)
        if not key or key == "narrator":
            return False
        controller.pending_unknown_speakers.discard(key)
        controller.narrator_fallback_speakers.add(key)
        controller.narrator_fallback_names[key] = character
        if not controller.is_live_running:
            controller.next_live_narrator_fallback_names[key] = character
        controller.status_handler(f"Using narrator voice for {character}")
        return True

    def unresolved_live_speakers(self) -> tuple[str, ...] | None:
        controller = self.controller
        if controller.settings.read_screen_pages:
            return ()
        if (
            controller.prepared_audio.active
            and not controller.navigation.audio_active()
        ):
            return ()
        if (
            controller.allow_unscoped_live_reading
            or controller.settings.audio_source_policy == "live-tts-only"
        ) and controller.can_start_live_from_ocr():
            return ()
        lookahead = controller.voice_warmup.lookahead()
        scope: tuple[ChapterDialogue | str, ...] | None = lookahead.preflight_rows()
        if not lookahead.store.has_dialogue:
            if controller.live_speaker_corpus_error:
                return None
            if controller.live_speaker_corpus is not None:
                scope = controller.live_speaker_corpus.speakers
        if scope is None:
            return None
        unresolved = []
        seen: set[str] = set()
        for line in scope:
            character = (line if isinstance(line, str) else line.speaker).strip()
            text = None if isinstance(line, str) else line.text
            key = normalize_character_name(character)
            if key in seen or not controller._speaker_requires_voice_decision(
                character,
                text,
                live_preflight=True,
            ):
                continue
            seen.add(key)
            unresolved.append(character)
        return tuple(unresolved)

    def approve_narrator_fallbacks(
        self, characters: Iterable[object]
    ) -> tuple[str, ...]:
        controller = self.controller
        if controller.is_live_running:
            raise RuntimeError("Stop live reading before approving narrator fallbacks")
        approved = {}
        for character in characters:
            name = str(character or "").strip()
            key = normalize_character_name(name)
            if not key or is_narrator(name):
                continue
            approved[key] = name
        controller.next_live_narrator_fallback_names = approved
        return tuple(approved.values())

    def preview(self, character: str, text: str) -> _ExecutorFuture:
        controller = self.controller
        if not controller.is_ready:
            raise RuntimeError("The speech engine is not ready")
        if controller.is_live_running:
            raise RuntimeError("Stop live reading before previewing a voice")
        if not text or not text.strip():
            raise ValueError("Enter preview text")
        controller.status_handler(f"Previewing {character or 'Narrator'} voice")
        executor = controller.speech_executor
        if executor is None:
            raise RuntimeError("The speech engine is not ready")
        if playback_started_context.get() is not None:
            return executor.submit(
                copy_context().run,
                self._preview_voice,
                character or "Narrator",
                text.strip(),
            )
        return executor.submit(
            self._preview_voice,
            character or "Narrator",
            text.strip(),
        )

    def _preview_voice(
        self, character: str, text: str
    ) -> tuple[str, str] | Literal[False]:
        try:
            completed = self.controller._speak_with_live_backend(character, text)
        finally:
            self.controller.diagnostics.refresh()
        return (character, text) if completed else False

    def _preview_voice_choice(
        self, choice: VoiceChoice, text: str
    ) -> tuple[str, str] | Literal[False]:
        voice_router = self.controller.voice_router
        if voice_router is None:
            raise RuntimeError("The speech engine is not ready")
        registry = voice_router.registry
        preview_character = VOICE_PREVIEW_CHARACTER
        preview_key = normalize_character_name(preview_character)
        had_assignment = preview_key in registry.assignments
        previous = registry.assignments.get(preview_key)
        # A preview must not register a new role for the next library refresh.
        registry.assignments[preview_key] = registry.resolve_source(choice.id)
        try:
            self._clear_voice_runtime_cache()
            completed = self.controller._speak_with_live_backend(
                preview_character, text
            )
        finally:
            if had_assignment:
                registry.assignments[preview_key] = previous
            else:
                registry.assignments.pop(preview_key, None)
            self._clear_voice_runtime_cache()
            self.controller.diagnostics.refresh()
        return (choice.label, text) if completed else False

    def _apply_narrator_voice(self, voice: CharacterVoice | None) -> None:
        voice_router = self.controller.voice_router
        if voice_router is None:
            return
        set_narrator_voice = getattr(voice_router, "set_narrator_voice", None)
        if callable(set_narrator_voice):
            set_narrator_voice(voice, self._narrator_fallback())
        else:
            setattr(voice_router, "narrator_voice", voice)

    def _clear_voice_runtime_cache(self) -> None:
        clear_runtime_cache = getattr(
            self.controller.voice_router, "clear_runtime_cache", None
        )
        if callable(clear_runtime_cache):
            clear_runtime_cache()
            return
        cache = getattr(self.controller.voice_router, "audio_cache", None)
        clear = getattr(cache, "clear", None)
        if callable(clear):
            clear()
