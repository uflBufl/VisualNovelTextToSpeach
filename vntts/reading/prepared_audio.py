"""Refresh Reading's recordings and story index without replacing accepted speech."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

from vntts.current_voice import CurrentVoiceSnapshot
from vntts.prepared_audio.store import PreparedAudioStore
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.content.snapshot import PreparedAudioSnapshot
from vntts.reading.dialogue import ChapterMatch
from vntts.reading.live import LiveDialogReader
from vntts.reading.matching.matcher import DialogueMatcher

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.generated_audio import PlaybackLibrary
    from vntts.settings import AppSettings
    from vntts.speech.contracts import SpeechBackend
    from vntts.voices import CharacterVoiceRegistry


@dataclass(frozen=True)
class PreparedAudioSelection:
    inventory: PreparedAudioSnapshot
    snapshot: PreparedAudioSnapshot
    voices: CurrentVoiceSnapshot
    library: PlaybackLibrary | None
    discovered_matcher: DialogueMatcher | None


@dataclass(frozen=True)
class _Refresh:
    settings: AppSettings
    previous: PreparedAudioSelection | None
    matcher: DialogueMatcher
    reader: LiveDialogReader | None
    epoch: int | None
    backend: SpeechBackend | GeneratedAudioFallbackBackend | None
    voice_router: object

    def is_current(
        self, app: AppController, cancelled: Callable[[], bool] | None
    ) -> bool:
        return (
            not app.shutdown_requested.is_set()
            and not (cancelled and cancelled())
            and app.settings is self.settings
            and app.prepared_audio.current is self.previous
            and app.dialogue_matcher is self.matcher
            and app.speech_backend is self.backend
            and app.voice_router is self.voice_router
            and app.live_reader is self.reader
            and (
                self.epoch is None
                or (
                    self.reader is not None
                    and self.reader.frame_route_epoch_is_current(self.epoch)
                )
            )
        )

    @property
    def same_profile(self) -> bool:
        return (
            self.previous is not None
            and self.previous.voices.settings.active_profile_id
            == self.settings.active_profile_id
        )

    def matcher_for(self, snapshot: PreparedAudioSnapshot) -> DialogueMatcher:
        previous = self.previous
        if self.settings.live_sequence_plan:
            bound_store = snapshot.pack_story_store(self.settings)
            if bound_store is not None:
                if self.matcher.store is not bound_store or not self.same_profile:
                    return DialogueMatcher(bound_store)
            elif (
                previous is not None
                and previous.snapshot.pack_story_store(self.settings)
                is self.matcher.store
            ):
                # The sequence no longer has a verified story for its events.
                return DialogueMatcher()
            return self.matcher
        if (
            previous is not None
            and self.same_profile
            and previous.discovered_matcher is not None
            and previous.snapshot.same_dialogue_as(snapshot)
        ):
            return previous.discovered_matcher
        return DialogueMatcher(snapshot.store)

    def position_for(
        self,
        current: ChapterMatch | None,
        snapshot: PreparedAudioSnapshot,
    ) -> ChapterMatch | None:
        # A revision can reorder a chapter or reuse an ID for different dialogue.
        if (
            current is None
            or current.anchor is None
            or self.previous is None
            or not self.same_profile
        ):
            return None
        line = snapshot.rebind_line(self.previous.snapshot, current.anchor)
        return ChapterMatch.confirmed(line) if line is not None else None


class PreparedAudioSession:
    def __init__(
        self,
        app: AppController,
        store: PreparedAudioStore | None,
        discover: Callable[..., PreparedAudioSnapshot],
    ) -> None:
        self._app = app
        self._store = store
        self._discover = discover
        self._checked_at = 0.0
        self.current: PreparedAudioSelection | None = None

    @property
    def active(self) -> bool:
        return self.current is not None

    @property
    def snapshot(self) -> PreparedAudioSnapshot | None:
        current = self.current
        return current.snapshot if current is not None else None

    @property
    def library(self) -> PlaybackLibrary | None:
        current = self.current
        return current.library if current is not None else None

    def refresh(
        self,
        *,
        force: bool = False,
        reuse_inventory: bool = False,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        app = self._app
        with app.navigation.lock:
            previous = self.current
            if previous is None and not force:
                return
            settings = app.settings
            reader = app.live_reader
            request = _Refresh(
                settings=settings,
                previous=previous,
                matcher=app.dialogue_matcher,
                reader=reader,
                epoch=reader.frames.epoch
                if isinstance(reader, LiveDialogReader)
                else None,
                backend=app.speech_backend,
                voice_router=app.voice_router,
            )
            now = monotonic()
            check_archive = force or now - self._checked_at >= 1.0

        if settings.read_screen_pages or not (
            settings.game_window_title or settings.story_index or settings.game_pack
        ):
            self._publish(request, None, DialogueMatcher(), cancelled=cancelled)
            return

        # Discovery, recording checks and voice projection can do file I/O.
        prior_voices = previous.voices if previous is not None else None
        voices = CurrentVoiceSnapshot.capture(app.voice_library, settings, prior_voices)
        voices_changed = voices is not prior_voices
        if force or previous is None or (check_archive and previous.snapshot.changed()):
            inventory = self._load_inventory(
                request, force=force, reuse_inventory=reuse_inventory
            )
            snapshot = inventory.for_settings(settings)
        elif voices_changed:
            inventory, snapshot = previous.inventory, previous.snapshot
        else:
            if check_archive:
                with app.navigation.lock:
                    if request.is_current(app, cancelled):
                        self._checked_at = max(self._checked_at, now)
            return

        matcher = request.matcher_for(snapshot)
        library = (
            previous.library
            if reuse_inventory
            and previous is not None
            and not voices_changed
            and previous.snapshot.sources == snapshot.sources
            and previous.snapshot.catalogs == snapshot.catalogs
            else snapshot.library_for(voices)
        )
        selection = PreparedAudioSelection(
            inventory,
            snapshot,
            voices,
            library,
            matcher if not settings.live_sequence_plan else None,
        )
        projection = (
            app.voice_assignments.project_current_voices(voices.library)
            if voices_changed and previous is not None
            else None
        )
        self._publish(
            request,
            selection,
            matcher,
            cancelled=cancelled,
            checked_at=now if check_archive else None,
            projection=projection,
        )

    def _load_inventory(
        self, request: _Refresh, *, force: bool, reuse_inventory: bool
    ) -> PreparedAudioSnapshot:
        settings = request.settings
        previous = request.previous
        if previous is None:
            self._app.status_handler("Loading game dialogue...")
        return self._discover(
            self._store or PreparedAudioStore(),
            game_pack=settings.game_pack,
            story_index=settings.story_index,
            generated_audio_manifest=settings.generated_audio_manifest,
            warn=self._app.status_handler,
            previous=(
                previous.inventory
                if previous is not None and (not force or reuse_inventory)
                else None
            ),
            game_window_title=settings.game_window_title,
            revalidate_previous=reuse_inventory,
        )

    def _publish(
        self,
        request: _Refresh,
        selection: PreparedAudioSelection | None,
        matcher: DialogueMatcher,
        *,
        cancelled: Callable[[], bool] | None,
        checked_at: float | None = None,
        projection: CharacterVoiceRegistry | None = None,
    ) -> None:
        app = self._app
        backend = request.backend
        previous = request.previous
        rebind = (
            selection.snapshot
            if selection is not None
            and not request.settings.live_sequence_plan
            and matcher is not request.matcher
            else None
        )
        while True:
            # Resolve outside both locks. If navigation advances during the
            # lookup, retry only this line against the already built catalog.
            current = request.matcher.current_match
            position = (
                request.position_for(current, rebind) if rebind is not None else None
            )
            # Wait for reservations without holding the story lock, even on unbind.
            with (
                backend.generated_preflight_lock
                if isinstance(backend, GeneratedAudioFallbackBackend)
                else nullcontext(),
                app.navigation.lock,
            ):
                if not request.is_current(app, cancelled):
                    return
                if rebind is not None:
                    if request.matcher.current_match is not current:
                        continue
                    matcher.last_resolution_diagnostics = {}
                    matcher.current_match = position
                if checked_at is not None:
                    self._checked_at = max(self._checked_at, checked_at)
                app.audio_routing.fish_context.invalidate()
                app.reading_content.retain_catalogs(
                    selection.snapshot.catalogs if selection is not None else ()
                )
                if (
                    selection is not None
                    and previous is not None
                    and selection.voices is not previous.voices
                ):
                    app.voice_assignments.refresh_current_voices(
                        selection.voices.library, projection=projection
                    )
                app.dialogue_matcher = matcher
                if isinstance(backend, GeneratedAudioFallbackBackend):
                    backend.library = (
                        selection.library
                        if selection is not None
                        and request.settings.audio_source_policy != "live-tts-only"
                        else None
                    )
                    backend.line_resolver = matcher
                self.current = selection
                return
