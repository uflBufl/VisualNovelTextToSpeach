"""Select and prepare Reading audio from game speech, recordings or live voices."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from enum import Enum, auto
from threading import Lock
from time import monotonic
from typing import Protocol, TypeGuard

from vntts.audio.events import fish_literal_text, spoken_text_for_tts, stale_fish_text
from vntts.audio.output import PlaybackAudioOutput
from vntts.audio.playback import (
    PlaybackOutcome,
    PreparedPlayback,
    SilentPlayback,
    prepare_silent_playback,
    prepare_spoken_text,
)
from vntts.bounded_cache import BoundedCache
from vntts.generated_audio import (
    GeneratedAudioLibrary,
    GeneratedAudioReference,
    LiveFallbackDecision,
    PreparedGeneratedAudio,
    entry_has_stale_fish_text,
    entry_renders_audio_events,
)
from vntts.prepared_audio.live_fallback import (
    LIVE_FALLBACK_AUDIO_EVENT_PROJECTION_VERSION,
)
from vntts.reading.audio_routes import (
    AudioEventOmissionRoute,
    AudioRouteTrace,
    GeneratedAudioRoute,
    LiveFallbackRoute,
    LiveSpeechRequired,
    LiveTTSRoute,
    PendingGeneratedAudioRoute,
    PlaybackGuard,
    PreparedSourceAudioPassThrough,
    ResolvedPendingRoute,
    RouteDecision,
    SourceAudioRoute,
    remaining_source_audio_lead,
)
from vntts.reading.audio_timing import NativeCue, game_audio_timing, has_native_events
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.route_playback import AudioRoutePlaybackOwner
from vntts.settings import (
    audio_source_policies,
    default_audio_source_policy,
    normalize_audio_source_policy,
)
from vntts.speech.contracts import SpeechBackend, SpeechBackendCapabilities
from vntts.speech.profiles import validate_speed, validate_volume
from vntts.voices import is_narrator, synthesis_character


class _LineResolver(Protocol):
    def resolve_exact(self, character: str, text: str) -> ChapterDialogue | None: ...

    def line_for_id(self, line_id: str) -> ChapterDialogue | None: ...


class _ResultLineResolver(_LineResolver, Protocol):
    def resolve_exact_with_result(
        self, character: str, text: str
    ) -> tuple[ChapterDialogue | None, str]: ...


def _has_result_resolver(resolver: _LineResolver) -> TypeGuard[_ResultLineResolver]:
    return callable(getattr(resolver, "resolve_exact_with_result", None))


class _VoiceRequirement(Enum):
    NO_LIVE_VOICE = auto()
    AUTHORIZED_LIVE = auto()
    LIVE = auto()


_DUPLICATE_CUE = "generated-audio-duplicates-native-cue"
_STALE_FISH_TEXT = "generated-audio-stale-fish-text"
_INCOMPATIBLE_RECORDINGS = (_DUPLICATE_CUE, _STALE_FISH_TEXT)
_NONDEFAULT_SPEED = "generated-audio-skipped-nondefault-speed"


@dataclass(frozen=True, slots=True)
class _RecordingCheck:
    audio: PreparedGeneratedAudio | None
    state: str
    reasons: tuple[str, ...] = ()


def _recording_key(line: ChapterDialogue | None) -> tuple[str, str] | None:
    if line is None or not line.line_id or not line.text_sha256:
        return None
    return line.line_id, line.text_sha256


def _compatible_recording(
    result: tuple[PreparedGeneratedAudio | None, str], text: str, *, native_events: bool
) -> tuple[PreparedGeneratedAudio | None, str]:
    prepared, _state = result
    if prepared is not None and stale_fish_text(
        text, prepared.provider, prepared.text_transform
    ):
        return None, _STALE_FISH_TEXT
    if native_events and prepared is not None and prepared.audio_events_rendered:
        return None, _DUPLICATE_CUE
    return result


class GeneratedAudioFallbackBackend:
    """Pass through source audio, prefer local generations, then use live TTS."""

    def __init__(
        self,
        live_backend: SpeechBackend | None,
        library: GeneratedAudioLibrary | None,
        line_resolver: _LineResolver,
        *,
        volume: object = 1.0,
        speed: object = 1.0,
        audio_output: PlaybackAudioOutput | None = None,
        playback_latency: object = "low",
        clock: Callable[[], float] = monotonic,
        audio_source_policy: str = default_audio_source_policy,
    ) -> None:
        audio_source_policy = normalize_audio_source_policy(audio_source_policy)
        self.library = None if audio_source_policy == "live-tts-only" else library
        self.line_resolver = line_resolver
        self.clock = clock
        if audio_source_policy not in audio_source_policies:
            raise ValueError(f"Unknown audio source policy: {audio_source_policy}")
        self.audio_source_policy = audio_source_policy
        prefix = "generated-audio" if self.library is not None else "story-audio"
        self.name = prefix if live_backend is None else f"{prefix}+{live_backend.name}"
        self.capabilities = (
            SpeechBackendCapabilities(False, False, True)
            if live_backend is None
            else live_backend.capabilities
        )
        self.generated_preflight_lock = Lock()
        self.live_mode_active = False
        self.speed = 1.0
        self.voice_override: Callable[[str], bool] | None = None
        self.prepare_live_dialogue: (
            Callable[[SpeechBackend, str, str, str | None], PreparedPlayback] | None
        ) = None
        self.source_audio_resolver: (
            Callable[[ChapterDialogue], ChapterDialogue] | None
        ) = None
        self.progress_wait_status: Callable[[str], object] = lambda _message: None
        self.progress_wait_request: Callable[[str, str], object] = (
            lambda _line_id, _text_sha256: None
        )
        self.progress_line_observed: Callable[[str, str], object] = (
            lambda _line_id, _text_sha256: None
        )
        self.progress_wait_description: Callable[[], str | None] = lambda: None
        self.playback_owner = AudioRoutePlaybackOwner(
            live_backend,
            audio_output=audio_output,
            playback_latency=playback_latency,
            clock=clock,
        )
        self.set_volume(volume, delegate=False)
        self.set_speed(speed, delegate=False)

    @property
    def library(self) -> GeneratedAudioLibrary | None:
        return self._library

    @library.setter
    def library(self, library: GeneratedAudioLibrary | None) -> None:
        # A published catalog starts a new set of reservations, even if it
        # reuses the same story index or library instance.
        self.generated_reservations: BoundedCache[
            tuple[str, str], PreparedGeneratedAudio
        ] = BoundedCache(32)
        self._library = library

    @property
    def live_backend(self) -> SpeechBackend | None:
        return self.playback_owner.live_backend

    def request_pending_audio(self, route: PendingGeneratedAudioRoute) -> None:
        if self.library is None:
            raise RuntimeError("Generated-audio progress route requires a library")
        self.progress_wait_request(route.line_id, route.text_sha256)

    def pending_progress_description(
        self, route: PendingGeneratedAudioRoute
    ) -> str | None:
        assert self.library is not None
        return self.progress_wait_description() or self.library.progress_description(
            route.line_id, route.text_sha256
        )

    def will_use_source_audio(self, character: str, text: str) -> bool:
        """Return whether reading this exact line stays in the game."""
        line = self._resolve_without_advancing(character, text)
        return line is not None and line.has_original_speech

    def has_resolved_route_in_live_mode(self, character: str, text: str) -> bool:
        """An authorized live fallback supplies its own voice choice."""
        return self._voice_requirement(character, text) is not _VoiceRequirement.LIVE

    def needs_live_voice_for_observation(self, character: str, text: str) -> bool:
        """Authorized fallbacks still need a primed live backend."""
        return (
            self._voice_requirement(character, text)
            is not _VoiceRequirement.NO_LIVE_VOICE
        )

    def _voice_requirement(self, character: str, text: str) -> _VoiceRequirement:
        """Inspect the same recordings as playback without advancing or reserving."""
        line = self._resolve_without_advancing(character, text)
        if line is not None and line.has_original_speech:
            return _VoiceRequirement.NO_LIVE_VOICE
        if self.library is None:
            return _VoiceRequirement.LIVE
        key = _recording_key(line)
        if line is None or key is None:
            if isinstance(
                self.line_resolver, DialogueMatcher
            ) and self._allows_generated(character):
                resolver = self.line_resolver.matching_snapshot()
                for candidate in resolver.equivalent_speech_candidates(character, text):
                    candidate_key = _recording_key(candidate)
                    if candidate.has_original_speech or candidate_key is None:
                        continue
                    prepared, _state = self._recording(
                        candidate_key,
                        candidate.text,
                        native_events=has_native_events(candidate),
                    )
                    if prepared is not None:
                        return _VoiceRequirement.NO_LIVE_VOICE
            return _VoiceRequirement.LIVE
        if self.library.find_audio_event_omission(*key) is not None:
            return _VoiceRequirement.NO_LIVE_VOICE
        if self.voice_override is not None and self.voice_override(character):
            return _VoiceRequirement.LIVE
        state = "not-applicable"
        if self._generated_enabled():
            prepared, state = self._recording(
                key, line.text, native_events=has_native_events(line)
            )
            if prepared is not None:
                return _VoiceRequirement.NO_LIVE_VOICE
        fallback, _reason = self._live_fallback(*key)
        if fallback is not None:
            return _VoiceRequirement.AUTHORIZED_LIVE
        if self._can_wait_for_recording((state,)):
            return _VoiceRequirement.NO_LIVE_VOICE
        return _VoiceRequirement.LIVE

    def _generated_enabled(self) -> bool:
        return self.audio_source_policy == "prefer-generated" and self.speed == 1.0

    def _allows_generated(self, character: str) -> bool:
        return self._generated_enabled() and not (
            self.voice_override is not None and self.voice_override(character)
        )

    def _can_wait_for_recording(self, reasons: tuple[str, ...]) -> bool:
        return (
            self._generated_enabled()
            and self.library is not None
            and self.library.runtime_progress
            and not any(reason in _INCOMPATIBLE_RECORDINGS for reason in reasons)
        )

    def _recording(
        self, key: tuple[str, str], text: str, *, native_events: bool
    ) -> tuple[PreparedGeneratedAudio | None, str]:
        # A read-only probe can run under the cursor lock. Do not wait on
        # publication, which acquires the preflight lock before the cursor lock.
        library = self.library
        if library is None:
            return None, "generated-audio-library-not-configured"
        cached = self.generated_reservations.get(key)
        return _compatible_recording(
            (cached, "generated-audio-entry-reserved")
            if cached is not None
            else library.find_with_preflight(*key),
            text,
            native_events=native_events,
        )

    def _generated_identity(self, line: ChapterDialogue) -> tuple[str, str] | None:
        key = _recording_key(line)
        if (
            line.has_original_speech
            or key is None
            or not self._allows_generated(line.speaker)
        ):
            return None
        return key

    def declares_generated_audio(self, line: ChapterDialogue) -> bool:
        """Check manifest eligibility without file I/O under the story cursor lock."""
        key = self._generated_identity(line)
        if key is None or self.library is None:
            return False
        entry = self.library.index.find(*key, verify_file=False)
        return (
            entry is not None
            and not entry_has_stale_fish_text(entry, line.text)
            and not (has_native_events(line) and entry_renders_audio_events(entry))
        )

    def _live_fallback(
        self, line_id: str, text_sha256: str
    ) -> tuple[LiveFallbackDecision | None, str | None]:
        if self.library is None:
            return None, None
        fallback = self.library.find_live_fallback(line_id, text_sha256)
        if fallback is not None and self.live_backend is not None:
            try:
                _validate_live_fallback_backend(self.live_backend, fallback)
            except ValueError:
                return None, "live-fallback-backend-mismatch"
        return fallback, None

    def reserve_generated_line_for_early_playback(self, line: ChapterDialogue) -> bool:
        """Prefix expansion requires a verified recording eligible for this line."""
        key = self._generated_identity(line)
        if key is None:
            return False
        with self.generated_preflight_lock:
            prepared, _state = self._recording(
                key, line.text, native_events=has_native_events(line)
            )
            if prepared is None:
                return False
            self.generated_reservations.put(key, prepared)
            return True

    def reserve_equivalent_audio(
        self,
        character: str,
        candidates: Iterable[ChapterDialogue],
        *,
        matches: Callable[[ChapterDialogue, GeneratedAudioReference], bool]
        | None = None,
    ) -> GeneratedAudioReference | None:
        """Keep ready speech independently of its canonical story location."""
        library = self.library
        if library is None or not self._allows_generated(character):
            return None
        for line in candidates:
            key = _recording_key(line)
            if key and not line.has_original_speech:
                reference = library.reserve(*key)
                if (
                    reference is not None
                    and not entry_has_stale_fish_text(reference.entry, line.text)
                    and not (
                        has_native_events(line)
                        and entry_renders_audio_events(reference.entry)
                    )
                    and (matches is None or matches(line, reference))
                ):
                    return reference
        return None

    def prepare_route(
        self,
        character: str,
        text: str,
        *,
        line_id: str | None = None,
        resolve_unidentified: bool = True,
        prepared_audio: GeneratedAudioReference | None = None,
        first_observed_at: float | None = None,
        complete_at_start: bool = False,
    ) -> RouteDecision:
        voice_overridden = self.voice_override is not None and self.voice_override(
            character
        )
        source_line, match_result = self._resolve_route_line(
            character, text, line_id, resolve_unidentified, voice_overridden
        )
        if (
            not complete_at_start
            and source_line is not None
            and source_line.has_original_speech
            and not source_line.has_full_source_audio
            and self.source_audio_resolver is not None
        ):
            measured = self.source_audio_resolver(source_line)
            if measured.has_full_source_audio:
                source_line = measured
        timing = game_audio_timing(
            source_line, first_observed_at, complete_at_start=complete_at_start
        )
        if isinstance(timing, PreparedSourceAudioPassThrough):
            return SourceAudioRoute(
                timing,
                AudioRouteTrace(
                    None,
                    "game",
                    match_result,
                    None,
                    None,
                    timing.line_id,
                    "source-audio-declared-available",
                ),
            )

        # A late match can tell us about a game cue without claiming this speech.
        admitted = line_id is not None or resolve_unidentified
        line = source_line if admitted and not voice_overridden else None
        key = _recording_key(line)
        if key and self.library is not None and self.library.runtime_progress:
            self.progress_line_observed(*key)

        # A voice override still respects an authorized silence.
        omission_key = key
        if voice_overridden:
            omission_key = _recording_key(
                source_line or self._resolve_without_advancing(character, text)
            )
        if omission_key and self.library is not None:
            omission = self.library.find_audio_event_omission(*omission_key)
            if omission is not None:
                return AudioEventOmissionRoute(
                    omission,
                    AudioRouteTrace(
                        None,
                        "audio-event-omission",
                        "exact",
                        f"authorized:{omission.reason}",
                        None,
                        omission.line_id,
                        "audio-event-omission-authorized",
                    ),
                )

        check = self._check_recordings(
            line,
            line.text if line is not None else text,
            match_result,
            timing,
            prepared_audio,
            voice_overridden=voice_overridden,
        )
        if check.audio is not None:
            return GeneratedAudioRoute(
                check.audio,
                AudioRouteTrace(
                    None,
                    "generated",
                    match_result,
                    ";".join(check.reasons) or None,
                    None,
                    line.line_id if line is not None else None,
                    check.state,
                    audio_line_id=check.audio.line_id,
                ),
                source_audio_lead_seconds=timing.lead_seconds or 0.0,
                source_audio_lead_deadline=timing.lead_deadline,
            )
        return self._fallback_route(character, text, line, match_result, timing, check)

    def _check_recordings(
        self,
        line: ChapterDialogue | None,
        text: str,
        match_result: str,
        cue: NativeCue,
        reference: GeneratedAudioReference | None,
        *,
        voice_overridden: bool,
    ) -> _RecordingCheck:
        """Prefer a canonical take and preserve the recording admitted with the chunk."""
        if voice_overridden:
            return _RecordingCheck(
                None, "skipped-manual-voice-override", ("manual-voice-override",)
            )
        reasons: tuple[str, ...] = (
            () if match_result == "exact" else (f"story-line-{match_result}",)
        )
        state = "not-applicable"
        if line is not None and line.source_audio_status != "unknown":
            if cue.partial:
                state = "source-audio-partial-cue"
            elif line.source_audio_status == "available":
                state = "source-audio-authority-unavailable"
            else:
                state = f"source-audio-{line.source_audio_status}"
            reasons += (state,)

        admitted = None
        admitted_state = state
        if reference is not None and self._generated_enabled():
            admitted, admitted_state = _compatible_recording(
                reference.load(), text, native_events=cue.has_events
            )
            if admitted is not None:
                if line is None or admitted.line_id == line.line_id:
                    return _RecordingCheck(admitted, admitted_state)
            else:
                state = admitted_state
                reasons += (state,)

        key = _recording_key(line)
        if key and self._generated_enabled() and self.library is not None:
            with self.generated_preflight_lock:
                audio, state = self._recording(key, text, native_events=cue.has_events)
            if audio is not None:
                return _RecordingCheck(audio, state, reasons)
        if admitted is not None:
            return _RecordingCheck(admitted, admitted_state)
        if line is None or self.audio_source_policy != "prefer-generated":
            return _RecordingCheck(None, state, reasons)
        elif self.library is None:
            state = "generated-audio-library-not-configured"
        elif self.speed != 1.0:
            state = _NONDEFAULT_SPEED
        return _RecordingCheck(None, state, (*reasons, state))

    def _fallback_route(
        self,
        character: str,
        text: str,
        line: ChapterDialogue | None,
        match_result: str,
        cue: NativeCue,
        check: _RecordingCheck,
    ) -> PendingGeneratedAudioRoute | LiveFallbackRoute | LiveTTSRoute:
        """Prefer an authorized live voice over waiting for an unpublished take."""
        key = _recording_key(line)
        fallback, mismatch = self._live_fallback(*key) if key else (None, None)
        reasons = check.reasons
        if mismatch:
            reasons += (mismatch,)
        reason = ";".join(dict.fromkeys(reasons)) or None
        if cue.partial:
            text = spoken_text_for_tts(text)
        if key and self._can_wait_for_recording(reasons) and fallback is None:
            return PendingGeneratedAudioRoute(
                *key,
                text,
                synthesis_character(character),
                AudioRouteTrace(
                    None,
                    "waiting-for-generation",
                    match_result,
                    reason,
                    None,
                    key[0],
                    "generation-in-progress",
                ),
                source_audio_lead_deadline=cue.pending_deadline(self.clock),
                native_audio_events_available=cue.has_events,
            )

        trace = AudioRouteTrace(
            None,
            "live-fallback" if fallback is not None else "live",
            match_result,
            reason,
            None,
            line.line_id if line is not None else None,
            check.state,
        )
        return self._live_route(
            synthesis_character(character),
            text,
            trace,
            fallback=fallback,
            source_audio_lead_seconds=cue.lead_seconds or 0.0,
            source_audio_lead_deadline=cue.lead_deadline,
        )

    def _prepare_live_speech(
        self,
        character: str,
        text: str,
        trace: AudioRouteTrace,
        fallback: LiveFallbackDecision | None,
    ) -> PreparedPlayback:
        backend = self.live_backend
        if fallback is not None:
            # An authorized voice requires its engine even for a silent projection.
            if backend is None:
                raise LiveSpeechRequired(trace)
            character = fallback.requested_voice_character

        if (
            fallback is not None
            and fallback.schema_version == LIVE_FALLBACK_AUDIO_EVENT_PROJECTION_VERSION
        ):
            # The approved text has already been projected for speech.
            evidence = fallback.evidence
            spoken = evidence.get("spoken_text") if evidence is not None else None
            if not isinstance(spoken, str):
                raise ValueError("Generated-audio event projection text is missing")
            if backend is not None and backend.name == "fish-s2-pro":
                spoken = fish_literal_text(spoken)
            silent = prepare_silent_playback(spoken)
        else:
            spoken, silent = prepare_spoken_text(text, backend=backend)
        if silent is not None:
            return silent
        if backend is None:
            raise LiveSpeechRequired(trace)
        if self.prepare_live_dialogue is not None:
            return self.prepare_live_dialogue(backend, character, spoken, trace.line_id)
        return backend.prepare_playback(character, spoken)

    def _live_route(
        self,
        character: str,
        text: str,
        trace: AudioRouteTrace,
        *,
        fallback: LiveFallbackDecision | None,
        source_audio_lead_seconds: float,
        source_audio_lead_deadline: float | None,
    ) -> LiveTTSRoute | LiveFallbackRoute:
        prepared = self._prepare_live_speech(character, text, trace, fallback)
        if fallback is None:
            return LiveTTSRoute(
                prepared,
                replace(trace, effective_source=prepared.audio_source),
                source_audio_lead_seconds=source_audio_lead_seconds,
                source_audio_lead_deadline=source_audio_lead_deadline,
            )
        return LiveFallbackRoute(
            prepared,
            fallback,
            replace(
                trace,
                effective_source=(
                    prepared.audio_source
                    if isinstance(prepared.payload, SilentPlayback)
                    else "live-fallback"
                ),
                fallback_reason=";".join(
                    part
                    for part in (trace.fallback_reason, f"authorized:{fallback.reason}")
                    if part
                ),
                artifact_preflight_state="live-fallback-authorized",
            ),
            source_audio_lead_seconds=source_audio_lead_seconds,
            source_audio_lead_deadline=source_audio_lead_deadline,
        )

    def _resolve_route_line(
        self,
        character: str,
        text: str,
        line_id: str | None,
        resolve_unidentified: bool,
        voice_overridden: bool,
    ) -> tuple[ChapterDialogue | None, str]:
        if line_id is not None:
            line = self.line_resolver.line_for_id(line_id)
            if (
                line is None
                or line.text != text
                or (
                    line.speaker != character
                    and not (line.has_original_speech and is_narrator(character))
                )
            ):
                return None, "line-id-mismatch"
            if voice_overridden and not line.has_original_speech:
                return line, "manual-voice-override"
            match_result = "exact"
        elif voice_overridden or not resolve_unidentified:
            line = self._resolve_without_advancing(character, text)
            if line is None or not line.has_original_speech:
                return (
                    line,
                    "skipped" if voice_overridden else "unresolved-at-admission",
                )
            match_result = "exact"
        else:
            line, match_result = self._resolve_line(character, text)
        return line, match_result

    def _resolve_line(
        self, character: str, text: str
    ) -> tuple[ChapterDialogue | None, str]:
        if _has_result_resolver(self.line_resolver):
            line, result = self.line_resolver.resolve_exact_with_result(character, text)
        else:
            line = self.line_resolver.resolve_exact(character, text)
            result = "exact" if line is not None else "no-match"
        if line is None and isinstance(self.line_resolver, DialogueMatcher):
            original = self.line_resolver.resolve_unambiguous_original(character, text)
            if original is not None:
                return original, "exact"
        return line, result

    def _resolve_without_advancing(
        self, character: str, text: str
    ) -> ChapterDialogue | None:
        if isinstance(self.line_resolver, DialogueMatcher):
            resolver = self.line_resolver.matching_snapshot()
            line, _result = resolver.resolve_exact_with_result(
                character, text, update_context=False
            )
            return line or resolver.resolve_unambiguous_original(character, text)
        current_match = getattr(self.line_resolver, "current_match", None)
        try:
            line, _result = self._resolve_line(character, text)
            return line
        finally:
            if hasattr(self.line_resolver, "current_match"):
                setattr(self.line_resolver, "current_match", current_match)

    def play_route(
        self,
        route: RouteDecision,
        *,
        playback_guard: PlaybackGuard = None,
        on_playback_dispatch: Callable[[RouteDecision], bool] | None = None,
    ) -> PlaybackOutcome:
        if isinstance(route, PendingGeneratedAudioRoute):
            return self.playback_owner.play_pending_route(
                route,
                self,
                playback_guard=playback_guard,
                on_playback_dispatch=on_playback_dispatch,
            )
        return self.playback_owner.play_route(
            route,
            playback_guard=playback_guard,
            on_playback_dispatch=on_playback_dispatch,
        )

    def resolved_pending_route(
        self, route: PendingGeneratedAudioRoute
    ) -> ResolvedPendingRoute | None:
        if self.library is None:
            return None
        omission = self.library.find_audio_event_omission(
            route.line_id, route.text_sha256
        )
        if omission is not None:
            return AudioEventOmissionRoute(
                omission,
                replace(
                    route.trace,
                    effective_source="audio-event-omission",
                    fallback_reason=f"authorized:{omission.reason}",
                    artifact_preflight_state="audio-event-omission-authorized",
                ),
            )
        if self._generated_enabled():
            prepared, state = _compatible_recording(
                self.library.find_with_preflight(route.line_id, route.text_sha256),
                route.text,
                native_events=route.native_audio_events_available,
            )
        else:
            prepared, state = None, _NONDEFAULT_SPEED
        if prepared is not None:
            return GeneratedAudioRoute(
                prepared,
                replace(
                    route.trace,
                    effective_source="generated",
                    artifact_preflight_state="generated-audio-entry-ready",
                ),
                source_audio_lead_seconds=remaining_source_audio_lead(
                    route, self.clock
                ),
                source_audio_lead_deadline=route.source_audio_lead_deadline,
            )
        live_fallback, mismatch = self._live_fallback(route.line_id, route.text_sha256)
        trace = route.trace
        if live_fallback is None:
            if mismatch is None and state not in (
                *_INCOMPATIBLE_RECORDINGS,
                _NONDEFAULT_SPEED,
            ):
                return None
            reason = mismatch or state
            reasons = (trace.fallback_reason or "").split(";")
            reasons.append(reason)
            trace = replace(
                trace,
                fallback_reason=";".join(dict.fromkeys(filter(None, reasons))),
                artifact_preflight_state=state,
            )
        return self._live_route(
            route.synthesis_character,
            route.text,
            trace,
            fallback=live_fallback,
            source_audio_lead_seconds=remaining_source_audio_lead(route, self.clock),
            source_audio_lead_deadline=route.source_audio_lead_deadline,
        )

    def prime(self, character: str) -> object:
        prime = getattr(self.live_backend, "prime", None)
        return prime(character) if callable(prime) else False

    def set_live_mode_active(self, active: object) -> object:
        self.live_mode_active = bool(active)
        configure = getattr(self.live_backend, "set_live_mode_active", None)
        return configure(active) if callable(configure) else self.live_mode_active

    def set_volume(self, volume: object, *, delegate: bool = True) -> float:
        self.playback_owner.volume = validate_volume(volume)
        configure = getattr(self.live_backend, "set_volume", None)
        if delegate and callable(configure):
            configure(self.playback_owner.volume)
        return self.playback_owner.volume

    def set_speed(self, speed: object, *, delegate: bool = True) -> float:
        self.speed = validate_speed(speed)
        configure = getattr(self.live_backend, "set_speed", None)
        if delegate and callable(configure):
            configure(self.speed)
        return self.speed

    def stop(self) -> bool:
        return self.playback_owner.stop()


def _validate_live_fallback_backend(
    backend: SpeechBackend, decision: LiveFallbackDecision
) -> None:
    if decision.schema_version == LIVE_FALLBACK_AUDIO_EVENT_PROJECTION_VERSION:
        return
    provider = getattr(backend, "name", None)
    model = (
        getattr(backend, "model_identity", None)
        or getattr(backend, "model_name", None)
        or provider
    )
    profile = getattr(backend, "generation_profile", None)
    if (
        provider != decision.provider
        or str(model) != decision.model
        or profile != decision.generation_profile
    ):
        raise ValueError(
            "Configured live backend differs from the authorized fallback decision"
        )
