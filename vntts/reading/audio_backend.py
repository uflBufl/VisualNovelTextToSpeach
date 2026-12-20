"""Select and prepare Reading audio from game speech, recordings or live voices."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from enum import Enum, auto
from threading import Lock
from time import monotonic
from typing import Protocol, TypeGuard

from vntts.audio.events import (
    fish_audio_event_text,
    plan_inline_audio_events,
    spoken_text_for_tts,
)
from vntts.audio.output import PlaybackAudioOutput
from vntts.audio.playback import (
    PlaybackOutcome,
    PreparedPlayback,
    SilentPlayback,
    prepare_silent_playback,
    prepare_spoken_text,
)
from vntts.bounded_cache import BoundedCache
from vntts.dialog import is_symbol_only_text
from vntts.generated_audio import (
    GeneratedAudioLibrary,
    GeneratedAudioReference,
    LiveFallbackDecision,
    PreparedGeneratedAudio,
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
from vntts.reading.content.original_speech import SOURCE_AUDIO_COMPLETION_MARGIN_SECONDS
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


def _allows_partial_source_audio_lead(text: str) -> bool:
    plan = plan_inline_audio_events(text)
    previous_end = 0
    for event in plan.events:
        span = text[previous_end : event["start"]].strip()
        if span and not is_symbol_only_text(span):
            return False
        previous_end = event["end"]
    return True


class _VoiceRequirement(Enum):
    NO_LIVE_VOICE = auto()
    AUTHORIZED_LIVE = auto()
    LIVE = auto()


_DUPLICATE_CUE = "generated-audio-duplicates-native-cue"
_NONDEFAULT_SPEED = "generated-audio-skipped-nondefault-speed"


def _partial_source_audio(line: ChapterDialogue | None) -> bool:
    return (
        line is not None
        and line.source_audio_status == "available"
        and line.source_audio_authoritative
        and line.source_audio_completeness == "partial"
    )


def _has_native_events(line: ChapterDialogue | None) -> bool:
    return (
        line is not None
        and _partial_source_audio(line)
        and fish_audio_event_text(line.text) != line.text
    )


def _compatible_recording(
    result: tuple[PreparedGeneratedAudio | None, str], *, native_events: bool
) -> tuple[PreparedGeneratedAudio | None, str]:
    prepared, _state = result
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
        self.generated_reservations: BoundedCache[
            tuple[str, str], PreparedGeneratedAudio
        ] = BoundedCache(32)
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
        if line is None or not line.line_id or not line.text_sha256:
            if isinstance(
                self.line_resolver, DialogueMatcher
            ) and self._allows_generated(character):
                resolver = self.line_resolver.matching_snapshot()
                for candidate in resolver.equivalent_speech_candidates(character, text):
                    if (
                        candidate.has_original_speech
                        or not candidate.line_id
                        or not candidate.text_sha256
                    ):
                        continue
                    prepared, _state = self._recording(candidate)
                    if prepared is not None:
                        return _VoiceRequirement.NO_LIVE_VOICE
            return _VoiceRequirement.LIVE
        if (
            self.library.find_audio_event_omission(line.line_id, line.text_sha256)
            is not None
        ):
            return _VoiceRequirement.NO_LIVE_VOICE
        if self.voice_override is not None and self.voice_override(character):
            return _VoiceRequirement.LIVE
        state = "not-applicable"
        if self._generated_enabled():
            prepared, state = self._recording(line)
            if prepared is not None:
                return _VoiceRequirement.NO_LIVE_VOICE
        fallback, _reason = self._live_fallback(line.line_id, line.text_sha256)
        if fallback is not None:
            return _VoiceRequirement.AUTHORIZED_LIVE
        if self._can_wait_for_recording(cue_conflict=state == _DUPLICATE_CUE):
            return _VoiceRequirement.NO_LIVE_VOICE
        return _VoiceRequirement.LIVE

    def _generated_enabled(self) -> bool:
        return self.audio_source_policy == "prefer-generated" and self.speed == 1.0

    def _allows_generated(self, character: str) -> bool:
        return self._generated_enabled() and not (
            self.voice_override is not None and self.voice_override(character)
        )

    def _can_wait_for_recording(self, *, cue_conflict: bool) -> bool:
        return (
            self._generated_enabled()
            and self.library is not None
            and self.library.runtime_progress
            and not cue_conflict
        )

    def _recording(
        self, line: ChapterDialogue
    ) -> tuple[PreparedGeneratedAudio | None, str]:
        # A read-only probe can run under the cursor lock. Do not wait on
        # publication, which acquires the preflight lock before the cursor lock.
        assert line.line_id and line.text_sha256
        library = self.library
        if library is None:
            return None, "generated-audio-library-not-configured"
        key = line.line_id, line.text_sha256
        cached = self.generated_reservations.get(key)
        return _compatible_recording(
            (cached, "generated-audio-entry-reserved")
            if cached is not None
            else library.find_with_preflight(*key),
            native_events=_has_native_events(line),
        )

    def _generated_identity(self, line: ChapterDialogue) -> tuple[str, str] | None:
        if (
            line.has_original_speech
            or not line.line_id
            or not line.text_sha256
            or not self._allows_generated(line.speaker)
        ):
            return None
        return line.line_id, line.text_sha256

    def declares_generated_audio(self, line: ChapterDialogue) -> bool:
        """Check manifest eligibility without file I/O under the story cursor lock."""
        key = self._generated_identity(line)
        if key is None or self.library is None:
            return False
        entry = self.library.index.find(*key, verify_file=False)
        return entry is not None and not (
            _has_native_events(line) and entry_renders_audio_events(entry)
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
            prepared, _state = self._recording(line)
            if prepared is None:
                return False
            self.generated_reservations.put(key, prepared)
            return True

    def reserve_equivalent_audio(
        self, character: str, candidates: Iterable[ChapterDialogue]
    ) -> GeneratedAudioReference | None:
        """Keep ready speech independently of its canonical story location."""
        if self.library is None or not self._allows_generated(character):
            return None
        for line in candidates:
            if line.line_id and line.text_sha256 and not line.has_original_speech:
                reference = self.library.reserve(line.line_id, line.text_sha256)
                if reference is not None and not (
                    _has_native_events(line)
                    and entry_renders_audio_events(reference.entry)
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
    ) -> RouteDecision:
        voice_overridden = self.voice_override is not None and self.voice_override(
            character
        )
        source_line, match_result = self._resolve_route_line(
            character, text, line_id, resolve_unidentified, voice_overridden
        )
        source_audio_completion = (
            float(source_line.source_audio_duration_seconds)
            if source_line is not None
            and source_line.source_audio_duration_seconds is not None
            and (
                not source_line.has_original_speech or source_line.has_full_source_audio
            )
            else None
        )
        source_audio_wait = (
            source_audio_completion + SOURCE_AUDIO_COMPLETION_MARGIN_SECONDS
            if source_audio_completion is not None
            else None
        )
        # shortcut: text estimates voice onset; revisit if game runs expose delayed speech.
        source_audio_deadline = (
            first_observed_at + source_audio_wait
            if first_observed_at is not None and source_audio_wait is not None
            else None
        )
        source_audio_partial = _partial_source_audio(source_line)
        if source_line is not None and source_line.has_original_speech:
            trace = AudioRouteTrace(
                None,
                "game",
                match_result,
                None,
                None,
                source_line.line_id,
                "source-audio-declared-available",
            )
            return SourceAudioRoute(
                PreparedSourceAudioPassThrough(
                    source_line.line_id,
                    source_line.text_sha256,
                    source_line.source_audio_id,
                    source_audio_wait,
                    "first-text-observation+indexed-duration+postroll"
                    if source_audio_deadline is not None
                    else "story-index+conservative-postroll"
                    if source_audio_wait is not None
                    else None,
                    source_audio_deadline,
                ),
                trace,
            )
        # A partial verdict does not place trailing/interleaved game cues before speech.
        source_audio_leading = (
            source_audio_partial
            and source_line is not None
            and _allows_partial_source_audio_lead(source_line.text)
        )
        native_audio_events_available = _has_native_events(source_line)
        lead_seconds = (source_audio_wait or 0.0) if source_audio_leading else 0.0
        lead_deadline = source_audio_deadline if source_audio_leading else None
        # Game timing is independent of permission to select a prepared recording.
        synthesis_admitted = line_id is not None or resolve_unidentified
        line = source_line if synthesis_admitted and not voice_overridden else None
        omission_line = line
        if voice_overridden:
            omission_line = source_line or self._resolve_without_advancing(
                character, text
            )
        if (
            line is not None
            and line.line_id
            and line.text_sha256
            and self.library is not None
            and self.library.runtime_progress
        ):
            self.progress_line_observed(line.line_id, line.text_sha256)
        fallback_reasons: list[str] = []
        artifact_preflight_state = "not-applicable"
        if voice_overridden:
            fallback_reasons.append("manual-voice-override")
            artifact_preflight_state = "skipped-manual-voice-override"
        elif match_result != "exact":
            fallback_reasons.append(f"story-line-{match_result}")
        if line is not None and line.source_audio_status != "unknown":
            if source_audio_partial:
                artifact_preflight_state = "source-audio-partial-cue"
            elif line.source_audio_status == "available":
                artifact_preflight_state = "source-audio-authority-unavailable"
            else:
                artifact_preflight_state = f"source-audio-{line.source_audio_status}"
            fallback_reasons.append(artifact_preflight_state)
        omission = (
            None
            if (
                omission_line is None
                or not omission_line.line_id
                or not omission_line.text_sha256
                or self.library is None
            )
            else self.library.find_audio_event_omission(
                omission_line.line_id, omission_line.text_sha256
            )
        )
        if omission is not None:
            trace = AudioRouteTrace(
                None,
                "audio-event-omission",
                "exact",
                f"authorized:{omission.reason}",
                None,
                omission.line_id,
                "audio-event-omission-authorized",
            )
            return AudioEventOmissionRoute(omission, trace)
        if (
            prepared_audio is not None
            and not voice_overridden
            and self._generated_enabled()
        ):
            reserved, artifact_preflight_state = _compatible_recording(
                prepared_audio.load(), native_events=native_audio_events_available
            )
            if reserved is not None:
                return GeneratedAudioRoute(
                    reserved,
                    AudioRouteTrace(
                        None,
                        "generated",
                        match_result,
                        None,
                        None,
                        line.line_id if line is not None else None,
                        artifact_preflight_state,
                        audio_line_id=reserved.line_id,
                    ),
                    source_audio_lead_seconds=lead_seconds,
                    source_audio_lead_deadline=lead_deadline,
                )
            fallback_reasons.append(artifact_preflight_state)
        if (
            line is not None
            and line.line_id
            and line.text_sha256
            and self._generated_enabled()
            and self.library is not None
        ):
            with self.generated_preflight_lock:
                prepared, artifact_preflight_state = self._recording(line)
            if prepared is not None:
                trace = AudioRouteTrace(
                    None,
                    "generated",
                    match_result,
                    ";".join(fallback_reasons) or None,
                    None,
                    line.line_id,
                    artifact_preflight_state,
                    audio_line_id=prepared.line_id,
                )
                return GeneratedAudioRoute(
                    prepared,
                    trace,
                    source_audio_lead_seconds=lead_seconds,
                    source_audio_lead_deadline=lead_deadline,
                )
            fallback_reasons.append(artifact_preflight_state)
        elif line is not None and self.audio_source_policy == "prefer-generated":
            if self.library is None:
                artifact_preflight_state = "generated-audio-library-not-configured"
            elif self.speed != 1.0:
                artifact_preflight_state = _NONDEFAULT_SPEED
            fallback_reasons.append(artifact_preflight_state)
        live_fallback = None
        if line is not None and line.line_id and line.text_sha256:
            live_fallback, mismatch = self._live_fallback(
                line.line_id, line.text_sha256
            )
            if mismatch:
                fallback_reasons.append(mismatch)
        if (
            line is not None
            and line.line_id
            and line.text_sha256
            and self._can_wait_for_recording(
                cue_conflict=_DUPLICATE_CUE in fallback_reasons
            )
            and live_fallback is None
        ):
            return PendingGeneratedAudioRoute(
                line.line_id,
                line.text_sha256,
                spoken_text_for_tts(text) if source_audio_partial else text,
                synthesis_character(character),
                AudioRouteTrace(
                    None,
                    "waiting-for-generation",
                    match_result,
                    ";".join(dict.fromkeys(fallback_reasons)) or None,
                    None,
                    line.line_id,
                    "generation-in-progress",
                ),
                source_audio_lead_deadline=(
                    self.clock() + lead_seconds
                    if source_audio_leading and lead_deadline is None
                    else lead_deadline
                ),
                native_audio_events_available=native_audio_events_available,
            )
        line_id = line.line_id if line is not None else None
        if source_audio_partial:
            text = spoken_text_for_tts(text)
        if live_fallback is not None:
            return self._live_fallback_route(
                live_fallback,
                text=text,
                trace=AudioRouteTrace(
                    None,
                    "live-fallback",
                    match_result,
                    ";".join(dict.fromkeys(fallback_reasons)) or None,
                    None,
                    line_id,
                    artifact_preflight_state,
                ),
                source_audio_lead_seconds=lead_seconds,
                source_audio_lead_deadline=lead_deadline,
            )
        return self._live_tts_route(
            synthesis_character(character),
            text,
            AudioRouteTrace(
                None,
                "live",
                match_result,
                ";".join(dict.fromkeys(fallback_reasons)) or None,
                None,
                line_id,
                artifact_preflight_state,
            ),
            source_audio_lead_seconds=lead_seconds,
            source_audio_lead_deadline=lead_deadline,
        )

    def _live_tts_route(
        self,
        character: str,
        text: str,
        trace: AudioRouteTrace,
        *,
        source_audio_lead_seconds: float = 0.0,
        source_audio_lead_deadline: float | None = None,
    ) -> LiveTTSRoute:
        text, prepared = prepare_spoken_text(text, backend=self.live_backend)
        if prepared is None:
            if self.live_backend is None:
                raise LiveSpeechRequired(trace)
            prepared = (
                self.prepare_live_dialogue(
                    self.live_backend, character, text, trace.line_id
                )
                if self.prepare_live_dialogue is not None
                else self.live_backend.prepare_playback(character, text)
            )
        return LiveTTSRoute(
            prepared,
            replace(trace, effective_source=prepared.audio_source),
            prepared.synthesis_ms,
            prepared.first_audio_ms,
            prepared.cache_source,
            source_audio_lead_seconds,
            source_audio_lead_deadline,
        )

    def _live_fallback_route(
        self,
        decision: LiveFallbackDecision,
        *,
        text: str,
        trace: AudioRouteTrace,
        source_audio_lead_seconds: float = 0.0,
        source_audio_lead_deadline: float | None = None,
    ) -> LiveFallbackRoute:
        if self.live_backend is None:
            raise LiveSpeechRequired(trace)
        if decision.schema_version == LIVE_FALLBACK_AUDIO_EVENT_PROJECTION_VERSION:
            evidence = decision.evidence
            spoken_text = evidence.get("spoken_text") if evidence is not None else None
            if not isinstance(spoken_text, str):
                raise ValueError("Generated-audio event projection text is missing")
            text = spoken_text
            prepared = prepare_silent_playback(text)
        else:
            text, prepared = prepare_spoken_text(text, backend=self.live_backend)
        if prepared is None:
            prepared = (
                self.prepare_live_dialogue(
                    self.live_backend,
                    decision.requested_voice_character,
                    text,
                    trace.line_id,
                )
                if self.prepare_live_dialogue is not None
                else self.live_backend.prepare_playback(
                    decision.requested_voice_character, text
                )
            )
        return LiveFallbackRoute(
            prepared,
            decision,
            replace(
                trace,
                effective_source=(
                    prepared.audio_source
                    if isinstance(prepared.payload, SilentPlayback)
                    else "live-fallback"
                ),
                fallback_reason=";".join(
                    part
                    for part in (trace.fallback_reason, f"authorized:{decision.reason}")
                    if part
                ),
                artifact_preflight_state="live-fallback-authorized",
            ),
            prepared.synthesis_ms,
            prepared.first_audio_ms,
            prepared.cache_source,
            source_audio_lead_seconds,
            source_audio_lead_deadline,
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
        if (
            line is not None
            and line.has_original_speech
            and not line.has_full_source_audio
            and self.source_audio_resolver is not None
        ):
            measured = self.source_audio_resolver(line)
            if measured.has_full_source_audio:
                line = measured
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
        if live_fallback is None:
            if mismatch is None and state not in (_DUPLICATE_CUE, _NONDEFAULT_SPEED):
                return None
            reason = mismatch or state
            reasons = (route.trace.fallback_reason or "").split(";")
            reasons.append(reason)
            return self._live_tts_route(
                route.synthesis_character,
                route.text,
                replace(
                    route.trace,
                    fallback_reason=";".join(dict.fromkeys(filter(None, reasons))),
                    artifact_preflight_state=state,
                ),
                source_audio_lead_seconds=remaining_source_audio_lead(
                    route, self.clock
                ),
                source_audio_lead_deadline=route.source_audio_lead_deadline,
            )
        return self._live_fallback_route(
            live_fallback,
            text=route.text,
            trace=route.trace,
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
