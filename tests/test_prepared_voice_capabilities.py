"""Prepared speech does not require a working optional live narrator."""

import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from tests.audio.output_fixtures import FakeAudioOutput
from vntts.audio.lifecycle import audio_lifecycle_context
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.controller import AppController
from vntts.generated_audio import GeneratedAudioLibrary, PreparedGeneratedAudio
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routes import (
    AudioRouteTrace,
    GeneratedAudioRoute,
    LiveTTSRoute,
    PendingGeneratedAudioRoute,
)
from vntts.reading.audio_routing import PreparedLiveChunkRoutes
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.tracking import SpeechChunk
from vntts.settings import AppSettings
from vntts.speaker_announcements import MOSS_ANNOUNCEMENT_INSTRUCTION
from vntts.speech.contracts import SpeechBackendCapabilities
from vntts.speech.errors import TTSConfigurationError, TTSSynthesisError
from vntts.speech.worker.client import IsolatedSpeechBackend
from vntts.speech.worker.protocol import _synthesis_request_from_document
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class PreparedVoiceCapabilitiesTest(unittest.TestCase):
    def create_backend(self, *, prepared=True, original=False, omission=False):
        self.line = ChapterDialogue("line", "chapter", 1, "Ada", "Hello.", "digest")
        if original:
            self.line = replace(
                self.line,
                source_audio_status="available",
                source_audio_main_story=True,
            )
        resolver = DialogueMatcher([self.line])
        self.recording = PreparedGeneratedAudio(
            "line", "digest", np.zeros(1, dtype=np.float32), 24_000
        )
        library = SimpleNamespace(
            runtime_progress=False,
            find_with_preflight=Mock(
                return_value=(self.recording if prepared else None, "test")
            ),
            find_audio_event_omission=Mock(return_value=object() if omission else None),
            find_live_fallback=Mock(return_value=None),
        )
        registry = CharacterVoiceRegistry([CharacterVoice("Ada", "ada")])
        live = SimpleNamespace(
            name="pocket-tts",
            capabilities=SpeechBackendCapabilities(True, True, False),
            registry=registry,
            narrator_reference="alba",
            generation_profile="default",
            process=object(),
            prime=Mock(return_value=True),
            prepare_playback=Mock(),
        )
        backend = GeneratedAudioFallbackBackend(
            live, library, resolver, audio_output=FakeAudioOutput()
        )
        backend.live_mode_active = True
        return backend

    def test_prepared_probe_does_not_select_or_reserve_a_route(self):
        for options in ({}, {"original": True}, {"omission": True}):
            with self.subTest(options=options):
                backend = self.create_backend(**options)
                initial_match = backend.line_resolver.current_match
                with patch.object(backend, "prepare_route") as prepare_route:
                    self.assertFalse(
                        backend.needs_live_voice_for_observation("Ada", "Hello.")
                    )
                self.assertIs(backend.line_resolver.current_match, initial_match)
                prepare_route.assert_not_called()
                backend.live_backend.prepare_playback.assert_not_called()
                self.assertIsNone(
                    backend.generated_reservations.get(("line", "digest"))
                )

    def test_live_fallback_unknown_and_override_still_require_priming(self):
        backend = self.create_backend(prepared=False)
        self.assertTrue(backend.needs_live_voice_for_observation("Ada", "Hello."))
        self.assertTrue(backend.needs_live_voice_for_observation("Ada", "Unmatched."))
        backend.library.runtime_progress = True
        self.assertFalse(backend.needs_live_voice_for_observation("Ada", "Hello."))
        backend.library.find_live_fallback.return_value = SimpleNamespace(
            schema_version=1,
            provider="pocket-tts",
            model="pocket-tts",
            generation_profile="default",
        )
        self.assertTrue(backend.needs_live_voice_for_observation("Ada", "Hello."))
        backend = self.create_backend()
        backend.voice_override = lambda _character: True
        self.assertTrue(backend.needs_live_voice_for_observation("Ada", "Hello."))
        backend.voice_override = None
        backend.speed = 1.2
        self.assertTrue(backend.needs_live_voice_for_observation("Ada", "Hello."))
        backend.speed = 1.0
        backend.audio_source_policy = "live-tts-only"
        self.assertTrue(backend.needs_live_voice_for_observation("Ada", "Hello."))

    def test_ambiguous_equivalent_audio_skips_priming_without_reserving(self):
        backend = self.create_backend()
        backend.line_resolver = DialogueMatcher(
            (self.line, replace(self.line, line_id="copy", chapter="other"))
        )
        backend.library.reserve = Mock()
        with patch.object(backend, "prepare_route") as prepare_route:
            self.assertFalse(backend.needs_live_voice_for_observation("Ada", "Hello."))
        backend.library.reserve.assert_not_called()
        prepare_route.assert_not_called()
        self.assertIsNone(backend.line_resolver.current_match)
        backend.library.find_with_preflight.return_value = (None, "missing")
        self.assertTrue(backend.needs_live_voice_for_observation("Ada", "Hello."))
        backend.library.find_with_preflight.return_value = (self.recording, "test")
        backend.voice_override = lambda _character: True
        self.assertTrue(backend.needs_live_voice_for_observation("Ada", "Hello."))

    def test_observation_probe_does_not_wait_on_catalog_publication(self):
        backend = self.create_backend()
        with patch.object(backend, "generated_preflight_lock") as lock:
            self.assertTrue(backend.has_resolved_route_in_live_mode("Ada", "Hello."))
            self.assertFalse(backend.needs_live_voice_for_observation("Ada", "Hello."))
            lock.__enter__.assert_not_called()

    def test_probe_never_temporarily_writes_the_live_cursor(self):
        class ReadOnlyCursor(DialogueMatcher):
            def __setattr__(self, name, value):
                if name == "current_match" and name in self.__dict__:
                    raise AssertionError(
                        "Observation preflight changed the live cursor"
                    )
                super().__setattr__(name, value)

        backend = self.create_backend()
        backend.line_resolver = ReadOnlyCursor((self.line,))
        self.assertTrue(backend.has_resolved_route_in_live_mode("Ada", "Hello."))
        self.assertFalse(backend.will_use_source_audio("Ada", "Hello."))
        self.assertFalse(backend.needs_live_voice_for_observation("Ada", "Hello."))
        backend.line_resolver = ReadOnlyCursor(
            (self.line, replace(self.line, line_id="copy", chapter="other"))
        )
        self.assertFalse(backend.needs_live_voice_for_observation("Ada", "Hello."))

    def test_incompatible_declared_fallback_still_waits_for_prepared_audio(self):
        backend = self.create_backend(prepared=False)
        backend.library.runtime_progress = True
        backend.library.find_live_fallback.return_value = SimpleNamespace(
            schema_version=1,
            provider="other",
            model="other",
            generation_profile="default",
        )
        self.assertIsInstance(
            backend.prepare_route("Ada", "Hello."), PendingGeneratedAudioRoute
        )
        self.assertFalse(backend.needs_live_voice_for_observation("Ada", "Hello."))

    def test_prepared_observation_skips_both_prime_paths_but_fallback_primes(self):
        backend = self.create_backend()
        controller = AppController(AppSettings())
        controller.speech_backend = backend
        controller.voice_router = SimpleNamespace(
            registry=backend.live_backend.registry
        )
        with ThreadPoolExecutor(max_workers=1) as executor:
            controller.speech_executor = executor
            with patch.object(controller.voice_warmup, "lookahead") as lookahead:
                self.assertFalse(controller.voice_warmup.observe("Ada", "Hello."))
                backend.live_backend.prime.assert_not_called()
                lookahead.assert_not_called()
            backend.library.find_with_preflight.return_value = (None, "missing")
            self.assertTrue(controller.voice_warmup.observe("Ada", "Hello."))
        backend.live_backend.prime.assert_called_once_with("Ada")

    def announcement_controller(self):
        backend = self.create_backend()
        self.errors = []
        self.statuses = []
        controller = AppController(
            AppSettings(speaker_announcement_mode="all-speakers"),
            error_handler=self.errors.append,
            status_handler=self.statuses.append,
        )
        controller.speech_backend = backend
        backend.live_backend.prepare_playback.return_value = PreparedPlayback(
            object(), None, None, None, "live:pocket-tts"
        )
        return controller

    def test_audiobook_cue_is_separate_from_spoken_text_and_dialogue(self):
        for name in ("fish-s2-pro", "moss-tts", "pocket-tts", "zonos3-mini"):
            with self.subTest(backend=name):
                controller = self.announcement_controller()
                worker = IsolatedSpeechBackend(
                    name, CharacterVoiceRegistry(), defer_startup=True
                )
                self.addCleanup(worker.shutdown)
                controller.speech_backend.playback_owner.live_backend = worker
                route, speaker = controller.speaker_announcements.prepare(
                    SpeechChunk(1, "Poacher I", "Stay here.", ordinal=1),
                    PreparedPlayback(object(), None, None, None, "generated"),
                )
                self.assertEqual(speaker, "Poacher I")
                payload = route.prepared.payload
                expected = {"pocket-tts": "Poacher I...", "moss-tts": "Poacher I."}.get(
                    name, "Poacher I:"
                )
                self.assertEqual(payload.text, expected)
                self.assertEqual(route.trace.chunk_characters, len(speaker))
                self.assertEqual(payload.voice, "Narrator")
                request = _synthesis_request_from_document(
                    dict(
                        voice=payload.voice,
                        text=payload.text,
                        generation_profile=payload.generation_profile,
                        cache_policy=payload.cache_policy.value,
                        instruction=payload.instruction,
                    ),
                    name,
                )
                if name == "moss-tts":
                    self.assertEqual(request.instruction, MOSS_ANNOUNCEMENT_INSTRUCTION)
                    self.assertEqual(request.instruction, "Calm audiobook narration.")
                elif name == "fish-s2-pro":
                    self.assertIn("audiobook", request.instruction)
                    self.assertIn("continuing intonation", request.instruction)
                else:
                    self.assertIsNone(request.instruction)
                ordinary = worker.prepare_playback("Narrator", "Stay here.").payload
                self.assertEqual(ordinary.text, "Stay here.")
                self.assertIsNone(ordinary.instruction)
                self.assertIsNone(worker.process)

    def test_only_the_separate_name_route_trims_silence(self):
        controller = self.announcement_controller()
        dialogue = PreparedPlayback(object(), None, None, None, "generated")
        route, _ = controller.speaker_announcements.prepare(
            SpeechChunk(1, "Ada", "Hello.", ordinal=1), dialogue
        )
        self.assertTrue(route.prepared.speaker_announcement)
        self.assertFalse(dialogue.speaker_announcement)
        self.assertFalse(
            controller.speech_backend.live_backend.prepare_playback.return_value.speaker_announcement
        )

    def test_stored_announcement_plays_with_live_narrator_unavailable(self):
        controller = self.announcement_controller()
        controller.settings = AppSettings(
            speaker_announcement_mode="narrator-fallback-roles"
        )
        with self.assertLogs("vntts.reading.announcements", level="WARNING"):
            controller.speaker_announcements.report_error(
                TTSConfigurationError("Unavailable")
            )
        backend = controller.speech_backend
        backend.library = Mock(spec=GeneratedAudioLibrary)
        name = PreparedGeneratedAudio(
            "name",
            "name-digest",
            np.ones(240, dtype=np.float32),
            24_000,
            voice_character="Narrator",
        )
        backend.library.find_speaker_announcement.return_value = name
        dialogue = GeneratedAudioRoute(
            replace(
                name,
                line_id="recording",
                text_sha256="digest",
                narrator_fallback_role="Ada!",
            ),
            AudioRouteTrace(None, "generated", "exact", None, None, "line", "verified"),
        )
        backend.prepare_route = Mock(return_value=dialogue)
        chunk = SpeechChunk(1, "Ada", "Hello.", ordinal=1, line_id="line")
        routes = controller.audio_routing.prepare_chunk(chunk)
        self.assertIs(routes.dialogue, dialogue)
        backend.library.find_speaker_announcement.assert_called_once_with(
            "recording", "digest", "Ada"
        )
        route = routes.speaker_announcement
        self.assertIsInstance(route, GeneratedAudioRoute)
        self.assertIs(route.prepared, name)
        self.assertEqual(
            route.trace.effective_source, "generated-accessibility-announcement"
        )
        self.assertEqual(route.trace.audio_line_id, "name")
        self.assertEqual(route.trace.chunk_ordinal, 0)
        backend.live_backend.prepare_playback.assert_not_called()
        controller.live_reader = Mock()
        controller.live_reader.playback.is_allowed.return_value = False
        interrupted = controller.speaker_announcements.play(
            chunk, route, routes.announced_speaker
        )
        self.assertIs(interrupted.status, PlaybackStatus.INTERRUPTED)
        self.assertFalse(backend.playback_owner.audio_output.plays)
        controller.live_reader.playback.is_allowed.return_value = True
        outcome = controller.speaker_announcements.play(
            chunk, route, routes.announced_speaker
        )
        self.assertIs(outcome.status, PlaybackStatus.COMPLETED)
        self.assertEqual(outcome.audio_source, route.trace.effective_source)
        np.testing.assert_array_equal(
            backend.playback_owner.audio_output.plays[0][0], name.samples
        )
        self.assertEqual(controller.history.snapshot(), [])
        self.assertEqual(
            controller.speaker_announcements.prepare(chunk, dialogue), (None, None)
        )
        controller.speaker_announcements.reset_speaker()
        backend.library.find_speaker_announcement.return_value = None
        self.assertEqual(
            controller.speaker_announcements.prepare(chunk, dialogue), (None, None)
        )
        backend.live_backend.prepare_playback.assert_not_called()
        backend.library.find_speaker_announcement.return_value = name
        repeated, _ = controller.speaker_announcements.prepare(chunk, dialogue)
        self.assertIs(repeated.prepared, name)
        self.assertEqual(self.errors, [])

    def test_announcement_setup_failure_restores_dialogue_playback_context(self):
        controller = self.announcement_controller()
        controller.live_reader = reader = Mock()
        reader.playback.set_audio.side_effect = RuntimeError("Display failed")
        chunk = SpeechChunk(1, "Ada", "Hello.")
        dialogue = PreparedPlayback(object(), None, None, None, "generated")
        announcements = controller.speaker_announcements
        route, speaker = announcements.prepare(chunk, dialogue)
        audio = PreparedLiveChunkRoutes(dialogue, route, speaker)
        context = {"chunk_id": "dialogue"}

        with (
            audio_lifecycle_context.set(context),
            self.assertLogs("vntts.reading.announcements", level="WARNING") as logs,
        ):
            self.assertIsNone(announcements.play_before_dialogue(chunk, audio))
            self.assertIs(audio_lifecycle_context.get(), context)

        self.assertIn("Display failed", logs.output[0])
        reader.playback.finish_output.assert_called_once_with(chunk, expected=None)
        self.assertIsNone(announcements.last_visible_speaker_key)
        self.assertEqual(self.errors, [])

    def test_missing_stored_announcement_uses_live_narrator(self):
        controller = self.announcement_controller()
        backend = controller.speech_backend
        backend.library = Mock(spec=GeneratedAudioLibrary)
        backend.library.find_speaker_announcement.return_value = None
        dialogue = GeneratedAudioRoute(
            PreparedGeneratedAudio(
                "line", "digest", np.ones(240, dtype=np.float32), 24_000
            ),
            AudioRouteTrace(None, "generated", "exact", None, None, "line", "verified"),
        )
        route, speaker = controller.speaker_announcements.prepare(
            SpeechChunk(1, "???", "Hello.", ordinal=1), dialogue
        )
        self.assertIsInstance(route, LiveTTSRoute)
        self.assertEqual(speaker, "Unknown")
        backend.library.find_speaker_announcement.assert_called_once_with(
            "line", "digest", "Unknown"
        )
        backend.live_backend.prepare_playback.assert_called_once_with(
            "Narrator", "Unknown:"
        )

    def test_configuration_failure_preserves_dialogue_and_does_not_mark_spoken(self):
        logs = self.enterContext(
            self.assertLogs("vntts.reading.announcements", level="WARNING")
        )
        controller = self.announcement_controller()
        chunk = SpeechChunk(1, "Ada", "Hello.", ordinal=1, explicit_replay=True)
        dialogue = PreparedPlayback(object(), None, None, None, "generated")
        announcement, speaker = controller.speaker_announcements.prepare(
            chunk, dialogue
        )
        self.assertIsInstance(announcement, LiveTTSRoute)
        controller.live_reader = Mock()
        controller.live_reader.playback.wait_until_playable.return_value = True
        failed = PlaybackOutcome(
            PlaybackStatus.FAILED,
            None,
            error="Accept the Pocket model terms and authenticate to enable cloning",
            error_type=TTSConfigurationError,
        )
        with (
            patch.object(
                controller.speaker_announcements, "_dispatch", return_value=failed
            ) as announce,
            patch.object(
                controller.dialogue_playback,
                "dispatch",
                return_value=PlaybackOutcome(PlaybackStatus.COMPLETED, 0.0),
            ) as play,
        ):
            routes = PreparedLiveChunkRoutes(dialogue, announcement, speaker)
            self.assertTrue(controller.dialogue_playback.play(chunk, routes))
            self.assertTrue(controller.dialogue_playback.play(chunk, routes))
        self.assertEqual(announce.call_count, 1)
        self.assertEqual(play.call_count, 2)
        self.assertIs(play.call_args.args[2], dialogue)
        self.assertIsNone(controller.speaker_announcements.last_visible_speaker_key)
        self.assertEqual(self.errors, [])
        self.assertEqual(len(logs.records), 1)
        self.assertIn("authenticate", logs.output[0])
        self.assertIn("dialogue will continue", logs.output[0])
        self.assertTrue(any("authenticate" in status for status in self.statuses))
        self.assertEqual(
            controller.speaker_announcements.prepare(chunk, dialogue), (None, None)
        )

    def test_preparation_capability_failure_is_retained_but_temporary_failure_retries(
        self,
    ):
        for failure in (
            TTSConfigurationError("Cloning unavailable"),
            TTSSynthesisError("Temporary failure"),
        ):
            with self.subTest(failure=type(failure).__name__):
                controller = self.announcement_controller()
                live = controller.speech_backend.live_backend
                controller.speech_backend.prepare_route = Mock(
                    return_value=PreparedPlayback(
                        object(), None, None, None, "generated"
                    )
                )
                live.prepare_playback.side_effect = failure
                chunk = SpeechChunk(1, "Ada", "Hello.", ordinal=1)
                with (
                    patch.object(
                        controller.audio_routing,
                        "materialize_route",
                        side_effect=lambda route, _cancelled: route,
                    ),
                    self.assertLogs(
                        "vntts.reading.announcements", level="WARNING"
                    ) as logs,
                ):
                    controller.audio_routing.prepare_chunk(chunk)
                    controller.audio_routing.prepare_chunk(chunk)
                expected = 1 if isinstance(failure, TTSConfigurationError) else 2
                self.assertEqual(live.prepare_playback.call_count, expected)
                self.assertEqual(self.errors, [])
                self.assertEqual(len(logs.records), expected)
                self.assertTrue(all(str(failure) in item for item in logs.output))
                self.assertIsNone(
                    controller.speaker_announcements.last_visible_speaker_key
                )

    def test_failed_speculative_prime_keeps_prepared_speech_and_required_live_error(
        self,
    ):
        controller = self.announcement_controller()
        controller.settings = AppSettings(speaker_announcement_mode="off")
        backend = controller.speech_backend
        controller.voice_router = SimpleNamespace(
            registry=backend.live_backend.registry
        )
        future = Future()
        controller.speech_executor = Mock()
        controller.speech_executor.submit.return_value = future
        self.assertTrue(controller.voice_warmup.observe("Ada", "Unmatched prefix"))
        failure = TTSConfigurationError("Pocket cloning unavailable")
        with self.assertLogs("vntts.reading.voice_warmup", level="WARNING") as logs:
            future.set_exception(failure)
        self.assertEqual(controller.voice_warmup.pending(), ())
        self.assertIn("Ada", logs.output[0])
        self.assertIs(logs.records[0].exc_info[1], failure)
        self.assertFalse(controller.voice_warmup.observe("Ada", "Unmatched prefix"))
        controller.speech_executor.submit.assert_called_once()

        dialogue = PreparedPlayback(object(), None, None, None, "generated")
        backend.prepare_route = Mock(return_value=dialogue)
        controller.live_reader = Mock()
        controller.live_reader.playback.wait_until_playable.return_value = True
        chunk = SpeechChunk(1, "Ada", "Hello.", ordinal=1)
        with (
            patch.object(
                controller.audio_routing,
                "materialize_route",
                side_effect=lambda route, _cancelled: route,
            ),
            patch.object(
                controller.dialogue_playback,
                "dispatch",
                return_value=PlaybackOutcome(PlaybackStatus.COMPLETED, 0.0),
            ) as play,
        ):
            self.assertIs(controller.audio_routing.prepare_chunk(chunk), dialogue)
            self.assertTrue(controller.dialogue_playback.play(chunk, dialogue))
        self.assertIs(play.call_args.args[2], dialogue)
        self.assertEqual(self.errors, [])
        controller.speech_backend = backend.live_backend
        backend.live_backend.prepare_playback.side_effect = failure
        with self.assertRaises(TTSConfigurationError) as caught:
            controller.audio_routing.prepare_chunk(chunk)
        self.assertIs(caught.exception, failure)

    def test_cancelled_or_successful_prime_cleans_up_without_warning(self):
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                controller = self.announcement_controller()
                controller.voice_router = SimpleNamespace(
                    registry=controller.speech_backend.live_backend.registry
                )
                future = Future()
                controller.speech_executor = Mock()
                controller.speech_executor.submit.return_value = future
                self.assertTrue(controller.voice_warmup.observe("Ada", "Unmatched"))
                with self.assertNoLogs("vntts.reading.voice_warmup", level="WARNING"):
                    if cancel:
                        future.cancel()
                    else:
                        future.set_result(True)
                self.assertEqual(controller.voice_warmup.pending(), ())
                self.assertEqual(self.errors, [])

    def test_live_narrator_configuration_or_runtime_change_allows_retry(self):
        for change in (
            "narrator_reference",
            "process",
            "backend",
            "registry",
            "startup",
        ):
            with self.subTest(change=change):
                controller = self.announcement_controller()
                controller.speaker_announcements.report_error(
                    TTSConfigurationError("Locked")
                )
                live = controller.speech_backend.live_backend
                if change == "backend":
                    controller.speech_backend.playback_owner.live_backend = (
                        SimpleNamespace(**vars(live))
                    )
                elif change == "registry":
                    live.registry = CharacterVoiceRegistry(
                        [CharacterVoice("Narrator", "new", reference=Path("voice.wav"))]
                    )
                elif change == "startup":
                    with patch.object(
                        type(controller.runtime_lifecycle), "prepare_startup"
                    ):
                        controller.prepare_startup()
                else:
                    setattr(
                        live, change, object() if change == "process" else "new-voice"
                    )
                route, speaker = controller.speaker_announcements.prepare(
                    SpeechChunk(1, "Ada", "Hello.", ordinal=1),
                    PreparedPlayback(object(), None, None, None, "generated"),
                )
                self.assertIsInstance(route, LiveTTSRoute)
                self.assertEqual(speaker, "Ada")


if __name__ == "__main__":
    unittest.main()
