import hashlib
import json
import os
import subprocess
import sys
import unittest
import wave
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread, current_thread
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

import numpy as np
from PIL import Image
from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.generated_audio import (
    GeneratedAudioIndex,
    GeneratedAudioManifestError,
    load_generated_audio_document,
    text_sha256,
    write_generated_audio_manifest,
)

from tests.audio.output_fixtures import FakeAudioOutput
from tests.symlink_support import symlink_or_skip
from vntts import generation_database
from vntts.audio.control import (
    PcmAdmission,
    PcmAdmissionRejected,
    pcm_admission_context,
)
from vntts.audio.playback import (
    PlaybackStatus,
    PreparedPlayback,
    SilentPlayback,
    outcome_for_prepared,
    prepare_voice_sequence,
)
from vntts.controller import AppController
from vntts.dialog_capture import CapturedDialogFrame
from vntts.document_identity import canonical_document_sha256
from vntts.generated_audio import (
    GeneratedAudioLibrary,
    GeneratedAudioReference,
    PreparedGeneratedAudio,
    _audio_event_omission_index,
    _live_fallback_index,
    _narrator_fallback_role,
    recorded_voice_identity,
)
from vntts.ocr.result import OCRResult
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_diagnostics import diagnostic_route_metrics
from vntts.reading.audio_routes import (
    AudioEventOmissionRoute,
    GeneratedAudioRoute,
    LiveFallbackRoute,
    LiveSpeechRequired,
    LiveTTSRoute,
    PendingGeneratedAudioRoute,
    PreparedSourceAudioPassThrough,
    SourceAudioRoute,
)
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.live_ocr.contracts import RecognizedDialog
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.tracking import IncrementalDialogTracker
from vntts.settings import AppSettings
from vntts.speech.contracts import SpeechBackendCapabilities
from vntts.voice_library import VoiceLibrary
from vntts.voices import CharacterVoiceRegistry


class ExplicitStreamAudioOutput(FakeAudioOutput):
    def __init__(self, sample_rate=48_000):
        super().__init__()
        self.sample_rate = sample_rate
        self.streams = []

    def query_devices(self, _device=None, _kind=None, **_options):
        return {"default_samplerate": self.sample_rate}

    def OutputStream(self, **options):
        owner = self

        class Stream:
            def __init__(self):
                self.options = options
                self.samples = None
                self.aborted = False

            def __enter__(self):
                owner.streams.append(self)
                return self

            def __exit__(self, _error_type, _error, _traceback):
                return False

            def write(self, samples):
                self.samples = np.asarray(samples)
                return False

            def abort(self):
                self.aborted = True

        return Stream()


def write_wav(path, samples, sample_rate=24_000):
    values = np.asarray(samples, dtype=np.float32)
    pcm = np.round(np.clip(values, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(pcm.tobytes())


class GeneratedAudioTest(unittest.TestCase):
    def test_non_spoken_live_routes_complete_without_tts_or_pcm(self):
        for text in ("?", "?!", "—", "_", "♪", "？ ！", "*whimper*", "*whimper* ..."):
            for with_backend in (False, True):
                with self.subTest(text=text, with_backend=with_backend):
                    live = self.create_live_backend() if with_backend else None
                    output = FakeAudioOutput()
                    backend = GeneratedAudioFallbackBackend(
                        live,
                        None,
                        self.create_resolver(text=text),
                        audio_source_policy="live-tts-only",
                        audio_output=output,
                    )
                    route = backend.prepare_route("Ada", text, line_id="game:1")
                    self.assertIsInstance(route, LiveTTSRoute)
                    self.assertIsInstance(route.prepared.payload, SilentPlayback)
                    rejected = backend.play_route(route, playback_guard=lambda: False)
                    self.assertEqual(rejected.status, PlaybackStatus.INTERRUPTED)
                    outcome = backend.play_route(route, playback_guard=lambda: True)
                    self.assertEqual(outcome.status, PlaybackStatus.COMPLETED)
                    self.assertEqual(outcome.playback_ms, 0.0)
                    self.assertIsNone(outcome.onset_observation(1.0))
                    self.assertEqual(output.plays, [])
                    if live is not None:
                        live.prepare_playback.assert_not_called()
                        live.play_prepared.assert_not_called()

    def test_live_cue_projection_preserves_the_original_route_identity(self):
        text = "*whimper* ... Doris ..."
        live = self.create_live_backend()
        resolver = self.create_resolver(text=text)
        backend = GeneratedAudioFallbackBackend(
            live, None, resolver, audio_output=FakeAudioOutput()
        )

        route = backend.prepare_route("Ada", text, line_id="game:1")

        self.assertEqual(route.trace.line_id, "game:1")
        self.assertEqual(route.trace.match_result, "exact")
        live.prepare_playback.assert_called_once_with("Ada", "... Doris...")
        self.assertEqual(resolver.line_for_id("game:1").text, text)

    def test_fish_live_routes_render_cues_only_when_native_cues_are_unavailable(self):
        for text, rendered in (
            ("*gasp*", "[gasp]"),
            ("*gasp* Hello.", "[gasp] Hello."),
            ("Hello. *gasp*", "Hello. [gasp]"),
        ):
            for source_status, completeness in (
                ("unknown", "unknown"),
                ("available", "partial"),
                ("available", "full"),
            ):
                with self.subTest(
                    text=text, source=source_status, completeness=completeness
                ):
                    live = self.create_live_backend()
                    live.name = "fish-s2-pro"
                    resolver = self.create_resolver(
                        text=text,
                        source_audio_status=source_status,
                        source_audio_completeness=completeness,
                        source_audio_authoritative=True,
                        source_audio_duration_seconds=1.0,
                    )
                    backend = GeneratedAudioFallbackBackend(
                        live, None, resolver, audio_output=FakeAudioOutput()
                    )
                    route = backend.prepare_route("Ada", text, line_id="game:1")
                    self.assertEqual(resolver.line_for_id("game:1").text, text)
                    if completeness == "full":
                        self.assertIsInstance(route, SourceAudioRoute)
                        live.prepare_playback.assert_not_called()
                    elif completeness == "partial":
                        if text == "*gasp*":
                            self.assertIsInstance(
                                route.prepared.payload, SilentPlayback
                            )
                            live.prepare_playback.assert_not_called()
                        else:
                            live.prepare_playback.assert_called_once_with(
                                "Ada", "Hello."
                            )
                    else:
                        live.prepare_playback.assert_called_once_with("Ada", rendered)

    def test_cue_inclusive_recording_marker_does_not_reclassify_legacy_fish_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            library, _audio = self.create_library(root, text="*gasp*")
            manifest = root / "generated-audio.json"
            document = json.loads(manifest.read_text(encoding="utf-8"))
            for provider, transform, expected in (
                ("fish-s2-pro", "short-trailing-ellipsis-v1", False),
                ("moss-tts", "fish-audio-events-v1", False),
                ("fish-s2-pro", "fish-audio-events-v1", True),
            ):
                with self.subTest(provider=provider, transform=transform):
                    document["entries"][0].update(
                        provider=provider,
                        text_transform=transform,
                        synthesis_text_sha256="a" * 64,
                    )
                    manifest.write_text(json.dumps(document), encoding="utf-8")
                    library = GeneratedAudioLibrary.load_optional(manifest)
                    self.assertIsNotNone(library)
                    self.assertEqual(
                        library.has_rendered_audio_events(
                            "game:1", text_sha256("*gasp*")
                        ),
                        expected,
                    )

    def test_reading_skips_old_fish_prompts_only_when_projection_changed(self):
        note = "[A thick notebook in which the explorer recorded everything from her travels]"
        log_entry = "18:05 Tuned in."
        for text, provider, transform, reusable in (
            (log_entry, "fish-s2-pro", "fish-audio-events-v1", False),
            (log_entry, "fish-s2-pro", "fish-audio-events-v2", True),
            (note, "fish-s2-pro", "fish-audio-events-v1", False),
            (note, "fish-s2-pro", "fish-audio-events-v2", True),
            (note, "moss-tts", "short-trailing-ellipsis-v1", True),
            ("A notebook.", "fish-s2-pro", "fish-audio-events-v1", True),
        ):
            with (
                self.subTest(text=text, provider=provider, transform=transform),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                self.create_library(root, text=text)
                manifest = root / "generated-audio.json"
                document = json.loads(manifest.read_text())
                document["entries"][0].update(
                    provider=provider, text_transform=transform
                )
                manifest.write_text(json.dumps(document))
                library = GeneratedAudioLibrary.load_optional(manifest)
                library.runtime_progress = True
                live = self.create_live_backend()
                live.name = "fish-s2-pro"
                resolver = self.create_resolver(speaker="Narrator", text=text)
                backend = GeneratedAudioFallbackBackend(
                    live, library, resolver, audio_output=FakeAudioOutput()
                )
                line = resolver.dialogue[0]
                self.assertEqual(backend.declares_generated_audio(line), reusable)
                self.assertEqual(
                    backend.reserve_equivalent_audio("Narrator", [line]) is not None,
                    reusable,
                )
                self.assertEqual(
                    backend.reserve_generated_line_for_early_playback(line), reusable
                )
                self.assertEqual(
                    backend.needs_live_voice_for_observation("Narrator", text),
                    not reusable,
                )
                route = backend.prepare_route("Narrator", text, line_id=line.line_id)
                self.assertIsInstance(
                    route, GeneratedAudioRoute if reusable else LiveTTSRoute
                )
                if not reusable:
                    live.prepare_playback.assert_called_once_with(
                        "Narrator",
                        note[1:-1] if text == note else "Eighteen oh five. Tuned in.",
                    )
                    self.assertEqual(line.text, text)

    def test_native_partial_cue_excludes_cue_inclusive_prepared_audio(self):
        text = "*gasp* Hello."
        prepared = PreparedGeneratedAudio(
            "game:1",
            text_sha256(text),
            np.zeros(1, dtype=np.float32),
            24_000,
            audio_events_rendered=True,
        )
        for selection in ("library", "reserved", "reference", "pending"):
            with self.subTest(selection=selection):
                live = self.create_live_backend()
                live.name = "fish-s2-pro"
                library = Mock(runtime_progress=True)
                library.find_audio_event_omission.return_value = None
                library.find_live_fallback.return_value = None
                library.find_with_preflight.return_value = (
                    None if selection == "pending" else prepared,
                    "generated-audio-entry-ready",
                )
                backend = GeneratedAudioFallbackBackend(
                    live,
                    library,
                    self.create_resolver(
                        text=text,
                        source_audio_status="available",
                        source_audio_completeness="partial",
                        source_audio_authoritative=True,
                        source_audio_duration_seconds=None,
                    ),
                    audio_output=FakeAudioOutput(),
                )
                reference = None
                if selection == "reserved":
                    backend.generated_reservations.put(
                        ("game:1", text_sha256(text)), prepared
                    )
                elif selection == "reference":
                    reference = Mock()
                    reference.load.return_value = (
                        prepared,
                        "generated-audio-entry-ready",
                    )
                route = backend.prepare_route("Ada", text, prepared_audio=reference)
                if selection == "pending":
                    self.assertIsInstance(route, PendingGeneratedAudioRoute)
                    library.find_with_preflight.return_value = (
                        prepared,
                        "generated-audio-entry-ready",
                    )
                    route = backend.resolved_pending_route(route)
                self.assertIsInstance(route, LiveTTSRoute)
                self.assertIn(
                    "generated-audio-duplicates-native-cue", route.trace.fallback_reason
                )
                live.prepare_playback.assert_called_once_with("Ada", "Hello.")

    def test_reserved_cue_conflict_allows_clean_take_but_never_waits_for_one(self):
        text = "*gasp* Hello."
        ready = PreparedGeneratedAudio(
            "game:1", text_sha256(text), np.zeros(1, dtype=np.float32), 24_000
        )
        reference = Mock(spec=GeneratedAudioReference)
        reference.load.return_value = (
            replace(ready, line_id="other", audio_events_rendered=True),
            "generated-audio-entry-ready",
        )
        library = Mock(spec=GeneratedAudioLibrary, runtime_progress=True)
        library.find_audio_event_omission.return_value = None
        library.find_live_fallback.return_value = None
        live = self.create_live_backend()
        backend = GeneratedAudioFallbackBackend(
            live,
            library,
            self.create_resolver(
                text=text,
                source_audio_status="available",
                source_audio_completeness="partial",
                source_audio_authoritative=True,
                source_audio_duration_seconds=0.75,
            ),
            audio_output=FakeAudioOutput(),
        )

        for take, expected in ((ready, GeneratedAudioRoute), (None, LiveTTSRoute)):
            with self.subTest(route=expected.__name__):
                library.find_with_preflight.return_value = (
                    take,
                    "generated-audio-entry-ready"
                    if take
                    else "generated-audio-entry-not-found",
                )
                route = backend.prepare_route(
                    "Ada",
                    text,
                    line_id="game:1",
                    prepared_audio=reference,
                    first_observed_at=10,
                )
                self.assertIsInstance(route, expected)
                self.assertEqual(route.trace.line_id, "game:1")
                self.assertIn(
                    "generated-audio-duplicates-native-cue", route.trace.fallback_reason
                )
                self.assertAlmostEqual(route.source_audio_lead_deadline, 11.1)
                if take is not None:
                    self.assertIs(route.prepared, ready)
                    live.prepare_playback.assert_not_called()
                else:
                    live.prepare_playback.assert_called_once_with("Ada", "Hello.")

    def test_nondefault_speed_never_waits_for_or_uses_a_pending_recording(self):
        library = Mock(runtime_progress=True)
        library.find_audio_event_omission.return_value = None
        library.find_live_fallback.return_value = None
        library.find_with_preflight.return_value = (None, "missing")
        live = self.create_live_backend()
        resolver = self.create_resolver()
        backend = GeneratedAudioFallbackBackend(
            live, library, resolver, audio_output=FakeAudioOutput()
        )
        pending = backend.prepare_route("Ada", "Hello.")
        self.assertIsInstance(pending, PendingGeneratedAudioRoute)

        backend.set_speed(1.2, delegate=False)
        library.find_with_preflight.reset_mock()
        self.assertFalse(backend.has_resolved_route_in_live_mode("Ada", "Hello."))
        self.assertTrue(backend.needs_live_voice_for_observation("Ada", "Hello."))
        self.assertFalse(
            backend.reserve_generated_line_for_early_playback(resolver.dialogue[0])
        )
        self.assertFalse(backend.declares_generated_audio(resolver.dialogue[0]))
        for route in (
            backend.prepare_route("Ada", "Hello."),
            backend.resolved_pending_route(pending),
        ):
            self.assertIsInstance(route, LiveTTSRoute)
            self.assertIn(
                "generated-audio-skipped-nondefault-speed", route.trace.fallback_reason
            )
        library.find_with_preflight.assert_not_called()
        library.index.find.assert_not_called()

    def test_native_partial_cue_probes_agree_with_playback_route(self):
        for text, renders_events, uses_generated in (
            ("*gasp* Hello.", True, False),
            ("*gasp* Hello.", False, True),
            ("Hello.", True, True),
        ):
            with self.subTest(text=text, renders_events=renders_events):
                live = self.create_live_backend()
                live.name = "fish-s2-pro"
                resolver = self.create_resolver(
                    text=text,
                    source_audio_status="available",
                    source_audio_completeness="partial",
                    source_audio_authoritative=True,
                )
                line = resolver.dialogue[0]
                prepared = PreparedGeneratedAudio(
                    "game:1",
                    text_sha256(text),
                    np.zeros(1, dtype=np.float32),
                    24_000,
                    audio_events_rendered=renders_events,
                )
                library = Mock(runtime_progress=True)
                library.find_audio_event_omission.return_value = None
                library.find_live_fallback.return_value = None
                library.find_with_preflight.return_value = (
                    prepared,
                    "generated-audio-entry-ready",
                )
                backend = GeneratedAudioFallbackBackend(
                    live, library, resolver, audio_output=FakeAudioOutput()
                )

                entry = SimpleNamespace(
                    document={
                        "provider": "fish-s2-pro",
                        "text_transform": "fish-audio-events-v1"
                        if renders_events
                        else "short-trailing-ellipsis-v1",
                    }
                )
                library.index.find.return_value = entry
                library.reserve.return_value = SimpleNamespace(entry=entry)
                self.assertEqual(backend.declares_generated_audio(line), uses_generated)
                library.index.find.assert_called_once_with(
                    line.line_id, line.text_sha256, verify_file=False
                )
                self.assertEqual(
                    backend.reserve_equivalent_audio("Ada", [line]) is not None,
                    uses_generated,
                )
                library.find_with_preflight.assert_not_called()
                with self.subTest(probe="resolved route"):
                    self.assertEqual(
                        backend.has_resolved_route_in_live_mode("Ada", text),
                        uses_generated,
                    )
                with self.subTest(probe="live voice"):
                    self.assertEqual(
                        backend.needs_live_voice_for_observation("Ada", text),
                        not uses_generated,
                    )
                with self.subTest(probe="early reservation"):
                    self.assertEqual(
                        backend.reserve_generated_line_for_early_playback(line),
                        uses_generated,
                    )
                self.assertIsNone(resolver.current_match)
                live.prepare_playback.assert_not_called()

                route = backend.prepare_route("Ada", text, line_id="game:1")

                self.assertIsInstance(
                    route, GeneratedAudioRoute if uses_generated else LiveTTSRoute
                )

    def test_native_partial_cue_keeps_prepared_fish_dialogue_without_tags(self):
        text = "Hello."
        prepared = PreparedGeneratedAudio(
            "game:1",
            text_sha256(text),
            np.zeros(1, dtype=np.float32),
            24_000,
            audio_events_rendered=True,
        )
        library = Mock()
        library.find_audio_event_omission.return_value = None
        library.find_with_preflight.return_value = (
            prepared,
            "generated-audio-entry-ready",
        )
        backend = GeneratedAudioFallbackBackend(
            self.create_live_backend(),
            library,
            self.create_resolver(
                text=text,
                source_audio_status="available",
                source_audio_completeness="partial",
                source_audio_authoritative=True,
            ),
            audio_output=FakeAudioOutput(),
        )

        route = backend.prepare_route("Ada", text, line_id="game:1")

        self.assertIsInstance(route, GeneratedAudioRoute)
        self.assertIs(route.prepared, prepared)

    def test_symbol_text_preserves_source_and_generated_audio_routes(self):
        text = "?!"
        with TemporaryDirectory() as directory:
            library, _audio = self.create_library(Path(directory), text=text)
            live = self.create_live_backend()
            resolver = self.create_resolver(
                text=text,
                source_audio_status="available",
                source_audio_id="voice-1",
                source_audio_duration_seconds=1.0,
                source_audio_authoritative=True,
            )
            for policy, route_type in (
                ("live-tts-only", SourceAudioRoute),
                ("prefer-generated", SourceAudioRoute),
            ):
                with self.subTest(policy=policy):
                    backend = GeneratedAudioFallbackBackend(
                        live,
                        library,
                        resolver,
                        audio_source_policy=policy,
                        audio_output=FakeAudioOutput(),
                    )
                    backend.set_live_mode_active(True)
                    route = backend.prepare_route("Ada", text, line_id="game:1")
                    self.assertIsInstance(route, route_type)
            live.prepare_playback.assert_not_called()

    def test_live_fallback_symbol_policy_uses_effective_projected_text(self):
        for projected in ("?", "No!"):
            with self.subTest(projected=projected), TemporaryDirectory() as directory:
                library = self.create_live_fallback_library(
                    Path(directory), text="?!", spoken_text=projected
                )
                live = self.create_live_backend()
                backend = GeneratedAudioFallbackBackend(
                    live,
                    library,
                    self.create_resolver(text="?!"),
                    audio_output=FakeAudioOutput(),
                )
                audio = PreparedPlayback(
                    "spoken", 21.0, 7.0, "fresh-generation", "live"
                )
                backend.prepare_live_dialogue = Mock(return_value=audio)

                route = backend.prepare_route("Ada", "?!", line_id="game:1")

                self.assertIsInstance(route, LiveFallbackRoute)
                self.assertEqual(route.trace.line_id, "game:1")
                live.prepare_playback.assert_not_called()
                if projected == "?":
                    self.assertIsInstance(route.prepared.payload, SilentPlayback)
                    self.assertEqual(route.trace.effective_source, "silence")
                    outcome = backend.play_route(route, playback_guard=lambda: True)
                    self.assertEqual(outcome.audio_source, "silence")
                    self.assertIsNone(outcome.first_audio_ms)
                    backend.prepare_live_dialogue.assert_not_called()
                    live.play_prepared.assert_not_called()
                else:
                    backend.prepare_live_dialogue.assert_called_once_with(
                        live, "Narrator", "No!", "game:1"
                    )
                    self.assertEqual(route.trace.effective_source, "live-fallback")
                    self.assertEqual(route.synthesis_ms, audio.synthesis_ms)
                    self.assertEqual(route.first_audio_ms, audio.first_audio_ms)
                    self.assertEqual(route.cache_source, audio.cache_source)

    def test_authorized_silent_projection_still_requires_a_live_engine(self):
        with TemporaryDirectory() as directory:
            backend = GeneratedAudioFallbackBackend(
                None,
                self.create_live_fallback_library(
                    Path(directory), text="?!", spoken_text="?"
                ),
                self.create_resolver(text="?!"),
                audio_output=FakeAudioOutput(),
            )
            with self.assertRaises(LiveSpeechRequired) as error:
                backend.prepare_route("Ada", "?!", line_id="game:1")

        self.assertEqual(error.exception.trace.effective_source, "live-fallback")
        self.assertEqual(error.exception.trace.line_id, "game:1")

    def test_symbol_silence_keeps_source_lead_and_dispatch_guard(self):
        backend = GeneratedAudioFallbackBackend(
            None,
            None,
            self.create_resolver(text="?"),
            audio_output=FakeAudioOutput(),
        )
        route = replace(
            backend.prepare_route("Ada", "?"), source_audio_lead_seconds=0.5
        )
        dispatch = Mock(return_value=True)
        with patch.object(
            backend.playback_owner, "_wait_for_source_audio_lead", return_value=False
        ) as wait:
            outcome = backend.play_route(
                route, playback_guard=lambda: True, on_playback_dispatch=dispatch
            )
        self.assertEqual(outcome.status, PlaybackStatus.INTERRUPTED)
        wait.assert_called_once()
        dispatch.assert_not_called()
        with patch.object(
            backend.playback_owner, "_wait_for_source_audio_lead", return_value=True
        ):
            dispatch.return_value = False
            outcome = backend.play_route(
                route, playback_guard=lambda: True, on_playback_dispatch=dispatch
            )
        self.assertEqual(outcome.status, PlaybackStatus.INTERRUPTED)
        dispatch.assert_called_once_with(route)
        self.assertIsNone(outcome.first_audio_ms)
        dispatch.reset_mock()
        dispatch.return_value = True
        with patch.object(
            backend.playback_owner, "_wait_for_source_audio_lead", return_value=True
        ):
            outcome = backend.play_route(
                route, playback_guard=lambda: True, on_playback_dispatch=dispatch
            )
        self.assertEqual(outcome.status, PlaybackStatus.COMPLETED)
        dispatch.assert_called_once_with(route)
        self.assertIsNone(outcome.first_audio_ms)

    def test_lossless_document_lookup_uses_the_library_identity_index(self):
        with TemporaryDirectory() as directory:
            legacy, _audio = self.create_library(Path(directory))
            document = load_generated_audio_document(legacy.manifest_path)
            library = GeneratedAudioLibrary(document)
            entry = document.records[0]
            with patch.object(
                type(document), "find", side_effect=AssertionError("linear scan")
            ):
                self.assertTrue(library.has_entry(entry.line_id, entry.text_sha256))
                self.assertFalse(library.has_entry("missing", entry.text_sha256))
                prepared = library.find(" " + entry.line_id, entry.text_sha256 + " ")
                self.assertIsNotNone(prepared)
                self.assertIsNotNone(library.find(entry.line_id, entry.text_sha256))

    def test_manual_override_restores_story_match_when_lookup_fails(self):
        for result_aware in (False, True):
            with self.subTest(result_aware=result_aware):
                previous = object()
                resolver = SimpleNamespace(
                    current_match=previous,
                    resolve_exact=Mock(),
                    line_for_id=Mock(),
                )

                def lookup(_character, _text):
                    resolver.current_match = object()
                    raise LookupError("lookup failed")

                method = (
                    "resolve_exact_with_result" if result_aware else "resolve_exact"
                )
                setattr(resolver, method, Mock(side_effect=lookup))
                live = self.create_live_backend()
                backend = GeneratedAudioFallbackBackend(
                    live, None, resolver, audio_output=FakeAudioOutput()
                )
                backend.voice_override = lambda _speaker: True

                with self.assertRaisesRegex(LookupError, "lookup failed"):
                    backend.prepare_route("Ada", "Hello.")

                self.assertIs(resolver.current_match, previous)
                getattr(resolver, method).assert_called_once_with("Ada", "Hello.")
                live.prepare_playback.assert_not_called()

    def test_stopped_preparation_reports_resume_action_without_playing_missing_audio(
        self,
    ):
        for initially_stopped in (False, True):
            with self.subTest(initially_stopped=initially_stopped):
                with TemporaryDirectory() as directory:
                    manifest = Path(directory) / "generated-audio.json"
                    write_generated_audio_manifest(
                        manifest, {"vntts.runtime.progress": True}, []
                    )
                    live = self.create_live_backend()
                    output = FakeAudioOutput()
                    backend = GeneratedAudioFallbackBackend(
                        live,
                        GeneratedAudioLibrary.load_optional(manifest),
                        self.create_resolver(),
                        audio_output=output,
                    )
                    route = backend.prepare_route("Ada", "Hello.")
                    stopped = initially_stopped
                    cancelled = Event()
                    statuses = []
                    message = "Preparation is stopped. Open Stories to continue."
                    backend.progress_wait_description = lambda: (
                        message if stopped else None
                    )

                    def status_changed(status):
                        nonlocal stopped
                        statuses.append(status)
                        if status == message:
                            cancelled.set()
                        stopped = True

                    backend.progress_wait_status = status_changed
                    outcome = backend.play_route(
                        route, playback_guard=lambda: not cancelled.is_set()
                    )

                self.assertEqual(statuses[-1], message)
                self.assertEqual(len(statuses), 1 if initially_stopped else 2)
                self.assertEqual(outcome.status, PlaybackStatus.INTERRUPTED)
                self.assertEqual(output.plays, [])
                live.prepare_playback.assert_not_called()

    def test_committed_sqlite_playback_does_not_import_authoring(self):
        digest = "a" * 64
        recording = {
            "status": "generated",
            "review_status": "pending_review",
            "line_id": "game:1",
            "text_sha256": digest,
            "path": "line.wav",
            "file_sha256": digest,
            "quality": {"sample_rate": 24_000, "sample_count": 24_000},
            "provider": "pocket-tts",
            "model": "pocket-tts",
            "prompt_sha256": digest,
            "seed": 0,
        }
        fallback = {
            "schema": "vntts.authoring-live-fallback-decision",
            "schema_version": 1,
            "reason": "generated_audio_rejected",
            "provider": "pocket-tts",
            "model": "pocket-tts",
            "generation_profile": "default",
            "queue_id": "fallback",
            "line_id": "game:2",
            "text_sha256": digest,
            "speaker": "Ada",
            "requested_voice_character": "Ada",
            "previous_result_sha256": digest,
            "decided_at": "2026-08-18T12:00:00+00:00",
        }
        probe = """
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from vntts.generated_audio import GeneratedAudioLibrary

library = GeneratedAudioLibrary(Path(sys.argv[2]))
digest = "a" * 64
assert library.runtime_progress
assert library.reserve("game:1", digest) is not None
assert library.reserve("game:3", digest) is None
decision = library.find_live_fallback("game:2", digest)
assert decision is not None and decision.reason == "generated_audio_rejected"
assert library.find_live_fallback("game:2", "b" * 64) is None
for module in sys.modules:
    if module.startswith(("vntts.authoring", "vntts.pregeneration")):
        raise AssertionError(f"Committed SQLite playback loaded {module}")
"""
        with TemporaryDirectory() as directory:
            path = generation_database.state_path(Path(directory))
            generation_database.write_state(
                path,
                {
                    "schema": generation_database.STATE_SCHEMA,
                    "schema_version": generation_database.STATE_VERSION,
                    "queue_sha256": digest,
                    "items": {
                        "pending": recording,
                        "rejected": {
                            **recording,
                            "line_id": "game:3",
                            "review_status": "rejected",
                        },
                        "fallback": {
                            "status": "live_fallback",
                            "review_status": "live_fallback",
                            "line_id": fallback["line_id"],
                            "text_sha256": digest,
                            "live_fallback": fallback,
                        },
                    },
                },
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    "-c",
                    probe,
                    str(Path(__file__).resolve().parents[1]),
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_runtime_progress_waits_for_the_exact_generated_line(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "audio" / "line.wav"
            audio.parent.mkdir()
            write_wav(audio, [0.0, 0.25, -0.25, 0.0])
            manifest = root / "generated-audio.json"
            write_generated_audio_manifest(
                manifest, {"vntts.runtime.progress": True}, []
            )
            generation_database.write_state(
                root / "generation-state.sqlite3",
                {
                    "queue_sha256": "a" * 64,
                    "schema": "vntts.authoring-generation-state",
                    "schema_version": 1,
                    "items": {},
                    "active": {
                        "line_id": "game:1",
                        "text_sha256": text_sha256("Hello."),
                        "attempt": 2,
                        "attempt_limit": 3,
                    },
                },
            )
            library = GeneratedAudioLibrary.load_optional(manifest)
            output = FakeAudioOutput()
            backend = GeneratedAudioFallbackBackend(
                self.create_live_backend(),
                library,
                self.create_resolver(),
                audio_output=output,
            )
            statuses = []
            requests = []
            observed = []
            backend.progress_wait_request = lambda *identity: requests.append(identity)
            backend.progress_line_observed = lambda *identity: observed.append(identity)
            route = backend.prepare_route("Ada", "Hello.")

            def publish_on_wait(message):
                statuses.append(message)
                if len(statuses) == 1:
                    write_generated_audio_manifest(
                        manifest,
                        {"vntts.runtime.progress": True},
                        [
                            {
                                "line_id": "game:1",
                                "text_sha256": text_sha256("Hello."),
                                "audio": "audio/line.wav",
                                "audio_format": "wav-pcm16-mono",
                                "audio_sha256": sha256_file(audio),
                                "sample_rate": 24_000,
                                "sample_count": 4,
                            }
                        ],
                    )

            backend.progress_wait_status = publish_on_wait
            dispatch = Mock(return_value=True)
            outcome = backend.play_route(route, on_playback_dispatch=dispatch)

        self.assertIsInstance(route, PendingGeneratedAudioRoute)
        self.assertTrue(outcome.successful)
        self.assertEqual(outcome.audio_source, "generated")
        self.assertEqual(len(output.plays), 1)
        samples, sample_rate, _options = output.plays[0]
        np.testing.assert_array_equal(samples, [0.0, 0.25, -0.25, 0.0])
        self.assertEqual(sample_rate, 24_000)
        dispatch.assert_called_once_with(ANY)
        self.assertIsInstance(dispatch.call_args.args[0], GeneratedAudioRoute)
        self.assertEqual(requests, [("game:1", text_sha256("Hello."))])
        self.assertEqual(observed, [("game:1", text_sha256("Hello."))])
        self.assertEqual(statuses[0], "Preparing this line - attempt 2 of 3.")
        self.assertEqual(statuses[-1], "Prepared audio is ready; continuing reading.")

    def test_library_reloads_an_atomically_replaced_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            library, _audio = self.create_library(root)
            manifest = root / "generated-audio.json"
            second_audio = root / "audio" / "second.wav"
            write_wav(second_audio, [0.0, 0.2, -0.2, 0.0])
            second_text_hash = text_sha256("Second line.")
            document = json.loads(manifest.read_text(encoding="utf-8"))
            write_generated_audio_manifest(
                manifest,
                {},
                [
                    *document["entries"],
                    {
                        "line_id": "game:2",
                        "text_sha256": second_text_hash,
                        "audio": "audio/second.wav",
                        "audio_format": "wav-pcm16-mono",
                        "audio_sha256": sha256_file(second_audio),
                        "sample_rate": 24_000,
                        "sample_count": 4,
                    },
                ],
            )

            prepared = library.find("game:2", second_text_hash)

        self.assertIsNotNone(prepared)
        self.assertEqual(prepared.line_id, "game:2")
        self.assertEqual(len(library.index.entries), 2)

    def test_rejected_manifest_reload_keeps_previous_audio_and_route_state(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            library, _audio = self.create_library(root)
            manifest = root / "generated-audio.json"
            warnings = []
            library.warn = warnings.append
            previous_index = library.index
            previous_fallbacks = library.live_fallbacks
            write_generated_audio_manifest(
                manifest,
                {
                    "vntts.runtime.progress": True,
                    "vntts.authoring.live_fallback": {"invalid": True},
                },
                [],
            )

            prepared = library.find("game:1", text_sha256("Hello."))

        self.assertIsNotNone(prepared)
        self.assertIs(library.index, previous_index)
        self.assertIs(library.live_fallbacks, previous_fallbacks)
        self.assertFalse(library.runtime_progress)
        self.assertEqual(len(warnings), 1)
        self.assertIn("update ignored", warnings[0])

    def test_preflight_keeps_entry_and_narrator_role_from_the_same_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old_audio = root / "old.wav"
            new_audio = root / "new.wav"
            write_wav(old_audio, [0.0, 0.25, -0.25, 0.0])
            write_wav(new_audio, [0.0, 0.5, -0.5, 0.0])
            manifest = root / "generated-audio.json"
            line_hash = text_sha256("Who is there?")

            def entry(audio, speaker, voice):
                return {
                    "line_id": "game:unknown",
                    "text_sha256": line_hash,
                    "audio": audio.name,
                    "audio_format": "wav-pcm16-mono",
                    "audio_sha256": sha256_file(audio),
                    "sample_rate": 24_000,
                    "sample_count": 4,
                    "speaker": speaker,
                    "requested_voice_character": voice,
                    "voice_character": voice,
                }

            write_generated_audio_manifest(
                manifest, {}, [entry(old_audio, "???", "Narrator")]
            )
            library = GeneratedAudioLibrary.load_optional(manifest)
            blocked = Event()
            release = Event()
            old_results = []
            original_open = open

            def open_audio(path, *args, **kwargs):
                if path == old_audio.resolve() and current_thread() is worker:
                    blocked.set()
                    if not release.wait(2):
                        raise TimeoutError("Timed out waiting for manifest reload")
                return original_open(path, *args, **kwargs)

            worker = Thread(
                target=lambda: old_results.append(
                    library.find("game:unknown", line_hash)
                )
            )
            with patch("vntts.path_safety.open", side_effect=open_audio, create=True):
                worker.start()
                try:
                    self.assertTrue(blocked.wait(2))
                    write_generated_audio_manifest(
                        manifest, {}, [entry(new_audio, "Ada", "Ada")]
                    )
                    new_result = library.find("game:unknown", line_hash)
                finally:
                    release.set()
                    worker.join(2)

        self.assertFalse(worker.is_alive())
        self.assertEqual(len(old_results), 1)
        self.assertEqual(old_results[0].narrator_fallback_role, "Unknown")
        np.testing.assert_array_equal(old_results[0].samples, [0.0, 0.25, -0.25, 0.0])
        self.assertIsNone(new_result.narrator_fallback_role)
        np.testing.assert_array_equal(new_result.samples, [0.0, 0.5, -0.5, 0.0])

    def test_reload_updates_route_metadata_without_reading_cached_pcm(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            library, _audio = self.create_library(root)
            manifest = root / "generated-audio.json"
            line_hash = text_sha256("Hello.")
            self.assertIsNotNone(library.find("game:1", line_hash))
            entry = json.loads(manifest.read_text(encoding="utf-8"))["entries"][0]
            write_generated_audio_manifest(
                manifest, {}, [{**entry, "provider": "updated-provider"}]
            )

            with patch("vntts.generated_audio.read_regular_bytes") as read_audio:
                updated, state = library.find_with_preflight("game:1", line_hash)

        read_audio.assert_not_called()
        self.assertEqual(state, "generated-audio-entry-ready")
        self.assertEqual(updated.provider, "updated-provider")

    def test_character_defaults_preserve_recordings_and_apply_only_to_live_synthesis(
        self,
    ):
        from vntts.controller import AppController
        from vntts.runtime_config import initialize_voice_router

        settings = AppSettings()
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        voices = VoiceLibrary(Path(directory.name) / "voices")
        voices.select("Narrator", route="voice", source_id="preset:marius")
        voices.select("Ada", route="voice", source_id="preset:anna")
        voices.select("Hotelier", route="narrator")
        tts = Mock()
        tts.has_speaker.return_value = True
        with patch(
            "vntts.runtime_config.find_default_voice_manifest", return_value=None
        ):
            router = initialize_voice_router(tts, settings, voice_library=voices)
            controller = AppController(settings, voice_library=voices)
            controller.voice_router = router
            self.assertFalse(controller.audio_routing.has_manual_voice_override("Ada"))
            self.assertFalse(controller._speaker_requires_voice_decision("Hotelier"))
            router.speak("Ada", "Missing recording.")
            tts.speak.assert_called_with(
                "Missing recording.", speaker="anna", speaker_wav=None
            )
            router.speak("Hotelier", "Narrator fallback.")
            tts.speak.assert_called_with(
                "Narrator fallback.", speaker="marius", speaker_wav=None
            )
            voices.select("Ada", route="voice", source_id="preset:alba")
            self.assertEqual(
                initialize_voice_router(tts, settings, voice_library=voices)
                .registry.resolve("Ada")
                .speaker,
                "alba",
            )

        with TemporaryDirectory() as directory:
            library, _audio = self.create_library(Path(directory))
            for policy, expected in (
                ("live-tts-only", SourceAudioRoute),
                ("prefer-generated", SourceAudioRoute),
            ):
                with self.subTest(policy=policy):
                    live = self.create_live_backend()
                    backend = GeneratedAudioFallbackBackend(
                        live,
                        library,
                        self.create_resolver(
                            source_audio_status="available",
                            source_audio_duration_seconds=1.0,
                            source_audio_authoritative=True,
                        ),
                        audio_source_policy=policy,
                        audio_output=FakeAudioOutput(),
                    )
                    backend.voice_override = (
                        controller.audio_routing.has_manual_voice_override
                    )
                    backend.set_live_mode_active(True)
                    self.assertIsInstance(
                        backend.prepare_route("Ada", "Hello."), expected
                    )
                    live.prepare_playback.assert_not_called()

    def test_prepared_recording_keeps_its_own_model_identity(self):
        from vntts.controller import AppController
        from vntts.settings import AppSettings

        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.create_library(root)
            manifest = root / "generated-audio.json"
            document = json.loads(manifest.read_text())
            document["entries"][0].update(
                provider="moss-tts", model="recorded-model", voice_character="Narrator"
            )
            manifest.write_text(json.dumps(document))
            library = GeneratedAudioLibrary.load_optional(manifest)
            prepared = library.find("game:1", text_sha256("Hello."))
            self.assertEqual(prepared.model, "recorded-model")
            controller = AppController(AppSettings(speech_backend="pocket-tts"))
            label = controller.audio_diagnostics.describe_source(prepared)
            self.assertIn("recorded-model", label)
            self.assertNotIn("pocket-tts", label)
            self.assertIn("source voice: unknown (not recorded)", label)

    def test_recorded_identity_is_bound_to_audio_and_route_without_current_defaults(
        self,
    ):
        from vntts.controller import AppController
        from vntts.settings import AppSettings

        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.create_library(root)
            manifest = root / "generated-audio.json"
            document = json.loads(manifest.read_text())
            entry = document["entries"][0]
            entry.update(
                provider="moss-tts",
                model="recorded-model",
                voice_character="Narrator",
                synthesis_provenance_sha256="a" * 64,
            )
            identity = {
                "schema_version": 1,
                "source_character": "Recorded Ada",
                "speaker": "recorded-ada",
                "reference_sha256s": ["b" * 64],
                "fixture_extension": {"source": "preserved"},
                **{
                    key: entry[key]
                    for key in (
                        "audio_sha256",
                        "synthesis_provenance_sha256",
                        "provider",
                        "model",
                        "voice_character",
                    )
                },
            }
            entry["vntts.recorded_voice"] = identity
            decoded = recorded_voice_identity(entry)
            self.assertEqual(decoded, identity)
            self.assertIsNot(decoded, identity)
            self.assertIsNot(
                decoded["reference_sha256s"], identity["reference_sha256s"]
            )
            manifest.write_text(json.dumps(document))
            prepared = GeneratedAudioLibrary.load_optional(manifest).find(
                "game:1", text_sha256("Hello.")
            )
            controller = AppController(AppSettings())
            label = controller.audio_diagnostics.describe_source(prepared)
            self.assertIn("Recorded Ada", label)
            self.assertIn("recorded-ada", label)
            self.assertNotIn("b" * 12, label)
            self.assertNotIn("alba", label)
            for field in (
                "audio_sha256",
                "synthesis_provenance_sha256",
                "provider",
                "model",
                "voice_character",
            ):
                with self.subTest(field=field):
                    changed = {**entry, field: "c" * 64}
                    self.assertIsNone(recorded_voice_identity(changed))
            for invalid in (
                {"schema_version": True},
                {"source_character": None},
                {"speaker": 17},
                {"reference_sha256s": ["bad"]},
            ):
                with self.subTest(invalid=invalid):
                    entry["vntts.recorded_voice"] = {**identity, **invalid}
                    self.assertIsNone(recorded_voice_identity(entry))

    def create_library(self, root, *, text="Hello."):
        audio = root / "audio" / "line.wav"
        audio.parent.mkdir()
        write_wav(audio, [0.0, 0.25, -0.25, 0.0])
        manifest = root / "generated-audio.json"
        write_generated_audio_manifest(
            manifest,
            {},
            [
                {
                    "line_id": "game:1",
                    "text_sha256": text_sha256(text),
                    "audio": "audio/line.wav",
                    "audio_format": "wav-pcm16-mono",
                    "audio_sha256": sha256_file(audio),
                    "sample_rate": 24_000,
                    "sample_count": 4,
                }
            ],
        )
        return GeneratedAudioLibrary(GeneratedAudioIndex.load(manifest)), audio

    def test_support111_merged_word_and_missing_speaker_use_prepared_speech(self):
        canonical = (
            "But if that's the case, his weapon shouldn't have been stuck "
            "in the ground along your escape route."
        )
        # Reconstructed from both archived chunk fingerprints, before/after restart.
        observed = canonical.replace("But if that's", "butif that’s")
        previous_text = "This part is consistent across every account. Only the small details differ."
        previous = ChapterDialogue(
            "previous", "1", 0, "Elma", previous_text, text_sha256(previous_text)
        )
        with TemporaryDirectory() as directory:
            library, _audio = self.create_library(Path(directory), text=canonical)
            for known_chapter in (False, True):
                with self.subTest(known_chapter=known_chapter):
                    target = self.create_resolver(
                        speaker="Elma", text=canonical
                    ).dialogue[0]
                    matcher = DialogueMatcher((previous, target))
                    if known_chapter:
                        matcher.select_line_id(previous.line_id)
                    live = self.create_live_backend()
                    live.prepare_playback.side_effect = RuntimeError(
                        "Live Pocket must not be used for this prepared line"
                    )
                    backend = GeneratedAudioFallbackBackend(
                        live, library, matcher, audio_output=FakeAudioOutput()
                    )
                    controller = AppController(
                        AppSettings(speaker_announcement_mode="off"),
                        dialogue_matcher=matcher,
                    )
                    controller.speech_backend = backend
                    controller.voice_router = Mock(registry=CharacterVoiceRegistry())
                    controller.prepared_audio = Mock(
                        active=True, snapshot=None, library=None
                    )
                    controller._resolve_voice_label = Mock(return_value="Elma")
                    frame = CapturedDialogFrame(
                        Image.new("RGB", (300, 100)),
                        0,
                        recognized_result=OCRResult(
                            "Narrator", observed, 95, "fixture", 1
                        ),
                    )

                    recognized = controller.recognition.recognize_frame(frame)

                    self.assertIsInstance(recognized, RecognizedDialog)
                    self.assertEqual(recognized.observed_text, observed)
                    self.assertEqual(recognized.character, "Elma")
                    self.assertEqual(recognized.text, canonical)
                    self.assertEqual(recognized.line_id, target.line_id)
                    tracker = IncrementalDialogTracker(complete_dialogue_only=True)
                    chunks = []
                    for _ in range(tracker.stability_frames):
                        chunks.extend(
                            tracker.observe_identified(
                                recognized.character,
                                recognized.text,
                                recognized.line_id,
                                exact=recognized.exact_match,
                            )
                        )
                    self.assertEqual(len(chunks), 1)
                    admitted = controller.navigation.playback.accept_chunk(chunks[0])
                    self.assertIsNotNone(admitted)

                    route = controller.audio_routing.prepare_chunk(admitted)

                    self.assertIsInstance(route, GeneratedAudioRoute)
                    self.assertEqual(route.trace.line_id, target.line_id)
                    self.assertEqual(route.prepared.text_sha256, text_sha256(canonical))
                    live.prepare_playback.assert_not_called()

    def test_returned_samples_cannot_change_cached_pcm(self):
        with TemporaryDirectory() as directory:
            library, _audio = self.create_library(Path(directory))
            line_hash = text_sha256("Hello.")
            first = library.find("game:1", line_hash)
            self.assertIsNotNone(first)
            first.samples[0] = 0.875

            second = library.find("game:1", line_hash)

        self.assertIsNotNone(second)
        self.assertEqual(float(second.samples[0]), 0.0)
        self.assertFalse(np.shares_memory(first.samples, second.samples))

    def test_generated_pcm_is_read_and_decoded_once(self):
        from vntts.generated_audio import _read_pcm16_mono_wav_bytes
        from vntts.path_safety import read_regular_bytes

        with TemporaryDirectory() as directory:
            library, _audio = self.create_library(Path(directory))
            with (
                patch(
                    "vntts.generated_audio.read_regular_bytes", wraps=read_regular_bytes
                ) as read_audio,
                patch(
                    "vntts.generated_audio._read_pcm16_mono_wav_bytes",
                    wraps=_read_pcm16_mono_wav_bytes,
                ) as decode,
            ):
                first = library.find("game:1", text_sha256("Hello."))
                second = library.find("game:1", text_sha256("Hello."))

        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        read_audio.assert_called_once_with(library.index.entries[0].audio)
        decode.assert_called_once()

    def test_loaded_and_reserved_audio_recheck_paths_after_directory_swap(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, audio = self.create_library(root)
            library = GeneratedAudioLibrary.load_optional(source.manifest_path)
            reference = library.reserve("game:1", text_sha256("Hello."))
            moved = root / "moved"
            audio.parent.rename(moved)
            symlink_or_skip(audio.parent, moved, target_is_directory=True)
            self.assertIsNone(reference.load()[0])
            self.assertIsNone(library.find("game:1", text_sha256("Hello.")))

    def test_optional_library_rejects_symlink_escape_from_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_root = root / "manifest"
            manifest_root.mkdir()
            external = root / "outside.wav"
            write_wav(external, [0.0, 0.25, -0.25, 0.0])
            symlink_or_skip(manifest_root / "linked.wav", external)
            manifest = manifest_root / "generated-audio.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema": "vntts.generated-audio",
                        "schema_version": 1,
                        "entry_count": 1,
                        "entries": [
                            {
                                "line_id": "game:1",
                                "text_sha256": text_sha256("Hello."),
                                "audio": "linked.wav",
                                "audio_format": "wav-pcm16-mono",
                                "audio_sha256": sha256_file(external),
                                "sample_rate": 24_000,
                                "sample_count": 4,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            warnings = []

            library = GeneratedAudioLibrary.load_optional(
                manifest, warn=warnings.append
            )

        self.assertIsNone(library)
        self.assertEqual(len(warnings), 1)
        self.assertIn("manifest directory", warnings[0])

    def test_lossless_manifest_exposes_bound_narrator_fallback_role(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "audio" / "line.wav"
            audio.parent.mkdir()
            write_wav(audio, [0.0, 0.25, -0.25, 0.0])
            manifest = root / "generated-audio.json"
            write_generated_audio_manifest(
                manifest,
                {},
                [
                    {
                        "line_id": "game:1",
                        "text_sha256": text_sha256("Hello."),
                        "audio": "audio/line.wav",
                        "audio_format": "wav-pcm16-mono",
                        "audio_sha256": sha256_file(audio),
                        "sample_rate": 24_000,
                        "sample_count": 4,
                        "speaker": "Poacher I",
                        "requested_voice_character": "Poacher I",
                        "voice_character": "Narrator",
                        "synthesis_fallback": {
                            "schema_version": 1,
                            "kind": "missing_voice_to_narrator",
                            "policy": {
                                "schema_version": 1,
                                "mode": "narrator_roles",
                                "roles": ["Poacher I"],
                            },
                            "source_voice_character": "Poacher I",
                            "synthesis_voice_character": "Narrator",
                            "narrator_character": "Centurion",
                        },
                    }
                ],
            )

            library = GeneratedAudioLibrary.load_optional(manifest)
            prepared = library.find("game:1", text_sha256("Hello."))

        self.assertEqual(prepared.narrator_fallback_role, "Poacher I")

    def test_lossless_manifest_maps_unattributed_narrator_to_unknown(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "line.wav"
            write_wav(audio, [0.0, 0.25, -0.25, 0.0])
            manifest = root / "generated-audio.json"
            write_generated_audio_manifest(
                manifest,
                {},
                [
                    {
                        "line_id": "game:unknown",
                        "text_sha256": text_sha256("Who is there?"),
                        "audio": "line.wav",
                        "audio_format": "wav-pcm16-mono",
                        "audio_sha256": sha256_file(audio),
                        "sample_rate": 24_000,
                        "sample_count": 4,
                        "speaker": "???",
                        "requested_voice_character": "Narrator",
                        "voice_character": "Narrator",
                    }
                ],
            )

            library = GeneratedAudioLibrary.load_optional(manifest)
            prepared = library.find("game:unknown", text_sha256("Who is there?"))
            write_generated_audio_manifest(
                manifest,
                {},
                [
                    {
                        "line_id": "game:unknown",
                        "text_sha256": text_sha256("Who is there?"),
                        "audio": "line.wav",
                        "audio_format": "wav-pcm16-mono",
                        "audio_sha256": sha256_file(audio),
                        "sample_rate": 24_000,
                        "sample_count": 4,
                        "speaker": "Ada",
                        "requested_voice_character": "Ada",
                        "voice_character": "Ada",
                    }
                ],
            )
            updated = library.find("game:unknown", text_sha256("Who is there?"))

        self.assertEqual(prepared.narrator_fallback_role, "Unknown")
        self.assertIsNone(updated.narrator_fallback_role)

    def create_resolver(
        self,
        *,
        speaker="Ada",
        text="Hello.",
        source_audio_status="unknown",
        source_audio_id=None,
        source_audio_duration_seconds=None,
        source_audio_completeness="full",
        source_audio_authoritative=False,
    ):
        return DialogueMatcher(
            [
                ChapterDialogue(
                    "game:1",
                    "1",
                    1,
                    speaker,
                    text,
                    text_sha256(text),
                    source_audio_status,
                    source_audio_id,
                    source_audio_duration_seconds,
                    source_audio_completeness,
                    None,
                    source_audio_authoritative,
                )
            ]
        )

    def create_live_backend(self):
        backend = Mock()
        backend.name = "live-test"
        backend.capabilities = SpeechBackendCapabilities(True, False, True)
        backend.prepare.return_value = "live-audio"
        backend.play.return_value = True
        backend.prepare_playback.return_value = PreparedPlayback(
            "live-audio", None, None, "fresh-generation", "live:live-test"
        )
        backend.play_prepared.side_effect = lambda prepared, **_kwargs: (
            outcome_for_prepared(
                prepared,
                PlaybackStatus.COMPLETED,
                0.0,
                first_audio_ms=prepared.first_audio_ms,
            )
        )
        backend.stop.return_value = False
        return backend

    def create_live_fallback_library(
        self,
        root,
        *,
        model="pocket-tts",
        runtime_progress=False,
        text="Hello.",
        spoken_text=None,
    ):
        manifest = root / "generated-audio.json"
        decision = {
            "schema": "vntts.authoring-live-fallback-decision",
            "schema_version": 1,
            "reason": "generated_audio_rejected",
            "provider": "pocket-tts",
            "model": model,
            "generation_profile": "default",
            "queue_id": "queue:1",
            "line_id": "game:1",
            "text_sha256": text_sha256(text),
            "speaker": "Ada",
            "requested_voice_character": "Narrator",
            "previous_result_sha256": "b" * 64,
            "decided_at": "2026-08-18T12:00:00+00:00",
        }
        if spoken_text is not None:
            base_result = {"status": "generated", "review_status": "rejected"}
            base_result_sha256 = canonical_document_sha256(base_result)
            decision["schema_version"] = 6
            decision["previous_result_sha256"] = base_result_sha256
            decision["evidence"] = {
                "schema": "vntts.authoring-audio-event-projection-live-fallback-evidence",
                "schema_version": 1,
                "batch_id": "a" * 64,
                "base_workspace_id": "workspace:1",
                "base_workspace_sha256": "b" * 64,
                "base_state_sha256": "c" * 64,
                "queue_sha256": "d" * 64,
                "queue_id": "queue:1",
                "base_result_sha256": base_result_sha256,
                "base_result": base_result,
                "plan_sha256": "e" * 64,
                "spoken_text": spoken_text,
                "spoken_text_sha256": hashlib.sha256(
                    spoken_text.encode("utf-8")
                ).hexdigest(),
                "source_character": "Ada",
                "synthesis_character": "Narrator",
            }
        decision["decision_sha256"] = canonical_document_sha256(decision)
        write_generated_audio_manifest(
            manifest,
            {
                **({"vntts.runtime.progress": True} if runtime_progress else {}),
                "vntts.authoring.live_fallback": {
                    "schema_version": 1,
                    "mode": "explicit",
                    "entries": [decision],
                },
            },
            [],
        )
        return GeneratedAudioLibrary.load_optional(manifest)

    def test_runtime_progress_uses_terminal_live_fallback_instead_of_waiting(self):
        with TemporaryDirectory() as directory:
            library = self.create_live_fallback_library(
                Path(directory), runtime_progress=True
            )
            live = self.create_live_backend()
            live.name = "pocket-tts"
            live.model_identity = None
            live.model_name = "pocket-tts"
            live.generation_profile = "default"
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                self.create_resolver(),
                audio_output=FakeAudioOutput(),
            )

            route = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(route, LiveFallbackRoute)

    def test_pending_runtime_progress_uses_published_terminal_live_fallback(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "generated-audio.json"
            write_generated_audio_manifest(
                manifest, {"vntts.runtime.progress": True}, []
            )
            library = GeneratedAudioLibrary.load_optional(manifest)
            live = self.create_live_backend()
            live.name = "pocket-tts"
            live.model_identity = None
            live.model_name = "pocket-tts"
            live.generation_profile = "default"
            resolver = self.create_resolver()
            backend = GeneratedAudioFallbackBackend(
                live, library, resolver, audio_output=FakeAudioOutput()
            )
            route = backend.prepare_route("Ada", "Hello.")
            self.assertIsInstance(route, PendingGeneratedAudioRoute)
            self.create_live_fallback_library(root, runtime_progress=True)
            backend.voice_override = Mock(return_value=True)
            dispatch = Mock(return_value=True)
            with patch.object(
                resolver,
                "line_for_id",
                side_effect=AssertionError("Pending route must not resolve again"),
            ):
                outcome = backend.play_route(
                    route,
                    playback_guard=lambda: True,
                    on_playback_dispatch=dispatch,
                )

        self.assertTrue(outcome.successful)
        self.assertEqual(outcome.audio_source, "live-fallback")
        dispatch.assert_called_once_with(ANY)
        self.assertIsInstance(dispatch.call_args.args[0], LiveFallbackRoute)
        backend.voice_override.assert_not_called()
        live.prepare_playback.assert_called_once_with("Narrator", "Hello.")

    def publish_omission(self, manifest, *, line_id="game:1", text="Hello."):
        decision = {
            "schema": "vntts.authoring-audio-event-omission",
            "schema_version": 1,
            "reason": "no_validated_source_or_supported_generator",
            "queue_id": "audio-event",
            "line_id": line_id,
            "text_sha256": text_sha256(text),
            "speaker": "Ada",
            "plan_sha256": "1" * 64,
            "spoken_text_sha256": text_sha256(text),
            "decided_at": "2026-01-01T00:00:00Z",
            "authority": {
                "batch_id": "2" * 64,
                "base_workspace_id": "base",
                "base_workspace_sha256": "3" * 64,
                "base_state_sha256": "4" * 64,
                "queue_sha256": "5" * 64,
            },
        }
        decision["decision_sha256"] = canonical_document_sha256(decision)
        write_generated_audio_manifest(
            manifest,
            {
                "vntts.runtime.progress": True,
                "vntts.authoring.audio_event_omission": {
                    "schema_version": 1,
                    "mode": "explicit",
                    "entries": [decision],
                },
            },
            [],
        )

    def test_pending_runtime_progress_accepts_omission_published_during_wait(self):
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "generated-audio.json"
            write_generated_audio_manifest(
                manifest, {"vntts.runtime.progress": True}, []
            )
            live = self.create_live_backend()
            output = FakeAudioOutput()
            backend = GeneratedAudioFallbackBackend(
                live,
                GeneratedAudioLibrary.load_optional(manifest),
                self.create_resolver(),
                audio_output=output,
            )
            pending = backend.prepare_route("Ada", "Hello.")
            self.assertIsInstance(pending, PendingGeneratedAudioRoute)
            self.assertIsNone(backend.resolved_pending_route(pending))

            def publish(_timeout):
                self.publish_omission(manifest)
                return False

            with patch.object(
                backend.playback_owner.progress_wait_stop, "wait", side_effect=publish
            ) as wait:
                outcome = backend.play_route(pending, playback_guard=lambda: True)

            self.assertIsInstance(
                backend.resolved_pending_route(pending), AudioEventOmissionRoute
            )
        self.assertTrue(outcome.successful)
        self.assertEqual(outcome.audio_source, "audio-event-omission")
        wait.assert_called_once()
        live.prepare_playback.assert_not_called()
        live.play_prepared.assert_not_called()
        self.assertEqual(output.plays, [])

    def test_pending_runtime_progress_rejects_omission_for_other_identity(self):
        for identity in ({"line_id": "other"}, {"text": "Changed."}):
            with self.subTest(identity=identity), TemporaryDirectory() as directory:
                manifest = Path(directory) / "generated-audio.json"
                write_generated_audio_manifest(
                    manifest, {"vntts.runtime.progress": True}, []
                )
                backend = GeneratedAudioFallbackBackend(
                    self.create_live_backend(),
                    GeneratedAudioLibrary.load_optional(manifest),
                    self.create_resolver(),
                    audio_output=FakeAudioOutput(),
                )
                pending = backend.prepare_route("Ada", "Hello.")
                self.publish_omission(manifest, **identity)
                self.assertIsNone(backend.resolved_pending_route(pending))

    def test_pending_omission_rechecks_guard_after_publication(self):
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "generated-audio.json"
            write_generated_audio_manifest(
                manifest, {"vntts.runtime.progress": True}, []
            )
            backend = GeneratedAudioFallbackBackend(
                self.create_live_backend(),
                GeneratedAudioLibrary.load_optional(manifest),
                self.create_resolver(),
                audio_output=FakeAudioOutput(),
            )
            pending = backend.prepare_route("Ada", "Hello.")
            self.publish_omission(manifest)
            guard = Mock(side_effect=(True, False))

            outcome = backend.play_route(pending, playback_guard=guard)

        self.assertEqual(outcome.status, PlaybackStatus.INTERRUPTED)

    def test_stop_during_omission_notification_interrupts_only_the_pending_line(self):
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "generated-audio.json"
            write_generated_audio_manifest(
                manifest, {"vntts.runtime.progress": True}, []
            )
            backend = GeneratedAudioFallbackBackend(
                self.create_live_backend(),
                GeneratedAudioLibrary.load_optional(manifest),
                self.create_resolver(),
                audio_output=FakeAudioOutput(),
            )
            pending = backend.prepare_route("Ada", "Hello.")
            self.assertIsInstance(pending, PendingGeneratedAudioRoute)
            self.publish_omission(manifest)
            notifications = []

            def stop_when_ready(message):
                notifications.append(message)
                if len(notifications) == 2:
                    self.assertTrue(backend.stop())

            backend.progress_wait_status = stop_when_ready
            stopped = backend.play_route(pending, playback_guard=lambda: True)
            self.assertEqual(stopped.status, PlaybackStatus.INTERRUPTED)
            self.assertFalse(backend.playback_owner.playback_active)
            retry = backend.play_route(pending, playback_guard=lambda: True)
            self.assertEqual(retry.status, PlaybackStatus.COMPLETED)
            self.assertEqual(retry.audio_source, "audio-event-omission")

    def test_ready_pending_route_waits_for_resume_or_cancellation(self):
        from vntts.audio.control import PlaybackPause, playback_pause_context

        for action in ("resume", "stop", "scene-change"):
            with self.subTest(action=action), TemporaryDirectory() as directory:
                manifest = Path(directory) / "generated-audio.json"
                write_generated_audio_manifest(
                    manifest, {"vntts.runtime.progress": True}, []
                )
                backend = GeneratedAudioFallbackBackend(
                    self.create_live_backend(),
                    GeneratedAudioLibrary.load_optional(manifest),
                    self.create_resolver(),
                    audio_output=FakeAudioOutput(),
                )
                pending = backend.prepare_route("Ada", "Hello.")
                self.publish_omission(manifest)
                pause = PlaybackPause()
                pause.set_paused(True)
                current = [True]

                def waiting(_seconds):
                    resolve.assert_not_called()
                    if action == "resume":
                        pause.set_paused(False)
                    elif action == "stop":
                        backend.stop()
                    else:
                        current[0] = False
                    return action == "stop"

                token = playback_pause_context.set(pause)
                try:
                    with (
                        patch.object(
                            backend,
                            "resolved_pending_route",
                            wraps=backend.resolved_pending_route,
                        ) as resolve,
                        patch.object(
                            backend.playback_owner.progress_wait_stop,
                            "wait",
                            side_effect=waiting,
                        ),
                    ):
                        outcome = backend.play_route(
                            pending, playback_guard=lambda: current[0]
                        )
                        self.assertEqual(resolve.call_count, int(action == "resume"))
                finally:
                    playback_pause_context.reset(token)
                self.assertEqual(
                    outcome.status,
                    PlaybackStatus.COMPLETED
                    if action == "resume"
                    else PlaybackStatus.INTERRUPTED,
                )

    def test_pending_fallback_backend_mismatch_uses_frozen_live_voice(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "generated-audio.json"
            write_generated_audio_manifest(
                manifest, {"vntts.runtime.progress": True}, []
            )
            library = GeneratedAudioLibrary.load_optional(manifest)
            live = self.create_live_backend()
            live.name = "pocket-tts"
            live.model_identity = None
            live.model_name = "pocket-tts"
            live.generation_profile = "default"
            resolver = self.create_resolver()
            backend = GeneratedAudioFallbackBackend(
                live, library, resolver, audio_output=FakeAudioOutput()
            )
            pending = backend.prepare_route("Ada", "Hello.")
            self.assertIsInstance(pending, PendingGeneratedAudioRoute)
            self.create_live_fallback_library(root, runtime_progress=True)
            live.model_name = "different-model"
            backend.voice_override = Mock(return_value=True)

            with patch.object(
                resolver,
                "line_for_id",
                side_effect=AssertionError("Pending route must not resolve again"),
            ):
                resolved = backend.resolved_pending_route(pending)
                outcome = backend.play_route(resolved)

        self.assertIsInstance(resolved, LiveTTSRoute)
        self.assertTrue(outcome.successful)
        self.assertIn("live-fallback-backend-mismatch", resolved.trace.fallback_reason)
        backend.voice_override.assert_not_called()
        live.prepare_playback.assert_called_once_with("Ada", "Hello.")

    def test_pending_partial_source_cue_keeps_the_remaining_generated_lead(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "generated-audio.json"
            write_generated_audio_manifest(
                manifest, {"vntts.runtime.progress": True}, []
            )
            clock = Mock(return_value=10.0)
            library = GeneratedAudioLibrary.load_optional(manifest)
            backend = GeneratedAudioFallbackBackend(
                self.create_live_backend(),
                library,
                self.create_resolver(
                    source_audio_status="available",
                    source_audio_duration_seconds=1.25,
                    source_audio_completeness="partial",
                    source_audio_authoritative=True,
                ),
                audio_source_policy="prefer-generated",
                audio_output=FakeAudioOutput(),
                clock=clock,
            )
            pending = backend.prepare_route("Ada", "Hello.", first_observed_at=9.5)
            self.assertIsInstance(pending, PendingGeneratedAudioRoute)
            self.assertAlmostEqual(pending.source_audio_lead_deadline, 11.1)
            clock.return_value = 10.25
            self.create_library(root)

            resolved = backend.resolved_pending_route(pending)
            clock.return_value = 10.75
            with patch.object(
                backend.playback_owner.source_audio_completion_stop,
                "wait",
                return_value=True,
            ) as wait:
                outcome = backend.play_route(resolved)

        self.assertIsInstance(resolved, GeneratedAudioRoute)
        self.assertAlmostEqual(resolved.source_audio_lead_seconds, 0.85)
        self.assertAlmostEqual(resolved.source_audio_lead_deadline, 11.1)
        self.assertIs(outcome.status, PlaybackStatus.INTERRUPTED)
        self.assertAlmostEqual(wait.call_args.args[0], 0.35)

    def test_pending_partial_source_cue_expired_before_fallback_does_not_wait_again(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "generated-audio.json"
            write_generated_audio_manifest(
                manifest, {"vntts.runtime.progress": True}, []
            )
            clock = Mock(return_value=10.0)
            library = GeneratedAudioLibrary.load_optional(manifest)
            live = self.create_live_backend()
            live.name = "pocket-tts"
            live.model_identity = None
            live.model_name = "pocket-tts"
            live.generation_profile = "default"
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                self.create_resolver(
                    source_audio_status="available",
                    source_audio_duration_seconds=1.25,
                    source_audio_completeness="partial",
                    source_audio_authoritative=True,
                ),
                audio_source_policy="prefer-generated",
                audio_output=FakeAudioOutput(),
                clock=clock,
            )
            pending = backend.prepare_route("Ada", "Hello.")
            self.assertIsInstance(pending, PendingGeneratedAudioRoute)
            clock.return_value = 12.0
            self.create_live_fallback_library(root, runtime_progress=True)

            resolved = backend.resolved_pending_route(pending)
            with patch.object(
                backend.playback_owner.source_audio_completion_stop,
                "wait",
            ) as wait:
                outcome = backend.play_route(resolved)

        self.assertIsInstance(resolved, LiveFallbackRoute)
        self.assertEqual(resolved.source_audio_lead_seconds, 0.0)
        self.assertTrue(outcome.successful)
        wait.assert_not_called()
        live.play_prepared.assert_called_once()

    def test_explicit_live_fallback_uses_bound_backend_or_selected_live_engine(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            library = self.create_live_fallback_library(root)
            live = self.create_live_backend()
            live.name = "pocket-tts"
            live.model_identity = None
            live.model_name = "pocket-tts"
            live.generation_profile = "default"
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                self.create_resolver(),
                audio_output=FakeAudioOutput(),
            )

            route = backend.prepare_route("Ada", "Hello.")
            outcome = backend.play_route(route)
            live.model_name = "different-model"
            other_model_route = backend.prepare_route("Ada", "Hello.")
            live.name = "moss-tts"
            other_engine_route = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(route, LiveFallbackRoute)
        self.assertEqual(route.decision.reason, "generated_audio_rejected")
        self.assertEqual(route.trace.effective_source, "live-fallback")
        self.assertEqual(
            route.trace.artifact_preflight_state, "live-fallback-authorized"
        )
        self.assertTrue(outcome.successful)
        self.assertEqual(outcome.audio_source, "live-fallback")
        self.assertIsInstance(other_model_route, LiveTTSRoute)
        self.assertIsInstance(other_engine_route, LiveTTSRoute)
        self.assertIn(
            "live-fallback-backend-mismatch", other_engine_route.trace.fallback_reason
        )
        live.prepare_playback.assert_called_with("Ada", "Hello.")

    def test_audio_event_projection_fallback_keeps_spoken_text_on_moss(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            text = "No! *gasp*"
            spoken_text = "No!"
            live = self.create_live_backend()
            live.name = "moss-tts"
            library = self.create_live_fallback_library(
                root, text=text, spoken_text=spoken_text
            )
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                self.create_resolver(text=text),
                audio_output=FakeAudioOutput(),
            )

            route = backend.prepare_route("Ada", text)

        self.assertIsInstance(route, LiveFallbackRoute)
        self.assertEqual(route.decision.requested_voice_character, "Narrator")
        live.prepare_playback.assert_called_once_with("Narrator", spoken_text)

    def test_malformed_live_fallback_disables_optional_generated_library(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "generated-audio.json"
            write_generated_audio_manifest(
                manifest,
                {
                    "vntts.authoring.live_fallback": {
                        "schema_version": 1,
                        "mode": "implicit",
                        "entries": [],
                    }
                },
                [],
            )
            warnings = []
            library = GeneratedAudioLibrary.load_optional(
                manifest, warn=warnings.append
            )

        self.assertIsNone(library)
        self.assertEqual(len(warnings), 1)
        self.assertIn("live fallback ledger is malformed", warnings[0])

    def test_runtime_metadata_rejects_non_integer_schema_versions(self):
        for loader, key in (
            (_live_fallback_index, "vntts.authoring.live_fallback"),
            (_audio_event_omission_index, "vntts.authoring.audio_event_omission"),
        ):
            for version in (True, 1.0):
                with self.subTest(key=key, version=version):
                    with self.assertRaisesRegex(ValueError, "ledger is malformed"):
                        loader(
                            {
                                key: {
                                    "schema_version": version,
                                    "mode": "explicit",
                                    "entries": [],
                                }
                            }
                        )

        with TemporaryDirectory() as directory:
            library = self.create_live_fallback_library(Path(directory))
            ledger = deepcopy(library.index.metadata["vntts.authoring.live_fallback"])
            for version in (True, 1.0):
                with self.subTest(entry_version=version):
                    entry = ledger["entries"][0]
                    entry["schema_version"] = version
                    entry["decision_sha256"] = canonical_document_sha256(
                        {
                            key: value
                            for key, value in entry.items()
                            if key != "decision_sha256"
                        }
                    )
                    with self.assertRaisesRegex(ValueError, "schema is unsupported"):
                        _live_fallback_index({"vntts.authoring.live_fallback": ledger})

    def test_narrator_provenance_rejects_non_integer_schema_versions(self):
        document = {
            "speaker": "Ada",
            "requested_voice_character": "Ada",
            "voice_character": "Narrator",
            "synthesis_fallback": {
                "schema_version": 1,
                "kind": "missing_voice_to_narrator",
                "policy": {
                    "schema_version": 1,
                    "mode": "narrator_roles",
                    "roles": ["Ada"],
                },
                "source_voice_character": "Ada",
                "synthesis_voice_character": "Narrator",
                "narrator_character": "Centurion",
            },
        }
        self.assertEqual(
            _narrator_fallback_role(SimpleNamespace(document=document)), "Ada"
        )
        for field in ("fallback", "policy"):
            for version in (True, 1.0):
                with self.subTest(field=field, version=version):
                    forged = deepcopy(document)
                    fallback = forged["synthesis_fallback"]
                    target = fallback if field == "fallback" else fallback["policy"]
                    target["schema_version"] = version
                    with self.assertRaisesRegex(
                        GeneratedAudioManifestError,
                        "Narrator fallback provenance is inconsistent",
                    ):
                        _narrator_fallback_role(SimpleNamespace(document=forged))

    def test_exact_line_uses_verified_generated_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            library, _audio = self.create_library(root)
            live = self.create_live_backend()
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                self.create_resolver(),
                audio_output=FakeAudioOutput(),
            )

            route = backend.prepare_route("ADA", "Hello.")

        self.assertIsInstance(route, GeneratedAudioRoute)
        self.assertEqual(route.prepared.line_id, "game:1")
        live.prepare_playback.assert_not_called()
        self.assertEqual(route.synthesis_ms, 0.0)
        self.assertEqual(route.trace.effective_source, "generated")
        self.assertEqual(route.trace.match_result, "exact")
        self.assertEqual(route.trace.line_id, "game:1")
        self.assertEqual(
            route.trace.artifact_preflight_state,
            "generated-audio-entry-ready",
        )

    def test_verified_generation_resolves_live_voice_preflight(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            library, _audio = self.create_library(root)
            resolver = self.create_resolver()
            backend = GeneratedAudioFallbackBackend(
                self.create_live_backend(),
                library,
                resolver,
                audio_output=FakeAudioOutput(),
            )

            resolved = backend.has_resolved_route_in_live_mode("Ada", "Hello.")

        self.assertTrue(resolved)
        self.assertIsNone(resolver.current_match)

    def test_explicit_live_fallback_resolves_live_voice_preflight(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            library = self.create_live_fallback_library(root)
            live = self.create_live_backend()
            live.name = "pocket-tts"
            live.model_identity = None
            live.model_name = "pocket-tts"
            live.generation_profile = "default"
            resolver = self.create_resolver()
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                resolver,
                audio_output=FakeAudioOutput(),
            )

            resolved = backend.has_resolved_route_in_live_mode("Ada", "Hello.")

        self.assertTrue(resolved)
        self.assertIsNone(resolver.current_match)

    def test_early_generated_reservation_never_bypasses_original_audio_or_override(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            library, _audio = self.create_library(root)
            source_resolver = self.create_resolver(
                source_audio_status="available",
                source_audio_duration_seconds=1.0,
                source_audio_authoritative=True,
            )
            source_backend = GeneratedAudioFallbackBackend(
                self.create_live_backend(),
                library,
                source_resolver,
                audio_source_policy="prefer-generated",
                audio_output=FakeAudioOutput(),
            )
            overridden_backend = GeneratedAudioFallbackBackend(
                self.create_live_backend(),
                library,
                self.create_resolver(),
                audio_source_policy="prefer-generated",
                audio_output=FakeAudioOutput(),
            )
            overridden_backend.voice_override = lambda _speaker: True

            self.assertFalse(
                source_backend.reserve_generated_line_for_early_playback(
                    source_resolver.dialogue[0]
                )
            )
            self.assertFalse(
                overridden_backend.reserve_generated_line_for_early_playback(
                    overridden_backend.line_resolver.dialogue[0]
                )
            )

    def test_early_generated_reservation_accepts_exact_generated_route(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            library, _audio = self.create_library(root)
            resolver = self.create_resolver(source_audio_status="absent")
            backend = GeneratedAudioFallbackBackend(
                self.create_live_backend(),
                library,
                resolver,
                audio_source_policy="prefer-generated",
                audio_output=FakeAudioOutput(),
            )

            self.assertTrue(
                backend.reserve_generated_line_for_early_playback(resolver.dialogue[0])
            )

    def test_partial_source_cue_can_reserve_generated_prefix(self):
        with TemporaryDirectory() as directory:
            library, _audio = self.create_library(Path(directory))
            resolver = self.create_resolver(
                source_audio_status="available",
                source_audio_duration_seconds=1.25,
                source_audio_completeness="partial",
                source_audio_authoritative=True,
            )
            backend = GeneratedAudioFallbackBackend(
                self.create_live_backend(),
                library,
                resolver,
                audio_source_policy="prefer-generated",
                audio_output=FakeAudioOutput(),
            )
            backend.set_live_mode_active(True)

            self.assertTrue(
                backend.reserve_generated_line_for_early_playback(resolver.dialogue[0])
            )
            route = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(route, GeneratedAudioRoute)
        self.assertEqual(route.source_audio_lead_seconds, 1.6)

    def test_source_audio_preflight_resolves_story_line_once(self):
        resolver = self.create_resolver(
            source_audio_status="available",
            source_audio_duration_seconds=1.0,
            source_audio_authoritative=True,
        )
        resolver.resolve_exact_with_result = Mock(
            wraps=resolver.resolve_exact_with_result
        )
        backend = GeneratedAudioFallbackBackend(
            self.create_live_backend(),
            None,
            resolver,
            audio_source_policy="prefer-generated",
            audio_output=FakeAudioOutput(),
        )

        self.assertTrue(backend.has_resolved_route_in_live_mode("Ada", "Hello."))
        resolver.resolve_exact_with_result.assert_called_once_with(
            "Ada", "Hello.", update_context=False
        )
        self.assertIsNone(resolver.current_match)

    def test_early_prefix_requires_verified_audio_and_carries_reserved_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            library, audio = self.create_library(root)
            resolver = self.create_resolver()
            live = self.create_live_backend()
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                resolver,
                audio_output=FakeAudioOutput(),
            )

            self.assertTrue(
                backend.reserve_generated_line_for_early_playback(resolver.dialogue[0])
            )
            audio.unlink()
            route = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(route, GeneratedAudioRoute)
        self.assertEqual(
            route.trace.artifact_preflight_state, "generated-audio-entry-reserved"
        )
        live.prepare_playback.assert_not_called()

        with TemporaryDirectory() as directory:
            root = Path(directory)
            library, audio = self.create_library(root)
            resolver = self.create_resolver()
            backend = GeneratedAudioFallbackBackend(
                self.create_live_backend(),
                library,
                resolver,
                audio_output=FakeAudioOutput(),
            )
            audio.unlink()

            self.assertFalse(
                backend.reserve_generated_line_for_early_playback(resolver.dialogue[0])
            )

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX FIFO admission")
    def test_special_generated_wav_is_missing_before_decode(self):
        native_open, native_path_open = os.open, Path.open
        for swap in (False, True):
            with self.subTest(swap=swap), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                library, audio = self.create_library(root)
                line_hash = text_sha256("Hello.")
                original = audio.read_bytes()
                fifo = root / "replacement"
                os.mkfifo(fifo)
                if not swap:
                    fifo.replace(audio)
                descriptors = []

                def admit(path, flags):
                    self.assertEqual(Path(path), audio)
                    self.assertTrue(
                        flags & os.O_NONBLOCK, "preflight must not wait for a writer"
                    )
                    if swap:
                        fifo.replace(audio)
                    descriptor = native_open(path, flags)
                    descriptors.append(descriptor)
                    return descriptor

                def reject_blocking_path_open(path, *args, **kwargs):
                    if path == audio:
                        self.fail("generated WAV must not use blocking Path.open")
                    return native_path_open(path, *args, **kwargs)

                with (
                    patch("vntts.path_safety.os.open", side_effect=admit),
                    patch.object(Path, "open", reject_blocking_path_open),
                    patch("vntts.generated_audio._read_pcm16_mono_wav_bytes") as decode,
                ):
                    prepared, state = library.find_with_preflight("game:1", line_hash)
                    self.assertIsNone(prepared)
                    self.assertEqual(state, "generated-audio-entry-missing")
                    decode.assert_not_called()
                self.assertEqual(len(descriptors), 1)
                with self.assertRaises(OSError):
                    os.fstat(descriptors[0])
                audio.unlink()
                audio.write_bytes(original)
                self.assertIsNotNone(library.find("game:1", line_hash))

    def test_game_audio_fallback_reason_is_kept_with_generated_route(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            library, _audio = self.create_library(root)
            backend = GeneratedAudioFallbackBackend(
                self.create_live_backend(),
                library,
                self.create_resolver(source_audio_status="missing"),
                audio_source_policy="prefer-generated",
                audio_output=FakeAudioOutput(),
            )
            backend.set_live_mode_active(True)

            route = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(route, GeneratedAudioRoute)
        self.assertEqual(route.trace.effective_source, "generated")
        self.assertEqual(
            route.trace.fallback_reason,
            "source-audio-missing",
        )
        self.assertEqual(route.trace.match_result, "exact")

    def test_normalized_exact_remains_eligible_and_ambiguous_match_uses_live(self):
        with TemporaryDirectory() as directory:
            library, _audio = self.create_library(Path(directory))
            dialogue = self.create_resolver().dialogue[0]
            resolver = Mock()
            resolver.resolve_exact_with_result.side_effect = (
                (dialogue, "normalized-exact"),
                (None, "ambiguous"),
            )
            live = self.create_live_backend()
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                resolver,
                audio_output=FakeAudioOutput(),
            )

            normalized = backend.prepare_route("Ada", "Hello.")
            ambiguous = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(normalized, GeneratedAudioRoute)
        self.assertEqual(normalized.trace.match_result, "normalized-exact")
        self.assertIsInstance(ambiguous, LiveTTSRoute)
        self.assertEqual(ambiguous.trace.match_result, "ambiguous")

    def test_text_mismatch_and_non_default_speed_fall_back_to_live_tts(self):
        with TemporaryDirectory() as directory:
            library, _audio = self.create_library(Path(directory))
            live = self.create_live_backend()
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                self.create_resolver(),
                speed=1.1,
                audio_output=FakeAudioOutput(),
            )

            first = backend.prepare_route("Ada", "Hello.")
            backend.set_speed(1.0, delegate=False)
            changed = backend.prepare_route("Ada", "Changed.")

        self.assertIsInstance(first, LiveTTSRoute)
        self.assertIsInstance(changed, LiveTTSRoute)
        self.assertEqual(first.prepared.payload, "live-audio")
        self.assertEqual(changed.prepared.payload, "live-audio")
        self.assertEqual(live.prepare_playback.call_count, 2)

    def test_manual_voice_override_skips_matching_generated_audio(self):
        with TemporaryDirectory() as directory:
            library, _audio = self.create_library(Path(directory))
            live = self.create_live_backend()
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                self.create_resolver(),
                audio_output=FakeAudioOutput(),
            )
            backend.voice_override = lambda character: character == "Ada"

            route = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(route, LiveTTSRoute)
        self.assertEqual(route.prepared.payload, "live-audio")
        live.prepare_playback.assert_called_once_with("Ada", "Hello.")
        self.assertEqual(
            route.trace.fallback_reason,
            "manual-voice-override",
        )
        self.assertEqual(route.trace.match_result, "skipped")

    def test_available_game_audio_bypasses_generated_and_live_tts(self):
        with TemporaryDirectory() as directory:
            library, _audio = self.create_library(Path(directory))
            live = self.create_live_backend()
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                self.create_resolver(
                    source_audio_status="available",
                    source_audio_id="voice-7",
                    source_audio_duration_seconds=1.0,
                    source_audio_authoritative=True,
                ),
                audio_source_policy="prefer-generated",
                audio_output=FakeAudioOutput(),
            )
            backend.set_live_mode_active(True)

            route = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(route, SourceAudioRoute)
        self.assertEqual(route.prepared.source_audio_id, "voice-7")
        self.assertEqual(route.prepared.completion_seconds, 1.35)
        self.assertEqual(route.trace.effective_source, "game")
        live.prepare_playback.assert_not_called()

    def test_full_original_live_route_keeps_timing_and_stop_guard_for_each_policy(self):
        for policy in ("prefer-generated", "live-tts-only"):
            with self.subTest(policy=policy):
                live = self.create_live_backend()
                backend = GeneratedAudioFallbackBackend(
                    live,
                    None,
                    self.create_resolver(
                        source_audio_status="available",
                        source_audio_duration_seconds=1.0,
                        source_audio_authoritative=True,
                    ),
                    audio_source_policy=policy,
                    audio_output=FakeAudioOutput(),
                )
                self.assertTrue(backend.will_use_source_audio("Ada", "Hello."))
                self.assertTrue(
                    backend.has_resolved_route_in_live_mode("Ada", "Hello.")
                )
                backend.set_live_mode_active(True)
                route = backend.prepare_route("Ada", "Hello.")
                self.assertIsInstance(route, SourceAudioRoute)
                self.assertEqual(route.prepared.completion_seconds, 1.35)
                with patch.object(
                    backend.playback_owner.source_audio_completion_stop, "wait"
                ) as wait:
                    outcome = backend.play_route(route, playback_guard=lambda: False)
                self.assertEqual(outcome.status, PlaybackStatus.INTERRUPTED)
                wait.assert_not_called()
                live.prepare_playback.assert_not_called()
                live.play_prepared.assert_not_called()

    def test_full_original_one_time_reading_does_not_duplicate_game_audio(self):
        with TemporaryDirectory() as directory:
            library, _audio = self.create_library(Path(directory))
            live = self.create_live_backend()
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                self.create_resolver(
                    source_audio_status="available",
                    source_audio_duration_seconds=1.0,
                    source_audio_authoritative=True,
                ),
                audio_source_policy="prefer-generated",
                audio_output=FakeAudioOutput(),
            )

            route = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(route, SourceAudioRoute)
        live.prepare_playback.assert_not_called()

    def test_original_suppression_precedes_overrides_and_reserved_audio_in_all_modes(
        self,
    ):
        for policy in ("prefer-generated", "live-tts-only"):
            for live_mode in (False, True):
                for admission_id in ("game:1", None):
                    with (
                        self.subTest(
                            policy=policy,
                            live_mode=live_mode,
                            admission_id=admission_id,
                        ),
                        TemporaryDirectory() as directory,
                    ):
                        library, _audio = self.create_library(Path(directory))
                        live = self.create_live_backend()
                        backend = GeneratedAudioFallbackBackend(
                            live,
                            library,
                            self.create_resolver(
                                source_audio_status="available",
                                source_audio_duration_seconds=1.0,
                                source_audio_authoritative=True,
                            ),
                            audio_source_policy=policy,
                            audio_output=FakeAudioOutput(),
                        )
                        backend.set_live_mode_active(live_mode)
                        backend.voice_override = lambda _character: True
                        reserved = Mock(spec=GeneratedAudioReference)
                        route = backend.prepare_route(
                            "Ada",
                            "Hello.",
                            line_id=admission_id,
                            resolve_unidentified=False,
                            prepared_audio=reserved,
                        )

                        self.assertIsInstance(route, SourceAudioRoute)
                        self.assertFalse(
                            backend.needs_live_voice_for_observation("Ada", "Hello.")
                        )
                        self.assertTrue(backend.will_use_source_audio("Ada", "Hello."))
                        live.prepare_playback.assert_not_called()
                        live.play_prepared.assert_not_called()
                        reserved.load.assert_not_called()

    def test_unknown_label_preserves_available_game_audio_before_narrator(self):
        live = self.create_live_backend()
        backend = GeneratedAudioFallbackBackend(
            live,
            None,
            self.create_resolver(
                speaker="???",
                source_audio_status="available",
                source_audio_id="voice-unknown",
                source_audio_duration_seconds=1.0,
                source_audio_authoritative=True,
            ),
            audio_source_policy="prefer-generated",
            audio_output=FakeAudioOutput(),
        )
        backend.set_live_mode_active(True)

        route = backend.prepare_route("???", "Hello.")

        self.assertIsInstance(route, SourceAudioRoute)
        self.assertEqual(route.prepared.source_audio_id, "voice-unknown")
        live.prepare_playback.assert_not_called()

    def test_unknown_label_uses_narrator_only_for_live_tts(self):
        live = self.create_live_backend()
        backend = GeneratedAudioFallbackBackend(
            live,
            None,
            self.create_resolver(speaker="???"),
            audio_source_policy="live-tts-only",
            audio_output=FakeAudioOutput(),
        )

        route = backend.prepare_route("???", "Hello.")

        self.assertIsInstance(route, LiveTTSRoute)
        live.prepare_playback.assert_called_once_with("Narrator", "Hello.")

    def test_live_only_ignores_preparation_inventory_for_unvoiced_lines(self):
        live = self.create_live_backend()
        library = Mock()
        library.runtime_progress = True
        backend = GeneratedAudioFallbackBackend(
            live,
            library,
            self.create_resolver(),
            audio_source_policy="live-tts-only",
            audio_output=FakeAudioOutput(),
        )

        route = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(route, LiveTTSRoute)
        self.assertFalse(backend.has_resolved_route_in_live_mode("Ada", "Hello."))
        self.assertTrue(backend.needs_live_voice_for_observation("Ada", "Hello."))
        self.assertEqual(library.mock_calls, [])
        live.prepare_playback.assert_called_once_with("Ada", "Hello.")

    def test_exact_original_without_ocr_speaker_or_stable_identity_never_generates(
        self,
    ):
        original = self.create_resolver(
            source_audio_status="available",
            source_audio_duration_seconds=1.0,
            source_audio_authoritative=True,
        ).dialogue[0]
        for speaker in ("", "???", "Narrator", "Ada"):
            for identity in (True, False):
                with self.subTest(speaker=speaker, identity=identity):
                    line = (
                        original
                        if identity
                        else replace(original, line_id=None, text_sha256=None)
                    )
                    live = self.create_live_backend()
                    backend = GeneratedAudioFallbackBackend(
                        live,
                        None,
                        DialogueMatcher([line]),
                        audio_source_policy="live-tts-only",
                        audio_output=FakeAudioOutput(),
                    )
                    self.assertTrue(backend.will_use_source_audio(speaker, "Hello."))
                    self.assertFalse(
                        backend.needs_live_voice_for_observation(speaker, "Hello.")
                    )
                    route = backend.prepare_route(speaker, "Hello.")
                    self.assertIsInstance(route, SourceAudioRoute)
                    if line.line_id is not None:
                        indexed_route = backend.prepare_route(
                            speaker, "Hello.", line_id=line.line_id
                        )
                        self.assertIsInstance(indexed_route, SourceAudioRoute)
                    live.prepare_playback.assert_not_called()

    def test_missing_speaker_does_not_authorize_ambiguous_or_named_mismatch_original(
        self,
    ):
        original = self.create_resolver(
            source_audio_status="available",
            source_audio_duration_seconds=1.0,
            source_audio_authoritative=True,
        ).dialogue[0]
        unvoiced = replace(
            original,
            line_id="game:2",
            sequence=2,
            speaker="Narrator",
            source_audio_status="absent",
        )
        for speaker, rows in (("Narrator", [original, unvoiced]), ("Bob", [original])):
            with self.subTest(speaker=speaker):
                live = self.create_live_backend()
                backend = GeneratedAudioFallbackBackend(
                    live,
                    None,
                    DialogueMatcher(rows),
                    audio_source_policy="live-tts-only",
                    audio_output=FakeAudioOutput(),
                )
                route = backend.prepare_route(speaker, "Hello.")
                self.assertIsInstance(route, LiveTTSRoute)
                live.prepare_playback.assert_called_once()

    def test_unknown_label_preserves_verified_generated_audio(self):
        with TemporaryDirectory() as directory:
            library, _audio = self.create_library(Path(directory))
            live = self.create_live_backend()
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                self.create_resolver(speaker="???"),
                audio_source_policy="prefer-generated",
                audio_output=FakeAudioOutput(),
            )

            route = backend.prepare_route("???", "Hello.")

        self.assertIsInstance(route, GeneratedAudioRoute)
        live.prepare_playback.assert_not_called()

    def test_unverified_game_audio_falls_back_to_live_tts(self):
        live = self.create_live_backend()
        backend = GeneratedAudioFallbackBackend(
            live,
            None,
            self.create_resolver(
                source_audio_status="available",
                source_audio_id="voice-7",
            ),
            audio_source_policy="prefer-generated",
            audio_output=FakeAudioOutput(),
        )
        backend.set_live_mode_active(True)

        route = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(route, LiveTTSRoute)
        self.assertEqual(route.prepared.payload, "live-audio")
        self.assertEqual(route.trace.effective_source, "live:live-test")
        self.assertIn(
            "source-audio-authority-unavailable",
            route.trace.fallback_reason,
        )
        self.assertFalse(backend.will_use_source_audio("Ada", "Hello."))

    def test_available_game_audio_is_known_before_unknown_voice_prompting(self):
        live = self.create_live_backend()
        resolver = self.create_resolver(
            source_audio_status="available",
            source_audio_duration_seconds=1.0,
            source_audio_authoritative=True,
        )
        backend = GeneratedAudioFallbackBackend(
            live,
            None,
            resolver,
            audio_source_policy="prefer-generated",
            audio_output=FakeAudioOutput(),
        )

        self.assertTrue(backend.will_use_source_audio("Ada", "Hello."))
        self.assertTrue(backend.will_use_source_audio("Ada", "Hello."))
        self.assertIsNone(resolver.current_match)
        backend.set_live_mode_active(True)

        self.assertTrue(backend.will_use_source_audio("Ada", "Hello."))
        self.assertFalse(backend.will_use_source_audio("Ada", "Different text."))

    def test_story_audio_routing_works_without_generated_library(self):
        live = self.create_live_backend()
        backend = GeneratedAudioFallbackBackend(
            live,
            None,
            self.create_resolver(
                source_audio_status="available",
                source_audio_duration_seconds=1.0,
                source_audio_authoritative=True,
            ),
            audio_source_policy="prefer-generated",
            audio_output=FakeAudioOutput(),
        )
        backend.set_live_mode_active(True)

        route = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(route, SourceAudioRoute)
        outcome = backend.play_route(route)
        self.assertIs(outcome.status, PlaybackStatus.COMPLETED)
        self.assertIsNotNone(outcome.playback_ms)
        live.prepare_playback.assert_not_called()

    def test_reserved_recording_keeps_its_source_separate_from_canonical_identity(self):
        with TemporaryDirectory() as directory:
            library, _audio = self.create_library(Path(directory))
            reserved = library.reserve("game:1", text_sha256("Hello."))
            self.assertIsNotNone(reserved)
            current = ChapterDialogue(
                "current", "current-chapter", 1, "Ada", "Hello.", text_sha256("Hello.")
            )
            ambiguous = DialogueMatcher(
                (current, replace(current, line_id="game:1", chapter="archive"))
            )
            preflight = GeneratedAudioFallbackBackend(
                None, library, ambiguous, audio_output=FakeAudioOutput()
            )
            self.assertTrue(preflight.has_resolved_route_in_live_mode("Ada", "Hello."))
            self.assertIsNone(ambiguous.current_match)
            resolver = DialogueMatcher((current,))
            for line_id in (None, current.line_id):
                with self.subTest(line_id=line_id):
                    output = FakeAudioOutput()
                    live = self.create_live_backend()
                    backend = GeneratedAudioFallbackBackend(
                        live, None, resolver, audio_output=output
                    )
                    route = backend.prepare_route(
                        "Ada",
                        "Hello.",
                        line_id=line_id,
                        resolve_unidentified=False,
                        prepared_audio=reserved,
                    )
                    self.assertIsInstance(route, GeneratedAudioRoute)
                    self.assertEqual(route.prepared.audio_path, reserved.entry.audio)
                    self.assertEqual(
                        route.prepared.audio_sha256, reserved.entry.audio_sha256
                    )
                    self.assertEqual(route.trace.line_id, line_id)
                    self.assertEqual(route.trace.audio_line_id, "game:1")
                    self.assertIsNone(resolver.current_match)
                    with patch(
                        "vntts.audio.lifecycle.record_audio_lifecycle"
                    ) as events:
                        denied = backend.play_route(route, playback_guard=lambda: False)
                        events.assert_not_called()
                        self.assertIs(denied.status, PlaybackStatus.INTERRUPTED)
                        outcome = backend.play_route(route)
                    event = next(
                        call
                        for call in events.call_args_list
                        if call.args[0] == "prepared-source"
                    )
                    self.assertEqual(event.kwargs["line_id"], line_id)
                    self.assertEqual(event.kwargs["audio_line_id"], "game:1")
                    self.assertIs(outcome.status, PlaybackStatus.COMPLETED)
                    self.assertIsNone(resolver.current_match)
                    live.prepare_playback.assert_not_called()

    def test_reserved_audio_does_not_override_live_policy_speed_or_voice_override(self):
        reserved = Mock(spec=GeneratedAudioReference)
        for controls in (
            {"audio_source_policy": "live-tts-only"},
            {"speed": 1.25},
            {"voice_override": lambda _character: True},
        ):
            with self.subTest(controls=controls):
                live = self.create_live_backend()
                backend = GeneratedAudioFallbackBackend(
                    live, None, self.create_resolver(), audio_output=FakeAudioOutput()
                )
                for key, value in controls.items():
                    setattr(backend, key, value)
                route = backend.prepare_route(
                    "Ada", "Hello.", resolve_unidentified=False, prepared_audio=reserved
                )
                self.assertIsInstance(route, LiveTTSRoute)
                reserved.load.assert_not_called()
                live.prepare_playback.assert_called_once_with("Ada", "Hello.")

    def test_complete_ambiguous_narration_reuses_foreign_audio_without_ownership(self):
        text = "She closes her eyes."
        donor = self.create_resolver(speaker="Narrator", text=text).dialogue[0]
        resolver = DialogueMatcher(
            (
                replace(donor, line_id="current", chapter="Hansel"),
                donor,
                replace(
                    donor,
                    line_id="and",
                    text="She closes her eyes and breathes.",
                    text_sha256=text_sha256("She closes her eyes and breathes."),
                ),
                replace(
                    donor,
                    line_id="comma",
                    text="She closes her eyes, striving to remember.",
                    text_sha256=text_sha256(
                        "She closes her eyes, striving to remember."
                    ),
                ),
            )
        )
        self.assertEqual(
            resolver.resolve_observation_among("", text, update_context=False).method,
            "expected-ambiguous",
        )
        with TemporaryDirectory() as directory:
            library, audio = self.create_library(Path(directory), text=text)
            live = self.create_live_backend()
            backend = GeneratedAudioFallbackBackend(
                live, library, resolver, audio_output=FakeAudioOutput()
            )
            self.assertTrue(backend.has_resolved_route_in_live_mode("Narrator", text))
            reserved = backend.reserve_equivalent_audio(
                "Narrator", resolver.equivalent_speech_candidates("Narrator", text)
            )
            route = backend.prepare_route(
                "Narrator", text, resolve_unidentified=False, prepared_audio=reserved
            )
            self.assertIsInstance(route, GeneratedAudioRoute)
            self.assertEqual(route.prepared.audio_path, audio.resolve())
            self.assertIsNone(route.trace.line_id)
            self.assertEqual(route.trace.audio_line_id, donor.line_id)
            self.assertIsNone(resolver.current_match)
            self.assertIs(backend.play_route(route).status, PlaybackStatus.COMPLETED)
            self.assertIsNone(resolver.current_match)
            live.prepare_playback.assert_not_called()

    def test_explicit_line_id_routes_repeated_text_without_resolution_ambiguity(self):
        repeated = "The same words appear twice."
        resolver = DialogueMatcher(
            [
                ChapterDialogue(
                    f"game:{sequence}",
                    "1",
                    sequence,
                    "Ada",
                    repeated,
                    text_sha256(repeated),
                    "available",
                    f"voice-{sequence}",
                    0.1,
                    "full",
                    None,
                    True,
                )
                for sequence in (1, 2)
            ]
        )
        backend = GeneratedAudioFallbackBackend(
            self.create_live_backend(),
            None,
            resolver,
            audio_source_policy="prefer-generated",
            audio_output=FakeAudioOutput(),
        )
        backend.set_live_mode_active(True)

        route = backend.prepare_route(
            "Ada",
            repeated,
            line_id="game:2",
        )

        self.assertIsInstance(route, SourceAudioRoute)
        self.assertEqual(route.prepared.line_id, "game:2")
        self.assertEqual(route.trace.line_id, "game:2")

        mismatch = backend.prepare_route("Ada", "Different words.", line_id="game:2")
        self.assertIsInstance(mismatch, LiveTTSRoute)
        self.assertEqual(mismatch.trace.match_result, "line-id-mismatch")
        self.assertIsNone(mismatch.trace.line_id)

    def test_main_story_original_without_duration_suppresses_tts_despite_override(self):
        line = replace(
            self.create_resolver(source_audio_status="available").dialogue[0],
            source_audio_main_story=True,
        )
        live = self.create_live_backend()
        backend = GeneratedAudioFallbackBackend(
            live, None, DialogueMatcher([line]), audio_output=FakeAudioOutput()
        )
        backend.set_live_mode_active(True)
        backend.voice_override = lambda _character: True

        route = backend.prepare_route("Ada", "Hello.")
        self.assertIsInstance(route, SourceAudioRoute)
        self.assertIsNone(route.prepared.completion_seconds)
        self.assertIsNone(route.prepared.completion_source)
        self.assertIs(
            backend.play_route(route).status, PlaybackStatus.PASSTHROUGH_UNOBSERVED
        )
        backend.source_audio_resolver = Mock(return_value=line)
        route = backend.prepare_route("Ada", "Hello.")
        self.assertIsInstance(route, SourceAudioRoute)
        self.assertIsNone(route.prepared.completion_seconds)

        backend.source_audio_resolver = Mock(
            return_value=replace(
                line, source_audio_authoritative=True, source_audio_duration_seconds=1.0
            )
        )
        route = backend.prepare_route("Ada", "Hello.")
        self.assertIsInstance(route, SourceAudioRoute)
        self.assertEqual(route.trace.line_id, line.line_id)
        live.prepare_playback.assert_not_called()

    def test_story_audio_with_explicit_completion_waits_before_finishing(self):
        live = self.create_live_backend()
        backend = GeneratedAudioFallbackBackend(
            live,
            None,
            self.create_resolver(
                source_audio_status="available",
                source_audio_duration_seconds=0.001,
                source_audio_authoritative=True,
            ),
            audio_source_policy="prefer-generated",
            audio_output=FakeAudioOutput(),
        )
        backend.set_live_mode_active(True)

        route = backend.prepare_route("Ada", "Hello.")

        self.assertEqual(route.prepared.completion_seconds, 0.351)
        self.assertEqual(
            route.prepared.completion_source,
            "story-index+conservative-postroll",
        )
        outcome = backend.play_route(route)
        self.assertIs(outcome.status, PlaybackStatus.COMPLETED)
        self.assertIsNotNone(outcome.playback_ms)

    def test_original_completion_uses_observation_deadline_after_queue_delay(self):
        for observed_at, played_at, expected_wait in (
            (10.0, 11.1, 0.25),
            (10.0, 13.0, 0.0),
            (None, 13.0, 1.35),
            (13.0, 13.5, 0.85),
        ):
            with self.subTest(observed_at=observed_at, played_at=played_at):
                now = [observed_at if observed_at is not None else 11.0]
                backend = GeneratedAudioFallbackBackend(
                    self.create_live_backend(),
                    None,
                    self.create_resolver(
                        source_audio_status="available",
                        source_audio_duration_seconds=1.0,
                        source_audio_authoritative=True,
                    ),
                    audio_source_policy="prefer-generated",
                    audio_output=FakeAudioOutput(),
                    clock=lambda: now[0],
                )
                backend.set_live_mode_active(True)
                route = backend.prepare_route(
                    "Ada", "Hello.", first_observed_at=observed_at
                )
                self.assertEqual(route.prepared.completion_seconds, 1.35)
                self.assertEqual(
                    route.prepared.completion_source,
                    "first-text-observation+indexed-duration+postroll"
                    if observed_at is not None
                    else "story-index+conservative-postroll",
                )
                now[0] = played_at
                with patch.object(
                    backend.playback_owner.source_audio_completion_stop,
                    "wait",
                    return_value=False,
                ) as wait:
                    outcome = backend.play_route(route)
                self.assertAlmostEqual(wait.call_args.args[0], expected_wait)
                self.assertIs(outcome.status, PlaybackStatus.COMPLETED)
                self.assertIsNone(outcome.first_audio_at)
                self.assertEqual(outcome.onset_provenance, "unobserved")
                self.assertEqual(outcome.end_provenance, "estimated")

    def test_partial_source_deadline_survives_preparation_and_queue_delay(self):
        for route_type in (GeneratedAudioRoute, LiveFallbackRoute, LiveTTSRoute):
            with (
                self.subTest(route=route_type.__name__),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                live = self.create_live_backend()
                live.name = "pocket-tts"
                live.model_identity = None
                live.model_name = "pocket-tts"
                live.generation_profile = "default"
                if route_type is GeneratedAudioRoute:
                    library, _audio = self.create_library(root)
                elif route_type is LiveFallbackRoute:
                    library = self.create_live_fallback_library(root)
                else:
                    library = None
                now = [10.5]
                backend = GeneratedAudioFallbackBackend(
                    live,
                    library,
                    self.create_resolver(
                        source_audio_status="available",
                        source_audio_duration_seconds=1.25,
                        source_audio_completeness="partial",
                        source_audio_authoritative=True,
                    ),
                    audio_source_policy="prefer-generated",
                    audio_output=FakeAudioOutput(),
                    clock=lambda: now[0],
                )
                route = backend.prepare_route("Ada", "Hello.", first_observed_at=10.0)
                self.assertIsInstance(route, route_type)
                self.assertAlmostEqual(route.source_audio_lead_deadline, 11.6)
                for played_at, expected_wait in ((11.0, 0.6), (12.0, None)):
                    now[0] = played_at
                    with (
                        patch.object(
                            backend.playback_owner.source_audio_completion_stop,
                            "wait",
                            return_value=False,
                        ) as wait,
                        patch(
                            "vntts.audio.lifecycle.record_audio_lifecycle"
                        ) as lifecycle,
                    ):
                        outcome = backend.play_route(route)
                    self.assertTrue(outcome.successful)
                    if expected_wait is None:
                        wait.assert_not_called()
                    else:
                        self.assertAlmostEqual(wait.call_args.args[0], expected_wait)
                    if route_type is GeneratedAudioRoute:
                        source = next(
                            call
                            for call in lifecycle.call_args_list
                            if call.args[0] == "prepared-source"
                        )
                        self.assertAlmostEqual(
                            source.kwargs["source_audio_lead_ms"],
                            (expected_wait or 0.0) * 1000,
                        )

    def test_partial_source_cue_lead_respects_inline_event_order(self):
        for text, leading in (
            ("Hello.", True),
            ("*gasp* Hello.", True),
            ("*gasp* *whimper* Hello.", True),
            ("... *gasp* ... *whimper* Hello.", True),
            ("Doris, she... *whimper*", False),
            ("Hello *gasp* there.", False),
            ("*gasp* Hello. *whimper*", False),
        ):
            for route_type in (
                GeneratedAudioRoute,
                LiveFallbackRoute,
                LiveTTSRoute,
                PendingGeneratedAudioRoute,
            ):
                for first_observed_at in (None, 10.0):
                    with (
                        self.subTest(
                            text=text,
                            route=route_type.__name__,
                            first_observed_at=first_observed_at,
                        ),
                        TemporaryDirectory() as directory,
                    ):
                        root = Path(directory)
                        live = self.create_live_backend()
                        live.name = "pocket-tts"
                        live.model_identity = None
                        live.model_name = "pocket-tts"
                        live.generation_profile = "default"
                        library = None
                        if route_type is GeneratedAudioRoute:
                            library, _audio = self.create_library(root, text=text)
                        elif route_type is LiveFallbackRoute:
                            library = self.create_live_fallback_library(root, text=text)
                        elif route_type is PendingGeneratedAudioRoute:
                            manifest = root / "generated-audio.json"
                            write_generated_audio_manifest(
                                manifest, {"vntts.runtime.progress": True}, []
                            )
                            library = GeneratedAudioLibrary.load_optional(manifest)
                        backend = GeneratedAudioFallbackBackend(
                            live,
                            library,
                            self.create_resolver(
                                text=text,
                                source_audio_status="available",
                                source_audio_duration_seconds=1.25,
                                source_audio_completeness="partial",
                                source_audio_authoritative=True,
                            ),
                            audio_output=FakeAudioOutput(),
                            clock=lambda: 10.0,
                        )
                        route = backend.prepare_route(
                            "Ada", text, first_observed_at=first_observed_at
                        )
                        self.assertIsInstance(route, route_type)
                        if route_type is PendingGeneratedAudioRoute:
                            self.create_library(root, text=text)
                            route = backend.resolved_pending_route(route)
                            self.assertIsInstance(route, GeneratedAudioRoute)
                        self.assertAlmostEqual(
                            route.source_audio_lead_seconds, 1.6 if leading else 0.0
                        )
                        if leading and (
                            first_observed_at is not None
                            or route_type is PendingGeneratedAudioRoute
                        ):
                            self.assertAlmostEqual(
                                route.source_audio_lead_deadline, 11.6
                            )
                        else:
                            self.assertIsNone(route.source_audio_lead_deadline)
                        if not leading:
                            with patch.object(
                                backend.playback_owner.source_audio_completion_stop,
                                "wait",
                            ) as wait:
                                outcome = backend.play_route(route)
                            self.assertTrue(outcome.successful)
                            wait.assert_not_called()

    def test_partial_source_cue_waits_then_routes_the_full_line_to_tts(self):
        live = self.create_live_backend()
        backend = GeneratedAudioFallbackBackend(
            live,
            None,
            self.create_resolver(
                source_audio_status="available",
                source_audio_duration_seconds=1.25,
                source_audio_completeness="partial",
                source_audio_authoritative=True,
            ),
            audio_source_policy="prefer-generated",
            audio_output=FakeAudioOutput(),
        )
        backend.set_live_mode_active(True)

        route = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(route, LiveTTSRoute)
        self.assertEqual(route.source_audio_lead_seconds, 1.6)
        self.assertIn("source-audio-partial-cue", route.trace.fallback_reason)
        self.assertFalse(backend.will_use_source_audio("Ada", "Hello."))

    def test_partial_source_cue_is_included_in_first_audio_latency(self):
        live = self.create_live_backend()
        clock = Mock(side_effect=[10.0, 11.6])
        backend = GeneratedAudioFallbackBackend(
            live,
            None,
            self.create_resolver(
                source_audio_status="available",
                source_audio_duration_seconds=1.25,
                source_audio_completeness="partial",
                source_audio_authoritative=True,
            ),
            audio_source_policy="prefer-generated",
            audio_output=FakeAudioOutput(),
            clock=clock,
        )
        backend.set_live_mode_active(True)
        route = backend.prepare_route("Ada", "Hello.")
        live.play_prepared.side_effect = None
        live.play_prepared.return_value = outcome_for_prepared(
            route.prepared,
            PlaybackStatus.COMPLETED,
            250.0,
            first_audio_ms=25.0,
        )
        backend.playback_owner._wait_for_source_audio_lead = Mock(return_value=True)

        outcome = backend.play_route(route)

        self.assertAlmostEqual(outcome.playback_ms, 1850.0)
        self.assertAlmostEqual(outcome.first_audio_ms, 1625.0)

    def test_unknown_source_completeness_falls_back_despite_measured_duration(self):
        backend = GeneratedAudioFallbackBackend(
            self.create_live_backend(),
            None,
            self.create_resolver(
                source_audio_status="available",
                source_audio_duration_seconds=1.25,
                source_audio_completeness="unknown",
            ),
            audio_source_policy="prefer-generated",
            audio_output=FakeAudioOutput(),
        )
        backend.set_live_mode_active(True)

        route = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(route, LiveTTSRoute)
        self.assertIn("source-audio-authority-unavailable", route.trace.fallback_reason)

    def test_one_time_read_does_not_silently_pass_through_game_audio(self):
        live = self.create_live_backend()
        backend = GeneratedAudioFallbackBackend(
            live,
            None,
            self.create_resolver(source_audio_status="available"),
            audio_output=FakeAudioOutput(),
        )

        route = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(route, LiveTTSRoute)
        self.assertEqual(route.prepared.payload, "live-audio")
        live.prepare_playback.assert_called_once_with("Ada", "Hello.")

    def test_live_tts_policy_skips_game_and_generated_audio(self):
        with TemporaryDirectory() as directory:
            library, _audio = self.create_library(Path(directory))
            live = self.create_live_backend()
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                self.create_resolver(source_audio_status="available"),
                audio_source_policy="live-tts-only",
                audio_output=FakeAudioOutput(),
            )
            backend.set_live_mode_active(True)

            route = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(route, LiveTTSRoute)
        self.assertEqual(route.prepared.payload, "live-audio")
        self.assertEqual(route.trace.effective_source, "live:live-test")
        live.prepare_playback.assert_called_once_with("Ada", "Hello.")

    def test_generated_policy_does_not_pass_through_game_audio(self):
        with TemporaryDirectory() as directory:
            library, _audio = self.create_library(Path(directory))
            live = self.create_live_backend()
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                self.create_resolver(source_audio_status="available"),
                audio_source_policy="prefer-generated",
                audio_output=FakeAudioOutput(),
            )
            backend.set_live_mode_active(True)

            route = backend.prepare_route("Ada", "Hello.")

        self.assertIsInstance(route, GeneratedAudioRoute)
        self.assertEqual(route.trace.effective_source, "generated")
        live.prepare_playback.assert_not_called()

    def test_invalid_audio_source_policy_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown audio source policy"):
            GeneratedAudioFallbackBackend(
                self.create_live_backend(),
                None,
                self.create_resolver(),
                audio_source_policy="surprise-me",
                audio_output=FakeAudioOutput(),
            )

    def test_undecodable_audio_falls_back_and_warns_once(self):
        warnings = []
        with TemporaryDirectory() as directory:
            library, audio = self.create_library(Path(directory))
            library.warn = warnings.append
            audio.write_bytes(b"modified")
            live = self.create_live_backend()
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                self.create_resolver(),
                audio_output=FakeAudioOutput(),
            )

            self.assertIsInstance(backend.prepare_route("Ada", "Hello."), LiveTTSRoute)
            self.assertIsInstance(backend.prepare_route("Ada", "Hello."), LiveTTSRoute)

        self.assertEqual(len(warnings), 1)
        self.assertIn("Generated audio is invalid", warnings[0])

    def test_generated_playback_applies_volume_and_honors_guard(self):
        audio_output = FakeAudioOutput()
        backend = GeneratedAudioFallbackBackend(
            self.create_live_backend(),
            Mock(),
            Mock(),
            volume=0.5,
            audio_output=audio_output,
        )
        route = GeneratedAudioRoute(
            PreparedGeneratedAudio(
                "game:1",
                hashlib.sha256(b"Hello.").hexdigest(),
                np.array([0.0, 0.5, -0.5], dtype=np.float32),
                24_000,
            ),
            Mock(effective_source="generated"),
        )

        interrupted = backend.play_route(route, playback_guard=lambda: False)
        self.assertIs(interrupted.status, PlaybackStatus.INTERRUPTED)
        self.assertEqual(audio_output.plays, [])
        completed = backend.play_route(route, playback_guard=lambda: True)
        self.assertIs(completed.status, PlaybackStatus.COMPLETED)

        played, sample_rate, options = audio_output.plays[0]
        np.testing.assert_allclose(played, [0.0, 0.25, -0.25])
        self.assertEqual(sample_rate, 24_000)
        self.assertEqual(options["latency"], "low")

    def test_cached_play_only_output_claims_before_generated_pcm(self):
        for allowed in (False, True):
            with self.subTest(allowed=allowed):
                output = FakeAudioOutput()
                backend = GeneratedAudioFallbackBackend(
                    self.create_live_backend(), Mock(), Mock(), audio_output=output
                )
                route = GeneratedAudioRoute(
                    PreparedGeneratedAudio(
                        "game:1", "hash", np.zeros(8, dtype=np.float32), 24_000
                    ),
                    Mock(effective_source="generated"),
                )

                def claim():
                    self.assertEqual(output.plays, [])
                    return allowed

                claim_pcm = Mock(side_effect=claim)
                token = pcm_admission_context.set(PcmAdmission(claim_pcm))
                try:
                    outcome = backend.play_route(route, playback_guard=lambda: True)
                finally:
                    pcm_admission_context.reset(token)

                claim_pcm.assert_called_once_with()
                self.assertEqual(len(output.plays), int(allowed))
                self.assertIsNone(outcome.first_audio_ms)
                self.assertIs(
                    outcome.status,
                    PlaybackStatus.COMPLETED if allowed else PlaybackStatus.FAILED,
                )
                self.assertIs(
                    outcome.error_type, None if allowed else PcmAdmissionRejected
                )

    def test_generated_dispatch_runs_after_lead_and_sample_preparation(self):
        for output_type in (FakeAudioOutput, ExplicitStreamAudioOutput):
            for allowed in (False, True):
                with self.subTest(output=output_type.__name__, allowed=allowed):
                    output = output_type()
                    backend = GeneratedAudioFallbackBackend(
                        self.create_live_backend(),
                        Mock(),
                        Mock(),
                        volume=0.5,
                        audio_output=output,
                    )
                    route = GeneratedAudioRoute(
                        PreparedGeneratedAudio(
                            "game:1", "hash", np.array([0.5], dtype=np.float32), 24_000
                        ),
                        Mock(effective_source="generated"),
                        source_audio_lead_seconds=0.1,
                    )
                    stages = []

                    def lead(seconds):
                        self.assertEqual(seconds, 0.1)
                        stages.append("lead")
                        return False

                    def prepare(_output, samples, sample_rate):
                        self.assertEqual(stages, ["lead"])
                        np.testing.assert_allclose(samples, [0.25])
                        stages.append("samples")
                        return samples, sample_rate

                    def dispatch(dispatched):
                        self.assertIs(dispatched, route)
                        self.assertEqual(stages, ["lead", "samples"])
                        self.assertEqual(output.plays, [])
                        if isinstance(output, ExplicitStreamAudioOutput):
                            self.assertEqual(output.streams, [])
                        stages.append("dispatch")
                        return allowed

                    with (
                        patch.object(
                            backend.playback_owner.source_audio_completion_stop,
                            "wait",
                            side_effect=lead,
                        ),
                        patch(
                            "vntts.reading.route_playback.match_output_sample_rate",
                            side_effect=prepare,
                        ),
                    ):
                        outcome = backend.play_route(
                            route, on_playback_dispatch=dispatch
                        )

                    self.assertEqual(stages, ["lead", "samples", "dispatch"])
                    self.assertIs(
                        outcome.status,
                        PlaybackStatus.COMPLETED
                        if allowed
                        else PlaybackStatus.INTERRUPTED,
                    )
                    writes = (
                        output.streams
                        if isinstance(output, ExplicitStreamAudioOutput)
                        else output.plays
                    )
                    self.assertEqual(len(writes), int(allowed))

    def test_generated_dispatch_cannot_override_stop(self):
        output = FakeAudioOutput()
        backend = GeneratedAudioFallbackBackend(
            self.create_live_backend(), Mock(), Mock(), audio_output=output
        )
        route = GeneratedAudioRoute(
            PreparedGeneratedAudio("game:1", "hash", np.zeros(24), 24_000),
            Mock(effective_source="generated"),
        )

        def dispatch(dispatched):
            self.assertIs(dispatched, route)
            backend.stop()
            return True

        outcome = backend.play_route(route, on_playback_dispatch=dispatch)

        self.assertIs(outcome.status, PlaybackStatus.INTERRUPTED)
        self.assertEqual(output.plays, [])

    def test_live_dispatch_runs_after_lead_and_honors_denial_and_stop(self):
        for action in ("allow", "deny", "stop"):
            with self.subTest(action=action):
                live = self.create_live_backend()
                backend = GeneratedAudioFallbackBackend(
                    live, None, self.create_resolver(), audio_output=FakeAudioOutput()
                )
                route = replace(
                    backend.prepare_route("Ada", "Hello."),
                    source_audio_lead_seconds=0.1,
                )

                def dispatch(dispatched):
                    self.assertIs(dispatched, route)
                    lead.assert_called_once_with(0.1)
                    live.play_prepared.assert_not_called()
                    if action == "stop":
                        backend.stop()
                    return action != "deny"

                with patch.object(
                    backend.playback_owner.source_audio_completion_stop,
                    "wait",
                    return_value=False,
                ) as lead:
                    outcome = backend.play_route(route, on_playback_dispatch=dispatch)

                self.assertIs(
                    outcome.status,
                    PlaybackStatus.COMPLETED
                    if action == "allow"
                    else PlaybackStatus.INTERRUPTED,
                )
                self.assertEqual(live.play_prepared.call_count, int(action == "allow"))

    def test_stop_between_live_voices_interrupts_only_the_current_route(self):
        live = self.create_live_backend()
        backend = GeneratedAudioFallbackBackend(
            live, None, self.create_resolver(), audio_output=FakeAudioOutput()
        )
        character = live.prepare_playback.return_value
        narrator = replace(character, payload="aside")
        live.prepare_playback.return_value = prepare_voice_sequence(
            (character, narrator, character)
        )
        route = backend.prepare_route("Ada", "Hello.")
        played = []

        def finish_part(part, *, playback_guard):
            played.append(part)
            self.assertTrue(playback_guard())
            if len(played) == 1:
                self.assertTrue(backend.stop())
                self.assertFalse(playback_guard())
            return outcome_for_prepared(part, PlaybackStatus.COMPLETED, 5.0)

        live.play_prepared.side_effect = finish_part
        self.assertIs(backend.play_route(route).status, PlaybackStatus.INTERRUPTED)
        self.assertEqual(played, [character])
        self.assertIs(backend.play_route(route).status, PlaybackStatus.COMPLETED)
        self.assertEqual(played, [character, character, narrator, character])

    def test_stop_during_waiting_generated_guard_cannot_write_the_first_block(self):
        output = ExplicitStreamAudioOutput()
        backend = GeneratedAudioFallbackBackend(
            self.create_live_backend(), Mock(), Mock(), audio_output=output
        )
        entered, resume = Event(), Event()
        outcomes = []

        def guard():
            if backend.playback_owner.playback_active:
                entered.set()
                resume.wait(2)
            return True

        route = GeneratedAudioRoute(
            PreparedGeneratedAudio("game:1", "hash", np.zeros(24), 24000),
            Mock(effective_source="generated"),
        )
        thread = Thread(
            target=lambda: outcomes.append(
                backend.play_route(route, playback_guard=guard)
            )
        )
        thread.start()
        try:
            self.assertTrue(entered.wait(1))
            self.assertTrue(backend.stop())
        finally:
            resume.set()
            thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(output.streams, [])
        self.assertIs(outcomes[0].status, PlaybackStatus.INTERRUPTED)
        self.assertIsNone(outcomes[0].first_audio_at)

    def test_generated_first_pcm_is_measured_after_successful_write_not_route_default(
        self,
    ):
        now = [10.0]
        output = ExplicitStreamAudioOutput()
        original = output.OutputStream

        def stream_factory(**options):
            stream = original(**options)
            write = stream.write

            def timed_write(samples):
                result = write(samples)
                now[0] = 10.115
                return result

            stream.write = timed_write
            return stream

        output.OutputStream = stream_factory
        backend = GeneratedAudioFallbackBackend(
            self.create_live_backend(),
            Mock(),
            Mock(),
            audio_output=output,
            clock=lambda: now[0],
        )
        route = GeneratedAudioRoute(
            PreparedGeneratedAudio(
                "game:1", "hash", np.zeros(24, dtype=np.float32), 24000
            ),
            Mock(effective_source="generated"),
        )
        self.assertIsNone(route.first_audio_ms)
        from vntts.audio.playback import replay_audio_capture_context

        with replay_audio_capture_context.set(True):
            outcome = backend.play_route(route)
        self.assertIs(outcome.replay_audio.pcm, route.prepared.samples)
        self.assertEqual(outcome.replay_audio.sample_rate, 24000)
        self.assertEqual(outcome.first_audio_at, 10.115)
        self.assertAlmostEqual(outcome.first_audio_ms, 115)
        self.assertEqual(outcome.onset_provenance, "measured")

        def failed_stream(**options):
            stream = original(**options)
            stream.write = Mock(side_effect=RuntimeError("device failed"))
            return stream

        output.OutputStream = failed_stream
        outcome = backend.play_route(route)
        self.assertIs(outcome.status, PlaybackStatus.FAILED)
        self.assertIsNone(outcome.first_audio_at)
        self.assertIsNone(outcome.first_audio_ms)
        self.assertEqual(outcome.onset_provenance, "unobserved")

    def test_generated_playback_uses_explicit_stream_across_mixed_rates(self):
        audio_output = ExplicitStreamAudioOutput(sample_rate=48_000)
        backend = GeneratedAudioFallbackBackend(
            self.create_live_backend(),
            Mock(),
            Mock(),
            audio_output=audio_output,
        )

        outcomes = []
        for sample_rate in (24_000, 48_000, 24_000):
            route = GeneratedAudioRoute(
                PreparedGeneratedAudio(
                    f"game:{sample_rate}",
                    hashlib.sha256(str(sample_rate).encode()).hexdigest(),
                    np.zeros(sample_rate // 100, dtype=np.float32),
                    sample_rate,
                ),
                Mock(effective_source="generated"),
            )
            outcomes.append(backend.play_route(route))

        self.assertEqual(audio_output.plays, [])
        self.assertEqual(len(audio_output.streams), 3)
        for stream in audio_output.streams:
            self.assertEqual(stream.options["samplerate"], 48_000)
            self.assertEqual(stream.options["channels"], 1)
            self.assertEqual(stream.options["dtype"], "float32")
            self.assertEqual(stream.samples.shape, (480, 1))
        self.assertEqual(
            [outcome.source_sample_rate for outcome in outcomes],
            [24_000, 48_000, 24_000],
        )
        self.assertEqual(
            [outcome.playback_sample_rate for outcome in outcomes],
            [48_000, 48_000, 48_000],
        )
        self.assertEqual(
            [outcome.expected_playback_ms for outcome in outcomes],
            [10.0, 10.0, 10.0],
        )

    def test_stop_leaves_explicit_stream_teardown_to_owner(self):
        entered = Event()
        released = Event()
        audio_output = ExplicitStreamAudioOutput()
        original_factory = audio_output.OutputStream

        def blocking_stream(**options):
            stream = original_factory(**options)

            def write(samples):
                stream.samples = np.asarray(samples)
                entered.set()
                released.wait(1)
                return False

            stream.write = write
            return stream

        audio_output.OutputStream = blocking_stream
        backend = GeneratedAudioFallbackBackend(
            self.create_live_backend(), Mock(), Mock(), audio_output=audio_output
        )
        route = GeneratedAudioRoute(
            PreparedGeneratedAudio(
                "game:1",
                hashlib.sha256(b"Hello.").hexdigest(),
                np.zeros(480, dtype=np.float32),
                48_000,
            ),
            Mock(effective_source="generated"),
        )
        outcomes = []
        worker = Thread(target=lambda: outcomes.append(backend.play_route(route)))

        worker.start()
        self.assertTrue(entered.wait(1))
        self.assertTrue(backend.stop())
        self.assertFalse(audio_output.streams[0].aborted)
        released.set()
        worker.join(1)

        self.assertFalse(worker.is_alive())
        self.assertIs(outcomes[0].status, PlaybackStatus.INTERRUPTED)

    def test_stop_during_generated_activation_cannot_be_lost(self):
        output = FakeAudioOutput()
        backend = GeneratedAudioFallbackBackend(
            self.create_live_backend(), Mock(), Mock(), audio_output=output
        )
        owner = backend.playback_owner
        route = GeneratedAudioRoute(
            PreparedGeneratedAudio(
                "game:1",
                hashlib.sha256(b"Hello.").hexdigest(),
                np.zeros(480, dtype=np.float32),
                48_000,
            ),
            Mock(effective_source="generated"),
        )
        clearing = Event()
        release_clear = Event()
        activated = Event()
        release_playback = Event()
        stopped = Event()
        original_clear = owner.generated_audio_stop.clear
        original_lead = owner._wait_for_source_audio_lead
        outcomes = []
        stop_results = []

        def pause_clear():
            original_clear()
            clearing.set()
            release_clear.wait(2)

        def pause_after_activation(*args):
            activated.set()
            release_playback.wait(2)
            return original_lead(*args)

        with (
            patch.object(owner.generated_audio_stop, "clear", side_effect=pause_clear),
            patch.object(
                owner, "_wait_for_source_audio_lead", side_effect=pause_after_activation
            ),
        ):
            worker = Thread(target=lambda: outcomes.append(backend.play_route(route)))
            stopper = Thread(
                target=lambda: (stop_results.append(backend.stop()), stopped.set())
            )
            try:
                worker.start()
                self.assertTrue(clearing.wait(1))
                stopper.start()
                release_clear.set()
                self.assertTrue(activated.wait(1))
                self.assertTrue(stopped.wait(1))
            finally:
                release_clear.set()
                release_playback.set()
                worker.join(2)
                if stopper.ident is not None:
                    stopper.join(2)

        self.assertFalse(worker.is_alive())
        self.assertFalse(stopper.is_alive())
        self.assertEqual(stop_results, [True])
        self.assertIs(outcomes[0].status, PlaybackStatus.INTERRUPTED)
        self.assertEqual(output.plays, [])

    def test_stop_at_source_lead_transition_cannot_start_generated_audio(self):
        output = FakeAudioOutput()
        backend = GeneratedAudioFallbackBackend(
            self.create_live_backend(), Mock(), Mock(), audio_output=output
        )
        route = GeneratedAudioRoute(
            PreparedGeneratedAudio(
                "game:1",
                hashlib.sha256(b"Hello.").hexdigest(),
                np.zeros(480, dtype=np.float32),
                48_000,
            ),
            Mock(effective_source="generated"),
            source_audio_lead_seconds=0.1,
        )

        def stop_at_wait(_seconds):
            self.assertTrue(backend.stop())
            return False

        dispatch = Mock(return_value=True)
        with patch.object(
            backend.playback_owner.source_audio_completion_stop,
            "wait",
            side_effect=stop_at_wait,
        ):
            outcome = backend.play_route(route, on_playback_dispatch=dispatch)

        self.assertIs(outcome.status, PlaybackStatus.INTERRUPTED)
        self.assertEqual(output.plays, [])
        dispatch.assert_not_called()

    def test_generated_guard_change_during_wait_returns_interrupted(self):
        playable = True

        class GuardChangingOutput(FakeAudioOutput):
            def wait(self):
                nonlocal playable
                playable = False
                return Mock(output_underflow=False)

        backend = GeneratedAudioFallbackBackend(
            self.create_live_backend(),
            Mock(),
            Mock(),
            audio_output=GuardChangingOutput(),
        )
        route = GeneratedAudioRoute(
            PreparedGeneratedAudio(
                "game:1",
                hashlib.sha256(b"Hello.").hexdigest(),
                np.array([0.0, 0.25], dtype=np.float32),
                24_000,
            ),
            Mock(),
        )

        outcome = backend.play_route(route, playback_guard=lambda: playable)

        self.assertIs(outcome.status, PlaybackStatus.INTERRUPTED)
        self.assertIsNone(outcome.first_audio_ms)
        self.assertEqual(outcome.onset_provenance, "unobserved")

    def test_preplay_guard_interruption_has_no_first_audio_or_device_output(self):
        output = FakeAudioOutput()
        backend = GeneratedAudioFallbackBackend(
            self.create_live_backend(),
            Mock(),
            Mock(),
            audio_output=output,
        )
        route = GeneratedAudioRoute(
            PreparedGeneratedAudio(
                "game:1",
                hashlib.sha256(b"Hello.").hexdigest(),
                np.array([0.0], dtype=np.float32),
                24_000,
            ),
            Mock(),
        )

        outcome = backend.play_route(route, playback_guard=lambda: False)

        self.assertIs(outcome.status, PlaybackStatus.INTERRUPTED)
        self.assertIsNone(outcome.first_audio_ms)
        self.assertEqual(output.plays, [])

    def test_generated_and_live_player_errors_return_failed_outcomes(self):
        class FailingOutput(FakeAudioOutput):
            def wait(self):
                raise RuntimeError("device failed")

        backend = GeneratedAudioFallbackBackend(
            self.create_live_backend(),
            Mock(),
            Mock(),
            audio_output=FailingOutput(),
        )
        generated = GeneratedAudioRoute(
            PreparedGeneratedAudio(
                "game:1",
                hashlib.sha256(b"Hello.").hexdigest(),
                np.array([0.0], dtype=np.float32),
                24_000,
            ),
            Mock(),
        )

        generated_outcome = backend.play_route(generated)

        live = self.create_live_backend()
        live.play_prepared.side_effect = RuntimeError("live failed")
        backend = GeneratedAudioFallbackBackend(
            live,
            None,
            self.create_resolver(),
            audio_output=FakeAudioOutput(),
        )
        live_route = backend.prepare_route("Ada", "Changed.")
        live_outcome = backend.play_route(live_route)

        self.assertIs(generated_outcome.status, PlaybackStatus.FAILED)
        self.assertIn("device failed", generated_outcome.error)
        self.assertIs(live_outcome.status, PlaybackStatus.FAILED)
        self.assertIn("live failed", live_outcome.error)

    def test_source_stop_cancels_wait_without_stopping_owned_device(self):
        output = FakeAudioOutput()
        backend = GeneratedAudioFallbackBackend(
            self.create_live_backend(),
            None,
            self.create_resolver(),
            audio_output=output,
        )
        route = SourceAudioRoute(
            PreparedSourceAudioPassThrough(
                "game:1",
                text_sha256("Hello."),
                completion_seconds=5.0,
            ),
            Mock(),
        )
        completed = Event()
        outcomes = []

        def play():
            outcomes.append(backend.play_route(route))
            completed.set()

        thread = Thread(target=play)
        thread.start()
        self.assertTrue(
            backend.playback_owner.source_audio_completion_stop.wait(0.01) is False
        )
        while not backend.playback_owner.playback_active:
            self.assertFalse(completed.wait(0.01))
        self.assertTrue(backend.stop())
        thread.join(1)

        self.assertTrue(completed.is_set())
        self.assertIs(outcomes[0].status, PlaybackStatus.INTERRUPTED)
        self.assertFalse(output.stopped)

    def test_live_and_original_routes_share_one_playback_owner(self):
        entered = Event()
        release = Event()
        source_finished = Event()
        live = self.create_live_backend()

        def play_live(prepared, **_kwargs):
            entered.set()
            self.assertTrue(release.wait(2))
            return outcome_for_prepared(prepared, PlaybackStatus.COMPLETED, 0.0)

        live.play_prepared.side_effect = play_live
        backend = GeneratedAudioFallbackBackend(
            live, None, self.create_resolver(), audio_output=FakeAudioOutput()
        )
        live_route = backend.prepare_route("Ada", "Changed.")
        original_route = SourceAudioRoute(
            PreparedSourceAudioPassThrough(
                "game:1", text_sha256("Hello."), completion_seconds=0.0
            ),
            Mock(),
        )
        outcomes = []
        live_worker = Thread(
            target=lambda: outcomes.append(backend.play_route(live_route))
        )

        def play_source():
            outcomes.append(backend.play_route(original_route))
            source_finished.set()

        source_worker = Thread(target=play_source)
        live_worker.start()
        self.assertTrue(entered.wait(1))
        self.assertTrue(backend.playback_owner.playback_active)
        source_worker.start()
        self.assertFalse(source_finished.wait(0.05))
        release.set()
        live_worker.join(2)
        source_worker.join(2)
        self.assertFalse(live_worker.is_alive() or source_worker.is_alive())
        self.assertEqual(
            [outcome.status for outcome in outcomes],
            [PlaybackStatus.COMPLETED, PlaybackStatus.COMPLETED],
        )

    def test_replaced_live_audio_supplies_diagnostics_and_playback_failure_metrics(
        self,
    ):
        with TemporaryDirectory() as directory:
            fallback = self.create_live_fallback_library(
                Path(directory), spoken_text="Hello."
            )
            for library, expected in (
                (None, LiveTTSRoute),
                (fallback, LiveFallbackRoute),
            ):
                with self.subTest(route=expected.__name__):
                    live = self.create_live_backend()
                    live.play_prepared.side_effect = RuntimeError("Output failed")
                    backend = GeneratedAudioFallbackBackend(
                        live,
                        library,
                        self.create_resolver(),
                        audio_output=FakeAudioOutput(),
                    )
                    route = backend.prepare_route("Ada", "Hello.", line_id="game:1")
                    self.assertIsInstance(route, expected)
                    audio = replace(
                        route.prepared,
                        payload="ready",
                        synthesis_ms=12.0,
                        first_audio_ms=3.0,
                        cache_source="memory-cache",
                    )

                    ready = replace(route, prepared=audio)
                    diagnostic = diagnostic_route_metrics(ready)
                    outcome = backend.play_route(ready)

                    self.assertEqual(outcome.status, PlaybackStatus.FAILED)
                    self.assertEqual(outcome.audio_source, route.trace.effective_source)
                    for metrics in (ready, diagnostic, outcome):
                        self.assertEqual(metrics.synthesis_ms, audio.synthesis_ms)
                        self.assertEqual(metrics.first_audio_ms, audio.first_audio_ms)
                        self.assertEqual(metrics.cache_source, audio.cache_source)
                    self.assertIsNone(route.first_audio_ms)
                    self.assertEqual(route.cache_source, "fresh-generation")

    def test_live_route_keeps_prepare_metrics_and_propagates_limited_result(self):
        live = self.create_live_backend()
        first_audio = iter((10.0, 999.0))

        def prepare(_character, text):
            first_ms = next(first_audio)
            synthesis_ms = 5.0 if text == "First." else 500.0
            return PreparedPlayback(
                text,
                synthesis_ms,
                first_ms,
                "fresh-generation",
                "live:live-test",
            )

        live.prepare_playback.side_effect = prepare
        live.play_prepared.side_effect = lambda prepared, **_kwargs: (
            outcome_for_prepared(
                prepared,
                PlaybackStatus.COMPLETED,
                20.0,
                generation_limited=True,
                first_audio_ms=prepared.first_audio_ms,
            )
        )
        backend = GeneratedAudioFallbackBackend(
            live,
            None,
            self.create_resolver(),
            audio_output=FakeAudioOutput(),
        )

        first = backend.prepare_route("Ada", "First.")
        second = backend.prepare_route("Ada", "Second.")
        outcome = backend.play_route(first)

        self.assertIsInstance(first, LiveTTSRoute)
        self.assertIsInstance(second, LiveTTSRoute)
        self.assertEqual(first.first_audio_ms, 10.0)
        self.assertEqual(first.synthesis_ms, 5.0)
        self.assertEqual(outcome.first_audio_ms, 10.0)
        self.assertEqual(outcome.synthesis_ms, 5.0)
        self.assertEqual(outcome.cache_source, "fresh-generation")
        self.assertEqual(outcome.audio_source, "live:live-test")
        self.assertTrue(outcome.generation_limited)


if __name__ == "__main__":
    unittest.main()
