import hashlib
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from tests.pregeneration.job_fixtures import clean_wav_bytes
from vntts.reference_transcripts import (
    ReferenceTranscriber,
    _cache_path,
    choose_reference_text,
    resolve_candidate_transcript,
)
from vntts.speech.asr_model import PARAKEET_V3
from vntts.speech.voice_candidate import VoiceCandidate
from vntts.speech.worker.factories import RetainedWorkerRuntime
from vntts.speech.worker.protocol import _registry_from_document, _serialize_registry
from vntts.voice_library import VoiceBinding, VoiceLibrary
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
    registry_with_voice_library,
    remember_voice_binding,
    resolve_required_voice_reference,
)


class ReferenceTranscriptTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(
            patch(
                "vntts.reference_transcripts.get_local_data_directory",
                return_value=self.root,
            )
        )
        self.audio = clean_wav_bytes()
        self.candidate = VoiceCandidate(
            "character:voice",
            "Voice",
            "voice",
            (hashlib.sha256(self.audio).hexdigest(),),
            source_excerpts=("A little more time, please.",),
            first_reference_duration_seconds=2.0,
        )
        self.asr = Mock(spec=ReferenceTranscriber)
        self.asr.recognize.return_value = "Stop the train!"

    def test_cache_identity_changes_with_model(self):
        digest = hashlib.sha256(self.audio).hexdigest()
        current = _cache_path(digest)
        with patch(
            "vntts.reference_transcripts.PARAKEET_V3",
            replace(PARAKEET_V3, tree_sha256="f" * 64),
        ):
            self.assertNotEqual(_cache_path(digest), current)

    def test_subtitle_priority_and_truncated_dialogue(self):
        for subtitle, heard in (
            (
                "We cannot wait for Miss Vertin, can we?",
                "We can't wait for Miss Vertin can we",
            ),
            ("Take care, Themis!", "Take care, Temis"),
            ("I am here, Themis!", "I'm here, Temis"),
            (
                "We can take them to the hills and wait for rescue.",
                "We can take them to the hills and wait for rescue",
            ),
            ("A new beginning.", "A new beginning..."),
        ):
            with self.subTest(subtitle=subtitle):
                self.assertEqual(
                    choose_reference_text([subtitle], heard, 3.0), subtitle
                )
        for subtitle, heard, seconds in (
            ("She will arrive before the first train.", "No, I refuse!", 3),
            (
                "What if we stayed here and waited for the others?",
                "What if we stayed here?",
                2,
            ),
            ("Let us go now.", "Let us!", 0.6),
            ("Are you sure you have the right address?", "Ha!", 1.0),
        ):
            with self.subTest(subtitle=subtitle):
                self.assertEqual(
                    choose_reference_text([subtitle], heard, seconds), heard
                )

    def test_conflicting_subtitles_and_no_speech(self):
        alternatives = ("Why are you here?", "I remember.")
        self.assertEqual(
            choose_reference_text(alternatives, "I remember", 2), alternatives[1]
        )
        self.assertIsNone(choose_reference_text(alternatives, None, 2))
        self.assertIsNone(
            choose_reference_text(
                ("We must leave before the storm arrives.",), "…", 0.6
            )
        )
        self.assertEqual(choose_reference_text(("Hello!",), None, 1.5), "Hello!")

    def test_subtitle_matching_without_the_extractor(self):
        with patch(
            "vntts.reference_transcripts.extractor_available", return_value=False
        ):
            self.assertEqual(
                choose_reference_text(("Take care, Themis!",), "Take care, Temis", 3),
                "Take care, Themis!",
            )
            self.assertEqual(
                choose_reference_text(
                    ("She will arrive before the first train.",), "No, I refuse!", 3
                ),
                "No, I refuse!",
            )

    def test_skip_original_for_confirmed_story_or_user_text_including_clear(self):
        read = Mock()
        with patch(
            "vntts.games.reverse1999.reference_story.is_voiced_story_reference",
            return_value=True,
        ):
            for supplied in (None, "", "Edited words."):
                candidate = replace(self.candidate, reference_transcript=supplied)
                result = resolve_candidate_transcript(
                    candidate, read, transcriber=self.asr
                )
                self.assertEqual(
                    result.reference_transcript,
                    supplied if supplied is not None else candidate.source_excerpts[0],
                )
        read.assert_not_called()
        self.asr.recognize.assert_not_called()

    def test_raw_recognition_cached_across_deferred_and_saved_sources(self):
        read = Mock(return_value=self.audio)
        deferred = replace(self.candidate, reference_sha256s=())
        resolved = resolve_candidate_transcript(deferred, read, transcriber=self.asr)
        self.assertEqual(resolved.reference_transcript, "Stop the train!")
        corrected = replace(self.candidate, source_excerpts=("Stop the train.",))
        self.assertEqual(
            resolve_candidate_transcript(
                corrected, read, transcriber=self.asr
            ).reference_transcript,
            "Stop the train.",
        )
        read.assert_called_once()
        self.asr.recognize.assert_called_once()
        with self.assertRaisesRegex(ValueError, "changed"):
            resolve_candidate_transcript(
                replace(corrected, reference_sha256s=("a" * 64,)),
                read,
                transcriber=self.asr,
            )

    def test_missing_model_and_cancellation_do_not_poison_cache(self):
        event = Event()
        event.set()
        read = Mock(return_value=self.audio)
        self.assertIs(
            resolve_candidate_transcript(
                self.candidate, read, transcriber=self.asr, cancellation=event
            ),
            self.candidate,
        )
        read.assert_not_called()
        with patch("vntts.speech.asr_model.resolve_managed_asr_model") as resolver:
            from vntts.speech.asr_model import ManagedAsrModelError

            resolver.side_effect = ManagedAsrModelError("unavailable")
            result = resolve_candidate_transcript(self.candidate, read)
            self.assertEqual(
                result.reference_transcript, self.candidate.source_excerpts[0]
            )
        self.assertEqual(
            resolve_candidate_transcript(
                self.candidate, read, transcriber=self.asr
            ).reference_transcript,
            "Stop the train!",
        )

    def test_live_references_share_one_lazy_recognizer_for_different_recordings(self):
        library = VoiceLibrary(self.root / "library")
        for role, seconds in (("Guest", 2), ("Host", 3)):
            path = self.root / f"{role}.wav"
            path.write_bytes(clean_wav_bytes(seconds=seconds))
            registry = CharacterVoiceRegistry(
                [
                    CharacterVoice(
                        "Voice", "voice", reference=path, reference_root=self.root
                    )
                ]
            )
            remember_voice_binding(
                library,
                registry,
                role,
                "character:voice",
                source_excerpts=self.candidate.source_excerpts,
            )
        with (
            patch("vntts.speech.asr_model.resolve_managed_asr_model"),
            patch("vntts.speech.parakeet.ParakeetTranscriber") as parakeet,
        ):
            parakeet.return_value.return_value = "Stop the train!"
            live = registry_with_voice_library(
                CharacterVoiceRegistry(), library, backend="fish-s2-pro"
            )
            _serialize_registry(live)
            parakeet.assert_not_called()
            for role in ("Guest", "Host", "Guest"):
                restored = _registry_from_document(_serialize_registry(live, (role,)))
                self.assertEqual(
                    restored.resolve(role).reference_transcript, "Stop the train!"
                )
            parakeet.assert_called_once()
            self.assertEqual(parakeet.return_value.call_count, 2)

    def test_worker_recognizes_the_selected_recording_even_with_a_shared_name(self):
        def pending(seconds):
            path = self.root / f"{seconds}.wav"
            audio = clean_wav_bytes(seconds=seconds)
            path.write_bytes(audio)
            binding = VoiceBinding(
                "Voice",
                None,
                "voice",
                (hashlib.sha256(audio).hexdigest(),),
                None,
                {"evidence": {"source_excerpts": self.candidate.source_excerpts}},
            )
            return CharacterVoice(
                "Voice", "voice", path, pending_subtitles=(binding, self.asr)
            )

        original, alternate = pending(2), pending(3)
        live = CharacterVoiceRegistry([original])
        live.assignments["narrator"] = alternate
        self.asr.recognize.side_effect = ("Stop the train!", "Wait for me!")
        first = _serialize_registry(live, ("???",))
        self.asr.recognize.assert_called_once()
        self.assertIsNone(first["voices"][0]["reference_transcript"])
        self.assertEqual(
            first["assignments"]["narrator"]["reference_transcript"], "Stop the train!"
        )
        self.assertEqual(_serialize_registry(live, ("Unknown",)), first)
        warmed = _serialize_registry(live, ("Voice",))
        self.assertEqual(warmed["voices"][0]["reference_transcript"], "Wait for me!")
        self.assertEqual(warmed["assignments"], first["assignments"])
        self.assertEqual(_serialize_registry(live), warmed)
        live.assignments["narrator"] = replace(alternate, reference_transcript="")
        cleared = _serialize_registry(live, ("Narrator",))
        self.assertEqual(cleared["assignments"]["narrator"]["reference_transcript"], "")
        self.assertEqual(self.asr.recognize.call_count, 2)

    def test_live_worker_checks_only_requested_unresolved_library_voices(self):
        path = self.root / "sample.wav"
        path.write_bytes(self.audio)
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Voice", "voice", reference=path, reference_root=self.root)]
        )
        library = VoiceLibrary(self.root / "library")
        remember_voice_binding(
            library,
            registry,
            "Guest",
            "character:voice",
            source_excerpts=self.candidate.source_excerpts,
        )
        remember_voice_binding(
            library,
            registry,
            "Quiet",
            "character:voice",
            source_excerpts=self.candidate.source_excerpts,
            reference_transcript="",
        )
        with patch.object(
            ReferenceTranscriber, "recognize", return_value="Stop the train!"
        ) as asr:
            for backend in ("pocket-tts", "fish-s2-pro", "qwen-tts"):
                live = registry_with_voice_library(registry, library, backend=backend)
                _serialize_registry(live)
                _serialize_registry(live, ("Other",))
                self.assertIsNone(live.resolve("Quiet").conditioning_transcript)
                if backend == "pocket-tts":
                    self.assertIsNone(live.resolve("Guest").conditioning_transcript)
                    asr.assert_not_called()
                    continue
                runtime = RetainedWorkerRuntime(backend)
                configured = runtime._configuration_identity(live, {})
                restored = _registry_from_document(
                    _serialize_registry(live, ("Guest",))
                )
                self.assertEqual(runtime._configuration_identity(live, {}), configured)
                quiet = restored.resolve("Quiet")
                self.assertIsNone(quiet.reference_transcript)
                restored.assignments["narrator"] = quiet
                for role in ("Narrator", "Unknown"):
                    reference = resolve_required_voice_reference(
                        restored,
                        role,
                        None if backend == "fish-s2-pro" else quiet.reference,
                        backend_name=backend,
                        missing_message="Missing narrator",
                        use_registry_narrator=backend == "fish-s2-pro",
                    )
                    self.assertIs(reference.selected_voice, quiet)
                    self.assertIsNone(reference.transcript(restored))
                self.assertEqual(
                    restored.resolve("Guest").reference_transcript, "Stop the train!"
                )
                self.assertEqual(
                    live.resolve("Guest").conditioning_transcript, "Stop the train!"
                )
            asr.assert_called_once()
