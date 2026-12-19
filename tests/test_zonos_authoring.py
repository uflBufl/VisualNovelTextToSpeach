import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from tests.bulk_generation_fixtures import SyntheticRenderer, queue_item, write_queue
from tests.pregeneration.job_fixtures import (
    FakeBackend,
    ambiguous_fixture,
    clean_wav_bytes,
)
from tests.story_fixtures import write_content
from tests.voice_manifest_fixtures import write_manifest
from vntts.authoring.cli import create_parser
from vntts.authoring.cli_generation import run_generation
from vntts.authoring.failure_repair import FailureRepairPolicy
from vntts.authoring.missing_voice_policy import (
    MissingVoicePolicy,
    generation_voice_configured,
)
from vntts.authoring.workbench import AuthoringWorkbenchError
from vntts.authoring.workspace_creation import _resume_run_config
from vntts.pregeneration.jobs.queue import PregenerationInputStore
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.pregeneration.jobs.voices import VoicePlanStore, _synthesis_controls
from vntts.pregeneration.playback.audition import (
    VoiceAuditionPreviewService,
    preview_identity,
)
from vntts.pregeneration.playback.coordinator import VoiceAuditionCoordinator
from vntts.reading.content.story_index import inspect_story_index
from vntts.settings import AppSettings
from vntts.speech.backends.zonos.model import ZONOS_MODEL_IDENTITY
from vntts.speech.offline_settings import resolve_pregeneration_settings
from vntts.speech.voice_candidate import VoiceCandidate
from vntts.voice_library import VoiceLibrary
from vntts.voices import (
    CharacterVoiceRegistry,
    default_voice_choice_id,
    remember_voice_binding,
)


class ZonosAuthoringTest(unittest.TestCase):
    def test_offline_settings_use_stable_profile_without_changing_live_settings(self):
        live = AppSettings(
            speech_backend="pocket-tts",
            offline_speech_backend="zonos3-mini",
            offline_tts_model="obsolete/model",
            offline_tts_profile="natural",
            tts_language="de",
        )
        offline = resolve_pregeneration_settings(live)
        self.assertEqual(offline.speech_backend, "zonos3-mini")
        self.assertEqual(offline.tts_profile, "stable")
        self.assertEqual(offline.tts_language, "English")
        self.assertEqual(live.tts_language, "de")
        self.assertIsNone(offline.tts_model)
        self.assertEqual(live.speech_backend, "pocket-tts")

    def test_preview_and_plan_identity_include_weights_and_implementation_revision(
        self,
    ):
        with TemporaryDirectory() as directory:
            _plan, group, _manifest = ambiguous_fixture(Path(directory))
            candidate = group.candidates[0]
            settings = AppSettings(speech_backend="zonos3-mini")

            def identity():
                return preview_identity(
                    candidate,
                    "Preview.",
                    backend="zonos3-mini",
                    model=None,
                    language="en",
                    profile="stable",
                )

            first = identity()
            controls = _synthesis_controls(settings)
            self.assertEqual(controls["model_identity"], ZONOS_MODEL_IDENTITY)
            with patch(
                "vntts.speech.backends.zonos.model.ZONOS_MODEL_IDENTITY",
                ZONOS_MODEL_IDENTITY + ":changed",
            ):
                self.assertNotEqual(identity(), first)
                self.assertNotEqual(_synthesis_controls(settings), controls)

    def test_warmup_and_reference_preview_reuse_one_offline_backend(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            settings = AppSettings(speech_backend="zonos3-mini", tts_profile="stable")
            plan = replace(
                plan,
                synthesis_backend="zonos3-mini",
                synthesis_model=settings.effective_tts_model,
            )
            backend = FakeBackend("zonos3-mini")
            factory = Mock(return_value=backend)
            service = VoiceAuditionPreviewService(
                root / "previews", backend_factory=factory
            )
            self.addCleanup(service.close)
            service.warmup(settings, cancel_event=Event())
            self.assertTrue(service.can_prefetch(plan))
            self.assertFalse(factory.call_args.kwargs["allow_download"])
            service.generate(plan, group, group.candidates[0].source_id)
            factory.assert_called_once()
            self.assertEqual(backend.requests[0].generation_profile, "stable")

    def test_automatic_narrator_preview_uses_native_voice_without_a_reference(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            candidate = VoiceCandidate(
                default_voice_choice_id,
                "Narrator",
                "ZONOS3-Mini default voice",
                (),
            )
            group = replace(group, character="Narrator", candidates=(candidate,))
            plan = replace(
                plan,
                voice_manifest=None,
                voice_manifest_sha256=None,
                synthesis_backend="zonos3-mini",
                synthesis_model=None,
                groups=(group,),
            )
            backend = FakeBackend("zonos3-mini")
            factory = Mock(return_value=backend)
            service = VoiceAuditionPreviewService(
                root / "previews", backend_factory=factory
            )
            self.addCleanup(service.close)
            preview = service.generate(plan, group, default_voice_choice_id)
            self.assertTrue(preview.path.is_file())
            self.assertEqual(backend.requests[0].voice, "Narrator")
            self.assertEqual(
                factory.call_args.args[1].resolve("Narrator").references, ()
            )

    def test_preview_coordinator_accepts_zonos_warmup(self):
        entered = Event()
        service = Mock()
        service.warmup.side_effect = lambda *_args, **_kwargs: entered.set()
        owner = VoiceAuditionCoordinator(service)
        self.addCleanup(owner.close)
        owner.session().warmup(AppSettings(speech_backend="zonos3-mini"))
        self.assertTrue(entered.wait(5))
        service.warmup.assert_called_once()

    def test_automatic_narrator_materializes_without_recordings_and_reaches_cli(self):
        from vntts.current_voice import CurrentVoiceSnapshot
        from vntts.generated_audio import GeneratedAudioLibrary
        from vntts.speech.backends.zonos.backend import ZONOS_ANNOUNCEMENT_PROFILE

        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_content(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("story",))
            plan = VoicePlanStore(jobs).create(
                job, AppSettings(speech_backend="zonos3-mini")
            )
            prepared = PregenerationInputStore(jobs).materialize(job, plan)
            registry = CharacterVoiceRegistry.from_file(prepared.voice_manifest)
            narrator = registry.resolve("Narrator")
            self.assertEqual(narrator.speaker, "ZONOS3-Mini default voice")
            self.assertEqual(narrator.references, ())
            self.assertGreater(prepared.ready_items, 0)
            self.assertTrue(
                generation_voice_configured("zonos3-mini", narrator.speaker, ())
            )
            self.assertFalse(generation_voice_configured("zonos3-mini", "alba", ()))
            arguments = create_parser().parse_args(
                [
                    "generate",
                    "--queue",
                    str(prepared.queue),
                    "--output",
                    str(root / "output"),
                    "--voice-manifest",
                    str(prepared.voice_manifest),
                    "--backend",
                    "zonos3-mini",
                    *(
                        arg
                        for role in prepared.narrator_fallback_roles
                        for arg in ("--narrator-fallback-role", role)
                    ),
                    "--speaker-announcements",
                    "all-speakers",
                    "--retries",
                    "0",
                ]
            )
            backend = SyntheticRenderer(diagnostics_backend="zonos3-mini")
            backend.name = "zonos3-mini"
            backend.model_identity = ZONOS_MODEL_IDENTITY
            factory = Mock(return_value=backend)
            result = run_generation(arguments, backend_factory=factory)
            self.assertIsNone(factory.call_args.kwargs["narrator_reference"])
            self.assertTrue(backend.requests)
            self.assertTrue(
                all(request.voice == "Narrator" for request in backend.requests)
            )
            library = GeneratedAudioLibrary(result.state)
            self.assertTrue(library.speaker_announcements)
            self.assertEqual(
                backend.requests[-1].generation_profile, ZONOS_ANNOUNCEMENT_PROFILE
            )
            announcement = next(iter(library.speaker_announcements.values()))
            voices = VoiceLibrary(root / "library")
            settings = AppSettings(offline_speech_backend="zonos3-mini")
            self.assertTrue(
                CurrentVoiceSnapshot.capture(voices, settings).matches(announcement)
            )
            voices.select("Narrator", route="voice", source_id="preset:marius")
            self.assertFalse(
                CurrentVoiceSnapshot.capture(voices, settings).matches(announcement)
            )

    def test_saved_cloned_narrator_keeps_its_recording_in_generation_inputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_content(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("story",))
            manifest = write_manifest(root / "voices", rhiannon=clean_wav_bytes())
            registry = CharacterVoiceRegistry.from_file(manifest)
            library = VoiceLibrary(root / "library")
            remember_voice_binding(library, registry, "Narrator", "character:rhiannon")
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(speech_backend="zonos3-mini"),
                manifest_path=manifest,
            )
            prepared = PregenerationInputStore(jobs).materialize(job, plan)
            narrator = CharacterVoiceRegistry.from_file(
                prepared.voice_manifest
            ).resolve("Narrator")
            self.assertEqual(narrator.speaker, "rhiannon-v1")
            self.assertTrue(narrator.references)
            self.assertEqual(narrator.references[0].read_bytes(), clean_wav_bytes())

    def test_explicit_missing_narrator_recording_does_not_silently_use_automatic_voice(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "voices.json"
            manifest.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Narrator",
                                "speaker": "chosen",
                                "references": ["missing.wav"],
                            }
                        ],
                    }
                )
            )
            queue = write_queue(
                root / "queue.jsonl", [queue_item("line", character="Narrator")]
            )
            arguments = create_parser().parse_args(
                [
                    "generate",
                    "--queue",
                    str(queue),
                    "--output",
                    str(root / "output"),
                    "--voice-manifest",
                    str(manifest),
                    "--backend",
                    "zonos3-mini",
                ]
            )
            factory = Mock()
            with self.assertRaisesRegex(RuntimeError, "Narrator voice.*no reference"):
                run_generation(arguments, backend_factory=factory)
            factory.assert_not_called()

    def test_workspace_config_pins_model_revision_and_stable_profile(self):
        config = _resume_run_config(
            "zonos3-mini", None, None, MissingVoicePolicy(), FailureRepairPolicy(), ()
        )
        self.assertEqual(config["model"], ZONOS_MODEL_IDENTITY)
        self.assertEqual(config["generation_profile"], "stable")
        with self.assertRaisesRegex(AuthoringWorkbenchError, "stable profile"):
            _resume_run_config(
                "zonos3-mini",
                None,
                "natural",
                MissingVoicePolicy(),
                FailureRepairPolicy(),
                (),
            )

    def test_cli_backend_sets_admit_zonos(self):
        for arguments in (
            [
                "generate",
                "--queue",
                "queue.jsonl",
                "--output",
                "output",
                "--voice-manifest",
                "voices.json",
            ],
            [
                "build-queue",
                "--story-index",
                "story.jsonl",
                "--voice-manifest",
                "voices.json",
                "--output",
                "queue.jsonl",
            ],
            [
                "preflight-queue",
                "--story-index",
                "story.jsonl",
                "--voice-manifest",
                "voices.json",
            ],
            ["create-workspace", "import"],
        ):
            with self.subTest(command=arguments[0]):
                self.assertEqual(
                    create_parser()
                    .parse_args([*arguments, "--backend", "zonos3-mini"])
                    .backend,
                    "zonos3-mini",
                )
