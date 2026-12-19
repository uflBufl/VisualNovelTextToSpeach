import hashlib
import json
import os
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread, current_thread
from types import SimpleNamespace
from unittest.mock import patch

import soundfile
from PIL import Image
from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.voice_manifest import VoiceManifestError

from tests.pocket_model_fixtures import pocket_model_readiness
from tests.pregeneration.job_fixtures import clean_wav_bytes
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from tests.story_fixtures import write_content
from tests.symlink_support import symlink_or_skip
from tests.voice_manifest_fixtures import (
    write_conflicting_manifest,
    write_manifest,
    write_player_candidate_manifest,
)
from vntts.content_revision import reusable_file_signature
from vntts.pregeneration.jobs.queue import (
    PregenerationInputStore,
)
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.pregeneration.jobs.voices import (
    PLAYER_VOICE_CANDIDATES_FIELD,
    PregenerationVoiceCancelled,
    ReferenceRanking,
    VoiceDecisionStore,
    VoicePlanStore,
    _decision_key,
    _load_registry,
    _materialize_voice_catalog,
    _VoiceReferenceFacts,
    player_voice_catalog_is_current,
    validated_player_voice_candidates,
)
from vntts.pregeneration.playback.audition import VoiceAuditionPreviewService
from vntts.prepared_audio.catalog import PreparationCatalog
from vntts.reading.content.story_index import inspect_story_index
from vntts.settings import AppSettings
from vntts.speech.backends.fish.model import MODEL_GGUF
from vntts.speech.offline_settings import resolve_pregeneration_settings
from vntts.speech.voice_candidate import (
    PregenerationVoiceError,
    reference_duration_seconds,
)
from vntts.story_voice_references import consolidate_voice_references
from vntts.versioned_json import write_versioned_json
from vntts.voice_library import VoiceLibrary
from vntts.voices import (
    CharacterVoiceRegistry,
    read_voice_reference_bytes,
    remember_voice_binding,
    voice_binding_source_id,
)


class VoicePlanStoreTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(pocket_model_readiness(False))

    def test_nano_story_choices_exclude_short_first_clips(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            document = json.loads(manifest.read_text())
            voice = next(
                voice
                for voice in document["voices"]
                if voice["character"] == "Rhiannon"
            )
            short = manifest.parent / "short.wav"
            short.write_bytes(clean_wav_bytes(seconds=5.0))
            long = manifest.parent / "long.wav"
            long.write_bytes(clean_wav_bytes(seconds=5.000125))
            voice["references"] = [short.name, long.name]
            manifest.write_text(json.dumps(document))
            store = VoicePlanStore(jobs)

            def rhiannon(backend):
                plan = store.create(
                    job, AppSettings(speech_backend=backend), manifest_path=manifest
                )
                return next(
                    group for group in plan.groups if group.character == "Rhiannon"
                )

            self.assertEqual(rhiannon("moss-tts").source_id, "character:rhiannon")
            group = rhiannon("chatterbox-nano")
            self.assertEqual(group.route, "narrator")
            self.assertFalse(group.candidate_inventory)

            voice["references"].reverse()
            manifest.write_text(json.dumps(document))
            group = rhiannon("chatterbox-nano")
            self.assertEqual(group.source_id, "character:rhiannon")

    def test_apple_chatterbox_voice_plans_bind_the_mlx_model_identity(self):
        from vntts.pregeneration.jobs.voices import _synthesis_controls
        from vntts.speech.backends.chatterbox.mlx_host import MODEL_IDENTITY

        settings = AppSettings(speech_backend="chatterbox-nano")
        with patch(
            "vntts.speech.runtime.platform.uses_chatterbox_mlx", return_value=True
        ):
            controls = _synthesis_controls(settings)
            self.assertEqual(controls["model_identity"], MODEL_IDENTITY)
        with patch(
            "vntts.speech.runtime.platform.uses_chatterbox_mlx", return_value=False
        ):
            self.assertNotIn("model_identity", _synthesis_controls(settings))

    def test_failed_and_cancelled_plan_trace_restores_its_operation_context(self):
        from vntts.support import performance_operation_id

        for error, outcome in (
            (PregenerationVoiceError("failed"), "failed"),
            (PregenerationVoiceCancelled("cancelled"), "cancelled"),
        ):
            with self.subTest(outcome=outcome), TemporaryDirectory() as directory:
                job, jobs = self.create_fixture(Path(directory))
                store = VoicePlanStore(jobs)
                token = performance_operation_id.set("enclosing-operation")
                try:
                    with (
                        patch.object(store, "_create", side_effect=error),
                        patch(
                            "vntts.pregeneration.jobs.voices.record_background_operation"
                        ) as record,
                        self.assertRaises(type(error)),
                    ):
                        store.create(job, AppSettings())
                    self.assertEqual(
                        performance_operation_id.get(), "enclosing-operation"
                    )
                    self.assertEqual(record.call_args.args[2], outcome)
                    self.assertNotEqual(
                        record.call_args.kwargs["operation_id"], "enclosing-operation"
                    )
                finally:
                    performance_operation_id.reset(token)

    def test_player_catalog_policy_matches_backend_for_cache_and_direct_admission(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            for policy in ("transcript-bound", "audio-only"):
                manifest = write_player_candidate_manifest(
                    root / policy, job.story_index_sha256, admission_policy=policy
                )
                for backend in ("moss-tts", "qwen-tts", "pocket-tts"):
                    with self.subTest(policy=policy, backend=backend):
                        compatible = (policy == "audio-only") == (backend == "moss-tts")
                        self.assertEqual(
                            player_voice_catalog_is_current(
                                manifest, speech_backend=backend
                            ),
                            compatible,
                        )
                        if compatible:
                            _, variants = validated_player_voice_candidates(
                                manifest, speech_backend=backend
                            )
                            self.assertEqual(len(variants), 2)
                            continue
                        with self.assertRaisesRegex(
                            PregenerationVoiceError, "refreshing.*speech engine"
                        ):
                            validated_player_voice_candidates(
                                manifest, speech_backend=backend
                            )
                        with self.assertRaisesRegex(
                            PregenerationVoiceError, "refreshing.*speech engine"
                        ):
                            VoicePlanStore(jobs).create(
                                job,
                                AppSettings(speech_backend=backend),
                                manifest_path=manifest,
                            )

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_reference_duration_refuses_fifo_swap_and_recovers(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "reference.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
                audio.writeframes(b"\x00\x00" * 16_000)
            gate: RegularFileGate = {"path": path, "armed": True}
            with swap_at_acquisition(self, gate):
                self.assertIsNone(reference_duration_seconds(path))
            self.assertFalse(gate["armed"], "regular file must be swapped at open")
            self.assertEqual(reference_duration_seconds(path), 1.0)

    def test_registry_and_manifest_share_one_snapshot_and_recheck_final_bytes(self):
        for restore in (True, False):
            with self.subTest(restore=restore), TemporaryDirectory() as directory:
                manifest_path = write_manifest(Path(directory) / "voices")
                original = manifest_path.read_bytes()
                expected = json.loads(original)
                changed = json.loads(original)
                changed["voices"][0]["speaker"] = "unbound-speaker"
                replacement = json.dumps(changed).encode()
                from_file = CharacterVoiceRegistry.from_file
                from_document = CharacterVoiceRegistry.from_document

                def replace_during_parse(parse, *args):
                    manifest_path.write_bytes(replacement)
                    try:
                        return parse(*args)
                    finally:
                        if restore:
                            manifest_path.write_bytes(original)

                with (
                    patch.object(
                        CharacterVoiceRegistry,
                        "from_file",
                        side_effect=lambda path: replace_during_parse(from_file, path),
                    ),
                    patch.object(
                        CharacterVoiceRegistry,
                        "from_document",
                        side_effect=lambda document, path: replace_during_parse(
                            from_document, document, path
                        ),
                    ),
                ):
                    if not restore:
                        with self.assertRaisesRegex(
                            PregenerationVoiceError, "changed while they were read"
                        ):
                            _load_registry(manifest_path)
                        continue
                    registry, digest, document = _load_registry(manifest_path)

                self.assertEqual(document, expected)
                self.assertEqual(digest, hashlib.sha256(original).hexdigest())
                self.assertEqual(registry.resolve("Rhiannon").speaker, "rhiannon-v1")
                self.assertEqual(manifest_path.read_bytes(), original)

    def test_replan_reuses_catalog_metadata_but_rechecks_policy_and_evidence(
        self,
    ) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "voices", job.story_index_sha256
            )
            store = VoicePlanStore(jobs)
            settings = AppSettings(speech_backend="pocket-tts")
            first = store.create(job, settings, manifest_path=manifest)
            with (
                patch("vntts.pregeneration.jobs.voices._load_registry") as load,
                patch("vntts.pregeneration.jobs.voices.decode_json") as decode,
                patch(
                    "vntts.pregeneration.jobs.voices._validate_player_voice_variant"
                ) as validate,
            ):
                self.assertTrue(
                    player_voice_catalog_is_current(
                        manifest, speech_backend="pocket-tts", prepared_by=store
                    )
                )
                self.assertFalse(
                    player_voice_catalog_is_current(
                        manifest, speech_backend="moss-tts", prepared_by=store
                    )
                )
                again = store.create(job, settings, manifest_path=manifest)
                self.assertEqual(first.groups, again.groups)
                with self.assertRaisesRegex(PregenerationVoiceError, "refreshing"):
                    store.create(
                        job,
                        AppSettings(speech_backend="moss-tts"),
                        manifest_path=manifest,
                    )
                (manifest.parent / "report.json").write_text("{}")
                with self.assertRaisesRegex(PregenerationVoiceError, "report changed"):
                    store.create(job, settings, manifest_path=manifest)
                load.assert_not_called()
                decode.assert_not_called()
                validate.assert_not_called()

    def test_catalog_reuse_checks_manifest_bytes_and_reference_replacements(
        self,
    ) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            store = VoicePlanStore(jobs)
            settings = AppSettings()
            first = store.create(job, settings, manifest_path=manifest)
            stamp = manifest.stat()
            manifest.write_bytes(
                manifest.read_bytes().replace(b"rhiannon-v1", b"rhiannon-v2")
            )
            os.utime(manifest, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            with patch(
                "vntts.pregeneration.jobs.voices.reusable_file_signature",
                return_value=None,
            ):
                second = store.create(job, settings, manifest_path=manifest)
            self.assertNotEqual(
                first.voice_manifest_sha256, second.voice_manifest_sha256
            )
            self.assertEqual(
                second.groups,
                VoicePlanStore(jobs)
                .create(job, settings, manifest_path=manifest)
                .groups,
            )
            with (
                patch(
                    "vntts.pregeneration.jobs.voices.reusable_directory_signature",
                    return_value=None,
                ),
                patch("vntts.pregeneration.jobs.voices._load_registry") as load,
            ):
                self.assertEqual(
                    store.create(job, settings, manifest_path=manifest).groups,
                    second.groups,
                )
                load.assert_not_called()
            # Re-establish directory revisions, then redirect a previously valid entry.
            store.create(job, settings, manifest_path=manifest)
            reference = manifest.parent / "references" / "unrelated.wav"
            outside = root / "other.wav"
            reference.rename(outside)
            symlink_or_skip(reference, outside)
            with self.assertRaisesRegex(PregenerationVoiceError, "symlink"):
                store.create(job, settings, manifest_path=manifest)

    def test_reference_swap_during_admission_cannot_seed_next_replan(self) -> None:
        # A filesystem tick may cover both admission and the replacement,
        # even with a nonzero sub-millisecond component in the timestamp.
        with (
            TemporaryDirectory() as directory,
            patch(
                "vntts.pregeneration.jobs.voices.reusable_directory_signature",
                return_value=(1, 2, 0o40755, 4096, 1234567, 1234567),
            ),
        ):
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices").resolve()
            store = VoicePlanStore(jobs)
            reference = manifest.parent / "references" / "unrelated.wav"

            def swap_after_load(path: Path):
                result = _load_registry(path)
                outside = root / "outside.wav"
                reference.rename(outside)
                symlink_or_skip(reference, outside)
                return result

            with patch(
                "vntts.pregeneration.jobs.voices._load_registry",
                side_effect=swap_after_load,
            ):
                store._source_registry(manifest)
            with self.assertRaisesRegex(PregenerationVoiceError, "symlink"):
                store.create(job, AppSettings(), manifest_path=manifest)

    def test_voice_catalog_writes_each_reference_before_reading_the_next(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            registry = CharacterVoiceRegistry.from_file(write_manifest(root / "voices"))
            catalog_root = jobs.directory_for(job.job_id)
            reads = 0

            def read_reference(voice, reference):
                nonlocal reads
                reads += 1
                if reads == 2:
                    self.assertEqual(
                        len(list(catalog_root.glob(".voice-catalog-*/references/*"))),
                        1,
                    )
                return read_voice_reference_bytes(voice, reference)

            with patch(
                "vntts.pregeneration.jobs.voices.read_voice_reference_bytes",
                side_effect=read_reference,
            ):
                manifest = _materialize_voice_catalog(jobs, job, registry)

            self.assertEqual(reads, 3)
            self.assertEqual(
                len(CharacterVoiceRegistry.from_file(manifest).unique_voices()), 3
            )

    @pocket_model_readiness(True)
    def test_reopened_plan_reuses_reference_validation_for_catalog_and_ranking(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "voices", job.story_index_sha256
            )
            references = tuple((manifest.parent / "references").glob("*.wav"))
            self.assertTrue(references)
            if any(reusable_file_signature(path) is None for path in references):
                self.skipTest("Filesystem cannot safely reuse metadata-bound facts")
            library = VoiceLibrary(root / "library")
            first = VoicePlanStore(jobs, voice_library=library).create(
                job, AppSettings(), manifest_path=manifest
            )
            # The first saved binding also becomes part of the published catalog.
            VoicePlanStore(jobs, voice_library=library).create(
                job, AppSettings(), manifest_path=manifest
            )
            with patch(
                "vntts.pregeneration.jobs.voices.read_voice_reference_bytes",
                wraps=read_voice_reference_bytes,
            ) as read_reference:
                second = VoicePlanStore(jobs, voice_library=library).create(
                    job, AppSettings(), manifest_path=manifest
                )
            for reference in references:
                self.assertEqual(
                    sum(
                        call.args[1].resolve() == reference.resolve()
                        for call in read_reference.call_args_list
                    ),
                    1,
                    reference,
                )
            self.assertEqual(
                [group.group_id for group in second.groups],
                [group.group_id for group in first.groups],
            )
            durations = {}
            for reference in references:
                with wave.open(str(reference), "rb") as recording:
                    durations[sha256_file(reference)] = (
                        recording.getnframes() / recording.getframerate()
                    )
            for candidate in second.groups[0].candidate_inventory:
                if candidate.reference_sha256s:
                    self.assertEqual(
                        candidate.reference_duration_seconds,
                        sum(
                            durations[digest] for digest in candidate.reference_sha256s
                        ),
                    )

    @pocket_model_readiness(True)
    def test_app_managed_catalog_keeps_playable_references_without_bulk_reads(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "voices", job.story_index_sha256
            )
            references = tuple((manifest.parent / "references").glob("*.wav"))
            expected = {sha256_file(path): path for path in references}
            store = VoicePlanStore(jobs, voice_library=VoiceLibrary(root / "library"))
            with (
                patch(
                    "vntts.reference_selection.make_reference_selector",
                    return_value=lambda _character: ReferenceRanking(None, None),
                ),
                patch(
                    "vntts.pregeneration.jobs.voices.read_voice_reference_bytes",
                    side_effect=AssertionError("The plan reread the managed WAV"),
                ),
                patch(
                    "vntts.story_voice_references.sha256_file",
                    side_effect=AssertionError("The plan rehashed the managed WAV"),
                ),
            ):
                plan = store.create(
                    job, AppSettings(), manifest_path=manifest, managed_catalog=True
                )
            group = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            candidate = next(
                candidate
                for candidate in group.candidate_inventory
                if candidate.source_id == group.source_id
            )
            source = expected[candidate.reference_sha256s[0]]
            original = source.read_bytes()
            catalog_references = Path(plan.voice_manifest).parent / "references"
            for path in catalog_references.glob("*.wav"):
                self.assertTrue(path.samefile(expected[path.stem]))
            for path in references:
                path.unlink()
            preview = VoiceAuditionPreviewService(root / "auditions")
            self.addCleanup(preview.close)
            audio = preview.reference_audio(plan, group, candidate.source_id)
            self.assertIsNotNone(audio)
            self.assertEqual(audio.payload, original)
            inputs = PregenerationInputStore(jobs)
            first = inputs.materialize(job, plan)
            resumed_job = jobs.load(job.job_id)
            self.assertEqual(inputs.materialize(resumed_job, plan), first)

    @pocket_model_readiness(True)
    def test_voice_edit_only_replans_changed_role_and_keeps_old_catalog_playable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            registry = CharacterVoiceRegistry.from_file(manifest)
            library = VoiceLibrary(root / "library")
            library.select("Narrator", route="voice", source_id="preset:marius")
            remember_voice_binding(library, registry, "Rhiannon", "character:rhiannon")
            store = VoicePlanStore(jobs, voice_library=library)
            settings = AppSettings()
            first = store.create(job, settings, manifest_path=manifest)
            old_manifest = Path(first.voice_manifest)
            old_bytes = old_manifest.read_bytes()
            old_files = {
                path: (path.stat().st_ino, path.stat().st_mtime_ns, sha256_file(path))
                for path in (old_manifest.parent / "references").iterdir()
            }
            remember_voice_binding(library, registry, "Rhiannon", "character:centurion")
            with (
                patch.object(
                    store, "_resolve_group", wraps=store._resolve_group
                ) as resolve,
                patch("vntts.pregeneration.jobs.voices.stage_voice_reference") as stage,
                patch(
                    "vntts.pregeneration.jobs.voices.stage_managed_voice_reference"
                ) as link,
            ):
                changed = store.create(job, settings, manifest_path=manifest)
            self.assertEqual(resolve.call_count, 1)
            stage.assert_not_called()
            link.assert_not_called()
            self.assertNotEqual(first.voice_manifest, changed.voice_manifest)
            self.assertEqual(old_manifest.parent, Path(changed.voice_manifest).parent)
            self.assertEqual(old_manifest.read_bytes(), old_bytes)
            self.assertEqual(
                old_files,
                {
                    path: (
                        path.stat().st_ino,
                        path.stat().st_mtime_ns,
                        sha256_file(path),
                    )
                    for path in (old_manifest.parent / "references").iterdir()
                },
            )
            for before, after in zip(first.groups, changed.groups, strict=True):
                if before.character == "Rhiannon":
                    self.assertNotEqual(
                        before.reference_sha256s, after.reference_sha256s
                    )
                    self.assertEqual(after.source_character, "Centurion")
                else:
                    self.assertIs(before, after)
            fresh = VoicePlanStore(jobs, voice_library=library).create(
                job, settings, manifest_path=manifest
            )
            self.assertEqual(replace(changed, created_at=fresh.created_at), fresh)
            remember_voice_binding(library, registry, "Rhiannon", "character:rhiannon")
            with (
                patch("vntts.pregeneration.jobs.voices.write_voice_manifest") as write,
                patch("vntts.pregeneration.jobs.voices.staged_directory") as staging,
            ):
                restored = store.create(job, settings, manifest_path=manifest)
            write.assert_not_called()
            staging.assert_not_called()
            self.assertEqual(replace(restored, created_at=first.created_at), first)

    @pocket_model_readiness(True)
    def test_incremental_routes_match_fresh_after_shared_dependency_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            registry = CharacterVoiceRegistry.from_file(manifest)
            library = VoiceLibrary(root / "library")
            library.select("Narrator", route="voice", source_id="preset:marius")
            remember_voice_binding(library, registry, "Rhiannon", "character:rhiannon")
            settings = AppSettings()
            store = VoicePlanStore(jobs, voice_library=library)

            def compare(*, rematch=False):
                def plan(planner):
                    return planner.create(
                        job, settings, manifest_path=manifest, ignore_decisions=rematch
                    )

                warm = plan(store)
                fresh = plan(VoicePlanStore(jobs, voice_library=library))
                self.assertEqual(replace(warm, created_at=fresh.created_at), fresh)
                return {group.character: group for group in warm.groups}

            first = compare()
            library.select("Narrator", route="voice", source_id="preset:alba")
            changed = compare()
            self.assertNotEqual(
                first["Hotelier"].control_sha256, changed["Hotelier"].control_sha256
            )
            self.assertNotEqual(
                first["Rhiannon"].decision_context_sha256,
                changed["Rhiannon"].decision_context_sha256,
            )
            library.link_person("Rhiannon", "Hotelier")
            self.assertNotIn("Hotelier", compare())
            library.unlink_person("Hotelier")
            self.assertIn("Hotelier", compare())
            reference = manifest.parent / "references" / "rhiannon.wav"
            original = reference.stat()
            payload = reference.read_bytes()
            reference.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
            os.utime(reference, ns=(original.st_atime_ns, original.st_mtime_ns))
            external = compare()
            self.assertNotEqual(
                first["Rhiannon"].source_id, external["Rhiannon"].source_id
            )
            self.assertEqual(
                first["Rhiannon"].reference_sha256s,
                external["Rhiannon"].reference_sha256s,
            )
            rematched = compare(rematch=True)
            self.assertEqual(
                rematched["Rhiannon"].reference_sha256s, (sha256_file(reference),)
            )
            settings = AppSettings(speech_backend="moss-tts")
            self.assertNotEqual(
                rematched["Rhiannon"].control_sha256,
                compare()["Rhiannon"].control_sha256,
            )

    @pocket_model_readiness(True)
    def test_managed_replan_restores_missing_alternative_without_reranking(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "voices", job.story_index_sha256
            )
            library = VoiceLibrary(root / "library")
            library.select("Narrator", route="voice", source_id="preset:marius")
            registry = CharacterVoiceRegistry.from_file(manifest)
            remember_voice_binding(
                library, registry, "Rhiannon", "character:playercandidaterhiannon1"
            )
            store = VoicePlanStore(jobs, voice_library=library)

            def plan():
                return store.create(
                    job, AppSettings(), manifest_path=manifest, managed_catalog=True
                )

            initial = plan()
            unselected = next(
                item
                for item in library.alternatives("Rhiannon")
                if item.sha256 != library.binding("Rhiannon").source_sha256
            )
            unselected.path.unlink()
            with patch(
                "vntts.pregeneration.jobs.voices._candidate_inventory",
                side_effect=AssertionError("reranked"),
            ):
                second = plan()
            self.assertEqual(replace(initial, created_at=second.created_at), second)
            self.assertEqual(sha256_file(unselected.path), unselected.sha256)

    @pocket_model_readiness(True)
    def test_source_swap_during_routing_cannot_seed_next_plan(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            registry = CharacterVoiceRegistry.from_file(manifest)
            library = VoiceLibrary(root / "library")
            remember_voice_binding(library, registry, "Rhiannon", "character:rhiannon")
            store = VoicePlanStore(jobs, voice_library=library)
            reference = manifest.parent / "references" / "rhiannon.wav"
            original = reference.read_bytes()
            group_lines = store._group_selected_lines

            def swap(*args, **kwargs):
                reference.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
                return group_lines(*args, **kwargs)

            with (
                patch.object(store, "_group_selected_lines", side_effect=swap),
                self.assertRaisesRegex(PregenerationVoiceError, "changed while"),
            ):
                store.create(job, AppSettings(), manifest_path=manifest)
            self.assertEqual(store.saved_documents(), ())
            reference.write_bytes(original)
            plan = store.create(job, AppSettings(), manifest_path=manifest)
            self.assertEqual(
                next(g.source_id for g in plan.groups if g.character == "Rhiannon"),
                "character:rhiannon",
            )

    def test_catalog_versions_never_admit_a_replaced_recording(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            registry = CharacterVoiceRegistry.from_file(write_manifest(root / "voices"))
            first = _materialize_voice_catalog(jobs, job, registry)
            audio = (
                CharacterVoiceRegistry.from_file(first).unique_voices()[0].references[0]
            )
            replacement = root / "changed.wav"
            replacement.write_bytes(b"changed")
            replacement.replace(audio)
            voices = list(registry.unique_voices())
            voices[0] = replace(voices[0], source_character="Changed")
            with self.assertRaisesRegex(OSError, "Unexpected voice reference"):
                _materialize_voice_catalog(jobs, job, CharacterVoiceRegistry(voices))
            self.assertEqual(list(first.parent.glob("manifest*.json")), [first])

    def test_reference_facts_invalidate_changed_files_and_voice_roots(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            registry = CharacterVoiceRegistry.from_file(write_manifest(root / "voices"))
            voice = registry.unique_voices()[0]
            reference = voice.references[0]
            facts = _VoiceReferenceFacts()
            first = facts.reference(voice, reference)
            self.assertEqual(first[1], 1.0)
            with patch(
                "vntts.pregeneration.jobs.voices.read_voice_reference_bytes",
                wraps=read_voice_reference_bytes,
            ) as read_reference:
                self.assertEqual(facts.reference(voice, reference), first)
            self.assertEqual(
                read_reference.call_count,
                int(reusable_file_signature(reference) is None),
            )
            original_stat = reference.stat()
            payload = reference.read_bytes()
            reference.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
            os.utime(
                reference, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns)
            )
            # A fresh planning attempt must recheck even restored timestamps.
            refreshed = _VoiceReferenceFacts().reference(voice, reference)
            self.assertNotEqual(first[0], refreshed[0])
            if os.name != "nt":
                self.assertEqual(facts.reference(voice, reference), refreshed)
            with self.assertRaisesRegex(
                VoiceManifestError, "within the manifest directory"
            ):
                facts.reference(
                    replace(voice, reference_root=root / "unrelated"), reference
                )
            alias = voice.reference_root / "alias"
            symlink_or_skip(alias, reference.parent, target_is_directory=True)
            with self.assertRaisesRegex(VoiceManifestError, "symlink"):
                facts.reference(voice, alias / reference.name)

    def test_reference_facts_rehash_when_metadata_cannot_guard_reuse(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            registry = CharacterVoiceRegistry.from_file(write_manifest(root / "voices"))
            voice = registry.unique_voices()[0]
            reference = voice.references[0]
            original_stat = reference.stat()
            facts = _VoiceReferenceFacts()
            with patch(
                "vntts.pregeneration.jobs.voices.reusable_file_signature",
                return_value=None,
            ):
                first = facts.reference(voice, reference)
                payload = reference.read_bytes()
                reference.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
                os.utime(
                    reference, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns)
                )
                second = facts.reference(voice, reference)
            self.assertNotEqual(first[0], second[0])

    def test_unowned_reference_facts_stream_and_catalog_keeps_owned_admission(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            registry = CharacterVoiceRegistry.from_file(write_manifest(root / "voices"))
            registry = CharacterVoiceRegistry(
                [
                    replace(voice, reference_root=None)
                    for voice in registry.unique_voices()
                ]
            )
            voice = registry.unique_voices()[0]
            facts = _VoiceReferenceFacts()
            with patch(
                "vntts.pregeneration.jobs.voices.read_voice_reference_bytes",
                side_effect=AssertionError("Unowned facts must keep streaming"),
            ):
                self.assertEqual(facts.reference(voice, voice.references[0])[1], 1.0)
            _materialize_voice_catalog(jobs, job, registry)
            with patch.object(
                facts,
                "reference",
                side_effect=AssertionError(
                    "Unowned facts cannot admit catalog references"
                ),
            ):
                _materialize_voice_catalog(jobs, job, registry, reference_facts=facts)

    def test_voice_catalogs_share_references_and_relink_legacy_copies(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            other_job = replace(job, job_id="a" * 24)
            registry = CharacterVoiceRegistry.from_file(write_manifest(root / "voices"))
            first = _materialize_voice_catalog(jobs, job, registry)
            second = _materialize_voice_catalog(jobs, other_job, registry)
            first_document = first.read_bytes()
            second_document = second.read_bytes()
            first_registry = CharacterVoiceRegistry.from_file(first)
            second_registry = CharacterVoiceRegistry.from_file(second)

            for voice in first_registry.unique_voices():
                first_reference = voice.references[0]
                second_reference = second_registry.resolve(voice.character).references[
                    0
                ]
                payload = first_reference.read_bytes()
                digest = hashlib.sha256(payload).hexdigest()
                self.assertEqual(second_reference.read_bytes(), payload)
                self.assertEqual(
                    first_reference.relative_to(first.parent.resolve()).as_posix(),
                    f"references/{digest}.wav",
                )
                self.assertTrue(os.path.samefile(first_reference, second_reference))

            legacy = first_registry.unique_voices()[0].references[0]
            payload = legacy.read_bytes()
            replacement = legacy.with_suffix(".legacy")
            replacement.write_bytes(payload)
            os.replace(replacement, legacy)
            shared = second_registry.resolve(
                first_registry.unique_voices()[0].character
            ).references[0]
            self.assertFalse(os.path.samefile(legacy, shared))

            corrupt = first_registry.unique_voices()[1].references[0]
            corrupt_bytes = corrupt.read_bytes() + b"changed"
            replacement.write_bytes(corrupt_bytes)
            os.replace(replacement, corrupt)

            consolidate_voice_references(jobs.root, apply=True)
            self.assertTrue(os.path.samefile(legacy, shared))
            self.assertEqual(corrupt.read_bytes(), corrupt_bytes)
            self.assertEqual(legacy.read_bytes(), payload)
            self.assertEqual(first.read_bytes(), first_document)
            self.assertEqual(second.read_bytes(), second_document)
            self.assertEqual(
                CharacterVoiceRegistry.from_file(first).resolve("Rhiannon").speaker,
                "rhiannon-v1",
            )

    def test_existing_voice_catalog_rechecks_sources_without_rewriting_references(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            registry = CharacterVoiceRegistry.from_file(write_manifest(root / "voices"))
            manifest = _materialize_voice_catalog(jobs, job, registry)
            with (
                patch(
                    "vntts.pregeneration.jobs.voices.read_voice_reference_bytes",
                    wraps=read_voice_reference_bytes,
                ) as read_reference,
                patch.object(Path, "write_bytes") as write_bytes,
            ):
                reused = _materialize_voice_catalog(jobs, job, registry)
            self.assertEqual(reused, manifest)
            self.assertEqual(read_reference.call_count, 3)
            write_bytes.assert_not_called()
            self.assertEqual(
                list(jobs.directory_for(job.job_id).glob(".voice-catalog-*")), []
            )

            reference = registry.unique_voices()[0].references[0]
            changed = reference.read_bytes() + b"changed"
            reference.write_bytes(changed)
            refreshed = _materialize_voice_catalog(jobs, job, registry)
            self.assertNotEqual(refreshed, manifest)
            self.assertTrue(manifest.is_file())
            changed_checksum = hashlib.sha256(changed).hexdigest()
            self.assertEqual(
                (
                    refreshed.parent / "references" / f"{changed_checksum}.wav"
                ).read_bytes(),
                changed,
            )

    def test_changed_reference_during_catalog_refresh_prevents_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            registry = CharacterVoiceRegistry.from_file(write_manifest(root / "voices"))
            manifest = _materialize_voice_catalog(jobs, job, registry)
            reference = registry.unique_voices()[0].references[0]
            reference.write_bytes(reference.read_bytes() + b"changed")
            reads = 0

            def change_after_fingerprint(voice, path):
                nonlocal reads
                reads += 1
                payload = read_voice_reference_bytes(voice, path)
                if reads == 3:
                    reference.write_bytes(reference.read_bytes() + b"changed again")
                return payload

            with (
                patch(
                    "vntts.pregeneration.jobs.voices.read_voice_reference_bytes",
                    side_effect=change_after_fingerprint,
                ),
                self.assertRaisesRegex(PregenerationVoiceError, "changed while"),
            ):
                _materialize_voice_catalog(
                    jobs, job, registry, reference_facts=_VoiceReferenceFacts()
                )
            self.assertEqual(
                list(
                    jobs.directory_for(job.job_id).glob("voice-catalog/manifest-*.json")
                ),
                [manifest],
            )
            self.assertEqual(
                list(jobs.directory_for(job.job_id).glob(".voice-catalog-*")), []
            )

    def test_cancellation_during_catalog_read_prevents_publication(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            registry = CharacterVoiceRegistry.from_file(write_manifest(root / "voices"))
            cancellation = Event()

            def cancel_after_read(voice, reference):
                payload = read_voice_reference_bytes(voice, reference)
                cancellation.set()
                return payload

            with (
                patch(
                    "vntts.pregeneration.jobs.voices.read_voice_reference_bytes",
                    side_effect=cancel_after_read,
                ),
                self.assertRaises(PregenerationVoiceCancelled),
            ):
                _materialize_voice_catalog(
                    jobs, job, registry, cancellation=cancellation
                )

            catalog_root = jobs.directory_for(job.job_id)
            self.assertEqual(list(catalog_root.glob("voice-catalog*")), [])
            self.assertEqual(list(catalog_root.glob(".voice-catalog-*")), [])

    @pocket_model_readiness(True)
    def test_automatic_reference_choices_preserve_display_excerpts(self):
        for qualified in (False, True):
            with self.subTest(qualified=qualified), TemporaryDirectory() as directory:
                root = Path(directory)
                job, jobs = self.create_fixture(root)
                manifest = write_player_candidate_manifest(
                    root / "voices", job.story_index_sha256
                )
                library = VoiceLibrary(root / "library")

                def qualify(plan):
                    group = next(
                        value for value in plan.groups if value.character == "Rhiannon"
                    )
                    return {group.group_id: group.candidates[-1].source_id}

                plan = VoicePlanStore(jobs, voice_library=library).create(
                    job,
                    AppSettings(),
                    manifest_path=manifest,
                    reference_qualifier=qualify if qualified else None,
                )
                group = next(
                    value for value in plan.groups if value.character == "Rhiannon"
                )
                candidate = next(
                    value
                    for value in group.candidates
                    if value.source_id == group.source_id
                )
                self.assertTrue(candidate.source_excerpts)
                self.assertIsNone(candidate.reference_transcript)
                binding = VoiceLibrary(library.root).binding(group.character)
                self.assertEqual(binding.source_sha256s, candidate.reference_sha256s)
                evidence = binding.provenance["evidence"]
                self.assertEqual(
                    evidence["source_excerpts"], list(candidate.source_excerpts)
                )
                self.assertNotIn("reference_transcript", evidence)

    @pocket_model_readiness(True)
    def test_planning_persists_one_automatic_voice_binding(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            for reference in ("rhiannon.wav", "centurion.wav"):
                with wave.open(
                    str(manifest.parent / "references" / reference), "wb"
                ) as audio:
                    audio.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
                    audio.writeframes(b"\x00\x00" * 24_000)
            library = VoiceLibrary(root / "library")
            planner = VoicePlanStore(jobs, voice_library=library)

            first = planner.create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )
            first_group = next(
                group for group in first.groups if group.character == "Rhiannon"
            )
            binding = library.binding("Rhiannon")
            with (
                patch(
                    "vntts.pregeneration.jobs.voices.record_background_operation"
                ) as record,
                patch.object(
                    library,
                    "_discovery_payload",
                    side_effect=AssertionError(
                        "Reopening re-imported a known reference"
                    ),
                ),
            ):
                second = planner.create(
                    job,
                    AppSettings(),
                    manifest_path=manifest,
                )
            routing = next(
                call
                for call in record.call_args_list
                if call.args[0] == "pregeneration-voice-plan-routing"
            )
            self.assertEqual(routing.kwargs["registry_builds"], 0)
            self.assertEqual(routing.kwargs["cache_misses"], 0)
            self.assertEqual(routing.kwargs["cache_hits"], len(second.groups))
            second_group = next(
                group for group in second.groups if group.character == "Rhiannon"
            )

            self.assertEqual(binding.route, "voice")
            self.assertEqual(library.binding("Rhiannon"), binding)
            self.assertEqual(second_group.group_id, first_group.group_id)

    @pocket_model_readiness(True)
    def test_planning_discards_obsolete_automatic_narrator_fallback(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            for reference in ("rhiannon.wav", "centurion.wav"):
                with wave.open(
                    str(manifest.parent / "references" / reference), "wb"
                ) as audio:
                    audio.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
                    audio.writeframes(b"\x00\x00" * 24_000)
            library = VoiceLibrary(root / "library")
            library.select("Rhiannon", route="narrator", method="automatic")

            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )

            rhiannon = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            self.assertEqual(rhiannon.route, "voice")
            self.assertEqual(library.binding("Rhiannon").route, "voice")

    def create_fixture(self, root):
        content = inspect_story_index(write_content(root / "content"))
        jobs = PregenerationJobStore(root / "jobs")
        job = jobs.create_or_resume(content, ("story",))
        return job, jobs

    @pocket_model_readiness(True)
    def test_voice_plan_correlates_phase_timings_with_one_operation(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            with patch(
                "vntts.pregeneration.jobs.voices.record_background_operation"
            ) as record:
                VoicePlanStore(jobs).create(
                    job,
                    AppSettings(),
                    manifest_path=write_manifest(root / "voices"),
                )

            self.assertTrue(
                all(
                    call.args[1] >= 0 and call.kwargs["cpu_ms"] >= 0
                    for call in record.call_args_list
                )
            )
            self.assertEqual(
                len({call.kwargs["operation_id"] for call in record.call_args_list}), 1
            )
            self.assertTrue(record.call_args_list[0].kwargs["operation_id"])

    def test_self_service_preserves_selected_backend_and_normalizes_profile(self):
        with patch(
            "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
            return_value=False,
        ):
            unsupported_moss = resolve_pregeneration_settings(
                AppSettings(
                    speech_backend="moss-tts",
                    tts_model="local-moss",
                    tts_profile="stable",
                ),
            )
        invalid_profile = resolve_pregeneration_settings(
            AppSettings(speech_backend="coqui-xtts", tts_profile="obsolete"),
        )

        self.assertEqual(unsupported_moss.speech_backend, "moss-tts")
        self.assertEqual(unsupported_moss.tts_model, "local-moss")
        self.assertEqual(unsupported_moss.tts_profile, "stable")
        self.assertEqual(invalid_profile.speech_backend, "coqui-xtts")
        self.assertEqual(invalid_profile.tts_profile, "stable")

    @patch("vntts.speech.runtime.platform.sys", SimpleNamespace(platform="darwin"))
    def test_self_service_uses_fish_profile_for_selected_offline_engine(self):
        settings = resolve_pregeneration_settings(
            AppSettings(
                offline_speech_backend="fish-s2-pro",
                offline_tts_model="obsolete-model",
                offline_tts_profile="expressive",
            )
        )
        self.assertEqual(settings.speech_backend, "fish-s2-pro")
        self.assertIsNone(settings.effective_tts_model)
        self.assertEqual(settings.tts_profile, "stable")

    @patch("vntts.speech.runtime.platform.sys", SimpleNamespace(platform="darwin"))
    def test_fish_voice_plan_pins_model_for_reuse_and_generation(self):
        from vntts.pregeneration.jobs.queue import _generation_controls_match
        from vntts.speech.backends.fish.model import (
            MODEL_4BIT_IDENTITY,
            MODEL_4BIT_REPO,
            MODEL_IDENTITY,
        )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            for model, identity in (
                (None, MODEL_IDENTITY),
                (MODEL_4BIT_REPO, MODEL_4BIT_IDENTITY),
            ):
                with self.subTest(model=model):
                    settings = resolve_pregeneration_settings(
                        AppSettings(
                            offline_speech_backend="fish-s2-pro",
                            offline_tts_model=model,
                        )
                    )
                    plan = VoicePlanStore(jobs).create(
                        job, settings, manifest_path=manifest
                    )
                    self.assertEqual(plan.synthesis_model, identity)
                    controls = {
                        "provider": "fish-s2-pro",
                        "generation_profile": "stable",
                        "model": identity,
                    }
                    self.assertTrue(_generation_controls_match(controls, plan))
                    controls["model"] = "older-fish-model"
                    self.assertFalse(_generation_controls_match(controls, plan))

    def test_self_service_drops_mlx_model_when_openmoss_is_required(self):
        with patch(
            "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
            return_value=True,
        ):
            settings = resolve_pregeneration_settings(
                AppSettings(
                    speech_backend="moss-tts",
                    tts_model="shraey/MOSS-TTS-Local-Transformer-v1.5-MLX-int8",
                )
            )

        self.assertEqual(settings.speech_backend, "moss-tts")
        self.assertIsNone(settings.tts_model)

    @pocket_model_readiness(True)
    def test_metadata_does_not_change_voice_groups_or_selection(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_conflicting_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            planner = VoicePlanStore(jobs, voice_library=library)
            settings = AppSettings()
            original = planner.create(job, settings, manifest_path=manifest)
            original_group = next(
                group for group in original.groups if group.character == "Rhiannon"
            )
            self.assertNotIn("age", original_group.to_document())
            path = Path(job.story_index)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            first = next(row for row in rows if row.get("line_id") == "line:rhiannon:1")
            second = next(
                row for row in rows if row.get("line_id") == "line:rhiannon:2"
            )
            first.update(source_bank="other.bnk", source_voice_id="audio-1")
            second["source_voice_id"] = "audio-2"
            for different_portrait in (False, True):
                if different_portrait:
                    second["portrait"] = 11
                path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
                changed_job = replace(job, story_index_sha256=sha256_file(path))
                plan = planner.create(changed_job, settings, manifest_path=manifest)
                groups = [
                    group for group in plan.groups if group.character == "Rhiannon"
                ]
                self.assertEqual(len(groups), 1)
                self.assertEqual(
                    plan.generation_line_count, original.generation_line_count
                )
                group = groups[0]
                self.assertEqual(group.group_id, original_group.group_id)
                self.assertEqual(group.line_ids, original_group.line_ids)
                self.assertIsNone(group.source_bank)
                self.assertIsNone(group.source_voice_id)
                self.assertEqual(group.candidates, original_group.candidates)
                self.assertEqual(group.source_id, original_group.source_id)
                self.assertEqual(
                    group.decision_context_sha256,
                    original_group.decision_context_sha256,
                )
            decisions = VoiceDecisionStore(
                root / "decisions.json",
                voice_library=library,
            )
            chosen = original_group.candidates[-1]
            decisions.remember(original_group, chosen.source_id)
            saved = VoicePlanStore(
                jobs,
                decisions=decisions,
                voice_library=library,
            ).create(changed_job, settings, manifest_path=manifest)
            saved_group = next(
                group for group in saved.groups if group.character == "Rhiannon"
            )
            self.assertEqual(saved_group.route, "voice")
            self.assertEqual(saved_group.resolution, "saved-voice-assignment")
            self.assertEqual(
                library.binding("Rhiannon").source_sha256s,
                chosen.reference_sha256s,
            )

    @pocket_model_readiness(True)
    def test_voice_plan_preserves_person_link_suggestions_without_linking(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            path = Path(job.story_index)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                match row.get("line_id"):
                    case "line:original":
                        row["source_voice_id"] = "r-10"
                    case "line:rhiannon:1":
                        row["voice_character"] = "Aderyn"
                        row["source_voice_id"] = "a-10"
                    case "line:rhiannon:2":
                        row["portrait"] = 11
                        row["source_voice_id"] = "r-11"
                    case "line:unknown":
                        row["speaker"] = "Aderyn"
                        row["voice_character"] = "Aderyn"
                        row["portrait"] = 11
                        row["source_bank"] = "rhiannon.bnk"
                        row["source_voice_id"] = "a-11"
                    case "line:unattributed":
                        row["speaker"] = "Rhiannon"
                        row["voice_character"] = "Rhiannon"
                        row["portrait"] = 10
                        row["source_bank"] = "rhiannon.bnk"
                        row["source_voice_id"] = "r-10"
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            job = replace(job, story_index_sha256=sha256_file(path))
            library = VoiceLibrary(root / "library")
            manifest = write_manifest(root / "voices")
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )

            self.assertEqual(len(plan.person_link_suggestions), 1)
            suggestion = plan.person_link_suggestions[0]
            self.assertEqual(
                (suggestion.left_role, suggestion.right_role), ("Aderyn", "Rhiannon")
            )
            self.assertEqual(suggestion.shared_portraits, ("10", "11"))
            self.assertEqual(suggestion.shared_source_banks, ("rhiannon.bnk",))
            self.assertEqual(
                plan.to_document()["person_link_suggestions"],
                [suggestion.to_document()],
            )
            self.assertEqual(library.canonical_role("Aderyn"), "Aderyn")
            library.link_person("Rhiannon", "Aderyn")
            linked = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )
            self.assertEqual(linked.person_link_suggestions, ())

    @pocket_model_readiness(True)
    def test_source_audio_is_excluded_and_lines_are_grouped_by_character(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")

            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )

            self.assertEqual(plan.generation_line_count, 4)
            self.assertEqual(len(plan.groups), 3)
            rhiannon = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            self.assertEqual(
                rhiannon.line_ids,
                ("line:rhiannon:1", "line:rhiannon:2"),
            )
            self.assertEqual(rhiannon.route, "voice")
            self.assertEqual(rhiannon.resolution, "known-character-voice")
            self.assertEqual(rhiannon.source_character, "Rhiannon")
            self.assertEqual(len(rhiannon.candidates), 1)
            self.assertEqual(
                rhiannon.candidates[0].source_id,
                "character:rhiannon",
            )
            self.assertEqual(
                rhiannon.candidates[0].reference_sha256s,
                rhiannon.reference_sha256s,
            )
            self.assertEqual(rhiannon.portrait, "10")
            self.assertEqual(
                rhiannon.sample_text,
                "This is the most useful preview sentence for my voice.",
            )
            self.assertEqual(rhiannon.alternate_sample_text, "Short.")
            self.assertNotIn("line:original", rhiannon.line_ids)
            self.assertTrue(jobs.catalog.has_plan(job.job_id))

    @pocket_model_readiness(True)
    def test_audition_samples_use_dialogue_and_preserve_story_cues(self):
        for dialogue in ("*whimper* ... Doris ...", "*gurgle*"):
            with self.subTest(dialogue=dialogue), TemporaryDirectory() as directory:
                root = Path(directory)
                path = write_content(root / "content")
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                for row in rows:
                    if row.get("line_id") == "line:rhiannon:1":
                        row["text"] = "*whimper*"
                    elif row.get("line_id") == "line:rhiannon:2":
                        row["text"] = dialogue
                canonical = "\n".join(json.dumps(row) for row in rows) + "\n"
                path.write_text(canonical)
                jobs = PregenerationJobStore(root / "jobs")
                job = jobs.create_or_resume(inspect_story_index(path), ("story",))

                plan = VoicePlanStore(jobs).create(
                    job, AppSettings(), manifest_path=write_manifest(root / "voices")
                )

                group = next(
                    group for group in plan.groups if group.character == "Rhiannon"
                )
                self.assertEqual(
                    group.sample_text,
                    "... Doris..." if "Doris" in dialogue else "Voice preview.",
                )
                self.assertIsNone(group.alternate_sample_text)
                self.assertEqual(group.line_ids, ("line:rhiannon:1", "line:rhiannon:2"))
                self.assertEqual(path.read_text(), canonical)
                self.assertEqual(Path(job.story_index).read_text(), canonical)

    @pocket_model_readiness(True)
    def test_explicit_person_link_groups_story_names_without_portrait_inference(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = write_content(root / "content")
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            next(row for row in rows if row.get("line_id") == "line:rhiannon:1")[
                "voice_character"
            ] = "Aderyn"
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            content = inspect_story_index(path)
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("story",))
            library = VoiceLibrary(root / "library")
            manifest = write_manifest(root / "voices")
            registry = CharacterVoiceRegistry.from_file(manifest)
            remember_voice_binding(library, registry, "Rhiannon", "character:rhiannon")
            library.discover(
                "Aderyn",
                manifest.parent / "references" / "centurion.wav",
                bind_if_missing=True,
            )
            library.link_person("Rhiannon", "Aderyn")

            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )

            groups = [value for value in plan.groups if value.character == "Rhiannon"]
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0].routing_role, "Rhiannon")
            self.assertEqual(groups[0].source_id, "character:rhiannon")
            self.assertEqual(
                set(groups[0].line_ids), {"line:rhiannon:1", "line:rhiannon:2"}
            )
            archived = next(
                binding
                for binding in library.archived_bindings("Rhiannon")
                if binding.variant_key == "story-name:aderyn"
            )
            self.assertIn(
                voice_binding_source_id(archived),
                {candidate.source_id for candidate in groups[0].candidate_inventory},
            )
            self.assertNotEqual(groups[0].source_id, voice_binding_source_id(archived))

            library.clear("Rhiannon")
            manifest_document = json.loads(manifest.read_text(encoding="utf-8"))
            manifest_document["voices"] = [
                voice
                for voice in manifest_document["voices"]
                if voice["character"] != "Rhiannon"
            ]
            manifest.write_text(json.dumps(manifest_document), encoding="utf-8")
            no_canonical_reference = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )
            aderyn = next(
                group
                for group in no_canonical_reference.groups
                if group.routing_role == "Rhiannon"
            )
            self.assertEqual(aderyn.route, "needs-audition")
            self.assertEqual(aderyn.resolution, "linked-reference-needs-preview")
            self.assertNotEqual(aderyn.source_id, voice_binding_source_id(archived))

    @pocket_model_readiness(True)
    def test_linked_names_share_reference_inventory_and_inherit_selected_voice(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = write_content(root / "content")
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            next(row for row in rows if row.get("line_id") == "line:rhiannon:1")[
                "voice_character"
            ] = "Aderyn"
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            content = inspect_story_index(path)
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("story",))
            manifest = write_player_candidate_manifest(
                root / "player-voices", job.story_index_sha256
            )
            document = json.loads(manifest.read_text(encoding="utf-8"))
            document[PLAYER_VOICE_CANDIDATES_FIELD]["variants"][1]["character"] = (
                "Aderyn"
            )
            manifest.write_text(json.dumps(document), encoding="utf-8")
            library = VoiceLibrary(root / "library")
            library.link_person("Rhiannon", "Aderyn")

            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )

            groups = {
                group.routing_role: group
                for group in plan.groups
                if group.character == "Rhiannon"
            }
            self.assertEqual(set(groups), {"Rhiannon"})
            self.assertEqual(
                set(groups["Rhiannon"].line_ids), {"line:rhiannon:1", "line:rhiannon:2"}
            )
            self.assertEqual(
                {
                    candidate.source_id
                    for candidate in groups["Rhiannon"].candidate_inventory
                },
                {
                    "character:playercandidaterhiannon1",
                    "character:playercandidaterhiannon2",
                },
            )

            library.clear("Rhiannon")
            document[PLAYER_VOICE_CANDIDATES_FIELD]["variants"] = [
                document[PLAYER_VOICE_CANDIDATES_FIELD]["variants"][1]
            ]
            manifest.write_text(json.dumps(document), encoding="utf-8")
            alias_only = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )
            aderyn = next(
                group for group in alias_only.groups if group.routing_role == "Rhiannon"
            )
            self.assertEqual(aderyn.route, "needs-audition")
            self.assertEqual(aderyn.resolution, "linked-reference-needs-preview")

    @pocket_model_readiness(True)
    def test_link_during_grouping_refreshes_alias_candidate_inventory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "voices", job.story_index_sha256
            )
            document = json.loads(manifest.read_text(encoding="utf-8"))
            document[PLAYER_VOICE_CANDIDATES_FIELD]["variants"][1]["character"] = (
                "Aderyn"
            )
            manifest.write_text(json.dumps(document), encoding="utf-8")
            library = VoiceLibrary(root / "library")
            store = VoicePlanStore(jobs, voice_library=library)
            group_lines = store._group_selected_lines

            def link_before_grouping(*args, **kwargs):
                library.link_person("Aderyn", "Rhiannon")
                return group_lines(*args, **kwargs)

            with patch.object(
                store, "_group_selected_lines", side_effect=link_before_grouping
            ):
                plan = store.create(
                    job,
                    AppSettings(),
                    manifest_path=manifest,
                )
            group = next(group for group in plan.groups if group.character == "Aderyn")
            self.assertEqual(
                {candidate.source_id for candidate in group.candidate_inventory},
                {
                    "character:playercandidaterhiannon1",
                    "character:playercandidaterhiannon2",
                },
            )

    def test_missing_named_role_and_unattributed_role_use_narrator_without_review(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )

            hotelier = next(
                group for group in plan.groups if group.character == "Hotelier"
            )
            unknown = next(
                group for group in plan.groups if group.character == "Narrator"
            )
            self.assertEqual(hotelier.route, "narrator")
            self.assertEqual(hotelier.resolution, "automatic-narrator-fallback")
            self.assertEqual(unknown.resolution, "narrator-dialogue")
            self.assertEqual(plan.audition_count, 0)
            self.assertEqual(plan.synthesis_profile, "default")

    def test_public_pocket_uses_selected_preset_instead_of_reference_cloning(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            library = VoiceLibrary(root / "library")
            library.select("Narrator", route="voice", source_id="preset:marius")
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=write_manifest(root / "voices"),
            )

            self.assertEqual(plan.audition_count, 0)
            for group in plan.groups:
                self.assertEqual(group.route, "narrator")
                self.assertEqual(group.source_character, "marius")
                self.assertEqual(group.source_speaker, "marius")
                self.assertEqual(group.reference_sha256s, ())

    def test_saved_xtts_presets_keep_identity_through_planning_and_staging(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            library = VoiceLibrary(root / "library")
            library.select("Narrator", route="voice", source_id="preset:Ana Florence")
            library.select("Rhiannon", route="voice", source_id="preset:Daisy Studious")
            settings = AppSettings(speech_backend="coqui-xtts")
            plan = VoicePlanStore(jobs, voice_library=library).create(job, settings)
            narrator = next(
                group for group in plan.groups if group.character == "Narrator"
            )
            character = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            self.assertEqual(narrator.source_id, "preset:Ana Florence")
            self.assertEqual(character.source_id, "preset:Daisy Studious")
            self.assertEqual(character.source_speaker, "Daisy Studious")
            self.assertEqual(character.reference_sha256s, ())
            prepared = PregenerationInputStore(jobs).materialize(job, plan)
            voices = json.loads(prepared.voice_manifest.read_text())["voices"]
            self.assertEqual(
                {voice["speaker"] for voice in voices},
                {"Ana Florence", "Daisy Studious"},
            )
            self.assertTrue(all(not voice["references"] for voice in voices))

    def test_xtts_narrator_requires_an_explicit_compatible_preset(self):
        from vntts.pregeneration.jobs.voices import pregeneration_narrator_source_id
        from vntts.voices import default_voice_choice_id

        settings = AppSettings(speech_backend="coqui-xtts")
        self.assertEqual(
            pregeneration_narrator_source_id(settings), default_voice_choice_id
        )
        self.assertEqual(
            pregeneration_narrator_source_id(
                settings.updated(narrator_speaker="Ana Florence")
            ),
            "preset:Ana Florence",
        )
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(Path(directory) / "library")
            for backend, model, source in (
                ("coqui-xtts", None, "preset:alba"),
                (
                    "coqui-xtts",
                    "tts_models/multilingual/multi-dataset/xtts_v1.1",
                    "preset:Ana Florence",
                ),
                ("pocket-tts", None, "preset:Ana Florence"),
            ):
                with self.subTest(backend=backend, model=model):
                    library.select("Narrator", route="voice", source_id=source)
                    chosen = AppSettings(speech_backend=backend, tts_model=model)
                    resolved = pregeneration_narrator_source_id(
                        chosen, voice_library=library
                    )
                    self.assertNotEqual(resolved, source)

    def test_xtts_model_switch_does_not_restore_an_incompatible_narrator_assignment(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            library = VoiceLibrary(root / "library")
            library.select("Narrator", route="voice", source_id="preset:Ana Florence")
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job, AppSettings(speech_backend="coqui-xtts", tts_model="custom-model")
            )
            self.assertTrue(
                all(group.narrator_candidate is None for group in plan.groups)
            )
            from vntts.pregeneration.jobs.queue import PregenerationQueueError

            with self.assertRaises(PregenerationQueueError):
                PregenerationInputStore(jobs).materialize(job, plan)

    def test_unknown_saved_pocket_preset_uses_default_narrator(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            library = VoiceLibrary(root / "library")
            library.select("Narrator", route="voice", source_id="preset:unknown")
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=write_manifest(root / "voices"),
            )

            narrator = next(
                group for group in plan.groups if group.character == "Narrator"
            )
            self.assertEqual(narrator.source_id, "preset:alba")
            PregenerationInputStore(jobs).materialize(job, plan)

    @pocket_model_readiness(True)
    def test_saved_alias_assignment_is_reused_automatically(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            remember_voice_binding(
                library,
                CharacterVoiceRegistry.from_file(manifest),
                "Rhiannon",
                "character:centurion",
            )
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )

            rhiannon = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            self.assertEqual(rhiannon.source_character, "Centurion")
            self.assertEqual(rhiannon.resolution, "saved-voice-assignment")

    @pocket_model_readiness(True)
    def test_rematching_clears_selected_story_roles_but_keeps_narrator_and_others(
        self,
    ):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            registry = CharacterVoiceRegistry.from_file(manifest)
            library.select("Narrator", route="voice", source_id="preset:marius")
            library.select("Unrelated Role", route="narrator")
            remember_voice_binding(
                library,
                registry,
                "Rhiannon",
                "character:centurion",
            )

            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=manifest,
                ignore_decisions=True,
            )

            rhiannon = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            self.assertEqual(rhiannon.source_character, "Rhiannon")
            self.assertEqual(rhiannon.resolution, "known-character-voice")
            self.assertEqual(
                library.binding("Rhiannon").source_sha256s,
                rhiannon.reference_sha256s,
            )
            self.assertEqual(
                library.binding("Rhiannon").provenance["method"], "automatic"
            )
            self.assertEqual(library.binding("Narrator").source_id, "preset:marius")
            self.assertEqual(library.binding("Unrelated Role").route, "narrator")

    @pocket_model_readiness(True)
    def test_cancelled_rematching_restores_previous_bindings(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            library = VoiceLibrary(root / "library")
            library.select("Rhiannon", route="narrator")
            store = VoicePlanStore(jobs, voice_library=library)
            cancellation = Event()

            def cancel_qualification(_plan):
                VoiceLibrary(library.root).select("Concurrent", route="live-fallback")
                cancellation.set()
                return {}

            with self.assertRaises(PregenerationVoiceCancelled):
                store.create(
                    job,
                    AppSettings(),
                    manifest_path=write_manifest(root / "voices"),
                    cancellation=cancellation,
                    ignore_decisions=True,
                    reference_qualifier=cancel_qualification,
                )

            self.assertEqual(library.binding("Rhiannon").route, "narrator")
            self.assertEqual(library.binding("Concurrent").route, "live-fallback")
            self.assertEqual(store.saved_documents(), ())

    @pocket_model_readiness(True)
    def test_character_defaults_apply_to_future_audio_with_manual_override_priority(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            settings = AppSettings()
            for source, expected_route, expected_voice in (
                ("character:centurion", "voice", "Centurion"),
                ("default", "narrator", "marius"),
                ("character:rhiannon", "voice", "Rhiannon"),
            ):
                with self.subTest(source=source):
                    library = VoiceLibrary(root / f"library-{expected_voice}")
                    library.select("Narrator", route="voice", source_id="preset:marius")
                    if source == "default":
                        library.select("Rhiannon", route="narrator")
                    else:
                        remember_voice_binding(
                            library,
                            CharacterVoiceRegistry.from_file(manifest),
                            "Rhiannon",
                            source,
                        )
                    plan = VoicePlanStore(jobs, voice_library=library).create(
                        job, settings, manifest_path=manifest
                    )
                    role = next(g for g in plan.groups if g.character == "Rhiannon")
                    self.assertEqual(role.route, expected_route)
                    self.assertEqual(role.source_character, expected_voice)
                    self.assertNotIn("line:original", role.line_ids)

    def test_game_voice_default_requires_pocket_cloning_access(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            remember_voice_binding(
                library,
                CharacterVoiceRegistry.from_file(manifest),
                "Rhiannon",
                "character:centurion",
            )
            with self.assertRaisesRegex(
                PregenerationVoiceError, "requires Pocket voice cloning access"
            ):
                VoicePlanStore(jobs, voice_library=library).create(
                    job, AppSettings(), manifest_path=manifest
                )

    @pocket_model_readiness(True)
    def test_close_variant_evidence_creates_one_informed_audition(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)

            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=write_conflicting_manifest(root / "voices"),
            )

            rhiannon = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            self.assertEqual(rhiannon.route, "needs-audition")
            self.assertEqual(rhiannon.resolution, "ambiguous-voice-evidence")
            self.assertEqual(rhiannon.source_id, "preset:alba")
            self.assertEqual(rhiannon.source_character, "alba")
            self.assertEqual(plan.audition_count, 1)
            self.assertEqual(len(rhiannon.candidate_inventory), 3)
            self.assertEqual(len(rhiannon.candidates), 3)
            self.assertEqual(
                {candidate.match_score for candidate in rhiannon.candidates}, {90}
            )
            self.assertIsNone(rhiannon.anchor_source_id)
            self.assertEqual(
                {candidate.source_character for candidate in rhiannon.candidates},
                {
                    "Rhiannon",
                    "Source reference Rhiannon adult",
                    "Source reference Rhiannon child",
                },
            )

    @pocket_model_readiness(True)
    def test_equally_ranked_story_voices_choose_one_without_narrator(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "player-voices",
                job.story_index_sha256,
                quality_scores=(100, 100),
            )

            document = json.loads(manifest.read_bytes())
            variants = document[PLAYER_VOICE_CANDIDATES_FIELD]["variants"]
            variants[0]["duration_seconds"] = 8.0
            variants[1]["duration_seconds"] = 4.0
            manifest.write_text(json.dumps(document))

            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )

            rhiannon = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            self.assertEqual(rhiannon.route, "voice")
            self.assertEqual(rhiannon.source_id, rhiannon.candidates[0].source_id)
            self.assertEqual(plan.audition_count, 0)
            self.assertEqual(len(rhiannon.candidates), 2)
            self.assertEqual(rhiannon.candidates[0].source_bank, "rhiannon.bnk")
            self.assertEqual(
                rhiannon.candidates[0].source_line_ids,
                ("line:source:1",),
            )
            self.assertEqual(
                rhiannon.candidates[0].source_voice_ids,
                ("play_rhiannon_1",),
            )

    def test_unusable_game_recordings_are_excluded_even_without_alternatives(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "voices",
                job.story_index_sha256,
                quality_scores=(100, 90),
                admission_policy="audio-only",
            )
            document = json.loads(manifest.read_bytes())
            variants = document[PLAYER_VOICE_CANDIDATES_FIELD]["variants"]
            settings = AppSettings(speech_backend="moss-tts")
            for index, variant in enumerate(variants):
                reference = manifest.parent / document["voices"][index]["references"][0]
                with wave.open(str(reference), "wb") as audio:
                    audio.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
                    audio.writeframes(bytes(32_000 + index * 2))
                variant["reference_sha256"] = sha256_file(reference)
                manifest.write_text(json.dumps(document))
                plan = VoicePlanStore(jobs).create(
                    job, settings, manifest_path=manifest
                )
                group = next(g for g in plan.groups if g.character == "Rhiannon")
                self.assertEqual(len(group.candidate_inventory), 2)
                remaining = [item["reference_sha256"] for item in variants[index + 1 :]]
                self.assertEqual(
                    [c.reference_sha256s[0] for c in group.candidates], remaining
                )
                self.assertEqual(group.route, "voice" if remaining else "narrator")

    @pocket_model_readiness(True)
    def test_player_variant_duration_refuses_unrepresentable_integer_and_recovers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "player-voices", job.story_index_sha256
            )
            original = manifest.read_bytes()
            _, original_variants = validated_player_voice_candidates(manifest)
            for duration in (10**400, -(10**400)):
                document = json.loads(original)
                document[PLAYER_VOICE_CANDIDATES_FIELD]["variants"][0][
                    "duration_seconds"
                ] = duration
                manifest.write_text(json.dumps(document), encoding="utf-8")
                with (
                    self.subTest(negative=duration < 0),
                    patch("vntts.support.record_game_import") as rejected,
                ):
                    _, variants = validated_player_voice_candidates(manifest)
                    self.assertEqual(variants, original_variants[1:])
                    rejected.assert_called_once_with(
                        "voice-candidate-validation",
                        outcome="rejected",
                        reason="Player voice candidate 0 has invalid duration_seconds",
                    )
                    plan = VoicePlanStore(jobs).create(
                        job,
                        AppSettings(),
                        manifest_path=manifest,
                    )
                    self.assertTrue(plan.groups)
            manifest.write_bytes(original)
            _, restored = validated_player_voice_candidates(manifest)
            self.assertEqual(restored, original_variants)
            self.assertEqual(manifest.read_bytes(), original)

    @pocket_model_readiness(True)
    def test_player_import_accepts_empty_optional_source_links(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "player-voices",
                job.story_index_sha256,
            )
            document = json.loads(manifest.read_text(encoding="utf-8"))
            for variant in document[PLAYER_VOICE_CANDIDATES_FIELD]["variants"]:
                variant["source_voice_ids"] = []
                variant["source_line_ids"] = []
                variant["source_excerpts"] = []
                variant["candidate_origin"] = "exact_bank_unrouted_media"
            manifest.write_text(json.dumps(document), encoding="utf-8")

            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )

            rhiannon = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            self.assertEqual(rhiannon.route, "narrator")
            self.assertEqual(rhiannon.candidates, ())
            self.assertEqual(len(rhiannon.candidate_inventory), 2)
            self.assertEqual(rhiannon.candidate_inventory[0].source_voice_ids, ())
            self.assertEqual(rhiannon.candidate_inventory[0].source_line_ids, ())

    @pocket_model_readiness(True)
    def test_unlinked_bank_clip_requires_a_manual_voice_choice(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "player-voices", job.story_index_sha256, quality_scores=(99,)
            )
            document = json.loads(manifest.read_text(encoding="utf-8"))
            variant = document[PLAYER_VOICE_CANDIDATES_FIELD]["variants"][0]
            variant["source_line_ids"] = []
            variant["source_excerpts"] = []
            variant["candidate_origin"] = "exact_bank_unrouted_media"
            manifest.write_text(json.dumps(document), encoding="utf-8")
            settings = AppSettings()
            source_id = "character:playercandidaterhiannon1"

            automatic = VoicePlanStore(jobs).create(
                job, settings, manifest_path=manifest
            )
            group = next(
                value for value in automatic.groups if value.character == "Rhiannon"
            )
            self.assertEqual(group.route, "narrator", group.candidate_inventory)
            self.assertEqual(group.candidates, ())
            self.assertEqual(len(group.candidate_inventory), 1)

            library = VoiceLibrary(root / "library")
            registry = CharacterVoiceRegistry.from_file(manifest)
            remember_voice_binding(
                library, registry, "Rhiannon", source_id, method="automatic"
            )
            original_binding = library.binding("Rhiannon")

            class CancelAtFinalGate:
                calls = 0

                def is_set(self):
                    self.calls += 1
                    return self.calls >= 3

            with self.assertRaises(PregenerationVoiceCancelled):
                VoicePlanStore(jobs, voice_library=library).create(
                    job,
                    settings,
                    manifest_path=manifest,
                    cancellation=CancelAtFinalGate(),
                )
            self.assertEqual(library.binding("Rhiannon"), original_binding)

            repeated = VoicePlanStore(jobs, voice_library=library).create(
                job, settings, manifest_path=manifest
            )
            group = next(
                value for value in repeated.groups if value.character == "Rhiannon"
            )
            self.assertEqual(group.route, "narrator", group.candidate_inventory)
            self.assertIsNone(library.binding("Rhiannon"))

            remember_voice_binding(library, registry, "Rhiannon", source_id)
            manual = VoicePlanStore(jobs, voice_library=library).create(
                job, settings, manifest_path=manifest
            )
            group = next(
                value for value in manual.groups if value.character == "Rhiannon"
            )
            self.assertEqual(group.route, "voice")
            self.assertEqual(group.resolution, "saved-voice-assignment")
            self.assertEqual(group.source_id, source_id)

    @pocket_model_readiness(True)
    def test_story_routed_voice_wins_over_unlinked_bank_clip(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "player-voices",
                job.story_index_sha256,
                quality_scores=(100, 60),
            )
            document = json.loads(manifest.read_text(encoding="utf-8"))
            unlinked = document[PLAYER_VOICE_CANDIDATES_FIELD]["variants"][0]
            unlinked["source_line_ids"] = []
            unlinked["source_excerpts"] = []
            unlinked["candidate_origin"] = "exact_bank_unrouted_media"
            manifest.write_text(json.dumps(document), encoding="utf-8")

            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )
            group = next(
                value for value in plan.groups if value.character == "Rhiannon"
            )
            self.assertEqual(group.route, "voice")
            self.assertEqual(group.source_id, "character:playercandidaterhiannon2")
            self.assertEqual(len(group.candidate_inventory), 2)
            self.assertEqual(len(group.candidates), 1)

    @pocket_model_readiness(True)
    @patch(
        "vntts.reference_selection.make_reference_selector",
        new=lambda *_args, **_kwargs: lambda _role: ReferenceRanking(None, None),
    )
    def test_player_audition_keeps_only_three_best_equal_evidence_clips(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "player-voices",
                job.story_index_sha256,
                quality_scores=(60, 100, 80, 70, 90),
            )

            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )

            rhiannon = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            self.assertEqual(len(rhiannon.candidate_inventory), 5)
            self.assertEqual(
                [candidate.source_character for candidate in rhiannon.candidates],
                [
                    "Player candidate Rhiannon 2",
                    "Player candidate Rhiannon 5",
                    "Player candidate Rhiannon 3",
                ],
            )

    @pocket_model_readiness(True)
    @patch(
        "vntts.reference_selection.make_reference_selector",
        new=lambda *_args, **_kwargs: lambda _role: ReferenceRanking(None, None),
    )
    def test_playable_main_voice_surfaces_without_auto_selecting_long_clips(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "player-voices",
                job.story_index_sha256,
                quality_scores=(100,) * 6,
            )
            document = json.loads(manifest.read_text(encoding="utf-8"))
            variants = document[PLAYER_VOICE_CANDIDATES_FIELD]["variants"]
            for index, duration in ((5, 9.0), (6, 15.0)):
                variant = variants[index - 1]
                line_id = f"playable-voice:3146:main:{index}"
                variant.update(
                    source_bank="hero3146_mainvoc.bnk",
                    source_line_ids=[line_id],
                    source_excerpts=[
                        {"line_id": line_id, "title": "Greeting", "text": "Hello."}
                    ],
                    duration_seconds=duration,
                )
                reference = (
                    manifest.parent / document["voices"][index - 1]["references"][0]
                )
                with wave.open(str(reference), "wb") as audio:
                    audio.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
                    audio.writeframes(b"\x00\x00" * round(duration * 16_000))
                variant["reference_sha256"] = sha256_file(reference)
            manifest.write_text(json.dumps(document), encoding="utf-8")

            settings = AppSettings()
            group = next(
                value
                for value in VoicePlanStore(jobs)
                .create(job, settings, manifest_path=manifest)
                .groups
                if value.character == "Rhiannon"
            )
            self.assertEqual(len(group.candidate_inventory), 6)
            self.assertEqual(
                [candidate.source_character for candidate in group.candidates],
                [
                    "Player candidate Rhiannon 1",
                    "Player candidate Rhiannon 2",
                    "Player candidate Rhiannon 5",
                ],
            )
            self.assertEqual(group.route, "voice")
            self.assertEqual(group.source_id, group.candidates[0].source_id)

            library = VoiceLibrary(root / "library")
            long_source = "character:playercandidaterhiannon6"
            remember_voice_binding(
                library,
                CharacterVoiceRegistry.from_file(manifest),
                "Rhiannon",
                long_source,
            )
            selected = next(
                value
                for value in VoicePlanStore(jobs, voice_library=library)
                .create(job, settings, manifest_path=manifest)
                .groups
                if value.character == "Rhiannon"
            )
            self.assertEqual(selected.route, "voice")
            self.assertEqual(selected.source_id, long_source)
            self.assertEqual(
                selected.reference_sha256s, (variants[5]["reference_sha256"],)
            )

    @pocket_model_readiness(True)
    def test_saved_player_voice_keeps_other_references_available_for_inspection(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "player-voices",
                job.story_index_sha256,
            )
            saved_source = "character:playercandidaterhiannon1"

            library = VoiceLibrary(root / "library")
            remember_voice_binding(
                library,
                CharacterVoiceRegistry.from_file(manifest),
                "Rhiannon",
                saved_source,
            )
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )

            rhiannon = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            binding = library.binding("Rhiannon")
            self.assertEqual(rhiannon.source_id, saved_source)
            self.assertEqual(binding.provenance["evidence"]["source_id"], saved_source)
            self.assertEqual(rhiannon.resolution, "saved-voice-assignment")
            self.assertEqual(len(rhiannon.candidates), 1)
            self.assertEqual(len(rhiannon.candidate_inventory), 2)

    @pocket_model_readiness(True)
    def test_saved_voice_uses_library_copy_if_original_source_disappears(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            remember_voice_binding(
                library,
                CharacterVoiceRegistry.from_file(manifest),
                "Rhiannon",
                "character:rhiannon",
            )
            document = json.loads(manifest.read_text(encoding="utf-8"))
            document["voices"] = [
                voice
                for voice in document["voices"]
                if voice["character"] != "Rhiannon"
            ]
            manifest.write_text(json.dumps(document), encoding="utf-8")

            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )
            selected = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            binding = library.binding("Rhiannon")
            self.assertEqual(selected.source_id, voice_binding_source_id(binding))
            self.assertEqual(selected.reference_sha256s, binding.source_sha256s)

    @patch(
        "vntts.reference_transcripts.cached_observation",
        return_value="original line one",
    )
    def test_fish_replans_saved_player_and_narrator_with_current_reference_text(
        self, _cached
    ):
        for qualified, original in ((False, None), (True, "Previous transcript.")):
            with self.subTest(qualified=qualified), TemporaryDirectory() as directory:
                root = Path(directory)
                job, jobs = self.create_fixture(root)
                manifest = write_player_candidate_manifest(
                    root / "voices", job.story_index_sha256, quality_scores=(99,)
                )
                document = json.loads(manifest.read_bytes())
                voice = document["voices"][0]
                if original:
                    voice["vntts.reference_transcript"] = original
                    manifest.write_text(json.dumps(document))
                library = VoiceLibrary(root / "library")
                remember_voice_binding(
                    library,
                    CharacterVoiceRegistry.from_file(manifest),
                    "Narrator",
                    "character:playercandidaterhiannon1",
                )
                planner = VoicePlanStore(jobs, voice_library=library)
                settings = AppSettings(
                    speech_backend="fish-s2-pro", tts_model=MODEL_GGUF
                )
                inputs = PregenerationInputStore(jobs)

                def qualify(plan):
                    group = next(g for g in plan.groups if g.character == "Rhiannon")
                    return {group.group_id: group.candidates[0].source_id}

                def prepare(expected):
                    plan = planner.create(
                        job,
                        settings,
                        manifest_path=manifest,
                        reference_qualifier=qualify if qualified else None,
                    )
                    group = next(g for g in plan.groups if g.character == "Rhiannon")
                    selected = plan.prepared_registry().resolve_source(group.source_id)
                    self.assertEqual(selected.reference_transcript, expected)
                    self.assertTrue(group.candidates[0].source_excerpts)
                    expected = expected or "Original line 1."
                    self.assertEqual(group.candidates[0].reference_transcript, expected)
                    prepared = inputs.materialize(job, plan)
                    voices = CharacterVoiceRegistry.from_file(prepared.voice_manifest)
                    for role in ("Rhiannon", "Narrator"):
                        self.assertEqual(
                            voices.resolve(role).reference_transcript, expected
                        )
                    return prepared.identity

                prepare(original)
                previous = prepare(original)
                voice["vntts.reference_transcript"] = "Exact words."
                manifest.write_text(json.dumps(document))
                updated = prepare("Exact words.")
                self.assertNotEqual(updated, previous)
                del voice["vntts.reference_transcript"]
                manifest.write_text(json.dumps(document))
                self.assertNotEqual(prepare(None), updated)

    @patch(
        "vntts.reference_transcripts.cached_observation",
        return_value="We must hurry now!",
    )
    def test_replan_preserves_distinct_transcripts_and_clear_on_the_same_recording(
        self, _cached
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "voices", job.story_index_sha256, quality_scores=(99,)
            )
            library = VoiceLibrary(root / "library")
            registry = CharacterVoiceRegistry.from_file(manifest)
            planner = VoicePlanStore(jobs, voice_library=library)
            settings = AppSettings(speech_backend="fish-s2-pro", tts_model=MODEL_GGUF)
            inputs = PregenerationInputStore(jobs)

            def save(role, text):
                remember_voice_binding(
                    library,
                    registry,
                    role,
                    "character:playercandidaterhiannon1",
                    reference_transcript=text,
                    source_excerpts=("Original line 1.",),
                )

            def prepare(expected):
                plan = planner.create(job, settings, manifest_path=manifest)
                group = next(g for g in plan.groups if g.character == "Rhiannon")
                self.assertEqual(group.candidates[0].reference_transcript, expected)
                binding = library.binding("Rhiannon")
                self.assertEqual(
                    binding.provenance["evidence"]["reference_transcript"], expected
                )
                prepared = inputs.materialize(job, plan)
                voices = CharacterVoiceRegistry.from_file(prepared.voice_manifest)
                self.assertEqual(
                    voices.resolve("Rhiannon").reference_transcript, expected or None
                )
                self.assertEqual(
                    voices.resolve("Narrator").reference_transcript, "Please hurry!"
                )
                return prepared.identity

            save("Narrator", "Please hurry!")
            prepare("We must hurry now!")
            automatic = prepare("We must hurry now!")
            save("Rhiannon", "Hurry now!")
            edited = prepare("Hurry now!")
            self.assertNotEqual(edited, automatic)
            save("Rhiannon", "")
            self.assertNotEqual(prepare(""), edited)

    def test_replanning_does_not_take_a_transcript_from_replaced_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            planner = VoicePlanStore(jobs, voice_library=library)
            settings = AppSettings(speech_backend="fish-s2-pro")
            planner.create(job, settings, manifest_path=manifest)
            saved = library.binding("Rhiannon")
            manifest = write_manifest(root / "voices", rhiannon=b"other take")
            document = json.loads(manifest.read_bytes())
            document["voices"][0]["vntts.reference_transcript"] = "Other words."
            manifest.write_text(json.dumps(document))
            plan = planner.create(job, settings, manifest_path=manifest)
            group = next(g for g in plan.groups if g.character == "Rhiannon")
            self.assertEqual(group.reference_sha256s, saved.source_sha256s)
            selected = plan.prepared_registry().resolve_source(group.source_id)
            self.assertIsNone(selected.reference_transcript)

    def test_manual_transcript_survives_replanning_with_original_game_voice(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            document = json.loads(manifest.read_bytes())
            document["voices"][0]["vntts.reference_transcript"] = "Catalog text."
            manifest.write_text(json.dumps(document), encoding="utf-8")
            registry = CharacterVoiceRegistry.from_file(manifest)
            library = VoiceLibrary(root / "library")
            planner = VoicePlanStore(jobs, voice_library=library)
            for transcript in ("Edited text.", "", "Catalog text."):
                with self.subTest(transcript=transcript):
                    remember_voice_binding(
                        library,
                        registry,
                        "Rhiannon",
                        "character:rhiannon",
                        reference_transcript=transcript,
                    )
                    plan = planner.create(
                        job,
                        AppSettings(speech_backend="qwen-tts"),
                        manifest_path=manifest,
                    )
                    group = next(g for g in plan.groups if g.character == "Rhiannon")
                    selected = CharacterVoiceRegistry.from_file(
                        plan.voice_manifest
                    ).resolve_source(group.source_id)
                    self.assertEqual(selected.reference_transcript, transcript or None)

    @pocket_model_readiness(True)
    def test_saved_flac_assignment_can_be_reused_for_story_generation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            reference = manifest.parent / "references" / "rhiannon.flac"
            soundfile.write(reference, [0.1, -0.1] * 12_000, 24_000)
            document = json.loads(manifest.read_bytes())
            document["voices"][0]["references"] = ["references/rhiannon.flac"]
            manifest.write_text(json.dumps(document), encoding="utf-8")
            library = VoiceLibrary(root / "library")
            binding = remember_voice_binding(
                library,
                CharacterVoiceRegistry.from_file(manifest),
                "Rhiannon",
                "character:rhiannon",
            )
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job, AppSettings(), manifest_path=manifest
            )
            group = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            self.assertEqual(group.source_id, "character:rhiannon")
            self.assertEqual(group.reference_sha256s, (sha256_file(reference),))
            self.assertEqual(library.binding("Rhiannon"), binding)
            ready = PregenerationInputStore(jobs).materialize(job, plan)
            voice = CharacterVoiceRegistry.from_file(ready.voice_manifest).resolve(
                "Rhiannon"
            )
            self.assertEqual(voice.reference.suffix, ".wav")

    def test_old_player_catalog_requires_refresh_before_planning(self):
        for version in (3, 4, 5, 6):
            with self.subTest(version=version):
                self.assert_old_player_catalog_requires_refresh(version)

    def assert_old_player_catalog_requires_refresh(self, version):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "player-voices", job.story_index_sha256
            )
            document = json.loads(manifest.read_text(encoding="utf-8"))
            document[PLAYER_VOICE_CANDIDATES_FIELD]["schema_version"] = version
            if version == 3:
                for variant in document[PLAYER_VOICE_CANDIDATES_FIELD]["variants"]:
                    del variant["source_excerpts"]
                    del variant["candidate_origin"]
            manifest.write_text(json.dumps(document), encoding="utf-8")

            self.assertFalse(player_voice_catalog_is_current(manifest))
            with self.assertRaisesRegex(PregenerationVoiceError, "need refreshing"):
                VoicePlanStore(jobs).create(job, AppSettings(), manifest_path=manifest)

    def test_player_import_candidates_reject_another_story_index(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "player-voices",
                "0" * 64,
            )

            with self.assertRaisesRegex(
                PregenerationVoiceError,
                "Player voice candidate evidence is invalid",
            ):
                VoicePlanStore(jobs).create(
                    job,
                    AppSettings(),
                    manifest_path=manifest,
                )

    @pocket_model_readiness(True)
    def test_player_import_skips_one_invalid_optional_candidate(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "player-voices",
                job.story_index_sha256,
            )
            document = json.loads(manifest.read_text(encoding="utf-8"))
            document[PLAYER_VOICE_CANDIDATES_FIELD]["variants"][1][
                "source_event_ids"
            ] = [2, "invalid"]
            manifest.write_text(json.dumps(document), encoding="utf-8")

            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )

            rhiannon = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            self.assertEqual(
                [
                    candidate.source_character
                    for candidate in rhiannon.candidate_inventory
                ],
                ["Player candidate Rhiannon 1"],
            )

    @pocket_model_readiness(True)
    def test_player_import_preserves_original_spoken_text(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "player-voices", job.story_index_sha256
            )
            document = json.loads(manifest.read_text(encoding="utf-8"))
            player = document[PLAYER_VOICE_CANDIDATES_FIELD]
            for index, variant in enumerate(player["variants"], 1):
                variant["source_excerpts"] = [
                    {
                        "line_id": f"line:source:{index}",
                        "title": "Chitchat",
                        "text": f"Original line {index}.",
                    }
                ]
                if index == 1:
                    variant["source_line_ids"] = ["line:alias:1", "line:source:1"]
                    variant["source_excerpts"].append(
                        {
                            "line_id": "line:alias:1",
                            "title": "Night",
                            "text": "Original line 1.",
                        }
                    )
            manifest.write_text(json.dumps(document), encoding="utf-8")

            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )

            group = next(
                value for value in plan.groups if value.character == "Rhiannon"
            )
            self.assertEqual(
                group.candidate_inventory[0].source_excerpts,
                ("Original line 1.",),
            )
            self.assertEqual(
                group.candidate_inventory[0].source_titles,
                ("Chitchat", "Night"),
            )

    @pocket_model_readiness(True)
    def test_player_import_skips_unbound_original_spoken_text(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "player-voices", job.story_index_sha256
            )
            document = json.loads(manifest.read_text(encoding="utf-8"))
            player = document[PLAYER_VOICE_CANDIDATES_FIELD]
            player["variants"][0]["source_excerpts"] = [
                {"line_id": "wrong-line", "title": None, "text": "Wrong speech."}
            ]
            player["variants"][1]["source_excerpts"] = []
            player["variants"][1]["source_line_ids"] = []
            player["variants"][1]["candidate_origin"] = "exact_bank_unrouted_media"
            manifest.write_text(json.dumps(document), encoding="utf-8")

            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )

            group = next(
                value for value in plan.groups if value.character == "Rhiannon"
            )
            self.assertEqual(len(group.candidate_inventory), 1)
            self.assertEqual(group.candidate_inventory[0].source_excerpts, ())

    def test_player_import_still_rejects_changed_candidate_report(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_player_candidate_manifest(
                root / "player-voices",
                job.story_index_sha256,
            )
            (manifest.parent / "report.json").write_text("changed", encoding="utf-8")

            with self.assertRaisesRegex(
                PregenerationVoiceError,
                "Player voice candidate report changed",
            ):
                VoicePlanStore(jobs).create(
                    job,
                    AppSettings(),
                    manifest_path=manifest,
                )

    @pocket_model_readiness(True)
    def test_player_import_candidate_ignores_changed_portrait(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            portraits = Path(job.story_index).parent / "portraits"
            portraits.mkdir()
            portrait = portraits / "10.png"
            Image.new("RGB", (32, 32), "purple").save(portrait)
            manifest = write_player_candidate_manifest(
                root / "player-voices",
                job.story_index_sha256,
                portrait_image_sha256=sha256_file(portrait),
            )

            settings = AppSettings()
            before = VoicePlanStore(jobs).create(job, settings, manifest_path=manifest)
            portrait.write_bytes(b"changed")
            after = VoicePlanStore(jobs).create(job, settings, manifest_path=manifest)
            self.assertEqual(
                [
                    (group.group_id, group.source_id, group.decision_context_sha256)
                    for group in before.groups
                ],
                [
                    (group.group_id, group.source_id, group.decision_context_sha256)
                    for group in after.groups
                ],
            )

    @pocket_model_readiness(True)
    def test_exact_queue_voice_binding_wins_without_prompt(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)

            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=write_conflicting_manifest(
                    root / "voices",
                    bind_selected_lines=True,
                ),
            )

            rhiannon = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            self.assertEqual(rhiannon.route, "voice")
            self.assertEqual(rhiannon.resolution, "exact-source-voice-binding")
            self.assertEqual(
                rhiannon.source_character,
                "Source reference Rhiannon adult",
            )
            self.assertEqual(plan.audition_count, 0)

    @pocket_model_readiness(True)
    def test_saved_ambiguous_choice_is_reused_without_another_prompt(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_conflicting_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            decisions = VoiceDecisionStore(
                root / "decisions.json", voice_library=library
            )
            store = VoicePlanStore(jobs, decisions=decisions, voice_library=library)
            settings = AppSettings()
            first = store.create(job, settings, manifest_path=manifest)
            group = next(
                value for value in first.groups if value.character == "Rhiannon"
            )

            decisions.remember(group, group.candidates[1].source_id)
            self.assertFalse(decisions.catalog.path.exists())
            restarted = VoicePlanStore(
                PregenerationJobStore(jobs.root),
                decisions=VoiceDecisionStore(
                    decisions.path, voice_library=VoiceLibrary(library.root)
                ),
            )
            second = restarted.create(job, settings, manifest_path=manifest)
            resolved = next(
                value for value in second.groups if value.character == "Rhiannon"
            )

            self.assertEqual(resolved.route, "voice")
            self.assertEqual(resolved.resolution, "saved-voice-assignment")
            self.assertEqual(
                resolved.source_character,
                group.candidates[1].source_character,
            )
            self.assertEqual(second.audition_count, 0)

            library.select("Narrator", route="voice", source_id="preset:marius")
            changed_narrator = store.create(job, settings, manifest_path=manifest)
            preserved = next(
                value
                for value in changed_narrator.groups
                if value.character == "Rhiannon"
            )
            self.assertEqual(preserved.reference_sha256s, resolved.reference_sha256s)
            self.assertEqual(preserved.source_character, resolved.source_character)
            self.assertEqual(preserved.resolution, "saved-voice-assignment")
            self.assertEqual(changed_narrator.audition_count, 0)

            reconsidered = store.create(
                job,
                settings,
                manifest_path=manifest,
                ignore_decisions=True,
            )
            reopened = next(
                value for value in reconsidered.groups if value.character == "Rhiannon"
            )
            self.assertEqual(reopened.route, "needs-audition")
            self.assertEqual(reconsidered.audition_count, 1)
            self.assertIsNone(library.binding("Rhiannon"))

    @pocket_model_readiness(True)
    def test_changed_eligible_reference_requires_a_new_choice(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_conflicting_manifest(root / "voices")
            decisions = VoiceDecisionStore(root / "decisions.json")
            store = VoicePlanStore(jobs, decisions=decisions)
            settings = AppSettings()
            first = store.create(job, settings, manifest_path=manifest)
            group = next(
                value for value in first.groups if value.character == "Rhiannon"
            )
            reference_before = group.candidate_inventory[-1].reference_sha256s
            decisions.remember(group, group.candidates[0].source_id)

            child_reference = manifest.parent / "references" / "child.wav"
            child_reference.write_bytes(b"changed child reference")
            second = store.create(job, settings, manifest_path=manifest)
            resolved = next(
                value for value in second.groups if value.character == "Rhiannon"
            )

            self.assertNotEqual(
                reference_before,
                resolved.candidate_inventory[-1].reference_sha256s,
            )
            self.assertEqual(resolved.route, "needs-audition")
            self.assertEqual(resolved.resolution, "ambiguous-voice-evidence")
            self.assertEqual(resolved.source_id, "preset:alba")
            self.assertEqual(second.audition_count, 1)

    def test_character_map_takes_precedence_over_the_on_screen_bystander(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        job, jobs = self.create_fixture(root)
        job = replace(job, provider_id="reverse1999")
        portraits = Path(job.catalog_story_index).parent / "portraits"
        portraits.mkdir()
        Image.new("RGB", (32, 32), "purple").save(portraits / "10.png")
        face = portraits / "story-27.png"
        Image.new("RGB", (32, 32), "green").save(face)
        digest = sha256_file(face)
        catalog = portraits / "characters.json"
        manifest = write_conflicting_manifest(root / "voices")

        def group():
            plan = VoicePlanStore(jobs).create(
                job, AppSettings(), manifest_path=manifest
            )
            return next(g for g in plan.groups if g.character == "Rhiannon")

        before = group()
        self.assertIsNone(before.portrait_image)
        catalog.write_text(
            json.dumps(
                {
                    "schema": "r1999.story-portraits",
                    "schema_version": 1,
                    "story_index_sha256": job.catalog_story_index_sha256,
                    "characters": {"Rhiannon": face.name},
                    "portraits": {face.name: digest},
                }
            )
        )
        after = group()
        self.assertEqual(after.portrait_image, str(face))
        self.assertEqual(after.portrait_image_sha256, digest)
        self.assertEqual(after.decision_context_sha256, before.decision_context_sha256)

    def test_exact_installed_portrait_is_checksum_bound_for_the_comparison(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            portraits = root / "content" / "portraits"
            portraits.mkdir()
            portrait = portraits / "10.png"
            Image.new("RGB", (32, 32), "purple").save(portrait)

            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=write_conflicting_manifest(root / "voices"),
            )
            rhiannon = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )

            self.assertEqual(rhiannon.portrait_image, str(portrait.resolve()))
            self.assertEqual(rhiannon.portrait_image_sha256, sha256_file(portrait))

    @pocket_model_readiness(True)
    def test_unrelated_reference_change_does_not_invalidate_other_group_controls(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices", unrelated=b"first")
            store = VoicePlanStore(jobs)
            settings = AppSettings()
            first = store.create(job, settings, manifest_path=manifest)
            first_group = next(
                group for group in first.groups if group.character == "Rhiannon"
            )

            manifest = write_manifest(root / "voices", unrelated=b"changed")
            second = store.create(job, settings, manifest_path=manifest)
            second_group = next(
                group for group in second.groups if group.character == "Rhiannon"
            )

            self.assertEqual(first_group.control_sha256, second_group.control_sha256)
            self.assertEqual(
                first_group.decision_context_sha256,
                second_group.decision_context_sha256,
            )

    @pocket_model_readiness(True)
    def test_selected_reference_or_backend_change_invalidates_only_affected_control(
        self,
    ):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices", rhiannon=b"first")
            store = VoicePlanStore(jobs)
            settings = AppSettings()
            first = store.create(job, settings, manifest_path=manifest)
            first_groups = {group.character: group for group in first.groups}

            manifest = write_manifest(root / "voices", rhiannon=b"changed")
            second = store.create(job, settings, manifest_path=manifest)
            second_groups = {group.character: group for group in second.groups}

            self.assertNotEqual(
                first_groups["Rhiannon"].control_sha256,
                second_groups["Rhiannon"].control_sha256,
            )
            self.assertEqual(
                first_groups["Hotelier"].control_sha256,
                second_groups["Hotelier"].control_sha256,
            )
            third = store.create(
                job,
                AppSettings(speech_backend="moss-tts"),
                manifest_path=manifest,
            )
            self.assertNotEqual(
                second.synthesis_controls_sha256,
                third.synthesis_controls_sha256,
            )

    def test_story_change_is_rejected_before_plan_publication(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            Path(job.story_index).write_text("changed", encoding="utf-8")
            store = VoicePlanStore(jobs)

            with self.assertRaisesRegex(PregenerationVoiceError, "changed"):
                store.create(job, AppSettings())

            self.assertEqual(store.saved_documents(), ())

    def test_decision_lookup_rejects_malformed_hashes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "decisions.json"
            decisions = VoiceDecisionStore(path)
            for digest in ("a" * 64, "A" * 64):
                self.assertIsNone(decisions.choice_for(digest, digest))
            for digest in (
                "+" + "a" * 63,
                "-" + "a" * 63,
                "0x" + "a" * 62,
                "a_" + "b" * 62,
                "a" * 63 + " ",
                "０" * 64,
            ):
                for group_id, context in ((digest, "b" * 64), ("b" * 64, digest)):
                    with (
                        self.subTest(group_id=group_id, context=context),
                        self.assertRaisesRegex(PregenerationVoiceError, "identity"),
                    ):
                        decisions.choice_for(group_id, context)
            self.assertFalse(decisions.catalog.path.exists())

    @pocket_model_readiness(True)
    def test_uncataloged_plan_is_refused_and_current_plan_uses_catalog(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=write_manifest(root / "voices"),
            )
            imported_jobs = PregenerationJobStore(root / "legacy-jobs")
            store = VoicePlanStore(imported_jobs)
            path = store.job_store.directory_for(job.job_id) / "voice-plan.json"
            path.parent.mkdir(parents=True)
            write_versioned_json(path, 5, plan.to_document())
            original = path.read_bytes()
            with self.assertRaisesRegex(PregenerationVoiceError, "back up"):
                store.saved_documents()
            self.assertFalse(imported_jobs.catalog.path.exists())
            store = VoicePlanStore(jobs)
            saved = store.saved_documents()
            self.assertEqual(saved[0]["groups"], plan.to_document()["groups"])
            self.assertEqual(
                saved[0]["synthesis_controls_sha256"], plan.synthesis_controls_sha256
            )
            updated = replace(plan, created_at="2026-10-24T12:00:00+00:00")
            store._persist_plan(job, updated)
            restarted = VoicePlanStore(PregenerationJobStore(jobs.root))
            self.assertEqual(
                restarted.saved_documents()[0]["created_at"], updated.created_at
            )
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse(
                (jobs.directory_for(job.job_id) / "voice-plan.json").exists()
            )

    @pocket_model_readiness(True)
    def test_legacy_decisions_are_ignored_and_preserved_after_new_choice(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=write_manifest(root / "voices"),
            )
            group = next(value for value in plan.groups if value.route == "voice")
            path = root / "legacy-decisions.json"
            write_versioned_json(
                path,
                1,
                {
                    "decisions": {
                        _decision_key(group.group_id, group.decision_context_sha256): {
                            "group_id": group.group_id,
                            "decision_context_sha256": group.decision_context_sha256,
                            "source_id": group.source_id,
                            "decided_at": "2026-10-24T12:00:00+00:00",
                        },
                    }
                },
            )
            original = path.read_bytes()
            decisions = VoiceDecisionStore(path, catalog=jobs.catalog)
            self.assertEqual(
                decisions.choice_for(group.group_id, group.decision_context_sha256),
                None,
            )
            decisions.remember(group, "default")
            restarted = VoiceDecisionStore(
                path, catalog=PregenerationJobStore(jobs.root).catalog
            )
            self.assertEqual(
                restarted.choice_for(group.group_id, group.decision_context_sha256),
                "default",
            )
            self.assertEqual(path.read_bytes(), original)
            new_path = root / "new-decisions.json"
            VoiceDecisionStore(new_path).remember(group, "default")
            self.assertFalse(new_path.exists())
            independent = VoiceDecisionStore(root / "independent-decisions.json")
            self.assertIsNone(
                independent.choice_for(group.group_id, group.decision_context_sha256)
            )

    @pocket_model_readiness(True)
    def test_decision_store_accepts_explicit_confirmation_of_automatic_route(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=write_manifest(root / "voices"),
            )
            decisions = VoiceDecisionStore(root / "decisions.json")

            group = next(value for value in plan.groups if value.route == "voice")
            decisions.remember(group, group.source_id)

            self.assertEqual(
                decisions.choice_for(group.group_id, group.decision_context_sha256),
                group.source_id,
            )

    @pocket_model_readiness(True)
    def test_decision_store_accepts_only_bound_candidate_or_narrator(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            manifest = write_manifest(root / "voices")
            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )
            selected = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            group = replace(selected, route="needs-audition")
            decisions = VoiceDecisionStore(root / "decisions.json")

            with self.assertRaisesRegex(PregenerationVoiceError, "not part"):
                decisions.remember(group, "character:unrelated")

            decisions.remember(group, group.candidates[0].source_id)
            reloaded = VoiceDecisionStore(root / "decisions.json")
            self.assertEqual(
                reloaded.choice_for(group.group_id, group.decision_context_sha256),
                group.candidates[0].source_id,
            )
            reused = VoicePlanStore(jobs, decisions=reloaded).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )
            reused_group = next(
                value for value in reused.groups if value.character == "Rhiannon"
            )
            self.assertEqual(reused_group.resolution, "saved-player-decision")
            self.assertEqual(reused_group.source_id, group.candidates[0].source_id)

            decisions.remember(group, "default")
            self.assertEqual(
                reloaded.choice_for(group.group_id, group.decision_context_sha256),
                "default",
            )

    @pocket_model_readiness(True)
    def test_decision_store_preserves_reference_excerpts_without_conditioning_text(
        self,
    ):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            library = VoiceLibrary(root / "library")
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=write_manifest(root / "voices"),
            )
            group = next(
                value for value in plan.groups if value.character == "Rhiannon"
            )
            decisions = VoiceDecisionStore(
                root / "decisions.json", voice_library=library
            )
            for transcript in (None, "", "The selected reference transcript."):
                for excerpts in (("The original spoken phrase.",), ()):
                    with self.subTest(transcript=transcript, excerpts=excerpts):
                        candidate = replace(
                            group.candidates[0],
                            source_excerpts=excerpts,
                            reference_transcript=transcript,
                        )
                        selected = replace(
                            group,
                            candidates=(candidate,),
                            candidate_inventory=(candidate,),
                        )
                        decisions.remember(selected, candidate.source_id)
                        binding = VoiceLibrary(library.root).binding(group.character)
                        evidence = binding.provenance["evidence"]
                        if excerpts:
                            self.assertEqual(
                                evidence["source_excerpts"], list(excerpts)
                            )
                        else:
                            self.assertNotIn("source_excerpts", evidence)
                        if transcript is None:
                            self.assertNotIn("reference_transcript", evidence)
                        else:
                            self.assertEqual(
                                evidence["reference_transcript"], transcript
                            )
                        self.assertEqual(candidate.reference_transcript, transcript)

    @pocket_model_readiness(True)
    def test_decision_store_validates_batch_before_updating_voice_library(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=write_manifest(root / "voices"),
            )
            first, second = plan.groups[:2]
            library = VoiceLibrary(root / "library")
            decisions = VoiceDecisionStore(
                root / "decisions.json",
                voice_library=library,
            )

            with self.assertRaisesRegex(PregenerationVoiceError, "not part"):
                decisions.remember_many(
                    ((first, "default"), (second, "character:unrelated"))
                )

            self.assertEqual(library.bindings(), ())
            for group in (first, second):
                self.assertIsNone(
                    decisions.choice_for(group.group_id, group.decision_context_sha256)
                )

    @pocket_model_readiness(True)
    def test_library_decisions_preserve_standalone_catalog_choices(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            library = VoiceLibrary(root / "library")
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=write_manifest(root / "voices"),
            )
            first = next(group for group in plan.groups if group.route == "voice")
            second = next(group for group in plan.groups if group is not first)
            path = root / "decisions.json"
            standalone = VoiceDecisionStore(path, catalog=jobs.catalog)
            standalone.remember(first, first.source_id)
            catalog_before = jobs.catalog.path.read_bytes()

            decisions = VoiceDecisionStore(
                path, voice_library=library, catalog=jobs.catalog
            )
            with patch.object(library, "_write", wraps=library._write) as write:
                decisions.remember_many(((first, "default"), (second, "default")))
            write.assert_called_once()

            reloaded_library = VoiceLibrary(library.root)
            self.assertEqual(
                reloaded_library.binding(first.character).route, "narrator"
            )
            self.assertEqual(
                reloaded_library.binding(second.character).route, "narrator"
            )
            self.assertEqual(jobs.catalog.path.read_bytes(), catalog_before)
            reloaded = VoiceDecisionStore(
                path, catalog=PregenerationJobStore(jobs.root).catalog
            )
            self.assertEqual(
                reloaded.choice_for(first.group_id, first.decision_context_sha256),
                first.source_id,
            )
            self.assertIsNone(
                reloaded.choice_for(second.group_id, second.decision_context_sha256)
            )

    @pocket_model_readiness(True)
    def test_library_decision_write_failure_leaves_previous_bindings(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            library = VoiceLibrary(root / "library")
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=write_manifest(root / "voices"),
            )
            original = library.bindings()
            decisions = VoiceDecisionStore(
                root / "decisions.json",
                voice_library=library,
            )
            with (
                patch.object(
                    library, "_write", side_effect=OSError("disk unavailable")
                ),
                self.assertRaisesRegex(OSError, "disk unavailable"),
            ):
                decisions.remember_many(
                    tuple((group, "default") for group in plan.groups[:2])
                )

            self.assertEqual(VoiceLibrary(library.root).bindings(), original)
            self.assertFalse(decisions.catalog.path.exists())

    def test_plan_failure_preserves_primary_when_rollback_is_fatal(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            library = VoiceLibrary(root / "library")
            planner = VoicePlanStore(jobs, voice_library=library)
            plan_error = OSError("plan creation failed")
            rollback_error = SystemExit("fatal rollback failure")
            rollback_error.add_note("rollback detail")

            def failed_create(*_args, rollback, **_kwargs):
                library.select("Temporary", route="live-fallback", rollback=rollback)
                raise plan_error

            with (
                patch.object(planner, "_create", side_effect=failed_create),
                patch.object(
                    library,
                    "rollback_bindings",
                    side_effect=rollback_error,
                ),
                self.assertRaisesRegex(OSError, "plan creation failed") as caught,
            ):
                planner.create(job, AppSettings())

            self.assertIs(caught.exception, plan_error)
            notes = " ".join(caught.exception.__notes__)
            self.assertIn("fatal rollback failure", notes)
            self.assertIn("rollback detail", notes)

    @pocket_model_readiness(True)
    def test_simultaneous_decisions_preserve_both_voice_groups(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs = self.create_fixture(root)
            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(),
                manifest_path=write_manifest(root / "voices"),
            )
            first, second = plan.groups[:2]
            path = root / "decisions.json"
            first_at_write = Event()
            second_started = Event()
            release_first = Event()
            errors = []
            original_write = PreparationCatalog.save_decisions

            def observed_write(*args, **kwargs):
                if current_thread().name == "first decision":
                    first_at_write.set()
                    if not release_first.wait(5):
                        raise TimeoutError("First decision was not released")
                return original_write(*args, **kwargs)

            def remember(group):
                try:
                    if group is second:
                        second_started.set()
                    VoiceDecisionStore(path).remember(group, "default")
                except BaseException as error:
                    errors.append(error)

            first_thread = Thread(target=remember, args=(first,), name="first decision")
            second_thread = Thread(
                target=remember, args=(second,), name="second decision"
            )
            with (
                patch.object(PreparationCatalog, "save_decisions", observed_write),
            ):
                first_thread.start()
                try:
                    self.assertTrue(first_at_write.wait(5))
                    second_thread.start()
                    self.assertTrue(second_started.wait(5))
                finally:
                    release_first.set()
                    first_thread.join(5)
                    if second_thread.ident is not None:
                        second_thread.join(5)

            self.assertFalse(first_thread.is_alive())
            self.assertFalse(second_thread.is_alive())
            self.assertEqual(errors, [])
            saved = VoiceDecisionStore(path)
            self.assertEqual(
                saved.choice_for(first.group_id, first.decision_context_sha256),
                "default",
            )
            self.assertEqual(
                saved.choice_for(second.group_id, second.decision_context_sha256),
                "default",
            )


if __name__ == "__main__":
    unittest.main()
