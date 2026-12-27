import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from r1999extractor.story_effects import StoryEffect
from vntts_artifacts.audio import write_pcm16_wav
from vntts_artifacts.story_index import write_story_index_document
from vntts_artifacts.voice_manifest import write_voice_manifest

from vntts.authoring.queue_builder import plan_generation_queue
from vntts.game_audio_decoder import VERSION, find_game_decoder
from vntts.games.reverse1999.importer import Reverse1999GameImporter
from vntts.pregeneration.jobs.queue import PregenerationInputStore
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.pregeneration.jobs.voices import VoicePlanStore
from vntts.reading.audio_routes import PreparedSourceAudioPassThrough
from vntts.reading.audio_timing import game_audio_timing
from vntts.reading.content import story_cache
from vntts.reading.content.original_speech import SOURCE_AUDIO_COMPLETION_MARGIN_SECONDS
from vntts.reading.content.story_index import inspect_story_index, open_reading_catalog
from vntts.settings import AppSettings
from vntts.speech.backends.fish.model import MODEL_GGUF


def radio_story(root):
    rows = []
    for sequence, text in enumerate(
        (
            "... Bzz ... Bzzzt ...",
            "A crackle of static comes through at her ear.",
            "... Bzz ... Bzzzt ...",
        ),
        1,
    ):
        rows.append(
            {
                "record_type": "line",
                "line_id": f"reverse1999:101422:{sequence}",
                "chapter": "101422",
                "sequence": sequence,
                "speaker": "Narrator",
                "voice_character": "Narrator",
                "text": text,
                "kind": "narration",
                "speakable": True,
                "collection_id": "story",
                "collection_kind": "main_story",
                "source_audio_status": "absent",
                "display_seconds": 1.0,
                "story_audio_cues": [
                    {
                        "cue_index": 1,
                        "source_audio_id": "500724",
                        "source_audio_status": "unavailable",
                        "audio_status": "configured_unavailable",
                        "audio_reason": "bank_not_installed",
                        "audio_kind": "other_audio",
                        "source_bank": "prologuechap_5",
                        "source_event": "play_wind"
                        if sequence == 3
                        else "play_plotsfx_chap5_radio_electromagnetic_wave",
                        "source_media_ids": [],
                        "available_media_ids": [],
                        "localized_parameter_2": 0.0,
                        "localized_parameter_5": 0.6,
                        "parameter_code_1": 0,
                        "parameter_code_3": 1,
                        "parameter_code_6": 1,
                        "scalar_parameter_4": 1.0,
                    }
                ],
            }
        )
    return write_story_index_document(
        root / "story-index.jsonl",
        {
            "game": "Reverse: 1999",
            "language": "en",
            "collections": [
                {
                    "collection_id": "story",
                    "kind": "main_story",
                    "title": "Radio",
                    "order": 1,
                }
            ],
        },
        rows,
    )


class StoryEffectPlaybackTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.story = radio_story(self.root)
        self.manifest = self.root / "voices.json"
        write_voice_manifest(self.manifest, {"version": 2, "voices": []})
        (self.root / "en").mkdir()
        (self.root / "reverse1999-installation.json").write_text(
            json.dumps({"audio_directory": str(self.root / "en")}), encoding="utf-8"
        )
        self.enterContext(
            patch(
                "vntts.games.reverse1999.source_audio.get_config_directory",
                return_value=self.root,
            )
        )
        self.enterContext(
            patch(
                "vntts.reading.content.story_cache.get_local_data_directory",
                return_value=self.root,
            )
        )
        self.decoder = self.enterContext(
            patch(
                "vntts.game_audio_decoder.find_game_decoder",
                return_value=self.root / "decoder",
            )
        )
        self.effect = self.enterContext(
            patch(
                "r1999extractor.story_effects.story_effect",
                return_value=StoryEffect("500724", 2.8),
            )
        )

    def test_only_the_matched_line_uses_game_timing_and_skips_voice_generation(self):
        original = self.story.path.read_bytes()
        first, narration, wind = self.story.records
        for backend in ("fish-s2-pro", None):
            queue = plan_generation_queue(
                self.story, (), self.manifest, backend=backend
            )
            self.assertEqual(
                [item["line_id"] for item in queue.items],
                [narration.line_id, wind.line_id],
            )
        content = inspect_story_index(self.story.path)
        self.assertEqual(content.selections[0].generation_lines, 2)
        catalog = open_reading_catalog(self.story.path)
        line = catalog.store.line_for_id(first.line_id)
        self.assertEqual(line.text, first.text)
        self.assertFalse(catalog.store.line_for_id(wind.line_id).has_original_speech)
        timing = game_audio_timing(line, 10.0)
        self.assertIsInstance(timing, PreparedSourceAudioPassThrough)
        self.assertEqual(timing.source_audio_id, "500724")
        self.assertAlmostEqual(
            timing.completion_deadline,
            10.0 + 2.8 + SOURCE_AUDIO_COMPLETION_MARGIN_SECONDS,
        )
        self.assertEqual(self.story.path.read_bytes(), original)

    def test_catalog_cache_does_not_freeze_availability(self):
        self.enterContext(
            patch("vntts.reading.content.story_cache.story_catalog_minimum_bytes", 1)
        )
        bank = self.root / "prologuechap_5.bnk"
        for installed in (False, True, True, False):
            if installed:
                if not bank.exists():
                    bank.write_bytes(b"fixture")
                self.effect.return_value = StoryEffect("500724", 2.8)
            else:
                bank.unlink(missing_ok=True)
                self.effect.return_value = None
            catalog = open_reading_catalog(self.story.path)
            with catalog.store.catalog:
                line = catalog.store.line_for_id(self.story.records[0].line_id)
                self.assertEqual(line.has_full_source_audio, installed)
            self.assertEqual(
                inspect_story_index(self.story.path).selections[0].generation_lines,
                3 - int(installed),
            )

    def test_only_a_bound_pack_uses_effects_for_an_unlabelled_story(self):
        header = {**self.story.metadata, "game": "Synthetic"}
        path = self.root / "generic.jsonl"
        write_story_index_document(
            path, header, [row.to_record() for row in self.story.records]
        )
        with (
            patch.object(story_cache, "story_catalog_minimum_bytes", 1),
            patch.object(
                story_cache,
                "story_effect_revision",
                side_effect=("installed", "removed"),
            ) as revision,
        ):
            for binding, available in (
                (None, False),
                ("reverse1999", True),
                ("reverse1999", False),
                (None, False),
            ):
                self.effect.return_value = (
                    StoryEffect("500724", 2.8) if available else None
                )
                catalog = open_reading_catalog(path, game_id=binding)
                with catalog.store.catalog:
                    line = catalog.store.line_for_id(self.story.records[0].line_id)
                    self.assertEqual(line.has_full_source_audio, available)
            self.assertEqual(revision.call_count, 2)

    def test_no_decoder_keeps_existing_speech_without_provisioning(self):
        self.decoder.return_value = None
        queue = plan_generation_queue(self.story, (), self.manifest)
        self.assertEqual(len(queue.items), 3)
        self.effect.assert_not_called()

    def test_first_import_inspects_effects_from_the_selected_installation(self):
        install = self.root / "game"
        audio = install / "audios" / "Windows" / "en"
        audio.mkdir(parents=True)
        (audio / "plotvoice.bnk").touch()
        (install / "bundles").mkdir()
        configs = install / "configs"
        (configs / "language").mkdir(parents=True)
        (configs / "language" / "json_language_en.json.dat").touch()
        (configs / "datacfg_1.dat").touch()
        installation_file = self.root / "reverse1999-installation.json"
        installation_file.unlink()
        importer = Reverse1999GameImporter(
            command=("extractor",),
            output_root=self.root / "import",
            installation_file=installation_file,
        )

        def finish(_arguments, _cancel):
            output = importer.output_root / "reverse1999"
            output.mkdir()
            radio_story(output)

        def verify_effect_resources(_cue, directory, *, decoder):
            self.assertEqual(directory, audio.resolve())
            self.assertEqual(decoder, self.decoder.return_value)
            self.assertFalse(installation_file.exists())
            return StoryEffect("500724", 2.8)

        self.effect.side_effect = verify_effect_resources
        with (
            patch.object(importer, "_run", side_effect=finish),
            patch(
                "vntts.games.reverse1999.importer.include_map_content",
                return_value=False,
            ),
        ):
            content = importer.import_installed(installation_root=install)
        self.assertEqual(content.selections[0].generation_lines, 2)
        self.assertEqual(
            Path(json.loads(installation_file.read_bytes())["audio_directory"]),
            audio.resolve(),
        )

    def test_windows_fish_stories_use_the_managed_decoder(self):
        from vntts import game_audio_decoder

        decoder = (
            self.root / "tools" / "vgmstream" / f"{VERSION}-win32" / "vgmstream-cli.exe"
        )
        decoder.parent.mkdir(parents=True)
        decoder.write_bytes(b"fixture decoder")
        reference = self.root / "reference.wav"
        write_pcm16_wav(reference, [0.0, 0.3, -0.3, 0.0], 24_000)
        write_voice_manifest(
            self.manifest,
            {
                "version": 2,
                "voices": [
                    {
                        "character": "Narrator",
                        "speaker": "narrator",
                        "references": [reference.name],
                    }
                ],
            },
        )
        self.decoder.side_effect = find_game_decoder
        self.enterContext(
            patch("vntts.reading.content.story_cache.story_catalog_minimum_bytes", 1)
        )

        def prepare(jobs, job):
            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(speech_backend="fish-s2-pro", tts_model=MODEL_GGUF),
                manifest_path=self.manifest,
            )
            return PregenerationInputStore(jobs).materialize(job, plan)

        with (
            patch.object(game_audio_decoder, "sys", SimpleNamespace(platform="win32")),
            patch.object(game_audio_decoder, "get_bundle_root", return_value=None),
            patch.object(game_audio_decoder, "_find_host_tool", return_value=None),
            patch.object(
                game_audio_decoder, "get_local_data_directory", return_value=self.root
            ),
        ):
            content = inspect_story_index(self.story.path)
            jobs = PregenerationJobStore(self.root / "jobs")
            job = jobs.create_or_resume(content, (content.selections[0].selection_id,))
            selected = jobs.selected_content(job)
            job = jobs.create_or_resume(selected, job.selected_story_ids)
            before = prepare(jobs, job)
            self.assertEqual(
                [item.line_id for item in before.checked_queue().items],
                [record.line_id for record in self.story.records],
            )
            self.effect.assert_not_called()
            verified = decoder.parent / "verified.json"
            checksums = json.dumps(
                {decoder.name: hashlib.sha256(decoder.read_bytes()).hexdigest()}
            )
            verified.write_text(checksums, encoding="utf-8")
            self.assertEqual(
                inspect_story_index(self.story.path).selections[0].generation_lines, 2
            )
            after = prepare(jobs, job)
            self.assertNotEqual(before.identity, after.identity)
            self.assertEqual(prepare(PregenerationJobStore(jobs.root), job), after)
            verified.write_text("{", encoding="utf-8")
            self.assertIsNone(find_game_decoder())
            verified.write_text(checksums, encoding="utf-8")
            decoder.write_bytes(b"damaged")
            self.assertIsNone(find_game_decoder())
            self.assertEqual(prepare(jobs, job), before)
        self.assertEqual(
            [item.line_id for item in after.checked_queue().items],
            [record.line_id for record in self.story.records[1:]],
        )
        self.assertEqual(self.effect.call_args.kwargs["decoder"], decoder)
