import hashlib
import json
import os
import shutil
import subprocess
import sys
import unittest
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Timer
from unittest.mock import ANY, Mock, call, patch

from r1999extractor import STORY_TEXT_POLICY
from r1999extractor.narrator_references import list_narrator_references
from r1999extractor.reverse1999_index import index_version
from r1999extractor.source_audio_policy import SOURCE_AUDIO_COMPLETENESS_POLICY
from r1999extractor.story_voice_candidates import StoryVoiceCandidateError
from vntts_artifacts import load_story_index_document, write_story_index_document
from vntts_artifacts.atomic_io import atomic_write_json
from vntts_artifacts.file_integrity import sha256_file

import vntts.games.reverse1999.importer as importer_module
from tests.story_fixtures import (
    write_content,
    write_source_audio_semantic_evidence,
    write_story_index,
)
from tests.symlink_support import symlink_or_skip
from tests.voice_manifest_fixtures import write_player_candidate_manifest
from vntts.character_portraits import character_portraits
from vntts.content_revision import ContentRevision, source_signature
from vntts.document_identity import canonical_document_sha256
from vntts.games import GameContentImportCancelled, GameContentImportError
from vntts.games.reverse1999.importer import (
    Reverse1999GameImporter,
    _cached_playable_voice_roles,
    resolve_reverse1999_installation,
)
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.reading.content.story_index import inspect_story_index
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.source_audio_progress import SourceAudioProgress
from vntts.source_audio_semantics import (
    BOUNDED_SEMANTIC_EVIDENCE_METHOD,
    SEMANTIC_EVIDENCE_PREPROCESSING,
)


class FinishedProcess:
    pid = 999_999_999
    stdin = None

    def __init__(self, returncode=0, *, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = StringIO(stdout)
        self.stderr = StringIO(stderr)
        self._stdout = stdout
        self._stderr = stderr
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.returncode

    def communicate(self, timeout=None):
        return self._stdout, self._stderr

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True


class RunningProcess(FinishedProcess):
    def __init__(self):
        super().__init__(None)

    def communicate(self, timeout=None):
        self.returncode = -15
        return "", ""


class CoveringVoiceCatalogTest(unittest.TestCase):
    def setUp(self):
        from r1999extractor.player_voice_cache import (
            CANDIDATE_ADMISSION_POLICY_VERSION,
            player_voice_cache,
        )
        from r1999extractor.story_voice_candidates import REPORT_SCHEMA, REPORT_VERSION

        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        claims = self.enterContext(ExitStack())
        self.enterContext(
            patch("vntts.voice_candidate_cache._candidate_claims", claims)
        )
        self.enterContext(patch("vntts.voice_candidate_cache._claimed_paths", set()))
        indexes = self.root / "reverse1999"
        story = write_story_index(indexes)
        content = inspect_story_index(story, provider_id="reverse1999")
        self.jobs = PregenerationJobStore(self.root / "jobs")

        def selection(*ids):
            job = self.jobs.create_or_resume(content, ids)
            return self.jobs.create_or_resume(self.jobs.selected_content(job), ids)

        self.chapter = selection("main-1")
        self.full = selection("main-1", "rhiannon")
        narrator = indexes / "narrator-index.jsonl"
        metadata, original, *_ = map(json.loads, story.read_text().splitlines())
        roles = ["Rhiannon", "Rhiannon child"]
        write_story_index_document(
            narrator,
            metadata,
            [
                dict(original, line_id=f"source:{i}", voice_character=role, sequence=i)
                for i, role in enumerate(roles, 1)
            ],
        )
        self.bank = indexes / "english-bank-index.json"
        self.bank.write_text("{}")
        cache = player_voice_cache(
            roles=roles,
            data_directory=self.root,
            target_story_index=self.full.story_index,
            reference_admission_policy="audio-only",
        )
        self.manifest = write_player_candidate_manifest(
            cache.manifest_path.parent,
            self.full.story_index_sha256,
            admission_policy="audio-only",
            quality_scores=(99, 98, 97),
        )
        self.document = json.loads(self.manifest.read_bytes())
        self.player = self.document["vntts.player.voice_candidates"]
        variants = self.player["variants"]
        variants[-1]["character"] = roles[-1]
        self.report = {
            "schema": REPORT_SCHEMA,
            "schema_version": REPORT_VERSION,
            "admission_policy_version": CANDIDATE_ADMISSION_POLICY_VERSION,
            "story_index_sha256": sha256_file(narrator),
            "bank_index_sha256": sha256_file(self.bank),
            "roles": roles,
            "reference_admission_policy": "audio-only",
            "candidate_count": len(variants),
            "candidates": [
                {key: row[key] for key in ("character", "reference_sha256")}
                for row in variants
            ],
        }
        self.publish()
        self.importer = Reverse1999GameImporter(output_root=self.root)
        self.enterContext(
            patch.object(
                self.importer,
                "command",
                return_value=(sys.executable, "-m", "r1999extractor.bootstrap"),
            )
        )

    def publish(self):
        path = self.manifest.with_name("report.json")
        path.write_text(json.dumps(self.report))
        self.player["candidate_report_sha256"] = sha256_file(path)
        self.manifest.write_text(json.dumps(self.document))

    def lookup(self):
        return self.importer.find_covering_voice_candidates(
            self.chapter, iter((self.full,)), speech_backend="moss-tts"
        )

    def test_smaller_snapshot_keeps_all_alternatives_without_ranking_again(self):
        from vntts.pregeneration.jobs.voices import VoicePlanStore
        from vntts.settings import AppSettings
        from vntts.speech.voice_candidate import PregenerationVoiceError
        from vntts.voice_library import VoiceLibrary
        from vntts.voices import CharacterVoiceRegistry, remember_voice_binding

        library = VoiceLibrary(self.root / "library")
        remember_voice_binding(
            library,
            CharacterVoiceRegistry.from_file(self.manifest),
            "Rhiannon",
            "character:playercandidaterhiannon1",
        )
        covering = self.lookup()
        self.assertIsNotNone(covering)
        self.assertNotEqual(
            self.chapter.story_index_sha256, self.full.story_index_sha256
        )
        store = VoicePlanStore(self.jobs, voice_library=library)
        settings = AppSettings(speech_backend="moss-tts")
        with patch("vntts.reference_selection.make_reference_selector") as selector:
            plan = store.create(
                self.chapter,
                settings,
                manifest_path=covering.manifest,
                managed_catalog=True,
                covering_catalog=covering,
            )
            selector.return_value.assert_not_called()
        self.assertEqual(plan.story_index_sha256, self.chapter.story_index_sha256)
        (group,) = plan.groups
        self.assertEqual(group.line_ids, ("reverse1999:2",))
        self.assertEqual(group.resolution, "saved-voice-assignment")
        self.assertEqual(len(group.candidate_inventory), 2)
        self.assertNotIn("playercandidaterhiannon3", plan.prepared_registry().voices)
        with self.assertRaises(PregenerationVoiceError):
            store.create(
                self.chapter,
                settings,
                manifest_path=covering.manifest,
                managed_catalog=True,
            )
        self.bank.write_text('{"updated":true}')
        self.assertIsNone(self.lookup())
        with self.assertRaises(PregenerationVoiceError):
            store.create(
                self.chapter,
                settings,
                manifest_path=covering.manifest,
                managed_catalog=True,
                covering_catalog=covering,
            )

    def test_report_conflict_even_for_unpublished_audio_requires_fresh_catalog(self):
        self.report["candidates"].append(
            dict(self.report["candidates"][0], character="Rhiannon child")
        )
        self.report["candidate_count"] += 1
        self.publish()
        self.assertIsNone(self.lookup())

    def test_unrelated_or_expanded_selection_and_different_policy_miss(self):
        lookup = self.importer.find_covering_voice_candidates
        self.assertIsNone(lookup(self.full, [self.chapter], speech_backend="moss-tts"))
        self.assertIsNone(
            lookup(self.chapter, [self.full], speech_backend="fish-s2-pro")
        )
        self.full = replace(self.full, source_story_index_sha256="b" * 64)
        self.assertIsNone(self.lookup())

    def test_damaged_reference_or_changed_report_misses(self):
        wav = self.manifest.parent / self.document["voices"][0]["references"][0]
        saved = wav.read_bytes()
        wav.write_bytes(b"changed")
        self.assertIsNone(self.lookup())
        wav.write_bytes(saved)
        self.manifest.with_name("report.json").write_text("{}")
        self.assertIsNone(self.lookup())

    def test_rebound_stale_report_or_missing_role_misses(self):
        digest = self.report["story_index_sha256"]
        self.report["story_index_sha256"] = "b" * 64
        self.publish()
        self.assertIsNone(self.lookup())
        self.report["story_index_sha256"] = digest
        self.player["variants"] = self.player["variants"][-1:]
        self.publish()
        self.assertIsNone(self.lookup())


class Reverse1999GameImporterTest(unittest.TestCase):
    def setUp(self):
        config = TemporaryDirectory()
        self.addCleanup(config.cleanup)
        override = patch(
            "vntts.games.reverse1999.importer.get_config_directory",
            return_value=Path(config.name),
        )
        override.start()
        self.addCleanup(override.stop)

    def test_browsing_local_voices_does_not_start_a_game_import(self):
        with TemporaryDirectory() as directory:
            importer = Reverse1999GameImporter(output_root=Path(directory))
            with patch.object(importer, "import_installed") as install:
                self.assertEqual(importer.narrator_characters(cached_only=True), ())
                self.assertEqual(importer.cached_character_voices(), ((), set()))
                install.assert_not_called()

    def test_browser_uses_the_live_spoken_reference_selection_across_roles(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        output = root / "reverse1999"
        index = output / "narrator-index.jsonl"
        spoken = "I can still hear the bells beyond the river."
        rows = []

        def line(role, text=spoken, *, playable=False, bank="story.bnk", media=None):
            sequence = len(rows) + 1
            rows.append(
                {
                    "record_type": "line",
                    "line_id": f"{'playable-voice' if playable else 'story'}:{sequence}",
                    "chapter": "1",
                    "sequence": sequence,
                    "speaker": role,
                    "voice_character": role,
                    "text": text,
                    "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "source_audio_status": "available",
                    "source_audio_id": str(sequence),
                    "source_event": f"voice_{sequence}",
                    "source_bank": bank,
                    "source_media_ids": media or [sequence],
                }
            )

        line("Everyone", "Let's go!")
        line("Investigator II", "No no no no no no.")
        line("Centurion", playable=True, bank="mianvoc_hero123.bnk")
        line("Rhiannon")
        line("Combat only")
        line("Combat only", playable=True, bank="combat.bnk")
        line("Split media", media=[100, 101])
        line("Conflicting transcript", media=[102])
        line(
            "Conflicting transcript",
            "A second line shares this recording.",
            media=[102],
        )
        line("Guest", media=[103])
        line("Guest", media=[103])
        write_story_index_document(
            index, {"game": "Reverse: 1999", "language": "en"}, rows
        )
        (output / "narrator-banks.json").write_text('["Rhiannon", "Bank only"]')
        (output / "english-bank-index.json").write_text('{"version": 6, "banks": []}')
        importer = Reverse1999GameImporter(output_root=root)
        with (
            patch.object(importer, "_bank_index_is_stale", return_value=False),
            patch.object(importer, "import_installed") as install,
            patch.object(importer, "_index_reference_durations") as durations,
            patch.object(importer, "prepare_voice_roles") as prepare,
        ):
            names, automatic = importer.cached_character_voices()
        self.assertEqual(set(names), {row["speaker"] for row in rows} | {"Bank only"})
        self.assertEqual(automatic, {"centurion", "guest"})
        for role in names:
            with self.subTest(role=role):
                if role in {"Centurion", "Guest"}:
                    self.assertTrue(list_narrator_references(index, role))
                else:
                    with self.assertRaisesRegex(
                        StoryVoiceCandidateError,
                        "No suitable installed spoken references",
                    ):
                        list_narrator_references(index, role)
        install.assert_not_called()
        durations.assert_not_called()
        prepare.assert_not_called()

    def test_narrator_list_reopening_reuses_admitted_source_checksums(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "reverse1999"
            story = write_story_index(output)
            narrator = output / "narrator-index.jsonl"
            narrator.write_bytes(story.read_bytes())
            banks = output / "narrator-banks.json"
            banks.write_text('["Rhiannon"]', encoding="utf-8")
            bank_index = output / "english-bank-index.json"
            bank_index.write_text('{"version": 6, "banks": []}', encoding="utf-8")
            importer = Reverse1999GameImporter(output_root=root)
            with patch(
                "r1999extractor.reverse1999_index.bank_index_staleness_reasons",
                return_value=[],
            ) as check_installed:
                self.assertEqual(
                    importer.narrator_characters(), ("Centurion", "Rhiannon")
                )
                with (
                    patch.object(
                        importer_module,
                        "sha256_file",
                        side_effect=AssertionError("rehash"),
                    ),
                    patch.object(
                        importer_module,
                        "read_regular_bytes",
                        side_effect=AssertionError("reread"),
                    ),
                    patch.object(
                        importer_module,
                        "read_regular_text",
                        side_effect=AssertionError("reparse"),
                    ),
                ):
                    reopened = Reverse1999GameImporter(output_root=root)
                    self.assertEqual(
                        reopened.narrator_characters(), ("Centurion", "Rhiannon")
                    )
                self.assertEqual(check_installed.call_count, 2)

                # The extractor publishes replacements atomically, including same-size catalogs.
                previous = banks.stat()
                replacement = banks.with_suffix(".new")
                replacement.write_text('["Sherlock"]', encoding="utf-8")
                os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
                replacement.replace(banks)
                self.assertEqual(
                    importer.narrator_characters(), ("Centurion", "Sherlock")
                )
                bank_index.write_text('{"version": 5, "banks": []}', encoding="utf-8")
                importer.narrator_characters()
                self.assertEqual(check_installed.call_args.args[0]["version"], 5)

    def test_cached_bank_fingerprints_still_check_installed_bank_changes(self):
        from r1999extractor.reverse1999_index import index_version

        with TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "audio"
            audio.mkdir()
            bank = audio / "hero.bnk"
            bank.write_bytes(b"original")
            fingerprint = bank.stat()
            index = root / "english-bank-index.json"
            index.write_text(
                json.dumps(
                    {
                        "version": index_version,
                        "game_audio_directory": str(audio),
                        "bank_count": 1,
                        "banks": [
                            {
                                "path": bank.name,
                                "size": fingerprint.st_size,
                                "mtime_ns": fingerprint.st_mtime_ns,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            check = Reverse1999GameImporter._bank_index_is_stale
            self.assertFalse(check(index))
            with patch.object(
                importer_module,
                "read_regular_text",
                side_effect=AssertionError("reparse"),
            ):
                self.assertFalse(check(index))
                bank.write_bytes(b"updated audio bank")
                self.assertTrue(check(index))

    def test_narrator_source_checksum_reuses_persisted_fine_file_identity(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "narrator-index.jsonl"
            source.write_bytes(b"original")
            checksum = Reverse1999GameImporter._narrator_source_sha256
            with patch(
                "r1999extractor.index_checksums.reusable_index_signature",
                side_effect=source_signature,
            ):
                first = checksum(source, source_signature(source))
                Reverse1999GameImporter._cached_narrator_source_sha256.cache_clear()
                with patch.object(
                    hashlib, "file_digest", side_effect=AssertionError("rehash")
                ):
                    self.assertEqual(checksum(source, source_signature(source)), first)

                # Atomic same-size replacements can preserve mtime, but not inode/ctime.
                previous = source.stat()
                replacement = source.with_suffix(".new")
                replacement.write_bytes(b"replaced")
                os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
                replacement.replace(source)
                second = checksum(source, source_signature(source))
                self.assertNotEqual(second, first)

            # Use the real platform policy: ctime can be birth time on Windows.
            source.write_bytes(b"modified")
            os.utime(source, ns=(previous.st_atime_ns, previous.st_mtime_ns))
            self.assertEqual(
                checksum(source, source_signature(source)), sha256_file(source)
            )

    def test_narrator_list_cold_reopening_uses_persisted_source_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "reverse1999"
            story = write_story_index(output)
            (output / "narrator-index.jsonl").write_bytes(story.read_bytes())
            (output / "narrator-banks.json").write_text('["Rhiannon"]')
            (output / "english-bank-index.json").write_text("{}")
            with (
                patch.object(
                    Reverse1999GameImporter, "_bank_index_is_stale", return_value=False
                ),
                patch(
                    "r1999extractor.index_checksums.reusable_index_signature",
                    side_effect=source_signature,
                ),
            ):
                importer = Reverse1999GameImporter(output_root=root)
                expected = importer.narrator_characters()
                Reverse1999GameImporter._cached_narrator_source_sha256.cache_clear()
                Reverse1999GameImporter._cached_narrator_character_voices.cache_clear()
                with (
                    patch.object(
                        hashlib,
                        "file_digest",
                        side_effect=AssertionError("rehash"),
                    ),
                    patch.object(
                        Reverse1999GameImporter,
                        "_narrator_index_character_voices",
                        side_effect=AssertionError("reparse"),
                    ),
                ):
                    reopened = Reverse1999GameImporter(output_root=root)
                    self.assertEqual(reopened.narrator_characters(), expected)

    def test_narrator_source_checksum_falls_back_without_reusable_identity(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "narrator-index.jsonl"
            source.write_bytes(b"original")
            checksum = Reverse1999GameImporter._narrator_source_sha256
            with patch(
                "r1999extractor.index_checksums.reusable_index_signature",
                side_effect=source_signature,
            ):
                expected = checksum(source, source_signature(source))
            with (
                patch(
                    "r1999extractor.index_checksums.reusable_index_signature",
                    return_value=None,
                ),
                patch.object(
                    hashlib, "file_digest", wraps=hashlib.file_digest
                ) as digest,
            ):
                self.assertEqual(checksum(source, source_signature(source)), expected)
            digest.assert_called_once()

    def test_narrator_source_checksum_rebuilds_invalid_optional_cache(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "narrator-index.jsonl"
            source.write_bytes(b"original")
            signature = source_signature(source)
            cache = source.with_suffix(".jsonl.sha256.json")
            checksum = Reverse1999GameImporter._narrator_source_sha256
            valid = {"version": 1, "signature": signature, "sha256": "0" * 64}
            with patch(
                "r1999extractor.index_checksums.reusable_index_signature",
                side_effect=source_signature,
            ):
                for payload in (
                    "invalid",
                    [],
                    valid | {"version": True},
                    valid | {"sha256": "invalid"},
                    valid | {"signature": [True, *signature[1:]]},
                ):
                    with self.subTest(payload=payload):
                        cache.write_text(json.dumps(payload), encoding="utf-8")
                        Reverse1999GameImporter._cached_narrator_source_sha256.cache_clear()
                        self.assertEqual(
                            checksum(source, signature), sha256_file(source)
                        )

    def test_narrator_list_projection_preserves_voice_and_legacy_status_rules(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = write_story_index(root)
            metadata, *records = [
                json.loads(row) for row in story.read_text().splitlines()
            ]
            banks = root / "narrator-banks.json"
            banks.write_text("[]", encoding="utf-8")
            rows = []
            for index, (speaker, voice, status) in enumerate(
                (
                    ("Alias", "Rhiannon", "installed"),
                    ("Narrator", "Narrator", "installed"),
                    ("Unavailable", "Unavailable", "configured_unavailable"),
                )
            ):
                row = dict(
                    records[0],
                    line_id=f"voice:{index}",
                    speaker=speaker,
                    voice_character=voice,
                    audio_status=status,
                )
                row.pop("source_audio_status", None)
                rows.append(row)
            metadata["line_count"] = len(rows)
            story.write_text(
                "\n".join(json.dumps(row) for row in (metadata, *rows)) + "\n"
            )
            self.assertEqual(
                Reverse1999GameImporter._cached_narrator_character_voices(
                    story, banks, sha256_file(story), sha256_file(banks)
                ),
                (("Rhiannon",), frozenset()),
            )
            for edit in (
                {"speaker": 42},
                {"voice_character": " padded "},
                {"source_audio_status": "absent", "audio_status": "installed"},
                {"audio_status": "invalid"},
            ):
                with self.subTest(edit=edit):
                    changed = [dict(rows[0], **edit), *rows[1:]]
                    story.write_text(
                        "\n".join(json.dumps(row) for row in (metadata, *changed))
                        + "\n"
                    )
                    with self.assertRaises(GameContentImportError):
                        Reverse1999GameImporter._cached_narrator_character_voices(
                            story, banks, sha256_file(story), sha256_file(banks)
                        )

    def test_narrator_banks_keep_mapping_and_list_contracts(self):
        for document in ({"Rhiannon": "hero.bnk"}, ["Rhiannon"], "Rhiannon", [42]):
            with self.subTest(document=document), TemporaryDirectory() as directory:
                story = write_story_index(Path(directory) / "story")
                banks = story.parent / "narrator-banks.json"
                banks.write_text(json.dumps(document), encoding="utf-8")
                arguments = (story, banks, sha256_file(story), sha256_file(banks))
                if isinstance(document, (dict, list)) and document != [42]:
                    names, _automatic = (
                        Reverse1999GameImporter._cached_narrator_character_voices(
                            *arguments
                        )
                    )
                    self.assertIn("Rhiannon", names)
                else:
                    with self.assertRaisesRegex(
                        GameContentImportError, "Narrator banks"
                    ):
                        Reverse1999GameImporter._cached_narrator_character_voices(
                            *arguments
                        )
                    self.assertFalse(
                        (story.parent / "narrator-characters.json").exists()
                    )

    def test_story_catalog_rollback_failure_keeps_extractor_error(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = write_story_index(root / "reverse1999")
            importer = Reverse1999GameImporter(output_root=root)
            with (
                patch.object(
                    importer, "_run", side_effect=RuntimeError("extractor failed")
                ),
                patch(
                    "vntts.games.reverse1999.importer.os.replace",
                    side_effect=OSError("rollback failed"),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "extractor failed") as raised:
                    importer._replace_story_catalog(("extractor",), None)
            self.assertTrue(story.is_file())
            self.assertTrue(
                any(
                    "story catalog rollback failed" in note
                    for note in raised.exception.__notes__
                )
            )

    def test_installed_story_change_check_reuses_saved_file_signatures(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            resources = root / "game"
            bundle = resources / "bundles" / "story.dat"
            bundle.parent.mkdir(parents=True)
            bundle.write_bytes(b"old story")
            configs = root / "configs"
            (configs / "language").mkdir(parents=True)
            (configs / "datacfg_1.dat").write_bytes(b"old config")
            episodes = configs / "datacfg_5.dat"
            episodes.write_bytes(b"old episode config")
            (configs / "language/json_language_en.json.dat").write_bytes(b"old text")
            audio = root / "audio"
            audio.mkdir()
            (audio / "hero.bnk").touch()
            story = write_content(root / "import" / "reverse1999")
            lines = story.read_text().splitlines()
            metadata = json.loads(lines[0])
            metadata["source_bundle"] = str(bundle.resolve())
            metadata["story_text_policy"] = STORY_TEXT_POLICY
            lines[0] = json.dumps(metadata)
            story.write_text("\n".join(lines) + "\n")
            importer = Reverse1999GameImporter(output_root=root / "import")
            roots = (resources, configs, audio)
            importer._remember_installation(roots)
            bank_index = story.parent / "english-bank-index.json"

            with patch.object(importer, "_bank_index_is_stale", return_value=False):
                self.assertTrue(importer.installed_story_changed())
                bank_index.write_text("{}")
                self.assertFalse(importer.installed_story_changed())
                importer._remember_story_inputs(story, roots)
                with patch("vntts.games.reverse1999.importer.MAP_CONTENT_VERSION", 999):
                    self.assertTrue(importer.installed_story_changed())
                self.assertFalse(importer.installed_story_changed())
                bundle.write_bytes(b"newer story content")
                self.assertTrue(importer.installed_story_changed())
                importer._remember_story_inputs(story, roots)
                self.assertFalse(importer.installed_story_changed())
                (configs / "datacfg_1.dat").write_bytes(b"new config")
                self.assertTrue(importer.installed_story_changed())
                importer._remember_story_inputs(story, roots)
                self.assertFalse(importer.installed_story_changed())
                episodes.write_bytes(b"new episode config")
                self.assertTrue(importer.installed_story_changed())
                importer._remember_story_inputs(story, roots)
                (configs / "datacfg_6.dat").touch()
                self.assertTrue(importer.installed_story_changed())
                importer._remember_story_inputs(story, roots)
            with patch.object(importer, "_bank_index_is_stale", return_value=True):
                self.assertTrue(importer.installed_story_changed())

    def test_story_text_policy_refreshes_managed_catalog_without_source_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = write_content(root / "reverse1999")
            lines = story.read_text().splitlines()
            metadata = json.loads(lines[0])
            importer = Reverse1999GameImporter(output_root=root)
            with patch.object(importer, "_previous_installation", return_value=None):
                self.assertTrue(importer.installed_story_changed())
                for policy, changed in (
                    ("old-policy", True),
                    (STORY_TEXT_POLICY, False),
                ):
                    with self.subTest(policy=policy):
                        metadata["story_text_policy"] = policy
                        lines[0] = json.dumps(metadata)
                        story.write_text("\n".join(lines) + "\n")
                        self.assertEqual(importer.installed_story_changed(), changed)

    def test_story_change_check_handles_nonobject_source_metadata(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = root / "reverse1999" / "story-index.jsonl"
            story.parent.mkdir()
            importer = Reverse1999GameImporter(output_root=root)
            with patch.object(
                importer, "_previous_installation", return_value=(root, root, root)
            ):
                for metadata in ([], None, True, 1, "metadata"):
                    with self.subTest(metadata=metadata):
                        story.write_text(json.dumps(metadata) + "\n", encoding="utf-8")
                        self.assertFalse(importer.installed_story_changed())

    def test_source_signatures_reject_noninteger_versions_and_counts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = root / "story-index.jsonl"
            story.write_bytes(b"x")
            inputs = tuple(root / f"input-{index}" for index in range(4))
            for path in inputs:
                path.write_bytes(b"x")
            importer = Reverse1999GameImporter(output_root=root)
            saved = {
                "version": 5,
                "map_content_version": importer_module.MAP_CONTENT_VERSION,
                "source_audio_completeness_policy": SOURCE_AUDIO_COMPLETENESS_POLICY,
                "story_index": importer._file_signature(story),
                "inputs": {
                    str(path): importer._file_signature(path) for path in inputs
                },
            }
            self.assertFalse(importer._saved_story_inputs_changed(story, saved))
            for outdated in (
                saved | {"version": 4},
                saved | {"map_content_version": 2},
                saved | {"source_audio_completeness_policy": "old-policy"},
            ):
                self.assertTrue(importer._saved_story_inputs_changed(story, outdated))
            for version in (True, 1.0):
                with self.subTest(version=version):
                    self.assertTrue(
                        importer._saved_story_inputs_changed(
                            story, saved | {"version": version}
                        )
                    )
            for target in ("story_index", "inputs"):
                for count in (True, 1.0):
                    with self.subTest(target=target, count=count):
                        malformed = json.loads(json.dumps(saved))
                        signature = (
                            malformed["story_index"]
                            if target == "story_index"
                            else malformed["inputs"][str(inputs[0])]
                        )
                        signature[0] = count
                        self.assertTrue(
                            importer._saved_story_inputs_changed(story, malformed)
                        )

    def test_narrator_banks_replacement_cannot_publish_names_under_old_digest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = write_story_index(root)
            banks = root / "narrator-banks.json"
            original = b'["Rhiannon"]'
            banks.write_bytes(original)
            story_checksum = sha256_file(story)
            banks_checksum = sha256_file(banks)
            read_bytes = importer_module.read_regular_bytes
            captures = []

            def replaced_read(path):
                if path != banks:
                    return read_bytes(path)
                captures.append(path)
                banks.write_bytes(b'["Unbound character"]')
                try:
                    return read_bytes(path)
                finally:
                    banks.write_bytes(original)

            with (
                patch.object(importer_module, "read_regular_bytes", replaced_read),
                self.assertRaisesRegex(GameContentImportError, "banks changed while"),
            ):
                Reverse1999GameImporter._cached_narrator_character_voices(
                    story, banks, story_checksum, banks_checksum
                )
            self.assertEqual(captures, [banks])
            self.assertEqual(banks.read_bytes(), original)
            self.assertFalse((root / "narrator-characters.json").exists())

    def test_optional_voice_caches_require_integer_versions(self):
        for version in (1, 2, 3, True, 1.0, 2.0, 3.0):
            with self.subTest(version=version), TemporaryDirectory() as directory:
                root = Path(directory)
                story = write_story_index(root)
                banks = root / "narrator-banks.json"
                banks.write_text('["Rhiannon"]', encoding="utf-8")
                checksum = sha256_file(story)
                atomic_write_json(
                    root / "playable-voice-roles.json",
                    {"version": version, "index_sha256": checksum, "roles": ["cached"]},
                )
                with self.subTest(cache="playable"):
                    self.assertEqual(
                        _cached_playable_voice_roles(story),
                        {"cached"}
                        if type(version) is int and version == 2
                        else {"centurion"},
                    )
                atomic_write_json(
                    root / "narrator-characters.json",
                    {
                        "version": version,
                        "story_index_sha256": checksum,
                        "narrator_banks_sha256": sha256_file(banks),
                        "characters": ["Cached"],
                        "automatic_roles": ["cached"],
                    },
                )
                names, automatic = (
                    Reverse1999GameImporter._cached_narrator_character_voices(
                        story, banks, checksum, sha256_file(banks)
                    )
                )
                self.assertEqual(
                    (names, automatic),
                    (("Cached",), {"cached"})
                    if type(version) is int and version == 3
                    else (("Centurion", "Rhiannon"), set()),
                )

    def test_narrator_cache_rejects_changed_inputs_before_publication(self):
        for changed_source in ("story", "banks"):
            with (
                self.subTest(changed_source=changed_source),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                story = write_story_index(root)
                banks = root / "narrator-banks.json"
                banks.write_text('["Rhiannon"]', encoding="utf-8")
                index_sha256 = sha256_file(story)
                banks_sha256 = sha256_file(banks)
                if changed_source == "story":
                    story.write_text(
                        story.read_text(encoding="utf-8").replace(
                            "Centurion", "Changed"
                        ),
                        encoding="utf-8",
                    )
                else:
                    banks.write_text('["Changed"]', encoding="utf-8")
                with self.assertRaisesRegex(
                    (GameContentImportError, ValueError), "changed"
                ):
                    Reverse1999GameImporter._cached_narrator_character_voices(
                        story, banks, index_sha256, banks_sha256
                    )
                self.assertFalse((root / "narrator-characters.json").exists())

    def test_narrator_checksum_disappearance_uses_import_error_boundary(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "reverse1999"
            story = write_story_index(output)
            (output / "narrator-index.jsonl").write_bytes(story.read_bytes())
            (output / "narrator-banks.json").write_text("[]", encoding="utf-8")
            (output / "english-bank-index.json").write_text("{}", encoding="utf-8")
            importer = Reverse1999GameImporter(output_root=root)
            with (
                patch.object(
                    importer,
                    "_bank_index_is_stale",
                    side_effect=lambda _path: (
                        (output / "narrator-index.jsonl").unlink(),
                        False,
                    )[1],
                ),
            ):
                with self.assertRaises(GameContentImportError) as raised:
                    importer.narrator_characters()
            self.assertIsInstance(raised.exception.__cause__, FileNotFoundError)

    def test_precancelled_import_does_not_start_a_process(self):
        with TemporaryDirectory() as directory:
            process_factory = Mock(return_value=RunningProcess())
            importer = Reverse1999GameImporter(
                command=("worker",),
                output_root=directory,
                popen_factory=process_factory,
            )
            cancelled = Event()
            cancelled.set()
            with self.assertRaises(GameContentImportCancelled):
                importer.import_installed(cancelled)
            process_factory.assert_not_called()

    def test_prepares_selected_stage_semantics_as_an_immutable_successor(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "content" / "story-index.jsonl"
            source.parent.mkdir(parents=True)
            text = "Original game voice."
            text_hash = hashlib.sha256(text.encode()).hexdigest()
            write_story_index_document(
                source,
                {"game": "Reverse: 1999", "language": "en"},
                [
                    {
                        "record_type": "line",
                        "line_id": "voice:1",
                        "chapter": "314501",
                        "sequence": 1,
                        "speaker": "A",
                        "text": text,
                        "text_sha256": text_hash,
                        "kind": "dialogue",
                        "source_audio_status": "available",
                        "source_bank": "voice.bnk",
                        "source_media_ids": [7],
                        "available_media_ids": [7],
                    },
                    {
                        "record_type": "line",
                        "line_id": "voice:untimed",
                        "chapter": "314501",
                        "sequence": 2,
                        "speaker": "A",
                        "text": "Cue without an exact media route.",
                        "kind": "dialogue",
                        "source_audio_status": "available",
                        "source_bank": "voice.bnk",
                        "source_media_ids": [8],
                        "available_media_ids": [],
                    },
                ],
            )
            content = inspect_story_index(source, provider_id="reverse1999")
            job = PregenerationJobStore(root / "jobs").create_or_resume(
                content, ("chapter:314501",)
            )
            importer = Reverse1999GameImporter(output_root=root / "imports")
            bank_index = (
                importer.output_root / "reverse1999" / "english-bank-index.json"
            )
            bank_index.parent.mkdir(parents=True)
            bank_index.write_text("{}", encoding="utf-8")
            model = root / "model"
            model.mkdir()
            original = source.read_bytes()

            def publish(arguments, _cancel_event, **_options):
                if "--evidence-output" not in arguments:
                    selected_source = load_story_index_document(
                        Path(arguments[arguments.index("--story-index") + 1])
                    )
                    self.assertNotIn("source_audio_semantics", selected_source.metadata)
                    self.assertNotIn(
                        "source_audio_semantic_evidence_entry_id",
                        selected_source.records[0].to_record(),
                    )
                    record = {
                        **selected_source.records[0].to_record(),
                        "source_audio_duration_seconds": 1.0,
                        "source_audio_duration_media_id": 7,
                        "source_audio_duration_media_sha256": "a" * 64,
                        "source_audio_duration_sample_rate": 24000,
                        "source_audio_duration_sample_count": 24000,
                        "source_audio_duration_decoder": "test",
                        "source_audio_completeness": "unknown",
                        "source_audio_completeness_reason": (
                            "duration-plausible-but-semantic-coverage-unverified"
                        ),
                    }
                    untimed = selected_source.records[1].to_record()
                    write_story_index_document(
                        Path(arguments[arguments.index("--output") + 1]),
                        {
                            **selected_source.metadata,
                            "game": "Reverse: 1999",
                            "language": "en",
                            "source_audio_completion": "verified-media-duration-seconds",
                        },
                        [record, untimed],
                    )
                    return "", ""
                timed = Path(arguments[arguments.index("--story-index") + 1])
                timed_document = load_story_index_document(timed)
                record = timed_document.records[0].to_record()
                untimed = timed_document.records[1].to_record()
                evidence_path = Path(
                    arguments[arguments.index("--evidence-output") + 1]
                )
                evidence = write_source_audio_semantic_evidence(
                    evidence_path,
                    method=BOUNDED_SEMANTIC_EVIDENCE_METHOD,
                    line_id="voice:1",
                    text=text,
                    media_id=None,
                    snapshot="test",
                    generated_at="2026-09-29T00:00:00+00:00",
                )
                record.update(
                    source_audio_completeness="full",
                    source_audio_completeness_reason=(
                        "matched-normalized-asr-transcript"
                    ),
                    source_audio_semantic_evidence_id=evidence.evidence_id,
                    source_audio_semantic_evidence_entry_id=evidence.entry_id,
                )
                write_story_index_document(
                    Path(arguments[arguments.index("--story-output") + 1]),
                    {
                        **timed_document.metadata,
                        "game": "Reverse: 1999",
                        "language": "en",
                        "source_audio_completion": "verified-media-duration-seconds",
                        "source_audio_semantics": {
                            "evidence_id": evidence.evidence_id,
                            "evidence_sha256": evidence.sha256,
                            "method": BOUNDED_SEMANTIC_EVIDENCE_METHOD,
                            "selected_chapters": ["314501"],
                            "applied_count": 1,
                        },
                    },
                    [record, untimed],
                )
                return "", ""

            def publish_semantics(_command, arguments, cancel_event, *_args, **options):
                run(arguments, cancel_event, **options)
                return "loaded", 1.0

            with (
                patch(
                    "vntts.games.reverse1999.importer.ensure_game_decoder",
                    return_value=root / "vgmstream-cli",
                ),
                patch.object(importer, "_publisher_command", return_value=("worker",)),
                patch.object(importer, "_resolve_asr_model", return_value=model),
                patch.object(importer, "_run", side_effect=publish) as run,
                patch.object(
                    importer._semantic_worker, "run", side_effect=publish_semantics
                ),
            ):
                successor = importer.prepare_source_audio_semantics(job)
                cached = importer.prepare_source_audio_semantics(job)
                self.assertEqual(
                    cached.story_index_sha256, successor.story_index_sha256
                )
                self.assertEqual(run.call_count, 2)

                self._assert_legacy_semantics_migrate(
                    root, successor, job, importer, run
                )

            self.assertEqual(
                successor.story_index.parent.name, SOURCE_AUDIO_COMPLETENESS_POLICY
            )

            self.assertEqual(source.read_bytes(), original)
            self.assertNotEqual(successor.story_index, source)
            self.assertEqual(successor.catalog_story_index, source.resolve())
            self.assertEqual(successor.selections[0].original_audio_lines, 1)
            self.assertEqual(successor.selections[0].generation_lines, 1)
            self.assertFalse(
                (successor.story_index.parent / "timed-story-index.jsonl").exists()
            )
            semantic_arguments = run.call_args_list[1].args[0]
            duration_arguments = run.call_args_list[0].args[0]
            shared_cache = str(
                importer.output_root / "reverse1999" / "source-audio-analysis-cache"
            )
            for arguments in (duration_arguments, semantic_arguments):
                self.assertEqual(
                    arguments[arguments.index("--cache-dir") + 1], shared_cache
                )
            self.assertEqual(
                semantic_arguments[semantic_arguments.index("--chapter") + 1],
                "314501",
            )

    def _assert_legacy_semantics_migrate(self, root, successor, job, importer, run):
        previous_calls = run.call_count
        legacy = root / "legacy" / "story-index.jsonl"
        legacy.parent.mkdir()
        previous = load_story_index_document(successor.story_index)
        authority = json.loads(
            successor.story_index.with_name(
                "source-audio-semantic-evidence.json"
            ).read_text()
        )
        authority["model"].pop("preprocessing")
        authority["evidence_id"] = canonical_document_sha256(
            {
                k: v
                for k, v in authority.items()
                if k not in {"generated_at", "evidence_id"}
            }
        )
        sidecar = legacy.with_name("source-audio-semantic-evidence.json")
        atomic_write_json(sidecar, authority, sort_keys=True)
        metadata = previous.metadata
        metadata["source_audio_semantics"].update(
            evidence_id=authority["evidence_id"],
            evidence_sha256=sha256_file(sidecar),
        )
        records = [record.to_record() for record in previous.records]
        records[0]["source_audio_semantic_evidence_id"] = authority["evidence_id"]
        write_story_index_document(legacy, metadata, records)
        legacy_bytes, sidecar_bytes = legacy.read_bytes(), sidecar.read_bytes()
        legacy_content = inspect_story_index(legacy, provider_id="reverse1999")
        legacy_job = PregenerationJobStore(root / "jobs").create_or_resume(
            legacy_content, job.selected_story_ids
        )
        upgraded = importer.prepare_source_audio_semantics(legacy_job)
        repeated = importer.prepare_source_audio_semantics(legacy_job)
        self.assertEqual(run.call_count, previous_calls + 2)
        self.assertEqual(upgraded.story_index_sha256, repeated.story_index_sha256)
        self.assertEqual(legacy.read_bytes(), legacy_bytes)
        self.assertEqual(sidecar.read_bytes(), sidecar_bytes)

    def test_source_asr_preprocessing_contract_matches_extractor(self):
        from r1999extractor.source_audio_semantics import (
            SEMANTIC_EVIDENCE_PREPROCESSING as recipe,
        )

        self.assertEqual(SEMANTIC_EVIDENCE_PREPROCESSING, recipe)

    def test_semantic_worker_caps_default_threads_and_preserves_explicit_environment(
        self,
    ):
        for cpu_count, override, frozen, expected_threads in (
            (8, {}, False, "4"),
            (2, {}, False, "2"),
            (None, {}, False, "1"),
            (8, {"OMP_NUM_THREADS": "8"}, False, None),
            (8, {"MKL_NUM_THREADS": "8"}, False, None),
            (8, {"OMP_NUM_THREADS": ""}, False, None),
            (8, {}, True, "4"),
        ):
            with (
                self.subTest(cpu_count=cpu_count, override=override, frozen=frozen),
                TemporaryDirectory() as directory,
                patch.dict(
                    os.environ, {"EXISTING": "preserved", **override}, clear=True
                ),
                patch(
                    "vntts.games.reverse1999.importer.os.cpu_count",
                    return_value=cpu_count,
                ),
                patch.object(sys, "frozen", frozen, create=True),
            ):
                root = Path(directory)
                importer = Reverse1999GameImporter(output_root=root)
                with (
                    patch.object(
                        importer, "_resolve_asr_model", return_value=root / "model"
                    ),
                    patch.object(
                        importer._semantic_worker, "run", return_value=("unused", None)
                    ) as run,
                ):
                    importer._publish_source_audio_semantics(
                        root / "timed.jsonl",
                        root / "semantic.jsonl",
                        root / "evidence.json",
                        root / "banks.json",
                        root / "decoder",
                        ("314501",),
                        None,
                        progress=None,
                        provision_model=False,
                        scan_progress=Mock() if frozen else None,
                    )

                expected_environment = {"EXISTING": "preserved", **override}
                if expected_threads is not None:
                    expected_environment.update(
                        OMP_NUM_THREADS=expected_threads,
                        MKL_NUM_THREADS=expected_threads,
                    )
                child_environment = run.call_args.kwargs["environment"]
                self.assertEqual(child_environment, expected_environment)
                self.assertEqual(
                    dict(os.environ), {"EXISTING": "preserved", **override}
                )
                if frozen:
                    self.assertEqual(
                        run.call_args.args[0],
                        (
                            sys.executable,
                            "--source-audio-publisher-worker",
                            "semantics",
                        ),
                    )

    def test_failed_update_restores_previous_story_catalog(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = write_content(root / "import" / "reverse1999")
            original = story.read_bytes()
            importer = Reverse1999GameImporter(
                command=("extractor",), output_root=root / "import"
            )

            def fail_after_story_write(_arguments, _cancel_event):
                replacement = story.with_suffix(".new")
                replacement.write_bytes(b"partial new catalog")
                os.replace(replacement, story)
                raise GameContentImportError("later importer step failed")

            with patch.object(importer, "_run", side_effect=fail_after_story_write):
                with self.assertRaisesRegex(GameContentImportError, "later"):
                    importer.import_installed()
            self.assertEqual(story.read_bytes(), original)

    def test_failed_first_import_removes_rejected_story_catalog(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "import"
            story = output / "reverse1999" / "story-index.jsonl"
            importer = Reverse1999GameImporter(
                command=("extractor",), output_root=output
            )

            def fail_after_story_write(_arguments, _cancel_event):
                story.parent.mkdir(parents=True)
                story.write_bytes(b"partial new catalog")
                raise GameContentImportError("later importer step failed")

            with patch.object(importer, "_run", side_effect=fail_after_story_write):
                with self.assertRaisesRegex(GameContentImportError, "later"):
                    importer.import_installed()
            self.assertFalse(story.exists())

    def test_failed_import_records_saved_source_fallback_and_process_details(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            process = FinishedProcess(
                2,
                stdout="Importing installed game\n",
                stderr="config-candidate: datacfg_1.dat missing\n"
                "Unable to find installed game configs\n",
            )
            importer = Reverse1999GameImporter(
                output_root=output,
                command=("extractor",),
                popen_factory=Mock(return_value=process),
            )
            with patch("vntts.support.record_game_import") as record:
                with self.assertRaisesRegex(
                    GameContentImportError, "Unable to find installed game configs"
                ):
                    importer.import_installed()
            events = [(call.args[0], call.kwargs) for call in record.call_args_list]
            self.assertTrue(
                any(
                    stage == "saved-source" and details.get("exists") is False
                    for stage, details in events
                )
            )
            self.assertTrue(
                any(
                    stage == "saved-source"
                    and details.get("exception_type") == "FileNotFoundError"
                    for stage, details in events
                )
            )
            self.assertTrue(
                any(
                    stage == "import-roots"
                    and "auto-discovery" in details.get("reason", "")
                    for stage, details in events
                )
            )
            preflight_end = next(
                index
                for index, (stage, details) in enumerate(events)
                if stage == "import-preflight" and details["outcome"] == "complete"
            )
            process_start = next(
                index
                for index, (stage, _) in enumerate(events)
                if stage == "process-start"
            )
            self.assertLess(preflight_end, process_start)
            terminal = next(
                details for stage, details in events if stage == "process-exit"
            )
            self.assertEqual(terminal["exit_code"], 2)
            self.assertGreaterEqual(terminal["elapsed_ms"], 0)
            stderr = next(
                details for stage, details in events if stage == "process-stderr"
            )
            self.assertIn("datacfg_1.dat missing", stderr["stderr_tail"])

    def test_semantic_preflight_cancellation_records_safe_terminal_timing(self):
        from types import SimpleNamespace

        importer = Reverse1999GameImporter()
        job = SimpleNamespace(
            provider_id=importer.provider_id, game=importer.display_name
        )
        error = GameContentImportCancelled("private dialogue and path")
        with (
            patch("vntts.support.record_game_import") as record,
            patch.object(
                importer, "_selected_source_audio_snapshot", side_effect=error
            ),
            patch.object(importer, "_run") as run,
        ):
            with self.assertRaises(GameContentImportCancelled) as raised:
                importer.prepare_source_audio_semantics(job)
        self.assertIs(raised.exception, error)
        run.assert_not_called()
        events = [(call.args[0], call.kwargs) for call in record.call_args_list]
        self.assertEqual(
            [stage for stage, _ in events], ["source-audio-semantic-preflight"] * 2
        )
        self.assertEqual(events[0][1]["outcome"], "started")
        self.assertEqual(events[1][1]["outcome"], "cancelled")
        self.assertGreaterEqual(events[1][1]["elapsed_ms"], 0)
        self.assertEqual(events[1][1]["exception_type"], "GameContentImportCancelled")
        self.assertNotIn("private dialogue", str(events))
        self.assertEqual(events[0][1]["operation_id"], events[1][1]["operation_id"])

    def test_folder_diagnostics_identify_missing_required_config(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "configs").mkdir()
            (root / "configs" / "datacfg_1.dat").touch()
            with patch("vntts.support.record_game_import") as record:
                with self.assertRaises(GameContentImportError):
                    resolve_reverse1999_installation(root)
            candidate = next(
                call.kwargs
                for call in record.call_args_list
                if call.args[0] == "config-candidate"
            )
            self.assertEqual(
                candidate["missing"], ["language/json_language_en.json.dat"]
            )

    def test_installation_search_skips_bundle_contents(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bundles" / "decoy" / "configs").mkdir(parents=True)
            resources = root / "content"
            configs = resources / "configs"
            (configs / "language").mkdir(parents=True)
            (configs / "datacfg_1.dat").touch()
            (configs / "language" / "json_language_en.json.dat").touch()
            audio = resources / "audios" / "en"
            audio.mkdir(parents=True)
            (audio / "voice.bnk").touch()

            with patch("vntts.support.record_game_import") as record:
                resolved = resolve_reverse1999_installation(root)

            self.assertEqual(
                resolved, (root.resolve(), configs.resolve(), audio.resolve())
            )
            result = next(
                call.kwargs
                for call in record.call_args_list
                if call.args[0] == "folder-result"
            )
            self.assertGreaterEqual(result["elapsed_ms"], 0)

    def test_narrator_decoder_uses_cancellable_subprocess_runner(self):
        cancellation = Event()
        process = RunningProcess()

        def start_process(*args, **kwargs):
            cancellation.set()
            return process

        importer = Reverse1999GameImporter(
            popen_factory=Mock(side_effect=start_process)
        )
        with self.assertRaises(GameContentImportCancelled):
            importer._decode_narrator(
                ["decoder", "-i", "source.wem"],
                capture_output=True,
                text=True,
                cancel_event=cancellation,
            )
        self.assertTrue(process.terminated)

    def test_narrator_listing_needs_no_decoder_and_selection_reaches_extractor(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            importer = Reverse1999GameImporter(output_root=root, command=("extractor",))
            manifest = (
                root / "reverse1999" / "voice-candidates" / "one" / "manifest.json"
            )
            manifest.parent.mkdir(parents=True)
            manifest.write_text("{}")
            with (
                patch(
                    "r1999extractor.narrator_references.NarratorReferenceSession",
                ) as listing,
                patch(
                    "vntts.games.reverse1999.importer.ensure_game_decoder",
                    return_value=root / "decoder",
                ) as decoder,
                patch.object(
                    importer,
                    "_run",
                    return_value=(json.dumps({"voice_manifest": str(manifest)}), ""),
                ) as run,
                patch.object(importer, "command", return_value=None) as command,
            ):
                session = listing.return_value
                session.references = ("line",)
                session.role = "Centurion"
                session.prepare.return_value = manifest
                self.assertEqual(importer.narrator_references("Centurion"), ("line",))
                listing.assert_called_once_with(
                    root / "reverse1999" / "narrator-index.jsonl",
                    root / "reverse1999" / "english-bank-index.json",
                    "Centurion",
                    root / "reverse1999" / "voice-candidates",
                )
                decoder.assert_not_called()
                run.assert_not_called()
                importer.prepare_voice_roles(
                    ("Centurion",), narrator=True, narrator_line_id="playable:5"
                )
                command.assert_not_called()
                self.assertEqual(
                    session.prepare.call_args.kwargs["line_id"], "playable:5"
                )
                self.assertEqual(
                    session.prepare.call_args.kwargs["decoder"], root / "decoder"
                )
                run.assert_not_called()

    def test_narrator_upgrade_reuses_previously_imported_custom_installation(self):
        self.enterContext(
            patch(
                "vntts.games.reverse1999.map_content._load_tables",
                return_value=({}, {}),
            )
        )
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            streaming_assets = root / "custom-drive" / "game" / "StreamingAssets"
            resources = streaming_assets / "PersistentRoot"
            (resources / "bundles").mkdir(parents=True)
            bundle = resources / "bundles" / "story.dat"
            bundle.touch()
            windows = streaming_assets / "Windows"
            (windows / "bundles").mkdir(parents=True)
            (windows / "bundles" / "other-story.dat").touch()
            configs = windows / "configs"
            (configs / "language").mkdir(parents=True)
            (configs / "datacfg_1.dat").touch()
            (configs / "language" / "json_language_en.json.dat").touch()
            audio = windows / "audios" / "Windows" / "en"
            audio.mkdir(parents=True)
            (audio / "hero.bnk").touch()
            output = root / "imports"
            story = write_content(output / "reverse1999")
            lines = story.read_text().splitlines()
            metadata = json.loads(lines[0])
            metadata["source_bundle"] = str(bundle)
            lines[0] = json.dumps(metadata)
            story.write_text("\n".join(lines) + "\n")
            # Existing narrator files do not mean the old single-folder scan is complete.
            (story.parent / "narrator-index.jsonl").write_text(story.read_text())
            (story.parent / "narrator-banks.json").write_text("{}")
            (story.parent / "english-bank-index.json").write_text(
                json.dumps(
                    {"version": 5, "game_audio_directory": str(audio), "banks": []}
                )
            )

            def finish_import(arguments, _cancel):
                self.assertEqual(
                    arguments[arguments.index("--resource-root") + 1], str(resources)
                )
                self.assertEqual(
                    arguments[arguments.index("--config-directory") + 1], str(configs)
                )
                self.assertEqual(
                    arguments[arguments.index("--game-audio-directory") + 1], str(audio)
                )
                (story.parent / "narrator-index.jsonl").write_text(story.read_text())
                (story.parent / "narrator-banks.json").write_text(
                    '{"Centurion": "hero.bnk"}'
                )
                from r1999extractor.reverse1999_index import build_bank_index

                build_bank_index(audio, output=story.parent / "english-bank-index.json")

            importer = Reverse1999GameImporter(
                command=("extractor",), output_root=output
            )
            with patch.object(importer, "_run", side_effect=finish_import) as run:
                self.assertIn("Centurion", importer.narrator_characters())
                self.assertIn("Centurion", importer.narrator_characters())
                run.assert_called_once()
                (story.parent / "english-bank-index.json").unlink()
                self.assertIn("Centurion", importer.narrator_characters())
                self.assertEqual(run.call_count, 2)

            # A fresh importer can recover after the entire disposable tree is removed.
            saved_story = story.read_text()
            shutil.rmtree(output)
            restarted = Reverse1999GameImporter(
                command=("extractor",), output_root=output
            )

            def reimport(arguments, cancel):
                story.parent.mkdir(parents=True)
                story.write_text(saved_story)
                finish_import(arguments, cancel)

            with patch.object(restarted, "_run", side_effect=reimport):
                self.assertIn("Centurion", restarted.narrator_characters())

    def test_automatic_import_uses_same_split_roots_for_extractor_and_map(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        resources = root / "story"
        configs = root / "data" / "configs"
        audio = root / "sounds" / "en"
        (resources / "bundles").mkdir(parents=True)
        (configs / "language").mkdir(parents=True)
        (configs / "datacfg_1.dat").touch()
        (configs / "language/json_language_en.json.dat").touch()
        audio.mkdir(parents=True)
        (audio / "hero.bnk").touch()
        importer = Reverse1999GameImporter(output_root=root / "import")

        def finish(arguments, cancel):
            for flag, path in (
                ("--resource-root", resources),
                ("--config-directory", configs),
                ("--game-audio-directory", audio),
            ):
                self.assertEqual(arguments[arguments.index(flag) + 1], str(path))
            write_content(importer.output_root / "reverse1999")

        with (
            patch(
                "r1999extractor.story_index.find_game_resource_root",
                return_value=resources,
            ),
            patch(
                "r1999extractor.reverse1999_config.find_game_config_directory",
                return_value=configs,
            ),
            patch(
                "r1999extractor.reverse1999_voice_import.find_game_audio_directory",
                return_value=audio,
            ),
            patch.object(importer, "_run", side_effect=finish),
            patch(
                "vntts.games.reverse1999.map_content._load_tables",
                return_value=({}, {}),
            ) as load,
        ):
            content = importer.import_installed()
        load.assert_called_once_with(configs)
        self.assertEqual(importer._previous_installation(), (resources, configs, audio))
        metadata = load_story_index_document(content.story_index).metadata
        self.assertEqual(
            metadata["map_content_version"], importer_module.MAP_CONTENT_VERSION
        )

    def test_import_publishes_portraits_for_the_final_story_before_voice_selection(
        self,
    ):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        importer = Reverse1999GameImporter(output_root=root)
        story = write_content(root / "reverse1999")
        directory = story.parent / "portraits"
        directory.mkdir()
        face = directory / "story-27.png"
        face.write_bytes(b"portrait")

        def publish(index, *, progress=None):
            if progress:
                progress({"processed": 1, "total": 1, "state": "publishing"})
            atomic_write_json(
                directory / "characters.json",
                {
                    "schema": "r1999.story-portraits",
                    "schema_version": 1,
                    "story_index_sha256": sha256_file(index),
                    "characters": {"Rhiannon": face.name},
                    "portraits": {face.name: sha256_file(face)},
                },
            )

        publish(story)
        initial = sha256_file(story)
        observed = []
        with (
            patch.object(importer, "_run"),
            patch(
                "vntts.games.reverse1999.map_content._load_tables",
                return_value=({}, {}),
            ),
            patch(
                "r1999extractor.story_portraits.prepare_story_portraits",
                side_effect=publish,
            ) as prepare,
        ):
            _, content = importer._replace_story_catalog(
                (), None, observed.append, roots=(root, root, root)
            )
            self.assertNotEqual(initial, content.catalog_story_index_sha256)
            self.assertIsNone(character_portraits(story, initial))
            self.assertEqual(
                character_portraits(story, content.catalog_story_index_sha256),
                {"rhiannon": (str(face), sha256_file(face))},
            )
            self.assertIn(
                SourceAudioProgress("portraits", 1, 1, "publishing"), observed
            )
            importer._replace_story_catalog((), None, None, roots=(root, root, root))
            prepare.assert_called_once_with(story, progress=ANY)

    def test_portrait_refresh_is_optional_but_honors_import_cancellation(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        importer = Reverse1999GameImporter(output_root=root)
        story = write_content(root / "reverse1999")
        cancelled = Event()
        with patch(
            "r1999extractor.story_portraits.prepare_story_portraits",
            side_effect=OSError("missing optional artwork"),
        ) as prepare:
            importer._refresh_story_portraits(story, cancelled, None)
            cancelled.set()
            prepare.side_effect = lambda index, progress: progress({})
            with self.assertRaises(GameContentImportCancelled):
                importer._refresh_story_portraits(story, cancelled, None)

    def test_explicit_and_automatic_imports_remember_validated_roots(self):
        self.enterContext(
            patch(
                "vntts.games.reverse1999.map_content._load_tables",
                return_value=({}, {}),
            )
        )
        for explicit in (False, True):
            with self.subTest(explicit=explicit), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                resources = root / "game"
                (resources / "bundles").mkdir(parents=True)
                bundle = resources / "bundles" / "story.dat"
                bundle.touch()
                configs = resources / "configs"
                (configs / "language").mkdir(parents=True)
                (configs / "datacfg_1.dat").touch()
                (configs / "language/json_language_en.json.dat").touch()
                audio = resources / "en"
                audio.mkdir()
                (audio / "hero.bnk").touch()
                output = root / "imports"
                saved = root / "config" / "installation.json"
                importer = Reverse1999GameImporter(
                    command=("extractor",), output_root=output, installation_file=saved
                )

                def finish(arguments, cancel):
                    story = write_content(output / "reverse1999")
                    lines = story.read_text().splitlines()
                    metadata = json.loads(lines[0])
                    metadata["source_bundle"] = str(bundle)
                    story.write_text(
                        "\n".join([json.dumps(metadata), *lines[1:]]) + "\n"
                    )

                with patch.object(importer, "_run", side_effect=finish):
                    importer.import_installed(
                        installation_root=resources if explicit else None
                    )
                self.assertTrue(saved.is_file())
                shutil.rmtree(output)
                restarted = Reverse1999GameImporter(
                    output_root=output, installation_file=saved
                )
                self.assertEqual(
                    restarted._previous_installation(), (resources, configs, audio)
                )
                self.assertEqual(restarted.selected_installation_root(), resources)
                # Removed game sources and malformed settings must allow fresh discovery.
                bundle.unlink()
                (configs / "datacfg_1.dat").unlink()
                self.assertIsNone(restarted._previous_installation())
                for malformed in (
                    "null",
                    "[]",
                    "{}",
                    "not json",
                    "[" * 100000 + "0" + "]" * 100000,
                ):
                    saved.write_text(malformed)
                    self.assertIsNone(restarted._previous_installation())

    def test_failed_or_cancelled_selection_preserves_last_successful_installation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            saved = root / "installation.json"
            saved.write_text('{"previous": "selection"}')
            importer = Reverse1999GameImporter(
                command=("extractor",),
                output_root=root / "imports",
                installation_file=saved,
            )
            for error in (
                OSError("startup"),
                GameContentImportError("failed"),
                GameContentImportCancelled("cancelled"),
            ):
                with (
                    self.subTest(error=error),
                    patch(
                        "vntts.games.reverse1999.importer.resolve_reverse1999_installation",
                        return_value=(root, root, root),
                    ),
                    patch.object(importer, "_run", side_effect=error),
                ):
                    with self.assertRaises(type(error)):
                        importer.import_installed(installation_root=root)
                    self.assertEqual(saved.read_text(), '{"previous": "selection"}')

    def test_selected_windows_child_keeps_its_bundle_when_persistent_root_also_has_one(
        self,
    ):
        with TemporaryDirectory() as temporary_directory:
            streaming_assets = Path(temporary_directory) / "StreamingAssets"
            persistent_root = streaming_assets / "PersistentRoot"
            (persistent_root / "bundles").mkdir(parents=True)
            (persistent_root / "bundles" / "persistent.dat").touch()
            windows = streaming_assets / "Windows"
            (windows / "bundles").mkdir(parents=True)
            (windows / "bundles" / "windows.dat").touch()
            configs = persistent_root / "configs"
            (configs / "language").mkdir(parents=True)
            (configs / "datacfg_1.dat").touch()
            (configs / "language" / "json_language_en.json.dat").touch()
            audio = persistent_root / "audios" / "Windows" / "en"
            audio.mkdir(parents=True)
            (audio / "activity.bnk").touch()

            resolved = resolve_reverse1999_installation(windows)

        self.assertEqual(
            resolved,
            (windows.resolve(), configs.resolve(), audio.resolve()),
        )

    def test_selected_persistent_root_ignores_unrelated_streaming_assets_sibling(self):
        with TemporaryDirectory() as temporary_directory:
            streaming_assets = Path(temporary_directory) / "StreamingAssets"
            persistent_root = streaming_assets / "PersistentRoot"
            (persistent_root / "bundles").mkdir(parents=True)
            (persistent_root / "bundles" / "story.dat").touch()
            unrelated = streaming_assets / "Unrelated"
            configs = unrelated / "configs"
            (configs / "language").mkdir(parents=True)
            (configs / "datacfg_1.dat").touch()
            (configs / "language" / "json_language_en.json.dat").touch()
            audio = unrelated / "audios" / "Windows" / "en"
            audio.mkdir(parents=True)
            (audio / "activity.bnk").touch()

            with self.assertRaisesRegex(
                GameContentImportError,
                "game configuration, English voice banks",
            ):
                resolve_reverse1999_installation(persistent_root)

    def test_unusable_previous_source_does_not_block_automatic_import(self):
        with TemporaryDirectory() as directory:
            story = write_content(Path(directory) / "reverse1999")
            lines = story.read_text().splitlines()
            importer = Reverse1999GameImporter(
                command=("extractor",), output_root=directory
            )
            for source in (
                None,
                "",
                str(Path(directory) / "removed" / "bundles" / "x"),
            ):
                with self.subTest(source=source):
                    metadata = json.loads(lines[0])
                    metadata["source_bundle"] = source
                    story.write_text(
                        "\n".join([json.dumps(metadata), *lines[1:]]) + "\n"
                    )
                    with patch.object(importer, "_run") as run:
                        importer.import_installed()
                    self.assertNotIn("--resource-root", run.call_args.args[0])

    def test_import_runs_bounded_command_and_consumes_shared_story_contract(self):
        with TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "imports"
            indexes = output / "reverse1999"
            write_story_index(indexes)
            bank_index = indexes / "english-bank-index.json"
            atomic_write_json(
                bank_index,
                {
                    "version": index_version,
                    "game_audio_directory": str(output),
                    "banks": [],
                },
            )
            process = FinishedProcess()
            popen = Mock(return_value=process)
            importer = Reverse1999GameImporter(
                command=("r1999-bootstrap",),
                output_root=output,
                popen_factory=popen,
            )

            content = importer.import_installed()
            saved = json.loads(
                (indexes / "voice-reference-durations.json").read_bytes()
            )
            self.assertEqual(saved["bank_revision"], list(source_signature(bank_index)))

        arguments = popen.call_args.args[0]
        self.assertEqual(arguments[0], "r1999-bootstrap")
        self.assertIn("--data-directory", arguments)
        self.assertIn(str(output), arguments)
        self.assertEqual(content.provider_id, "reverse1999")
        self.assertEqual(content.game, "Reverse: 1999")

    def test_story_import_forwards_real_progress_in_stage_order(self):
        observed = []
        script = (
            "import json,sys; assert '--progress-stdout' in sys.argv; "
            "emit=lambda stage,n,total: print('R1999_PROGRESS '+json.dumps({"
            "'schema':'r1999.source-audio-progress','schema_version':1,"
            "'stage':stage,'processed':n,'total':total,'state':'analyzing'}),flush=True); "
            "emit('configuration',0,0); emit('banks',0,0); emit('banks',0,13); "
            "emit('banks',6,13); emit('banks',3,13); emit('banks',8,12); "
            "emit('duration',3,8); emit('story-assets',1,4); emit('banks',13,13); "
            "emit('artifacts',0,0); emit('portraits',0,2); emit('portraits',2,2)"
        )
        with TemporaryDirectory() as directory:
            output = Path(directory)
            write_story_index(output / "reverse1999")
            importer = Reverse1999GameImporter(
                command=(sys.executable, "-c", script),
                output_root=output,
                installation_file=output / "installation.json",
            )
            importer.import_installed(progress=observed.append)

        self.assertEqual(
            [(value.stage, value.processed, value.total) for value in observed],
            [
                ("configuration", 0, 0),
                ("banks", 0, 0),
                ("banks", 0, 13),
                ("banks", 6, 13),
                ("story-assets", 1, 4),
                ("artifacts", 0, 0),
                ("portraits", 0, 2),
                ("portraits", 2, 2),
                ("catalog", 0, 0),
            ],
        )

    def test_cancelling_catalog_indexing_restores_previous_story_bytes(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            story = write_story_index(output / "reverse1999")
            original = story.read_bytes()
            first_line, records = original.split(b"\n", 1)
            metadata = json.loads(first_line)
            metadata["game_version"] = "updated"
            replacement = story.with_name("updated.jsonl")
            replacement.write_bytes((json.dumps(metadata) + "\n").encode() + records)
            cancelled = Event()
            importer = Reverse1999GameImporter(
                command=("extractor",),
                output_root=output,
                installation_file=output / "installation.json",
            )

            def progress(value):
                if value.stage == "catalog" and value.total:
                    cancelled.set()

            with (
                patch.object(
                    importer,
                    "_run",
                    side_effect=lambda *_args, **_kwargs: replacement.replace(story),
                ),
                patch(
                    "vntts.reading.content.story_cache.story_catalog_minimum_bytes", 0
                ),
                patch(
                    "vntts.reading.content.story_cache.story_catalog_path",
                    return_value=output / "catalog.sqlite3",
                ),
                self.assertRaises(GameContentImportCancelled),
            ):
                importer.import_installed(cancelled, progress=progress)
            self.assertEqual(story.read_bytes(), original)
            self.assertFalse((output / "catalog.sqlite3").exists())

    def test_failed_import_exposes_last_plain_error_line(self):
        process = FinishedProcess(
            2,
            stderr="details\nUnable to find installed English game audio\n",
        )
        with TemporaryDirectory() as temporary_directory:
            importer = Reverse1999GameImporter(
                command=("r1999-bootstrap",),
                output_root=temporary_directory,
                popen_factory=Mock(return_value=process),
            )

            with self.assertRaisesRegex(
                GameContentImportError,
                "Unable to find installed English game audio",
            ):
                importer.import_installed()

    def test_cancellation_terminates_only_the_owned_importer_process(self):
        process = RunningProcess()
        cancelled = Event()

        def start_process(*args, **kwargs):
            cancelled.set()
            return process

        with TemporaryDirectory() as temporary_directory:
            importer = Reverse1999GameImporter(
                command=("r1999-bootstrap",),
                output_root=temporary_directory,
                popen_factory=Mock(side_effect=start_process),
            )
            with self.assertRaises(GameContentImportCancelled):
                importer.import_installed(cancelled)

        self.assertTrue(process.terminated)
        self.assertFalse(process.killed)

    def test_missing_importer_is_reported_without_starting_a_process(self):
        importer = Reverse1999GameImporter(popen_factory=Mock())

        with patch.object(importer, "command", return_value=None):
            availability = importer.availability()
            with self.assertRaisesRegex(GameContentImportError, "not installed"):
                importer.import_installed()

        self.assertFalse(availability.available)
        importer.popen_factory.assert_not_called()

    def test_external_launcher_does_not_make_an_uninstalled_extractor_available(self):
        configured = ("/outside/r1999-bootstrap", "--custom")
        with (
            patch.object(importer_module, "extractor_available", return_value=False),
            patch.object(importer_module.shutil, "which", return_value=configured[0]),
        ):
            importer = Reverse1999GameImporter()
            self.assertIsNone(importer.command())
            self.assertFalse(importer.availability().available)

            importer = Reverse1999GameImporter(command=configured)
            self.assertEqual(importer.command(), configured)
            self.assertTrue(importer.availability().available)

    def test_existing_story_without_selected_original_audio_can_use_local_voices(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        importer = Reverse1999GameImporter(output_root=root, popen_factory=Mock())
        content = inspect_story_index(
            write_story_index(root / "reverse1999"), provider_id=importer.provider_id
        )
        jobs = PregenerationJobStore(root / "jobs")
        generated = jobs.create_or_resume(content, ("rhiannon",))
        original = jobs.create_or_resume(content, ("main-1",))

        with patch.object(importer_module, "extractor_available", return_value=False):
            self.assertIsNone(importer.prepare_voice_candidates(generated))
            self.assertIsNone(importer.prepare_source_audio_semantics(generated))
            with self.assertRaisesRegex(GameContentImportError, "not installed"):
                importer.prepare_source_audio_semantics(original)
        importer.popen_factory.assert_not_called()

    def test_large_importer_output_is_drained_before_waiting_for_exit(self):
        cancelled = Event()
        timeout = Timer(5, cancelled.set)
        timeout.start()
        try:
            stdout, stderr = Reverse1999GameImporter()._run(
                (
                    sys.executable,
                    "-c",
                    "import sys; sys.stdout.write('x' * 1048576); "
                    "sys.stderr.write('y' * 1048576)",
                ),
                cancelled,
            )
        finally:
            timeout.cancel()
        self.assertEqual(stdout, "x" * 1048576)
        self.assertEqual(stderr, "y" * 1048576)

    def test_source_audio_progress_arrives_before_exit_and_can_cancel_worker(self):
        cancelled = Event()
        observed = []

        def progress(value):
            observed.append(value)
            cancelled.set()

        script = (
            "import json,time; print('R1999_PROGRESS '+json.dumps({"
            "'schema':'r1999.source-audio-progress','schema_version':1,"
            "'stage':'duration','processed':1,'total':8,'state':'analyzing'}),flush=True); "
            "time.sleep(30)"
        )
        with self.assertRaises(GameContentImportCancelled):
            Reverse1999GameImporter()._run(
                (sys.executable, "-c", script),
                cancelled,
                scan_progress=progress,
            )
        self.assertEqual(observed, [SourceAudioProgress("duration", 1, 8, "analyzing")])

    def test_final_source_audio_progress_preserves_large_stdout_and_stderr(self):
        observed = []
        script = (
            "import json,sys; print('R1999_PROGRESS '+json.dumps({"
            "'schema':'r1999.source-audio-progress','schema_version':1,"
            "'stage':'semantics','processed':8,'total':8,'state':'publishing'}),flush=True); "
            "sys.stdout.write('x'*1048576); sys.stderr.write('y'*1048576)"
        )
        stdout, stderr = Reverse1999GameImporter()._run(
            (sys.executable, "-c", script),
            None,
            scan_progress=observed.append,
        )
        self.assertEqual(stdout, "x" * 1048576)
        self.assertEqual(stderr, "y" * 1048576)
        self.assertEqual(
            observed, [SourceAudioProgress("semantics", 8, 8, "publishing")]
        )

    def test_cancellation_interrupts_importer_while_communicating(self):
        cancelled = Event()
        timeout = Timer(0.2, cancelled.set)
        timeout.start()
        try:
            with self.assertRaises(GameContentImportCancelled):
                Reverse1999GameImporter()._run(
                    (sys.executable, "-c", "import time; time.sleep(30)"),
                    cancelled,
                )
        finally:
            timeout.cancel()

    def test_extractor_stream_delivers_both_phases_and_keeps_final_json(self):
        observed = []
        script = (
            "import argparse,json,sys; "
            "from r1999extractor.source_audio_progress import "
            "SourceAudioProgressStream,report_source_audio_progress; "
            "parser=argparse.ArgumentParser(); "
            "parser.add_argument('--progress-stdout',action='store_true'); "
            "assert parser.parse_args().progress_stdout; "
            "writer=SourceAudioProgressStream(); sys.stdout.write('decoder status'); "
            "report_source_audio_progress(writer,'references',0,1); "
            "report_source_audio_progress(writer,'references',1,1,'publishing'); "
            "report_source_audio_progress(writer,'portraits',0,1); "
            "report_source_audio_progress(writer,'portraits',1,1,'publishing'); "
            "print(json.dumps({'voice_manifest':'voices.json'}))"
        )
        with TemporaryDirectory() as directory:
            importer = Reverse1999GameImporter(
                popen_factory=partial(subprocess.Popen, cwd=directory)
            )
            stdout, stderr = importer._run_source_audio_publisher(
                (sys.executable, "-c", script), None, observed.append
            )
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertEqual(
            observed,
            [
                SourceAudioProgress("references", 0, 1, "analyzing"),
                SourceAudioProgress("references", 1, 1, "publishing"),
                SourceAudioProgress("portraits", 0, 1, "analyzing"),
                SourceAudioProgress("portraits", 1, 1, "publishing"),
            ],
        )
        self.assertIn("decoder status\n", stdout)
        self.assertNotIn("R1999_PROGRESS", stdout)
        self.assertEqual(
            json.loads(stdout.splitlines()[-1]), {"voice_manifest": "voices.json"}
        )
        self.assertEqual(stderr, "")

    def test_progress_rejects_malformed_embedded_and_regressing_events(self):
        document = {
            "schema": "r1999.source-audio-progress",
            "schema_version": 1,
            "stage": "semantics",
            "processed": 3,
            "total": 8,
            "state": "analyzing",
        }
        embedded = "x" * 4097 + "R1999_PROGRESS " + json.dumps(document) + "\n"
        malformed = "R1999_PROGRESS " + " " * 4097 + "\nR1999_PROGRESS {broken\n"
        documents = (
            document,
            document,
            document | {"processed": 2},
            document | {"total": 9},
            document | {"stage": "duration"},
            document | {"processed": 8, "state": "publishing"},
            document | {"processed": 8},
        )
        script = (
            "import json,sys; "
            f"sys.stdout.write({embedded + malformed!r}); "
            f"[print('R1999_PROGRESS '+json.dumps(d)) for d in {documents!r}]"
        )
        observed = []
        stdout, stderr = Reverse1999GameImporter()._run(
            (sys.executable, "-c", script), None, scan_progress=observed.append
        )
        self.assertEqual(stdout, embedded + malformed)
        self.assertEqual(stderr, "")
        self.assertEqual(
            observed,
            [
                SourceAudioProgress("semantics", 3, 8, "analyzing"),
                SourceAudioProgress("semantics", 8, 8, "publishing"),
            ],
        )

    def test_progress_callback_failure_reaps_child_and_closes_stdout(self):
        processes = []
        streams = []

        def start(*args, **kwargs):
            process = subprocess.Popen(*args, **kwargs)
            processes.append(process)
            streams.append(process.stdout)
            return process

        script = (
            "import time; print('R1999_PROGRESS "
            '{"schema":"r1999.source-audio-progress","schema_version":1,'
            '"stage":"duration","processed":0,"total":1,"state":"analyzing"}'
            "',flush=True); time.sleep(30)"
        )
        importer = Reverse1999GameImporter(popen_factory=start)
        with self.assertRaisesRegex(RuntimeError, "callback failed"):
            importer._run(
                (sys.executable, "-c", script),
                None,
                scan_progress=Mock(side_effect=RuntimeError("callback failed")),
            )
        self.assertIsNotNone(processes[0].poll())
        self.assertTrue(streams[0].closed)

    def test_communication_failure_reaps_owned_importer(self):
        class BrokenPipeProcess(RunningProcess):
            def communicate(self, timeout=None):
                if not self.terminated:
                    raise OSError("importer pipe failed")
                self.returncode = -15
                return "", ""

        process = BrokenPipeProcess()
        importer = Reverse1999GameImporter(popen_factory=Mock(return_value=process))

        with self.assertRaisesRegex(OSError, "importer pipe failed"):
            importer._run(("worker",), None)

        self.assertTrue(process.terminated)
        self.assertEqual(process.returncode, -15)

    def test_frozen_app_uses_its_hidden_provider_worker_entrypoint(self):
        importer = Reverse1999GameImporter()

        with (
            patch.object(importer_module, "extractor_available", return_value=True),
            patch.object(sys, "frozen", True, create=True),
        ):
            command = importer.command()

        self.assertEqual(
            command,
            (
                sys.executable,
                "--game-content-import-worker",
                "reverse1999",
            ),
        )

    def test_frozen_app_uses_hidden_source_audio_publisher_worker(self):
        for conflicting_executable in (None, "/outside/r1999-source-audio-duration"):
            with (
                self.subTest(executable=conflicting_executable),
                patch(
                    "vntts.games.reverse1999.importer.shutil.which",
                    return_value=conflicting_executable,
                ),
                patch.object(sys, "frozen", True, create=True),
            ):
                command = Reverse1999GameImporter._publisher_command(
                    "r1999-source-audio-duration",
                    "r1999extractor.source_audio_duration",
                )
                self.assertEqual(
                    command,
                    (sys.executable, "--source-audio-publisher-worker", "duration"),
                )

    def test_one_selected_installation_folder_resolves_all_importer_inputs(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "Reverse1999"
            resources = root / "ResLib" / "iOS"
            (resources / "bundles").mkdir(parents=True)
            configs = resources / "configs"
            (configs / "language").mkdir(parents=True)
            (configs / "datacfg_1.dat").touch()
            (configs / "language" / "json_language_en.json.dat").touch()
            audio = resources / "audios" / "iOS" / "en"
            audio.mkdir(parents=True)
            (audio / "activity.bnk").touch()

            resolved = resolve_reverse1999_installation(root)

        self.assertEqual(
            resolved,
            (resources.resolve(), configs.resolve(), audio.resolve()),
        )

    def test_incomplete_selected_installation_explains_missing_parts(self):
        with TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(
                GameContentImportError,
                "story bundles, game configuration, English voice banks",
            ):
                resolve_reverse1999_installation(temporary_directory)

    def test_prepares_candidates_only_for_selected_roles_with_source_audio(self):
        with (
            TemporaryDirectory() as temporary_directory,
            ExitStack() as claims,
            patch("vntts.voice_candidate_cache._candidate_claims", claims),
            patch("vntts.voice_candidate_cache._claimed_paths", set()),
        ):
            root = Path(temporary_directory)
            content = inspect_story_index(
                write_content(root / "content"),
                provider_id="selected-story-index",
            )
            job = PregenerationJobStore(root / "jobs").create_or_resume(
                content,
                ("story",),
            )
            output = root / "imports"
            manifest = (
                output / "reverse1999" / "voice-candidates" / "id" / "manifest.json"
            )
            manifest.parent.mkdir(parents=True)
            manifest.write_text("{}", encoding="utf-8")
            process = FinishedProcess(
                stdout=json.dumps({"voice_manifest": str(manifest)}) + "\n"
            )
            popen = Mock(return_value=process)
            importer = Reverse1999GameImporter(
                command=("r1999-bootstrap",),
                output_root=output,
                popen_factory=popen,
            )

            with (
                patch(
                    "vntts.games.reverse1999.importer.ensure_game_decoder",
                    return_value=root / "tools" / "vgmstream-cli",
                ),
                patch("vntts.source_audio_process.RecorderJob"),
                patch("vntts.source_audio_process.psutil.Process"),
            ):
                result = importer.prepare_voice_candidates(
                    job, speech_backend="moss-tts"
                )

        arguments = popen.call_args.args[0]
        self.assertEqual(result, manifest.resolve())
        self.assertIn("--prepare-voice-candidates-only", arguments)
        self.assertEqual(
            arguments[arguments.index("--reference-admission-policy") + 1], "audio-only"
        )
        self.assertEqual(
            arguments[arguments.index("--target-story-index") + 1],
            str(job.story_index),
        )
        self.assertTrue(
            popen.call_args.kwargs["env"]["PATH"].startswith(str(root / "tools"))
        )
        roles = [
            arguments[index + 1]
            for index, value in enumerate(arguments)
            if value == "--voice-candidate-role"
        ]
        self.assertEqual(roles, ["Rhiannon"])

    def test_voice_candidate_preparation_blocks_concurrent_prune(self):
        from vntts.voice_candidate_cache import prune_obsolete_voice_candidate_caches

        with TemporaryDirectory() as temporary_directory:
            base = Path(temporary_directory)
            output = base / "imports"
            root = output / "reverse1999" / "voice-candidates"
            candidate = root / ("a" * 24)
            candidate.mkdir(parents=True)
            manifest = candidate / "manifest.json"
            manifest.write_text("{}", encoding="utf-8")
            jobs = base / "jobs"
            jobs.mkdir()
            importer = Reverse1999GameImporter(
                command=("r1999-bootstrap",), output_root=output
            )

            def prepare(*_args, **_kwargs):
                self.assertEqual(prune_obsolete_voice_candidate_caches(root, jobs), ())
                self.assertTrue(candidate.exists())
                return json.dumps({"voice_manifest": str(manifest)}), ""

            with (
                patch(
                    "vntts.games.reverse1999.importer.ensure_game_decoder",
                    return_value=base / "vgmstream-cli",
                ),
                patch.object(importer, "_run", side_effect=prepare),
                patch("vntts.voice_candidate_cache._claim_candidate"),
            ):
                self.assertEqual(
                    importer.prepare_voice_roles(("Rhiannon",)), manifest.resolve()
                )
            self.assertEqual(
                prune_obsolete_voice_candidate_caches(root, jobs),
                (candidate.resolve(),),
            )

    def test_voice_editor_reuses_only_the_current_role_catalog_across_openings(self):
        with TemporaryDirectory() as directory, ExitStack() as claims:
            output = Path(directory).resolve()
            root = output / "reverse1999"
            root.mkdir()
            story = root / "story-index.jsonl"
            bank = root / "english-bank-index.json"
            story.touch()
            bank.touch()
            claims.enter_context(
                patch("vntts.voice_candidate_cache._candidate_claims", claims)
            )
            claims.enter_context(
                patch("vntts.voice_candidate_cache._claimed_paths", set())
            )
            decoder = claims.enter_context(
                patch(
                    "vntts.games.reverse1999.importer.ensure_game_decoder",
                    return_value=output / "decoder",
                )
            )
            manifest = root / "voice-candidates" / "candidate" / "manifest.json"

            def publish(*_args, **_kwargs):
                manifest.parent.mkdir(parents=True, exist_ok=True)
                manifest.write_text("{}")
                return json.dumps({"voice_manifest": str(manifest)}), ""

            publisher = claims.enter_context(
                patch.object(
                    Reverse1999GameImporter,
                    "_run_source_audio_publisher",
                    side_effect=publish,
                )
            )

            def open_editor(role="Rhiannon", backend="moss-tts"):
                importer = Reverse1999GameImporter(
                    command=("r1999-bootstrap",), output_root=output
                )
                return importer.prepare_voice_roles((role,), speech_backend=backend)

            self.assertEqual(open_editor(), manifest)
            with patch.object(Reverse1999GameImporter, "_record") as record:
                self.assertEqual(open_editor(), manifest)
            self.assertEqual(
                record.call_args_list,
                [
                    call("voice-candidates-cache-wait", outcome="started"),
                    call(
                        "voice-candidates-cache-validation",
                        outcome="complete",
                        elapsed_ms=ANY,
                        cache_state={"wait_ms": ANY},
                    ),
                ],
            )
            decoder.assert_called_once()
            publisher.assert_called_once()
            open_editor(role="Centurion")
            open_editor(backend="pocket-tts")
            bank.write_text("updated bank index")
            open_editor()
            (root / "narrator-index.jsonl").touch()
            open_editor()
            manifest.unlink()
            open_editor()
            self.assertEqual(publisher.call_count, 6)

    @unittest.skipUnless(os.name == "posix", "uses persisted index checksums")
    def test_prepared_voice_catalog_bypasses_the_decoder_in_a_new_process(self):
        with TemporaryDirectory() as directory, ExitStack() as claims:
            output = Path(directory).resolve()
            root = output / "reverse1999"
            manifest = root / "voice-candidates" / ("a" * 24) / "manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("{}")
            (root / "story-index.jsonl").touch()
            (root / "english-bank-index.json").touch()
            claims.enter_context(
                patch("vntts.voice_candidate_cache._candidate_claims", claims)
            )
            claims.enter_context(
                patch("vntts.voice_candidate_cache._claimed_paths", set())
            )
            importer = Reverse1999GameImporter(output_root=output)
            with (
                patch.object(importer, "command", return_value=(sys.executable, "-m")),
                patch("r1999extractor.player_voice_cache.player_voice_cache") as lookup,
                patch(
                    "vntts.games.reverse1999.importer.ensure_game_decoder"
                ) as decoder,
                patch.object(importer, "_run_source_audio_publisher") as publisher,
            ):
                lookup.return_value.existing_manifest.return_value = manifest
                self.assertEqual(
                    importer.prepare_voice_roles(
                        ("Rhiannon",), speech_backend="moss-tts"
                    ),
                    manifest,
                )
                lookup.assert_called_once_with(
                    roles=("Rhiannon",),
                    data_directory=output,
                    target_story_index=root / "story-index.jsonl",
                    reference_admission_policy="audio-only",
                )
                lookup.return_value.existing_manifest.assert_called_once_with(
                    load_cached_manifest=importer_module.load_voice_manifest,
                )
                decoder.assert_not_called()
                publisher.assert_not_called()

    def test_voice_candidate_manifest_must_not_be_a_symlink(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            candidate_root = root / "imports/reverse1999/voice-candidates/id"
            candidate_root.mkdir(parents=True)
            actual = candidate_root / "actual.json"
            actual.write_text("{}", encoding="utf-8")
            alias = candidate_root / "manifest.json"
            symlink_or_skip(alias, actual)
            importer = Reverse1999GameImporter(
                command=("r1999-bootstrap",),
                output_root=root / "imports",
            )

            with (
                patch(
                    "vntts.games.reverse1999.importer.ensure_game_decoder",
                    return_value=root / "vgmstream-cli",
                ),
                patch.object(
                    importer,
                    "_run",
                    return_value=(
                        json.dumps({"voice_manifest": str(alias)}),
                        "",
                    ),
                ),
                self.assertRaisesRegex(GameContentImportError, "usable manifest"),
            ):
                importer.prepare_voice_roles(("Rhiannon",))

    def test_prepares_selected_role_from_playable_or_other_story_catalog(self):
        for source_line in ("playable-voice:1:2:0", "other-story:rhiannon:1"):
            with (
                self.subTest(source_line=source_line),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                story = write_content(root / "content")
                metadata, *records = [
                    json.loads(line) for line in story.read_text().splitlines()
                ]
                original = next(
                    row for row in records if row.get("line_id") == "line:original"
                )
                write_story_index_document(
                    story, metadata, [row for row in records if row is not original]
                )
                content = inspect_story_index(story, provider_id="reverse1999")
                job = PregenerationJobStore(root / "jobs").create_or_resume(
                    content, ("story",)
                )
                importer = Reverse1999GameImporter(output_root=root / "imports")
                with patch.object(
                    importer, "prepare_voice_roles", return_value=root / "manifest.json"
                ) as prepare:
                    self.assertIsNone(importer.prepare_voice_candidates(job))
                    prepare.assert_not_called()
                    catalog = (
                        importer.output_root / "reverse1999" / "narrator-index.jsonl"
                    )
                    catalog.parent.mkdir(parents=True)
                    original["line_id"] = source_line
                    original["chapter"] = "outside-selected-story"
                    if source_line.startswith("playable-voice:"):
                        original["source_bank"] = "hero1_battle.bnk"
                        write_story_index_document(catalog, metadata, records)
                        self.assertIsNone(importer.prepare_voice_candidates(job))
                        prepare.assert_not_called()
                        original["source_bank"] = "hero1_mainvoc.bnk"
                    write_story_index_document(catalog, metadata, records)
                    self.assertEqual(
                        importer.prepare_voice_candidates(job), root / "manifest.json"
                    )
                    prepare.assert_called_once_with(
                        ("Rhiannon",),
                        None,
                        speech_backend="",
                        progress=None,
                        target_story_index=job.story_index,
                        scan_progress=None,
                    )

                    cache = catalog.parent / "playable-voice-roles.json"
                    saved_roles = json.loads(cache.read_text(encoding="utf-8"))
                    saved_roles["roles"].append("")
                    cache.write_text(json.dumps(saved_roles), encoding="utf-8")

                    with patch(
                        "vntts.games.reverse1999.importer.load_story_index_snapshot",
                        side_effect=AssertionError("reference index was reparsed"),
                    ):
                        self.assertEqual(
                            importer.prepare_voice_candidates(job),
                            root / "manifest.json",
                        )

                    catalog.write_text("broken catalog", encoding="utf-8")
                    with self.assertRaises(GameContentImportError):
                        importer.prepare_voice_candidates(job)


class ReadingSourceAudioMeasurementTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = write_content(self.root / "catalog")
        document = load_story_index_document(self.source)
        metadata = dict(document.metadata)
        metadata.pop("source_audio_semantics")
        metadata.pop("source_audio_completion")
        records = [
            {
                **{
                    key: value
                    for key, value in row.to_record().items()
                    if not key.startswith(
                        (
                            "source_audio_duration_",
                            "source_audio_completeness",
                            "source_audio_semantic_",
                        )
                    )
                },
                "collection_kind": "main_story",
            }
            for row in document.records
        ]
        records.append(
            {
                **records[0],
                "line_id": "other:chapter",
                "chapter": "other",
                "sequence": 1,
            }
        )
        write_story_index_document(self.source, metadata, records)
        self.admit_revision()
        self.importer = Reverse1999GameImporter(output_root=self.root / "import")
        self.bank = (
            self.importer.output_root / "reverse1999" / "english-bank-index.json"
        )
        self.bank.parent.mkdir(parents=True)
        self.bank.write_text("{}")
        decoder = patch(
            "vntts.games.reverse1999.importer.ensure_game_decoder",
            return_value=self.root / "decoder",
        )
        decoder.start()
        self.addCleanup(decoder.stop)
        for name, kwargs in (
            ("_bank_index_is_stale", {"return_value": False}),
            ("_publisher_command", {"return_value": ("duration-worker",)}),
            ("_resolve_asr_model", {"side_effect": AssertionError("ASR is forbidden")}),
        ):
            mocked = patch.object(self.importer, name, **kwargs)
            mocked.start()
            self.addCleanup(mocked.stop)
        worker = patch.object(self.importer, "_run", side_effect=self.publish)
        self.worker = worker.start()
        self.addCleanup(worker.stop)

    def admit_revision(self):
        signature = source_signature(self.source)
        payload = self.source.read_bytes()
        document = load_story_index_document(self.source)
        self.revision = ContentRevision.capture(
            self.source, payload, document, signature=signature
        )

    def publish(self, arguments, cancellation, **_options):
        from r1999extractor.source_audio_duration import (
            SourceAudioTiming,
            annotate_story_index_source_audio_durations,
        )

        probe = Mock()
        probe.cache_hits = 0
        probe.decoder_probes = 1
        probe.probe.return_value = SourceAudioTiming(
            1.25, 7, "a" * 64, 24000, 30000, "test-decoder"
        )
        annotate_story_index_source_audio_durations(
            Path(arguments[arguments.index("--story-index") + 1]),
            self.bank,
            Path(arguments[arguments.index("--output") + 1]),
            chapters=(arguments[arguments.index("--chapter") + 1],),
            probe=probe,
        )
        return "", ""

    def test_measures_without_generation_or_asr_and_reuses_verified_chapter(self):
        original = self.source.read_bytes()
        cancellation = Event()
        measured = self.importer.prepare_reading_source_audio(
            self.revision, "1", cancellation
        )
        repeated = self.importer.prepare_reading_source_audio(
            self.revision, "1", cancellation
        )

        self.assertEqual(measured, repeated)
        self.worker.assert_called_once()
        arguments, passed_cancel = self.worker.call_args.args
        self.assertIs(passed_cancel, cancellation)
        self.assertEqual(arguments[0], "duration-worker")
        self.assertEqual(arguments[arguments.index("--chapter") + 1], "1")
        self.assertIn("--cache-dir", arguments)
        self.assertIn("reading-source-audio", measured.parts)
        chapter_input = Path(arguments[arguments.index("--story-index") + 1])
        for path in (chapter_input, measured):
            self.assertEqual(
                {row.chapter for row in load_story_index_document(path).records}, {"1"}
            )
        line = DialogueMatcher.load_optional(measured).line_for_id("line:original")
        self.assertTrue(line.has_full_source_audio)
        self.assertEqual(line.source_audio_duration_seconds, 1.25)
        self.assertEqual(self.source.read_bytes(), original)

    def test_source_and_bank_changes_get_separate_cached_results(self):
        first = self.importer.prepare_reading_source_audio(self.revision, "1", None)
        document = load_story_index_document(self.source)
        write_story_index_document(
            self.source,
            {**document.metadata, "game_version": "updated"},
            [row.to_record() for row in document.records],
        )
        self.admit_revision()
        second = self.importer.prepare_reading_source_audio(self.revision, "1", None)
        self.bank.write_text('{"version": "updated"}')
        third = self.importer.prepare_reading_source_audio(self.revision, "1", None)

        self.assertNotEqual(first, second)
        self.assertNotEqual(second, third)
        self.assertEqual(self.worker.call_count, 3)

    def test_chapter_preparation_never_rehashes_or_reloads_full_revision(self):
        def hash_only_bank(path):
            self.assertEqual(path, self.bank)
            return sha256_file(path)

        with (
            patch(
                "vntts.games.reverse1999.importer.sha256_file",
                side_effect=hash_only_bank,
            ),
            patch(
                "vntts.games.reverse1999.importer.load_verified_story_index_document",
                side_effect=AssertionError("full source was reloaded"),
            ),
        ):
            self.importer.prepare_reading_source_audio(self.revision, "1", None)
            self.importer.prepare_reading_source_audio(self.revision, "other", None)
        self.assertEqual(self.worker.call_count, 2)

    def test_invalid_cached_timing_is_remeasured(self):
        measured = self.importer.prepare_reading_source_audio(self.revision, "1", None)
        document = load_story_index_document(measured)
        records = [row.to_record() for row in document.records]
        records[0].pop("source_audio_duration_sample_count")
        write_story_index_document(measured, document.metadata, records)

        self.importer.prepare_reading_source_audio(self.revision, "1", None)

        self.assertEqual(self.worker.call_count, 2)
        self.assertTrue(
            DialogueMatcher.load_optional(measured)
            .line_for_id("line:original")
            .has_full_source_audio
        )

    def test_main_timing_preserves_other_story_semantic_evidence(self):
        self.source = write_content(self.root / "semantic-catalog")
        document = load_story_index_document(self.source)
        records = [row.to_record() for row in document.records]
        records[0]["collection_kind"] = "character_story"
        main = {
            key: value
            for key, value in records[0].items()
            if not key.startswith(
                (
                    "source_audio_duration_",
                    "source_audio_completeness",
                    "source_audio_semantic_",
                )
            )
        }
        main.update(line_id="line:main", chapter="main", collection_kind="main_story")
        write_story_index_document(self.source, document.metadata, [*records, main])
        self.admit_revision()
        original = self.source.read_bytes()
        evidence_path = self.source.with_name("source-audio-semantic-evidence.json")
        original_evidence = evidence_path.read_bytes()

        measured = self.importer.prepare_reading_source_audio(
            self.revision, "main", None
        )

        matcher = DialogueMatcher.load_optional(measured)
        self.assertTrue(matcher.line_for_id("line:main").has_full_source_audio)
        self.assertIsNone(matcher.line_for_id("line:original"))
        self.assertTrue(
            DialogueMatcher.load_optional(self.source)
            .line_for_id("line:original")
            .has_full_source_audio
        )
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(evidence_path.read_bytes(), original_evidence)

    def test_admitted_bank_is_not_revalidated_after_publishing(self):
        def change_after_publish(arguments, cancellation, **_options):
            self.publish(arguments, cancellation)
            self.bank.write_text('{"version": "updated"}')
            return "", ""

        self.worker.side_effect = change_after_publish
        with (
            patch(
                "vntts.games.reverse1999.importer.sha256_file", wraps=sha256_file
            ) as hashed,
            patch.object(
                self.importer,
                "_bank_index_is_stale",
                wraps=self.importer._bank_index_is_stale,
            ) as checked,
        ):
            measured = self.importer.prepare_reading_source_audio(
                self.revision, "1", None
            )
        self.assertTrue(measured.is_file())
        self.assertEqual(
            sum(call.args == (self.bank,) for call in hashed.call_args_list), 1
        )
        checked.assert_called_once_with(self.bank)

    def test_source_is_not_revalidated_after_publishing_admitted_chapter(self):
        def change_after_publish(arguments, cancellation, **_options):
            self.publish(arguments, cancellation)
            self.source.write_bytes(self.source.read_bytes() + b"\n")
            return "", ""

        self.worker.side_effect = change_after_publish
        measured = self.importer.prepare_reading_source_audio(self.revision, "1", None)
        self.assertTrue(measured.is_file())

    def test_publisher_cannot_expand_the_measured_chapter(self):
        def publish_with_another_chapter(arguments, cancellation, **_options):
            self.publish(arguments, cancellation)
            output = Path(arguments[arguments.index("--output") + 1])
            document = load_story_index_document(output)
            extra = next(
                row.to_record()
                for row in load_story_index_document(self.source).records
                if row.chapter == "other"
            )
            write_story_index_document(
                output,
                document.metadata,
                [*(row.to_record() for row in document.records), extra],
            )
            return "", ""

        self.worker.side_effect = publish_with_another_chapter
        with self.assertRaisesRegex(GameContentImportError, "unverifiable"):
            self.importer.prepare_reading_source_audio(self.revision, "1", None)

    def test_rejects_other_story_types_missing_chapters_and_stale_banks(self):
        with self.assertRaisesRegex(GameContentImportError, "main-story"):
            self.importer.prepare_reading_source_audio(self.revision, "missing", None)
        document = load_story_index_document(self.source)
        records = [row.to_record() for row in document.records]
        records[0]["collection_kind"] = "character_story"
        write_story_index_document(self.source, document.metadata, records)
        self.admit_revision()
        with self.assertRaisesRegex(GameContentImportError, "main-story"):
            self.importer.prepare_reading_source_audio(self.revision, "1", None)
        records[0]["collection_kind"] = "main_story"
        write_story_index_document(self.source, document.metadata, records)
        self.admit_revision()
        with patch.object(self.importer, "_bank_index_is_stale", return_value=True):
            with self.assertRaisesRegex(GameContentImportError, "stale"):
                self.importer.prepare_reading_source_audio(self.revision, "1", None)
        self.worker.assert_not_called()

    def test_cancelled_or_unverifiable_publisher_output_cannot_be_used(self):
        cancellation = Event()

        def cancel_after_publish(arguments, event, **_options):
            self.publish(arguments, event)
            event.set()
            return "", ""

        self.worker.side_effect = cancel_after_publish
        with self.assertRaises(GameContentImportCancelled):
            self.importer.prepare_reading_source_audio(self.revision, "1", cancellation)
        self.worker.side_effect = lambda arguments, event, **_options: (
            shutil.copyfile(self.source, arguments[arguments.index("--output") + 1]),
            "",
        )
        self.bank.write_text('{"version": "new"}')
        with self.assertRaisesRegex(GameContentImportError, "unverifiable"):
            self.importer.prepare_reading_source_audio(self.revision, "1", None)


if __name__ == "__main__":
    unittest.main()
