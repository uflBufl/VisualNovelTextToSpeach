import json
import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.bulk_generation_fixtures import SyntheticRenderer, queue_item, write_queue
from tests.reading.content.fixtures import store_with_pack_copies
from tests.story_fixtures import write_synthetic_game_pack
from tests.symlink_support import symlink_or_skip
from vntts.authoring.bulk_generation import run_bulk_generation
from vntts.document_identity import sha256_file
from vntts.reading.content.discovery import discover_prepared_audio
from vntts.settings import AppSettings


def revise(path, *, speaker="Ada", **metadata):
    header, row = map(json.loads, path.read_text().splitlines())
    header.update(metadata)
    row["speaker"] = speaker
    path.write_text("".join(json.dumps(item) + "\n" for item in (header, row)))


class ReadingSelectionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.pack, self.line_id, self.text, self.digest, self.wav = (
            write_synthetic_game_pack(self.root / "book")
        )
        self.story = self.pack.with_name("story-index.jsonl")
        self.settings = AppSettings(story_index=str(self.story))

    def recording(self, snapshot):
        return snapshot.library_for(lambda _: True).reserve(self.line_id, self.digest)

    def test_local_path_only_binds_the_revision_admitted_by_its_job(self):
        store, _ = store_with_pack_copies(self.root, self.pack, games=("first",))
        warnings = []
        previous = None

        def reload():
            nonlocal previous
            previous = discover_prepared_audio(
                store,
                story_index=self.story,
                previous=previous,
                revalidate_previous=True,
                warn=warnings.append,
            )
            return previous.for_settings(self.settings)

        self.assertIsNotNone(self.recording(reload()))
        revise(self.story, game="Unrelated book")
        local = reload()
        self.assertEqual(local.catalogs[0].game_id, "")
        self.assertIsNone(self.recording(local))
        revise(self.story, game_id="second")
        different = reload()
        self.assertEqual(different.catalogs[0].game_id, "second")
        self.assertIsNone(self.recording(different))
        revise(self.story, game_id="first", game_version="2")
        self.assertIsNotNone(self.recording(reload()))
        self.assertEqual(warnings, [])
        self.story.unlink()
        missing = reload()
        self.assertIsNone(missing.store.line_for_id(self.line_id))
        self.assertIsNone(self.recording(missing))

    def test_disagreeing_jobs_cannot_assign_a_game_to_an_anonymous_revision(self):
        store, _ = store_with_pack_copies(self.root, self.pack, games=("a", "b"))
        jobs = store.catalog.playback_jobs.return_value
        for order in (jobs, list(reversed(jobs))):
            store.catalog.playback_jobs.return_value = order
            inventory = discover_prepared_audio(store, story_index=self.story)
            selected = inventory.for_settings(self.settings)
            self.assertEqual(selected.catalogs[0].game_id, "")
            self.assertIsNone(self.recording(selected))

    def test_local_jobs_with_identical_names_own_separate_recordings_and_positions(
        self,
    ):
        store, packs = store_with_pack_copies(self.root, self.pack, games=(None, None))
        other_pack, *_ = write_synthetic_game_pack(self.root / "other")
        other = other_pack.with_name(self.story.name)
        other_job = store.catalog.playback_jobs.return_value[1]
        other_job.update(source_story_index=str(other), story_index=str(other))
        inventory = None
        for revision in ("same bytes", "different bytes"):
            if revision == "different bytes":
                revise(other, game_version="2")
                other_job.update(catalog_story_index_sha256=sha256_file(other))
            inventory = discover_prepared_audio(
                store, previous=inventory, revalidate_previous=True
            )
            by_title = inventory.for_settings(
                AppSettings(game_window_title="Synthetic Game")
            )
            self.assertFalse(by_title.sources)
            self.assertFalse(by_title.catalogs)
            first = inventory.for_settings(self.settings)
            second = inventory.for_settings(AppSettings(story_index=str(other)))
            self.assertNotEqual(first.dialogue_scope, second.dialogue_scope)
            for snapshot, pack in zip((first, second), packs, strict=True):
                by_pack = inventory.for_settings(AppSettings(game_pack=str(pack)))
                self.assertEqual(snapshot.sources, by_pack.sources)
                (source,) = snapshot.sources
                self.assertEqual(source.pack_manifest, pack)
                self.assertIsNotNone(self.recording(snapshot))

    def test_explicit_audio_for_a_local_story_does_not_join_a_namesake_game(self):
        other, *_ = write_synthetic_game_pack(self.root / "other")
        store, _ = store_with_pack_copies(self.root, other, games=("Synthetic Game",))
        inventory = discover_prepared_audio(
            store,
            story_index=self.story,
            generated_audio_manifest=self.story.with_name("generated-audio.json"),
        )
        selected = inventory.for_settings(self.settings)
        (source,) = selected.sources
        self.assertEqual(source.story_index, self.story)
        self.assertEqual(selected.catalogs[0].game_id, "")
        self.assertEqual(self.recording(selected).entry.audio, self.wav)

    def test_exported_stories_pack_cannot_borrow_a_matching_display_name(self):
        other, *_ = write_synthetic_game_pack(self.root / "other")
        store, _ = store_with_pack_copies(self.root, other, games=("Synthetic Game",))
        document = json.loads(self.pack.read_bytes())
        document["vntts.self-service"] = {"schema_version": 1}
        document["game"]["id"] = "Synthetic Game"
        self.pack.write_text(json.dumps(document))
        inventory = discover_prepared_audio(
            store, game_pack=self.pack, story_index=self.story
        )
        selected = inventory.for_settings(
            self.settings.updated(game_pack=str(self.pack))
        )
        (source,) = selected.sources
        self.assertEqual(source.pack_manifest, self.pack)
        self.assertEqual(source.game_id, "")
        self.assertEqual(self.recording(selected).entry.audio, self.wav)

    def test_live_progress_and_its_projection_share_the_original_local_revision(self):
        store, _ = store_with_pack_copies(self.root, self.pack, games=("a", "b", None))
        first, second, local = store.catalog.playback_jobs.return_value
        identity = "c" * 64
        job = store.directory_for(local["job_id"])
        directory = job / f"generation-input-{identity[:16]}"
        directory.mkdir()
        projected = directory / self.story.name
        shutil.copyfile(self.story, projected)
        revise(projected, game_version="selected")
        voices = directory / "voice-manifest.json"
        shutil.copyfile(self.story.with_name(voices.name), voices)
        item = queue_item("prepared", character="Ada", text=self.text)
        item.update(line_id=self.line_id, queue_id=f"{self.line_id}:{self.digest[:16]}")
        queue = write_queue(directory / "queue.jsonl", [item])
        store.generation_input_directories.return_value = (directory,)
        store.catalog.input_document.return_value = {
            "identity": identity,
            "job_id": local["job_id"],
            "queue_sha256": sha256_file(queue),
            "story_index_sha256": sha256_file(projected),
            "voice_manifest_sha256": sha256_file(voices),
        }
        generated = run_bulk_generation(
            queue,
            job / f"generation-output-{identity[:16]}",
            SyntheticRenderer(),
            provider="synthetic",
            model="synthetic-v1",
        )
        # This job is still generating and has no published pack.
        (job / "game-packs").rename(job / "unpublished")
        settings = self.settings.updated(
            story_index=str(projected), generated_audio_manifest=str(generated.state)
        )

        def discover(previous=None):
            return discover_prepared_audio(
                store,
                story_index=projected,
                generated_audio_manifest=generated.state,
                previous=previous,
                revalidate_previous=True,
            )

        store.catalog.playback_jobs.return_value = (local, first)
        bound = discover()
        self.assertEqual(bound.for_settings(settings).dialogue_scope, {"a"})
        store.catalog.playback_jobs.return_value = (local, first, second)
        for inventory in (discover(bound), discover()):
            selected = inventory.for_settings(settings)
            self.assertEqual(
                selected.dialogue_scope,
                {(self.story, sha256_file(self.story))},
            )
            (source,) = selected.sources
            self.assertEqual(source.library.manifest_path, generated.state)
            self.assertEqual(selected.catalogs[-1].story_index, projected)
            self.assertIsNotNone(self.recording(selected))

    def test_alias_does_not_let_an_archived_pack_override_standalone_speech(self):
        pack, key, *_ = write_synthetic_game_pack(
            self.root / "original", pack_game_id="reverse1999", main_story_original=True
        )
        store, _ = store_with_pack_copies(self.root, pack, games=("reverse1999",))
        alias = self.root / "alias"
        symlink_or_skip(alias, pack.parent, target_is_directory=True)
        story = alias / self.story.name
        inventory = discover_prepared_audio(store, story_index=story)
        selected = inventory.for_settings(AppSettings(story_index=str(story)))
        self.assertFalse(selected.store.line_for_id(key).has_original_speech)
        self.assertFalse(selected.sources)

    def test_selected_pack_or_story_owns_shared_ids_in_the_installed_game(self):
        root = self.root / "installed"
        installed, *_ = write_synthetic_game_pack(root / "test" / "test")
        revise(
            installed.with_name(self.story.name),
            speaker="Bea",
            game_id="synthetic-game",
        )
        for generated in (True, False):
            pack, *_ = write_synthetic_game_pack(
                self.root / f"chosen-{generated}", include_generated=generated
            )
            with self.subTest(generated=generated):
                inventory = discover_prepared_audio(catalog_root=root, game_pack=pack)
                selected = inventory.for_settings(AppSettings(game_pack=str(pack)))
                self.assertEqual(
                    selected.store.line_for_id(self.line_id).speaker, "Ada"
                )
                self.assertEqual(self.recording(selected) is not None, generated)
        revise(self.story, game_id="synthetic-game")
        inventory = discover_prepared_audio(catalog_root=root, story_index=self.story)
        selected = inventory.for_settings(self.settings)
        self.assertEqual(selected.store.line_for_id(self.line_id).speaker, "Ada")

    def test_selected_manifest_owns_its_bindings_when_the_audio_component_is_shared(
        self,
    ):
        store, (archived,) = store_with_pack_copies(
            self.root, self.pack, games=("old",)
        )
        chosen = archived.with_name("selected.json")
        document = json.loads(archived.read_bytes())
        document["game"]["id"] = "chosen"
        chosen.write_text(json.dumps(document))
        inventory = discover_prepared_audio(store, game_pack=chosen)
        selected = inventory.for_settings(AppSettings(game_pack=str(chosen)))
        self.assertEqual(selected.sources[0].game_id, "chosen")
        self.assertIsNotNone(self.recording(selected))

    def test_unrelated_folder_name_cannot_grant_installed_game_identity(self):
        pack, *_ = write_synthetic_game_pack(self.root / "reverse1999" / "other")
        path = pack.with_name(self.story.name)
        revise(path, game="Reverse: 1999")
        inventory = discover_prepared_audio(story_index=path)
        self.assertEqual(inventory.catalogs[0].game_id, "")

    def test_adapter_binding_is_refreshed_when_the_extractor_location_changes(self):
        pack, *_ = write_synthetic_game_pack(self.root / "reverse1999")
        story = pack.with_name(self.story.name)
        revise(story, game="Reverse: 1999")
        with patch.dict(os.environ, R1999_EXTRACTOR_DATA=str(self.root)):
            previous = discover_prepared_audio(story_index=story)
        self.assertEqual(previous.catalogs[0].game_id, "reverse1999")
        with patch.dict(os.environ, R1999_EXTRACTOR_DATA=str(self.root / "other")):
            inventory = discover_prepared_audio(
                story_index=story, previous=previous, revalidate_previous=True
            )
        self.assertEqual(inventory.catalogs[0].game_id, "")
