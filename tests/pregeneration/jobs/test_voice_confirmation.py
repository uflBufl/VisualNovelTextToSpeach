import json
import sqlite3
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts_artifacts import write_story_index_document

from tests.pocket_model_fixtures import pocket_model_readiness
from tests.voice_manifest_fixtures import write_manifest
from vntts.pregeneration.jobs.queue import PregenerationInputStore
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.pregeneration.jobs.voice_confirmation import confirmed_covering_jobs
from vntts.pregeneration.jobs.voices import VoicePlanStore
from vntts.reading.content.story_index import inspect_story_index
from vntts.settings import AppSettings
from vntts.voice_library import VoiceLibrary
from vntts.voices import CharacterVoiceRegistry, remember_voice_binding


class StoryVoiceConfirmationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        story = self.root / "story-index.jsonl"
        write_story_index_document(
            story,
            {
                "game": "Synthetic Game",
                "language": "en",
                "collections": [
                    {
                        "collection_id": key,
                        "title": key,
                        "kind": "main_story",
                        "order": order,
                    }
                    for order, key in enumerate(("main", "other"), 1)
                ],
            },
            [
                {
                    "record_type": "line",
                    "line_id": f"line-{chapter}-{sequence}",
                    "chapter": str(chapter),
                    "sequence": sequence,
                    "speaker": role,
                    "text": f"Dialogue in chapter {chapter} for {role}.",
                    "kind": "dialogue",
                    "collection_id": "main" if chapter < 4 else "other",
                    "source_audio_status": "absent",
                }
                for chapter, roles in enumerate(
                    (
                        ("Rhiannon", "Guest"),
                        ("Rhiannon",),
                        ("Guest", "Host"),
                        ("Rhiannon",),
                    ),
                    1,
                )
                for sequence, role in enumerate(roles, 1)
            ],
        )
        self.content = inspect_story_index(story)
        self.episodes = tuple(s.selection_id for s in self.content.selections[:3])
        self.jobs = PregenerationJobStore(self.root / "jobs")
        self.store = PregenerationInputStore(self.jobs)
        self.library = VoiceLibrary(self.root / "library")
        self.library.select("Narrator", route="voice", source_id="preset:alba")
        self.library.select("Rhiannon", route="voice", source_id="preset:marius")
        self.settings = AppSettings()
        self.manifest = None

    def plan(self, *episodes):
        job = self.jobs.create_or_resume(
            self.content,
            tuple(self.content.selections[i - 1].selection_id for i in episodes),
        )
        plan = VoicePlanStore(self.jobs, voice_library=self.library).create(
            job, self.settings, manifest_path=self.manifest
        )
        return job, plan

    def confirm(self, *episodes):
        prepared = self.store.materialize(*self.plan(*episodes))
        self.store.confirm(prepared)
        return prepared

    def pending(self, *episodes):
        job, plan = self.plan(*episodes)
        pending = self.store.unconfirmed_voice_groups(
            job, plan, story_ids=self.episodes
        )
        if pending is None:
            return None
        return {group.character for group in plan.groups if group.group_id in pending}

    def test_subset_expansion_and_combined_approvals_use_confirmed_roles_only(self):
        self.confirm(1)
        self.store = PregenerationInputStore(PregenerationJobStore(self.jobs.root))
        self.assertEqual(self.pending(2), set())
        self.assertEqual(self.pending(1, 2), set())
        self.assertEqual(self.pending(1, 2, 3), {"Host"})
        self.confirm(3)
        self.assertEqual(self.pending(1, 2, 3), set())
        self.assertIsNone(self.pending(4))
        self.assertIsNone(self.pending(1, 4))
        self.assertIsNone(self.pending(1))

    def test_covered_job_must_be_confirmed_and_wholly_in_the_same_story(self):
        self.confirm(1, 4)
        self.assertIsNone(self.pending(2))
        self.store.materialize(*self.plan(1, 2, 3))
        self.assertIsNone(self.pending(2))
        self.confirm(1, 2)
        job, plan = self.plan(2)
        with patch(
            "vntts.pregeneration.jobs.queue._load_existing", side_effect=AssertionError
        ):
            self.assertEqual(
                list(confirmed_covering_jobs(self.jobs, job, self.episodes)),
                [self.jobs.create_or_resume(self.content, self.episodes[:2])],
            )
            self.assertEqual(
                self.store.unconfirmed_voice_groups(job, plan, story_ids=self.episodes),
                frozenset(),
            )
        self.assertEqual(
            list(confirmed_covering_jobs(self.jobs, self.plan(1, 2)[0], self.episodes)),
            [],
        )
        for changed in (
            replace(job, game="Different game"),
            replace(job, game_id="another"),
            replace(job, provider_id="another"),
            replace(job, source_story_index_sha256="b" * 64),
        ):
            self.assertIsNone(
                self.store.unconfirmed_voice_groups(
                    changed, plan, story_ids=self.episodes
                )
            )
        self.assertIsNone(self.store.unconfirmed_voice_groups(job, plan, story_ids=()))

    def test_changed_roles_and_narrator_only_require_affected_choices(self):
        self.confirm(1, 2, 3)
        self.library.select("Narrator", route="voice", source_id="preset:jean")
        self.assertEqual(self.pending(1, 2), {"Guest"})
        self.assertEqual(self.pending(1, 2, 3), {"Guest", "Host"})
        self.library.select("Narrator", route="voice", source_id="preset:alba")
        self.library.select("Rhiannon", route="voice", source_id="preset:jean")
        self.assertEqual(self.pending(1), {"Rhiannon"})
        self.settings = self.settings.updated(narrator_speaker="marius")
        self.assertIsNone(self.pending(1))

    def test_unconfirmed_replan_does_not_replace_an_earlier_approval(self):
        self.confirm(1, 2)
        self.library.select("Rhiannon", route="narrator")
        self.store.materialize(*self.plan(1, 2))
        self.assertEqual(self.pending(1), {"Rhiannon"})
        self.library.select("Rhiannon", route="voice", source_id="preset:marius")
        self.assertEqual(self.pending(1), set())

    def test_legacy_receipt_requires_proof_that_latest_plan_was_confirmed(self):
        prepared = self.confirm(1, 2)
        with closing(sqlite3.connect(self.jobs.catalog.path)) as db:
            db.execute(
                "UPDATE generation_inputs SET payload=json_remove(payload, '$.voice_groups')"
            )
            db.commit()
        self.assertEqual(self.pending(1), set())
        self.library.select("Rhiannon", route="narrator")
        self.plan(1, 2)
        self.assertIsNone(self.pending(1))
        self.assertTrue(self.store.was_confirmed(prepared))

    def test_missing_or_damaged_receipt_never_authorizes_a_subset(self):
        prepared = self.confirm(1, 2)
        receipt = prepared.directory / "voice-confirmation.json"
        original = json.loads(receipt.read_bytes())
        for fields in (
            {"confirmed": 1},
            {"queue_sha256": "0" * 64},
            {"identity": "b" * 64},
        ):
            receipt.write_text(json.dumps({**original, **fields}), encoding="utf-8")
            self.assertIsNone(self.pending(2))
            self.assertEqual(
                list(
                    confirmed_covering_jobs(self.jobs, self.plan(2)[0], self.episodes)
                ),
                [],
            )
        receipt.unlink()
        self.assertIsNone(self.pending(2))

    @pocket_model_readiness(True)
    def test_same_source_id_with_new_reference_requires_review(self):
        self.manifest = write_manifest(self.root / "voices")
        registry = CharacterVoiceRegistry.from_file(self.manifest)
        remember_voice_binding(self.library, registry, "Rhiannon", "character:rhiannon")
        self.confirm(1, 2)
        self.assertEqual(self.pending(1), set())
        source = registry.resolve("Rhiannon").references[0]
        source.write_bytes(registry.resolve("Centurion").references[0].read_bytes())
        remember_voice_binding(self.library, registry, "Rhiannon", "character:rhiannon")
        self.assertEqual(self.pending(1), {"Rhiannon"})
