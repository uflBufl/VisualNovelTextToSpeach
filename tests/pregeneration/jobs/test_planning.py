import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from tests.story_fixtures import write_story_index
from vntts.games.reverse1999.importer import CoveringVoiceCatalog
from vntts.pregeneration.jobs.planning import VoicePlanner
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.reading.content.story_index import inspect_story_index
from vntts.settings import AppSettings


class VoicePlannerTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.content = inspect_story_index(write_story_index(root / "content"))
        self.jobs = PregenerationJobStore(root / "jobs")
        self.importer = Mock()
        self.importer.prepare_source_audio_semantics.return_value = None
        self.importer.prepare_voice_candidates.return_value = None
        self.planner = VoicePlanner(
            self.jobs, Mock(), Mock(), self.importer, Mock(), Mock(), Mock()
        )
        self.enterContext(
            patch(
                "vntts.pregeneration.jobs.planning.find_default_voice_manifest",
                return_value=None,
            )
        )

    def test_no_candidates_is_a_cached_result_for_only_the_current_job(self):
        first = self.jobs.create_or_resume(self.content, ("main-1",))
        second = self.jobs.create_or_resume(self.content, ("rhiannon",))
        initial = self.planner.create(first, AppSettings(), Event())
        self.planner.create(initial.job, AppSettings(), Event())
        self.importer.prepare_voice_candidates.assert_called_once()
        self.planner.create(second, AppSettings(), Event())
        self.assertEqual(self.importer.prepare_voice_candidates.call_count, 2)

    def test_covering_catalog_does_not_replace_the_episode_catalog(self):
        job = self.jobs.create_or_resume(self.content, ("main-1",))
        covering = Mock(spec=CoveringVoiceCatalog, manifest=Path("covering.json"))
        self.importer.find_covering_voice_candidates.return_value = covering
        result = self.planner.create(
            job,
            AppSettings(),
            Event(),
            semantic_enabled=True,
            story_ids=frozenset({"main-1", "main-2"}),
        )
        self.assertIs(
            self.planner.voice_plan_store.create.call_args.kwargs["covering_catalog"],
            covering,
        )
        self.assertIsNone(self.planner.cached)
        self.planner.create(result.job, AppSettings(), Event())
        self.importer.prepare_voice_candidates.assert_called_once()
        self.assertIsNone(
            self.planner.voice_plan_store.create.call_args.kwargs["covering_catalog"]
        )
