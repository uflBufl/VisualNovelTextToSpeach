import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.story_index import (
    load_story_index_document,
    write_story_index_document,
)

from tests.audio.output_fixtures import FakeAudioOutput
from tests.bulk_generation_fixtures import audio_samples
from tests.pregeneration.job_fixtures import fixture
from tests.story_fixtures import write_verified_source_story
from vntts.audio.playback import PlaybackStatus
from vntts.controller import AppController
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.pregeneration.jobs.pack import OfflinePackPublisher
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routes import GeneratedAudioRoute, SourceAudioRoute
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.settings import AppSettings


class PublishedPackPlaybackTest(unittest.TestCase):
    def test_mixed_pack_routes_original_and_generated_without_live_synthesis(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, inputs, result, _items = fixture(root)
            story = load_story_index_document(inputs.story_index)
            write_verified_source_story(inputs.story_index)
            verified = load_story_index_document(inputs.story_index)
            original = verified.records[0]
            write_story_index_document(
                inputs.story_index,
                verified.metadata,
                [
                    *(record.to_record() for record in story.records),
                    original.to_record(),
                ],
            )
            inputs = replace(
                inputs,
                story_index_sha256=sha256_file(inputs.story_index),
                source_audio_semantic_evidence=(
                    inputs.story_index.parent / "source-audio-semantic-evidence.json"
                ),
                source_audio_semantic_evidence_sha256=sha256_file(
                    inputs.story_index.parent / "source-audio-semantic-evidence.json"
                ),
            )
            job = replace(
                job,
                story_index_sha256=sha256_file(inputs.story_index),
                selected_line_ids=(*job.selected_line_ids, original.line_id),
            )
            pack = OfflinePackPublisher().publish(job, inputs, result)
            settings = pack.imported.apply_to(AppSettings())
            self.assertEqual(settings.audio_source_policy, "prefer-generated")
            live = Mock()
            live.name = "unused-live"
            output = FakeAudioOutput()
            output.query_devices = Mock(return_value={"default_samplerate": 16_000})
            backend = GeneratedAudioFallbackBackend(
                live,
                GeneratedAudioLibrary.load_optional(settings.generated_audio_manifest),
                DialogueMatcher.load_optional(settings.story_index),
                audio_source_policy=settings.audio_source_policy,
                audio_output=output,
            )
            backend.voice_override = AppController(
                settings
            ).audio_routing.has_manual_voice_override
            backend.set_live_mode_active(True)
            source = backend.prepare_route(original.speaker, original.text)
            generated = backend.prepare_route("Narrator", "Prepared line generated.")
            self.assertIsInstance(source, SourceAudioRoute)
            self.assertGreater(source.prepared.completion_seconds, 1.25)
            self.assertIsInstance(generated, GeneratedAudioRoute)
            outcome = backend.play_route(generated)
            self.assertEqual(outcome.status, PlaybackStatus.COMPLETED)
            self.assertEqual(len(output.plays), 1)
            played, sample_rate, _options = output.plays[0]
            self.assertEqual(sample_rate, 16_000)
            np.testing.assert_allclose(played, audio_samples(), atol=1 / 32768)
            live.prepare_playback.assert_not_called()
            live.play_prepared.assert_not_called()
