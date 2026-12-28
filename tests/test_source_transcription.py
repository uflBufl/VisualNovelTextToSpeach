import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from vntts_artifacts.story_index import write_story_index_document

from tests.test_source_audio_semantics import semantic_story
from vntts.document_identity import canonical_document_sha256
from vntts.games.reverse1999 import source_transcription as publisher
from vntts.games.reverse1999.importer import Reverse1999GameImporter
from vntts.source_audio_semantics import (
    SourceAudioSemanticEvidenceError,
    load_source_audio_semantic_evidence,
    semantic_preprocessing_is_current,
    source_audio_coverage,
    validate_source_audio_semantic_evidence,
)
from vntts.speech.managed_model_installation import model_tree_sha256


class SourceTranscriptionTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.timed = self.root / "timed.jsonl"
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "weights").write_bytes(b"snapshot")
        self.decoder = self.root / "decoder"
        self.decoder.write_bytes(b"decoder")
        self.media = {1: b"pause", 2: b"speech"}
        records = []
        for index, media_id in enumerate((1, 2, 2)):
            records.append(
                {
                    "record_type": "line",
                    "line_id": f"test:{index}",
                    "chapter": "chapter",
                    "sequence": index,
                    "speaker": "Ada",
                    "text": "Let us go.",
                    "text_sha256": hashlib.sha256(b"Let us go.").hexdigest(),
                    "kind": "dialogue",
                    "source_audio_status": "available",
                    "source_bank": "voices",
                    "source_audio_id": str(media_id),
                    "source_audio_completeness": "unknown",
                    "source_media_ids": [media_id],
                    "available_media_ids": [media_id],
                    "source_audio_duration_media_id": media_id,
                    "source_audio_duration_media_sha256": hashlib.sha256(
                        self.media[media_id]
                    ).hexdigest(),
                }
            )
        write_story_index_document(
            self.timed, {"game": "Synthetic", "language": "en"}, records
        )
        resolver = self.enterContext(
            patch.object(publisher.cues, "_load_resolver")
        ).return_value
        resolver.read_single_available_media.side_effect = lambda resolution: (
            resolution.media_ids[0],
            self.media[resolution.media_ids[0]],
        )
        self.enterContext(
            patch.object(
                publisher.cues, "_decode_wem", side_effect=lambda payload, *_: payload
            )
        )

    def publish(self, name, recognize):
        directory = self.root / name
        evidence = directory / "source-audio-semantic-evidence.json"
        story = publisher.publish_source_audio_semantic_evidence(
            self.timed,
            self.root / "banks",
            evidence,
            directory / "story-index.jsonl",
            self.model,
            model_digest=model_tree_sha256(self.model),
            chapters=["chapter"],
            decoder=str(self.decoder),
            cache_dir=self.root / "cache",
            transcriber=recognize,
            progress=None,
        )
        authority = load_source_audio_semantic_evidence(evidence, story)
        return story, authority

    def test_silence_is_partial_and_only_recognized_speech_is_cached(self):
        recognize = Mock(
            side_effect=lambda audio: "" if audio == b"pause" else "Let us go."
        )
        story, evidence = self.publish("first", recognize)
        self.assertEqual(recognize.call_count, 2)
        self.assertEqual(evidence["model"]["kind"], "parakeet")
        self.assertTrue(semantic_preprocessing_is_current(evidence))
        self.assertEqual(
            [line.document["source_audio_completeness"] for line in story.records],
            ["partial", "full", "full"],
        )
        self.assertTrue(
            Reverse1999GameImporter._semantic_evidence_is_current(
                story.path, story, {line.line_id for line in story.records}
            )
        )
        empty = next(
            row for row in evidence["entries"] if not row["observed_transcript"]
        )
        self.assertEqual(empty["reason"], "asr-no-transcript")
        self.assertEqual(source_audio_coverage(empty), "partial")
        empty["verdict"] = "full"
        with self.assertRaisesRegex(SourceAudioSemanticEvidenceError, "empty"):
            validate_source_audio_semantic_evidence(evidence)
        recognize.reset_mock()
        repeat, _ = self.publish("repeat", recognize)
        recognize.assert_called_once_with(b"pause")
        self.assertEqual(repeat.metadata["source_audio_semantics"]["cache_hits"], 1)
        (self.model / "weights").write_bytes(b"changed")
        recognize.reset_mock()
        self.publish("new", recognize)
        self.assertEqual(recognize.call_count, 2)

    def test_rejects_changed_media_even_when_transcript_is_cached(self):
        self.publish("first", lambda _: "Let us go.")
        self.media[2] = b"changed"
        with self.assertRaisesRegex(SourceAudioSemanticEvidenceError, "media changed"):
            self.publish("changed", lambda _: "Let us go.")
        self.assertFalse((self.root / "changed" / "story-index.jsonl").exists())

    def test_old_evidence_is_readable_but_needs_reanalysis(self):
        story = semantic_story(self.root / "previous", current=True)
        evidence = load_source_audio_semantic_evidence(
            story.path.with_name("source-audio-semantic-evidence.json"), story
        )
        evidence["model"].update(
            kind="whisper", decoding="deterministic_greedy_default"
        )
        evidence["evidence_id"] = canonical_document_sha256(
            {
                key: value
                for key, value in evidence.items()
                if key not in {"generated_at", "evidence_id"}
            }
        )
        self.assertFalse(
            semantic_preprocessing_is_current(
                validate_source_audio_semantic_evidence(evidence)
            )
        )
