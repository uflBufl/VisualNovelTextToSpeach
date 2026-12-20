import hashlib
import json
import math
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from vntts_artifacts.story_index import (
    load_story_index_document,
    write_story_index_document,
)

from tests.audio.output_fixtures import FakeAudioOutput
from tests.story_fixtures import (
    semantic_evidence_document,
    semantic_evidence_entry,
    write_synthetic_game_pack,
    write_verified_source_story,
)
from vntts.source_audio_semantics import (
    BOUNDED_SEMANTIC_EVIDENCE_METHOD,
    SEMANTIC_EVIDENCE_PREPROCESSING,
    SOURCE_AUDIO_COMPARISON,
    SourceAudioSemanticEvidenceError,
    canonical_document_sha256,
    load_source_audio_semantic_evidence,
    merge_source_audio_semantics,
    normalize_semantic_text,
    project_source_audio_semantics,
    reset_stale_source_audio_semantics,
    semantic_preprocessing_is_current,
    semantic_text_sha256,
    source_audio_coverage,
    source_audio_semantic_reuse_identities,
    source_audio_semantics_need_migration,
    validate_source_audio_semantic_evidence,
)


def semantic_story(root, *, current=False, partial=False, line_id="test:0"):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "story-index.jsonl"
    write_verified_source_story(path)
    story = load_story_index_document(path)
    evidence_path = root / "source-audio-semantic-evidence.json"
    evidence = json.loads(evidence_path.read_bytes())
    evidence["model"].pop("preprocessing", None)
    if current:
        evidence["model"]["preprocessing"] = SEMANTIC_EVIDENCE_PREPROCESSING
        evidence["model"]["comparison"] = SOURCE_AUDIO_COMPARISON
    entry = evidence["entries"][0]
    if current:
        entry.update(
            method=BOUNDED_SEMANTIC_EVIDENCE_METHOD,
            normalized_expected_text=normalize_semantic_text(story.records[0].text),
            reason="matched-normalized-asr-transcript",
        )
    entry["source_line_ids"] = [line_id]
    if partial:
        entry.update(
            observed_transcript="Different spoken words",
            normalized_observed_text_sha256=semantic_text_sha256(
                "Different spoken words"
            ),
            verdict="partial",
            reason="asr-transcript-mismatch",
        )
    entry["entry_id"] = canonical_document_sha256(
        {k: v for k, v in entry.items() if k not in {"entry_id", "source_line_ids"}}
    )
    evidence["evidence_id"] = canonical_document_sha256(
        {k: v for k, v in evidence.items() if k not in {"evidence_id", "generated_at"}}
    )
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    metadata = deepcopy(story.metadata)
    metadata["source_audio_semantics"].update(
        evidence_id=evidence["evidence_id"],
        evidence_sha256=hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
        method=entry["method"],
    )
    record = story.records[0].to_record()
    record.update(
        line_id=line_id,
        source_audio_completeness=entry["verdict"],
        source_audio_completeness_reason=entry["reason"],
        source_audio_semantic_evidence_id=evidence["evidence_id"],
        source_audio_semantic_evidence_entry_id=entry["entry_id"],
    )
    native = {**record, "line_id": line_id + ":native", "sequence": 11}
    native.pop("source_audio_semantic_evidence_id")
    native.pop("source_audio_semantic_evidence_entry_id")
    native.update(
        source_audio_completeness="partial",
        source_audio_completeness_reason="short-cue",
    )
    return write_story_index_document(path, metadata, [record, native])


def publish_semantic_story(story, evidence, records=None):
    evidence["evidence_id"] = canonical_document_sha256(
        {k: v for k, v in evidence.items() if k not in {"evidence_id", "generated_at"}}
    )
    path = story.path.with_name("source-audio-semantic-evidence.json")
    path.write_text(json.dumps(evidence), encoding="utf-8")
    records = records if records is not None else [r.to_record() for r in story.records]
    for record in records:
        if record.get("source_audio_semantic_evidence_entry_id") is not None:
            record["source_audio_semantic_evidence_id"] = evidence["evidence_id"]
    metadata = deepcopy(story.metadata)
    metadata["source_audio_semantics"].update(
        evidence_id=evidence["evidence_id"],
        evidence_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        applied_count=sum(
            r.get("source_audio_semantic_evidence_entry_id") is not None
            for r in records
        ),
    )
    story = write_story_index_document(story.path, metadata, records)
    return story, load_source_audio_semantic_evidence(path, story)


class SourceAudioSemanticEvidenceTest(unittest.TestCase):
    def test_interior_word_join_keeps_negations_and_numbers_exact(self):
        for word in ("seventeen", "thirteen", "nothing", "without", "nobody", "never"):
            with self.subTest(word=word):
                entry = {
                    "locale": "en",
                    "verdict": "partial",
                    "normalized_expected_text": f"they found {word} in the field by the old house",
                    "observed_transcript": f"they found {word}ing the field by the old house",
                }
                self.assertEqual(source_audio_coverage(entry), "partial")

    def test_bounded_evidence_reaches_game_route_for_real_asr_mismatches(self):
        from vntts.generated_audio import PreparedGeneratedAudio
        from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
        from vntts.reading.audio_routes import GeneratedAudioRoute, SourceAudioRoute
        from vntts.reading.matching.matcher import DialogueMatcher

        cases = (
            (
                "Madam Hofmann was calm till the end. Why? Was she not afraid?",
                "Mother Mothman was calm till the end. Why? Was she not afraid?",
                "full",
                "full",
            ),
            (
                "No. I just read her fear through her trembling fingers ...",
                "No. I just fed her fear to her trembling fingers.",
                "full",
                "full",
            ),
            (
                "But she would not show it. She knew it would've frightened me ...",
                "But she would not show it. She knew it would have frightened me.",
                "full",
                "full",
            ),
            (
                "It simply could not be tamed!",
                "It's simply cannot be tamed!",
                "partial",
                "full",
            ),
            (
                "Death is but the final ripple in life's waters, perhaps the calmest of all.",
                "Death is but the final rippling life's waters, perhaps the calmest of all.",
                "partial",
                "full",
            ),
            (
                "And while those waters yet stir, Narcissus, you should ...",
                "And while those waters yet stir, Narcissists, you should.",
                "partial",
                "full",
            ),
            (
                "I heard the children sing in the hall after dinner.",
                "I heard the children singing the hall after dinner.",
                "partial",
                "full",
            ),
            (
                "I saw the ships near Alexandria before the storm.",
                "I saw the ships near Aleksandria before the storm.",
                "partial",
                "partial",
            ),
            (
                "I left the keys with Katherine before the storm.",
                "I left the keys with Katherinne before the storm.",
                "partial",
                "full",
            ),
            (
                "I left the keys with Katherine before the storm.",
                "I left the keys with Katherinabelle before the storm.",
                "partial",
                "partial",
            ),
            (
                "Death is but the final ripple in life's waters, perhaps the calmest of all.",
                "Death is but the final ripple life's waters, perhaps the calmest of all.",
                "partial",
                "partial",
            ),
            (
                "And while those waters yet stir, Narcissus, you should ...",
                "And while those waters yet stir, Narcissists, you ...",
                "partial",
                "partial",
            ),
            (
                "And while those waters yet stir, Narcissus, you should ...",
                "And while those waters yet stir, someone, you should.",
                "partial",
                "partial",
            ),
            (
                "The clock will strike seventeen times before we return.",
                "The clock will strike seventeeen times before we return.",
                "partial",
                "partial",
            ),
            (
                "Narcissus.",
                "Nice success.",
                "partial",
                "partial",
            ),
            (
                "Narcissus, my child.",
                "Nice success.",
                "partial",
                "partial",
            ),
            (
                "It simply could not be tamed!",
                "It simply cannot.",
                "partial",
                "partial",
            ),
            (
                "It simply could not be tamed!",
                "It simply can be tamed!",
                "partial",
                "partial",
            ),
            (
                "Friends, I never meddle in another's fate.",
                "My dear friends.",
                "partial",
                "partial",
            ),
        )
        for expected, observed, stored, coverage in cases:
            with self.subTest(observed=observed), TemporaryDirectory() as directory:
                story = semantic_story(Path(directory), current=True)
                path = story.path.with_name("source-audio-semantic-evidence.json")
                evidence = json.loads(path.read_text())
                entry = evidence["entries"][0]
                entry.update(
                    verdict=stored,
                    reason=(
                        "asr-transcript-mismatch"
                        if stored == "partial"
                        else "matched-normalized-asr-transcript"
                    ),
                    normalized_expected_text=normalize_semantic_text(expected),
                    displayed_text_sha256=hashlib.sha256(expected.encode()).hexdigest(),
                    normalized_displayed_text_sha256=semantic_text_sha256(expected),
                    observed_transcript=observed,
                    normalized_observed_text_sha256=semantic_text_sha256(observed),
                )
                entry["entry_id"] = canonical_document_sha256(
                    {
                        k: v
                        for k, v in entry.items()
                        if k not in {"entry_id", "source_line_ids"}
                    }
                )
                record = story.records[0].to_record()
                record.update(
                    text=expected,
                    text_sha256=entry["displayed_text_sha256"],
                    source_audio_completeness=stored,
                    source_audio_completeness_reason=entry["reason"],
                    source_audio_semantic_evidence_entry_id=entry["entry_id"],
                )
                story, _ = publish_semantic_story(story, evidence, [record])
                matcher = DialogueMatcher.load_optional(story.path)
                line = matcher.line_for_id("test:0")
                self.assertEqual(line.source_audio_completeness, coverage)
                generated = PreparedGeneratedAudio(
                    line.line_id, line.text_sha256, np.zeros(2, dtype=np.float32), 24000
                )
                library = Mock(runtime_progress=False)
                library.find_audio_event_omission.return_value = None
                library.find_with_preflight.return_value = (
                    generated,
                    "generated-audio-entry-ready",
                )
                backend = GeneratedAudioFallbackBackend(
                    None, library, matcher, audio_output=FakeAudioOutput()
                )
                backend.set_live_mode_active(True)
                self.assertIsInstance(
                    backend.prepare_route(line.speaker, expected, line_id=line.line_id),
                    SourceAudioRoute if coverage == "full" else GeneratedAudioRoute,
                )
                if stored != "full":
                    continue
                entry["observed_transcript"] = "A completely different short phrase."
                entry["normalized_observed_text_sha256"] = semantic_text_sha256(
                    entry["observed_transcript"]
                )
                entry["entry_id"] = canonical_document_sha256(
                    {
                        k: v
                        for k, v in entry.items()
                        if k not in {"entry_id", "source_line_ids"}
                    }
                )
                evidence["evidence_id"] = canonical_document_sha256(
                    {
                        k: v
                        for k, v in evidence.items()
                        if k not in {"evidence_id", "generated_at"}
                    }
                )
                with self.assertRaisesRegex(
                    SourceAudioSemanticEvidenceError, "contradicts"
                ):
                    validate_source_audio_semantic_evidence(evidence)

    def test_reuse_identity_survives_selection_changes_without_reading_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = semantic_story(root / "source", current=True)
            evidence = load_source_audio_semantic_evidence(
                story.path.with_name("source-audio-semantic-evidence.json"), story
            )
            original = story.records[0].to_record()
            sibling = {**original, "line_id": "test:1", "sequence": 12}
            evidence["entries"][0]["source_line_ids"].append("test:1")
            text = "Another line."
            extra_entry, extra_entry_id = semantic_evidence_entry(
                method=BOUNDED_SEMANTIC_EVIDENCE_METHOD,
                line_id="test:2",
                text=text,
                displayed_text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                media_id=71,
                media_sha256="d" * 64,
            )
            evidence["entries"].append(extra_entry)
            extra = {
                **original,
                "line_id": "test:2",
                "sequence": 13,
                "text": text,
                "text_sha256": extra_entry["displayed_text_sha256"],
                "source_audio_duration_media_sha256": "d" * 64,
                "source_audio_semantic_evidence_entry_id": extra_entry_id,
            }
            story, evidence = publish_semantic_story(
                story,
                evidence,
                [original, sibling, extra, story.records[1].to_record()],
            )
            original_records = [record.to_record() for record in story.records]
            original_evidence = deepcopy(evidence)
            expected = source_audio_semantic_reuse_identities(story, evidence)
            self.assertNotIn("test:0:native", expected)
            aggregate_ids = set()
            for index, selection in enumerate(
                ((0,), (0, 1), (2, 0), (2, 1, 0), (0, 1, 2))
            ):
                with self.subTest(selection=selection):
                    destination = root / str(index)
                    metadata, records, evidence_path = project_source_audio_semantics(
                        story,
                        [story.records[i].to_record() for i in selection],
                        destination,
                    )
                    selected = write_story_index_document(
                        destination / "story-index.jsonl", metadata, records
                    )
                    selected_evidence = load_source_audio_semantic_evidence(
                        evidence_path, selected
                    )
                    aggregate_ids.add(selected_evidence["evidence_id"])
                    with patch(
                        "vntts.source_audio_semantics.read_regular_bytes",
                        side_effect=AssertionError(
                            "Reuse identity must not read files"
                        ),
                    ):
                        actual = source_audio_semantic_reuse_identities(
                            selected, selected_evidence
                        )
                    self.assertEqual(
                        actual, {line_id: expected[line_id] for line_id in actual}
                    )
                    self.assertEqual(actual["test:0"], expected["test:0"])
            self.assertGreater(len(aggregate_ids), 1)
            self.assertEqual(evidence, original_evidence)
            self.assertEqual([r.to_record() for r in story.records], original_records)

    def test_reuse_identity_preserves_complete_semantic_authority(self):
        with TemporaryDirectory() as directory:
            story = semantic_story(Path(directory), current=True)
            evidence_path = story.path.with_name("source-audio-semantic-evidence.json")
            baseline = load_source_audio_semantic_evidence(evidence_path, story)
            expected = source_audio_semantic_reuse_identities(story, baseline)
            changes = (
                ("model", "snapshot", "different-snapshot"),
                ("model", "sha256", "e" * 64),
                ("model", "preprocessing", "different-preprocessing"),
                ("model", "extension", {"version": 2}),
                ("entry", "extension", {"version": 2}),
                ("evidence", "extension", {"version": 2}),
                ("evidence", "locale", "fr"),
            )
            for owner, field, value in changes:
                with self.subTest(owner=owner, field=field):
                    evidence = deepcopy(baseline)
                    entry = evidence["entries"][0]
                    target = {
                        "model": evidence["model"],
                        "entry": entry,
                        "evidence": evidence,
                    }[owner]
                    target[field] = value
                    if field == "sha256":
                        entry["model_sha256"] = value
                    source = deepcopy(story)
                    if field == "locale":
                        entry["locale"] = value
                        source.metadata["language"] = value
                    entry["entry_id"] = canonical_document_sha256(
                        {
                            k: v
                            for k, v in entry.items()
                            if k not in {"entry_id", "source_line_ids"}
                        }
                    )
                    records = [r.to_record() for r in story.records]
                    records[0]["source_audio_semantic_evidence_entry_id"] = entry[
                        "entry_id"
                    ]
                    changed, validated = publish_semantic_story(
                        source, evidence, records
                    )
                    self.assertNotEqual(
                        source_audio_semantic_reuse_identities(changed, validated),
                        expected,
                    )

    def test_reuse_identity_ignores_catalog_hash_and_publication_time(self):
        with TemporaryDirectory() as directory:
            story = semantic_story(Path(directory), current=True)
            evidence = load_source_audio_semantic_evidence(
                story.path.with_name("source-audio-semantic-evidence.json"), story
            )
            expected = source_audio_semantic_reuse_identities(story, evidence)
            aggregate_id = evidence["evidence_id"]
            evidence["source_story_index_sha256"] = "f" * 64
            evidence["generated_at"] = "2026-11-02T00:00:00+00:00"
            changed, validated = publish_semantic_story(story, evidence)
            self.assertNotEqual(validated["evidence_id"], aggregate_id)
            self.assertEqual(
                source_audio_semantic_reuse_identities(changed, validated), expected
            )

    def test_reuse_identity_rejects_changed_record_binding_or_membership(self):
        with TemporaryDirectory() as directory:
            story = semantic_story(Path(directory), current=True)
            evidence = load_source_audio_semantic_evidence(
                story.path.with_name("source-audio-semantic-evidence.json"), story
            )
            changes = {
                "source_audio_semantic_evidence_id": "f" * 64,
                "source_audio_semantic_evidence_entry_id": "f" * 64,
                "source_audio_duration_media_sha256": "f" * 64,
                "text_sha256": "f" * 64,
                "text": "Different text.",
                "source_audio_completeness": "partial",
                "source_audio_completeness_reason": "changed",
            }
            for field, value in changes.items():
                with self.subTest(field=field):
                    changed = deepcopy(story)
                    changed.records[0].document[field] = value
                    with self.assertRaises(SourceAudioSemanticEvidenceError):
                        source_audio_semantic_reuse_identities(changed, evidence)
            for field in ("source_line_ids", "locale"):
                with self.subTest(field=field):
                    changed = deepcopy(evidence)
                    changed["entries"][0][field] = (
                        ["another-line"] if field == "source_line_ids" else "fr"
                    )
                    with self.assertRaises(SourceAudioSemanticEvidenceError):
                        source_audio_semantic_reuse_identities(story, changed)

    def test_punctuation_variants_keep_exact_evidence_through_merge(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = semantic_story(root / "source", current=True)
            records = []
            entries = []
            for index, text in enumerate(("I'm Cornerstone.", "I'm Cornerstone ...")):
                text_hash = hashlib.sha256(text.encode()).hexdigest()
                line_id = f"variant:{index}"
                entry, entry_id = semantic_evidence_entry(
                    method=BOUNDED_SEMANTIC_EVIDENCE_METHOD,
                    line_id=line_id,
                    text=text,
                    displayed_text_sha256=text_hash,
                    media_id=7,
                )
                entries.append(entry)
                records.append(
                    {
                        **source.records[0].to_record(),
                        "line_id": line_id,
                        "sequence": index,
                        "text": text,
                        "text_sha256": text_hash,
                        "source_audio_semantic_evidence_entry_id": entry_id,
                    }
                )
            entries.sort(key=lambda entry: entry["displayed_text_sha256"])
            authority, evidence_id = semantic_evidence_document(entries)
            evidence_path = source.path.with_name("source-audio-semantic-evidence.json")
            evidence_path.write_text(json.dumps(authority), encoding="utf-8")
            metadata = deepcopy(source.metadata)
            metadata["source_audio_semantics"].update(
                evidence_id=evidence_id,
                evidence_sha256=hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
                applied_count=2,
            )
            for record in records:
                record["source_audio_semantic_evidence_id"] = evidence_id
            source = write_story_index_document(source.path, metadata, records)
            self.assertEqual(
                len(
                    load_source_audio_semantic_evidence(evidence_path, source)[
                        "entries"
                    ]
                ),
                2,
            )
            records.sort(key=lambda record: record["text_sha256"], reverse=True)
            metadata, merged, merged_path = merge_source_audio_semantics(
                source, (source,), records, root / "merged"
            )
            published = write_story_index_document(
                root / "merged" / "story-index.jsonl", metadata, merged
            )
            self.assertEqual(
                load_source_audio_semantic_evidence(merged_path, published)["entries"],
                entries,
            )
            records[0]["text_sha256"] = records[1]["text_sha256"]
            records[0]["text"] = records[1]["text"]
            tampered = write_story_index_document(source.path, source.metadata, records)
            with self.assertRaisesRegex(SourceAudioSemanticEvidenceError, "changed"):
                load_source_audio_semantic_evidence(evidence_path, tampered)

    def test_reset_rejects_source_sidecar_symlink_and_hardlink_destinations(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = semantic_story(root / "legacy")
            evidence = story.path.parent / "source-audio-semantic-evidence.json"
            alias = root / "alias.jsonl"
            alias.hardlink_to(story.path)
            symlink = root / "symlink.jsonl"
            symlink.symlink_to(root / "new.jsonl")
            original = story.path.read_bytes(), evidence.read_bytes()
            for destination in (story.path, evidence, alias, symlink):
                with (
                    self.subTest(destination=destination),
                    self.assertRaises(SourceAudioSemanticEvidenceError),
                ):
                    reset_stale_source_audio_semantics(story, destination)
            self.assertEqual((story.path.read_bytes(), evidence.read_bytes()), original)

    def test_reset_rejects_source_change_during_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = semantic_story(root / "legacy")
            destination = root / "reset" / "story-index.jsonl"

            def change_source(*args):
                result = write_story_index_document(*args)
                story.path.write_bytes(story.path.read_bytes() + b"\n")
                return result

            with patch(
                "vntts.source_audio_semantics.write_story_index_document",
                side_effect=change_source,
            ):
                with self.assertRaisesRegex(
                    SourceAudioSemanticEvidenceError, "changed while read"
                ):
                    reset_stale_source_audio_semantics(story, destination)
            self.assertFalse(destination.exists())

    def test_cumulative_current_incompatible_models_still_fail(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old = semantic_story(root / "old", current=True)
            new = semantic_story(root / "new", current=True, line_id="test:new")
            evidence_path = new.path.parent / "source-audio-semantic-evidence.json"
            evidence = json.loads(evidence_path.read_bytes())
            evidence["model"]["snapshot"] = "another-model-snapshot"
            evidence["evidence_id"] = canonical_document_sha256(
                {
                    k: v
                    for k, v in evidence.items()
                    if k not in {"evidence_id", "generated_at"}
                }
            )
            evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
            metadata = deepcopy(new.metadata)
            metadata["source_audio_semantics"].update(
                evidence_id=evidence["evidence_id"],
                evidence_sha256=hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
            )
            records = [record.to_record() for record in new.records]
            records[0]["source_audio_semantic_evidence_id"] = evidence["evidence_id"]
            new = write_story_index_document(new.path, metadata, records)
            records = [r.to_record() for story in (old, new) for r in story.records]
            catalog = write_story_index_document(
                root / "catalog.jsonl",
                {"game": old.game, "language": old.language},
                records,
            )
            with self.assertRaisesRegex(
                SourceAudioSemanticEvidenceError, "incompatible models"
            ):
                merge_source_audio_semantics(
                    catalog, (old, new), records, root / "merged"
                )

    def test_legacy_reset_preserves_native_timing_and_is_idempotent(self):
        for partial in (False, True):
            with self.subTest(partial=partial), TemporaryDirectory() as directory:
                root = Path(directory)
                story = semantic_story(root / "legacy", partial=partial)
                original = story.path.read_bytes()
                self.assertTrue(source_audio_semantics_need_migration(story))
                self.assertFalse(
                    semantic_preprocessing_is_current(
                        load_source_audio_semantic_evidence(
                            story.path.parent / "source-audio-semantic-evidence.json",
                            story,
                        )
                    )
                )
                destination = root / "reset" / "story-index.jsonl"
                reset = reset_stale_source_audio_semantics(story, destination)
                expected = story.records[0].to_record()
                expected["source_audio_completeness"] = "unknown"
                for key in (
                    "source_audio_completeness_reason",
                    "source_audio_semantic_evidence_id",
                    "source_audio_semantic_evidence_entry_id",
                ):
                    expected.pop(key)
                self.assertEqual(reset.records[0].to_record(), expected)
                self.assertEqual(reset.records[1], story.records[1])
                self.assertNotIn("source_audio_semantics", reset.metadata)
                self.assertEqual(story.path.read_bytes(), original)
                self.assertFalse(source_audio_semantics_need_migration(reset))
                self.assertIs(
                    reset_stale_source_audio_semantics(reset, destination), reset
                )
                again = reset_stale_source_audio_semantics(story, destination)
                self.assertEqual(again.metadata, reset.metadata)
                self.assertEqual(again.records, reset.records)

    def test_current_evidence_passes_through_without_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = semantic_story(root / "current", current=True)
            destination = root / "unused.jsonl"
            self.assertFalse(source_audio_semantics_need_migration(story.path))
            self.assertIs(reset_stale_source_audio_semantics(story, destination), story)
            self.assertFalse(destination.exists())

    def test_tampered_sidecar_is_rejected_before_reset_or_migration_decision(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = semantic_story(root / "legacy")
            evidence_path = story.path.parent / "source-audio-semantic-evidence.json"
            evidence_path.write_bytes(evidence_path.read_bytes() + b"\n")
            destination = root / "reset.jsonl"
            for operation in (
                lambda: source_audio_semantics_need_migration(story),
                lambda: reset_stale_source_audio_semantics(story, destination),
            ):
                with self.assertRaises(SourceAudioSemanticEvidenceError):
                    operation()
            self.assertFalse(destination.exists())

    def test_reset_preserves_and_validates_selected_origin(self):
        from vntts.document_identity import sha256_file
        from vntts.selected_story_snapshot import create_selected_story_snapshot
        from vntts.story_index_snapshot import load_story_index_snapshot

        with TemporaryDirectory() as directory:
            root = Path(directory)
            story = semantic_story(root / "legacy")
            selected = create_selected_story_snapshot(
                story.path,
                sha256_file(story.path),
                tuple(record.line_id for record in story.records),
                ("chapter:24006",),
                root / "selected",
            )
            document = load_story_index_snapshot(selected, selected.read_bytes())
            reset = reset_stale_source_audio_semantics(
                document, root / "reset" / "story-index.jsonl"
            )
            self.assertEqual(
                reset.metadata["selection_origin"],
                document.metadata["selection_origin"],
            )
            validated = load_story_index_snapshot(reset.path, reset.path.read_bytes())
            self.assertEqual(validated.records, reset.records)

    def test_cumulative_merge_expires_legacy_and_retains_current_latest_owner(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old = semantic_story(root / "old")
            new = semantic_story(root / "new", current=True, line_id="test:new")
            records = [r.to_record() for story in (old, new) for r in story.records]
            original = deepcopy(records)
            catalog = write_story_index_document(
                root / "catalog.jsonl",
                {"game": old.game, "language": old.language},
                records,
            )
            metadata, merged, evidence_path = merge_source_audio_semantics(
                catalog, (old, new), records, root / "merged"
            )
            self.assertEqual(records, original)
            self.assertEqual(merged[0]["source_audio_completeness"], "unknown")
            self.assertNotIn("source_audio_semantic_evidence_entry_id", merged[0])
            self.assertEqual(merged[1], original[1])
            self.assertEqual(merged[2]["source_audio_completeness"], "full")
            self.assertEqual(merged[3], original[3])
            published = write_story_index_document(
                root / "merged" / "story-index.jsonl", metadata, merged
            )
            evidence = load_source_audio_semantic_evidence(evidence_path, published)
            self.assertTrue(semantic_preprocessing_is_current(evidence))
            self.assertEqual(len(evidence["entries"]), 1)
            # Replacing an old line uses the current owner's evidence.
            replacement = semantic_story(root / "replacement", current=True)
            _, replaced, _ = merge_source_audio_semantics(
                catalog,
                (old, replacement),
                [r.to_record() for r in replacement.records],
                root / "replaced",
            )
            self.assertEqual(replaced[0]["source_audio_completeness"], "full")

    def test_captured_empty_evidence_does_not_reopen_an_available_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "source-audio-semantic-evidence.json"
            path.write_text("replacement must not be read", encoding="utf-8")
            with patch("vntts.source_audio_semantics.read_regular_bytes") as read:
                with self.assertRaises(SourceAudioSemanticEvidenceError):
                    load_source_audio_semantic_evidence(path, payload=b"")
            read.assert_not_called()

    def test_invalid_extra_values_use_domain_error_for_objects_and_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_synthetic_game_pack(root, include_semantics=True)
            path = root / "source-audio-semantic-evidence.json"
            original = json.loads(path.read_text(encoding="utf-8"))
            for location in ("document", "entry"):
                for value in (math.nan, math.inf, -math.inf, {"not JSON"}):
                    with self.subTest(location=location, value=value):
                        document = json.loads(json.dumps(original))
                        target = (
                            document
                            if location == "document"
                            else document["entries"][0]
                        )
                        target["unexpected"] = value
                        with self.subTest(boundary="object"):
                            with self.assertRaises(SourceAudioSemanticEvidenceError):
                                validate_source_audio_semantic_evidence(document)
                        if isinstance(value, float):
                            path.write_text(json.dumps(document), encoding="utf-8")
                            with self.subTest(boundary="file"):
                                with self.assertRaises(
                                    SourceAudioSemanticEvidenceError
                                ):
                                    load_source_audio_semantic_evidence(path)

    def test_valid_extra_values_remain_lossless(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_synthetic_game_pack(root, include_semantics=True)
            path = root / "source-audio-semantic-evidence.json"
            document = json.loads(path.read_text(encoding="utf-8"))
            entry = document["entries"][0]
            entry["extra"] = {"duration": 2.5, "labels": [None, True, "valid"]}
            entry["entry_id"] = canonical_document_sha256(
                {
                    key: value
                    for key, value in entry.items()
                    if key not in {"entry_id", "source_line_ids"}
                }
            )
            document["extra"] = [1, 2.5, False, None]
            document["evidence_id"] = canonical_document_sha256(
                {
                    key: value
                    for key, value in document.items()
                    if key not in {"evidence_id", "generated_at"}
                }
            )
            path.write_text(json.dumps(document), encoding="utf-8")
            self.assertEqual(load_source_audio_semantic_evidence(path), document)
