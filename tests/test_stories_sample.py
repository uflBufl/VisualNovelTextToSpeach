import os
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import soundfile as sf
from vntts_artifacts.story_index import write_story_index_document
from vntts_artifacts.voice_generation_queue import write_voice_generation_queue
from vntts_artifacts.voice_manifest import write_voice_manifest

from scripts.stories_sample import StoriesSampleError, prepare_sample
from tests.bulk_generation_fixtures import audio_samples, queue_item
from vntts.audio.events import FISH_AUDIO_EVENTS_TRANSFORM
from vntts.document_identity import sha256_file
from vntts.generation_database import (
    STATE_SCHEMA,
    STATE_VERSION,
    state_path,
    write_state,
)
from vntts.pregeneration.jobs.generation import _synthesis_cache_directory
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.speech.backends.fish.model import MODEL_GGUF_Q8_IDENTITY, MODEL_IDENTITY
from vntts.voices import CharacterVoiceRegistry

_WORDS = (
    "apple banana cherry date elderberry fig grape honeydew lemon mango "
    "orange papaya quince raspberry strawberry tamarind watermelon"
).split()


def _write_saved_job(
    jobs: Path,
    job_name: str,
    *,
    modified: int,
    ordinary_count: int,
    language: str = "en",
    model: str = MODEL_GGUF_Q8_IDENTITY,
) -> tuple[Path, dict[str, dict[str, object]]]:
    root = jobs / job_name
    source = root / ("generation-input-" + "a" * 16)
    output = root / ("generation-output-" + "a" * 16)
    references = source / "references"
    references.mkdir(parents=True)
    output.mkdir()
    manifest = source / "voice-manifest.json"
    voices = []
    voice_hashes = {}
    for index, character in enumerate(
        ("Ada", "Basil", "Unused", "Missing", "Narrator"), 1
    ):
        reference = f"references/{character}.wav"
        if character != "Missing":
            sf.write(source / reference, audio_samples() / index, 16_000)
            voice_hashes[character] = [sha256_file(source / reference)]
        voices.append(
            {
                "character": character,
                "speaker": character,
                "references": [reference],
                "vntts.reference_transcript": "An existing sample transcript.",
            }
        )
    write_voice_manifest(manifest, {"version": 2, "voices": voices})

    phrases = (
        "Try the {word}.",
        "There is still enough time to bring the {word} back with you.",
        "If you want to bring the {word} with you tomorrow, please put it in the basket before everybody else leaves.",
    )
    ordinary = {
        f"ordinary-{index}": queue_item(
            f"ordinary-{index}",
            character=("Ada", "Basil")[index % 2],
            text=phrases[index % 3].format(word=word),
        )
        for index, word in enumerate(_WORDS[:ordinary_count])
    }
    extras = {
        "projection": queue_item(
            "projection", character="Ada", text="Some projected speech."
        ),
        "invalid-reference": queue_item("invalid-reference", character="Missing"),
        "missing-recording": queue_item("missing-recording", character="Ada"),
        "native-event": queue_item("native-event", character="Ada", text="*chirp*"),
        "different-provider": queue_item("different-provider", character="Ada"),
    }
    lines = ordinary | extras
    for index, item in enumerate(lines.values(), 1):
        item.update(
            kind="dialogue",
            previous_text="The previous line.",
            next_text="The next line.",
            context={"fixture": index},
            source_audio_status="absent",
            source_audio_reason="fixture_absent",
        )
    story = source / "story-index.jsonl"
    metadata = {"game": "Synthetic Game", "language": language}
    write_story_index_document(
        story,
        metadata,
        [
            {
                **item,
                "record_type": "line",
                "chapter": "fixture",
                "sequence": index,
            }
            for index, item in enumerate(lines.values(), 1)
        ],
    )
    queue = source / "queue.jsonl"
    write_voice_generation_queue(
        queue,
        {
            **metadata,
            "source_story_index": story.name,
            "source_story_index_sha256": sha256_file(story),
            "source_voice_manifest": manifest.name,
            "source_voice_manifest_sha256": sha256_file(manifest),
        },
        list(lines.values()),
    )
    items = {}
    for index, (name, item) in enumerate(lines.items()):
        wav = output / f"take-{index}.wav"
        sf.write(wav, audio_samples(), 16_000)
        items[item["queue_id"]] = {
            "status": "approved",
            "review_status": "approved",
            "line_id": item["line_id"],
            "text_sha256": item["text_sha256"],
            "provider": "moss-tts" if name == "different-provider" else "fish-s2-pro",
            "model": model,
            "generation_profile": "stable",
            "text_transform": (
                "audio-event-spoken-projection-v1"
                if name == "projection"
                else FISH_AUDIO_EVENTS_TRANSFORM
            ),
            "voice_character": item["voice_character"],
            "path": wav.name,
            "file_sha256": sha256_file(wav),
            "vntts.recorded_voice": {
                "reference_sha256s": voice_hashes.get(item["voice_character"], []),
            },
        }
        if name == "missing-recording":
            wav.unlink()
    write_state(
        state_path(output),
        {
            **metadata,
            "schema": STATE_SCHEMA,
            "schema_version": STATE_VERSION,
            "queue_sha256": sha256_file(queue),
            "items": items,
        },
    )
    os.utime(queue, (modified, modified))
    return source, ordinary


class StoriesSampleTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.jobs = self.root / "jobs"
        self.ready = self.enterContext(
            patch("scripts.stories_sample.fish_gguf_ready", return_value=True)
        )
        self.template = self.root / "template"
        self.template.mkdir()
        store = patch(
            "scripts.stories_sample.PregenerationJobStore",
            return_value=PregenerationJobStore(self.jobs),
        )
        store.start()
        self.addCleanup(store.stop)

    def test_newest_usable_job_keeps_only_balanced_private_inputs(self):
        old = 1_700_000_000
        _write_saved_job(self.jobs, "a" * 24, modified=old, ordinary_count=16)
        current, expected = _write_saved_job(
            self.jobs, "b" * 24, modified=old + 10, ordinary_count=16
        )
        _write_saved_job(
            self.jobs, "c" * 24, modified=old + 20, ordinary_count=16, language="fr"
        )
        journal_source, _ = _write_saved_job(
            self.jobs, "d" * 24, modified=old + 30, ordinary_count=16
        )
        journal_output = journal_source.with_name(
            journal_source.name.replace("generation-input-", "generation-output-")
        )
        database = state_path(journal_output)
        database.with_name(f"{database.name}-journal").write_bytes(b"transaction")
        before = {
            path: sha256_file(path) for path in self.jobs.rglob("*") if path.is_file()
        }

        with patch("scripts.stories_sample.sha256_file", wraps=sha256_file) as digest:
            source, plan = prepare_sample(self.template)
        checked_takes = [
            call.args[0]
            for call in digest.call_args_list
            if call.args[0].suffix == ".wav"
        ]
        self.assertEqual(len(checked_takes), 14)
        source.verify_files()
        items = source.checked_queue().items
        self.assertEqual(len(items), 14)
        self.assertEqual(len({item.line_id for item in items}), 14)
        self.assertTrue(
            all(
                len(item.text) <= 60 and len(item.text.split()) >= 3
                for item in items[:2]
            )
        )
        self.assertNotEqual(items[0].voice_character, items[1].voice_character)
        voices = Counter(item.voice_character for item in items[2:])
        self.assertEqual(set(voices), {"Ada", "Basil"})
        self.assertLessEqual(abs(voices["Ada"] - voices["Basil"]), 2)
        self.assertTrue(any(len(item.text) < 30 for item in items[2:]))
        self.assertTrue(any(len(item.text) > 85 for item in items[2:]))
        expected_rows = {row["queue_id"]: row for row in expected.values()}
        for item in items:
            self.assertEqual(item.document, expected_rows[item.queue_id])
        self.assertEqual(
            source.story_index.read_bytes(),
            (current / source.story_index.name).read_bytes(),
        )
        self.assertEqual(
            source.voice_manifest.read_bytes(),
            (current / source.voice_manifest.name).read_bytes(),
        )
        self.assertEqual(plan.job_id, current.parent.name)
        self.assertEqual(plan.synthesis_model, MODEL_GGUF_Q8_IDENTITY)
        self.assertEqual(plan.synthesis_profile, "stable")
        self.assertEqual(plan.voice_manifest, str(source.voice_manifest))
        registry = CharacterVoiceRegistry.from_file(source.voice_manifest)
        self.assertEqual(
            registry.resolve("Ada").reference_transcript,
            "An existing sample transcript.",
        )
        self.assertEqual(
            {p.name for p in (source.directory / "references").iterdir()},
            {"Ada.wav", "Basil.wav", "Narrator.wav"},
        )
        self.assertFalse(source.output_directory.exists())
        self.assertEqual(source.output_directory.parent, self.template)
        self.assertEqual(_synthesis_cache_directory(source).parent, self.template)
        self.assertEqual(
            {
                path: sha256_file(path)
                for path in self.jobs.rglob("*")
                if path.is_file()
            },
            before,
        )

        second = self.root / "second"
        second.mkdir()
        repeated, _ = prepare_sample(second)
        self.assertEqual(
            [item.document for item in repeated.checked_queue().items],
            [item.document for item in items],
        )

    def test_requires_minimum_benchmark_rows_beyond_warmups(self):
        _write_saved_job(self.jobs, "a" * 24, modified=1_700_000_000, ordinary_count=9)
        with self.assertRaisesRegex(
            StoriesSampleError, "too few eligible English Fish"
        ):
            prepare_sample(self.template)
        self.assertEqual(list(self.template.iterdir()), [])

        _write_saved_job(self.jobs, "b" * 24, modified=1_700_000_010, ordinary_count=10)
        source, _ = prepare_sample(self.template)
        self.assertEqual(source.ready_items, 10)

    @patch("scripts.stories_sample.is_windows_x64", return_value=True)
    def test_windows_uses_saved_gguf_and_skips_newer_mlx(self, _windows):
        _write_saved_job(
            self.jobs,
            "a" * 24,
            modified=1_700_000_010,
            ordinary_count=16,
            model=MODEL_IDENTITY,
        )
        with self.assertRaisesRegex(StoriesSampleError, "Fish GGUF"):
            prepare_sample(self.template)
        current, _ = _write_saved_job(
            self.jobs, "b" * 24, modified=1_700_000_000, ordinary_count=16
        )
        from vntts.speech.backends.fish.model import MODEL_GGUF_IDENTITY

        _write_saved_job(
            self.jobs,
            "c" * 24,
            modified=1_700_000_020,
            ordinary_count=16,
            model=MODEL_GGUF_IDENTITY,
        )
        self.ready.side_effect = lambda model: model == MODEL_GGUF_Q8_IDENTITY
        _, plan = prepare_sample(self.template)
        self.assertEqual(plan.job_id, current.parent.name)
        self.assertEqual(plan.synthesis_model, MODEL_GGUF_Q8_IDENTITY)
