import hashlib
import json
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import numpy as np
from vntts_artifacts.audio import write_pcm16_wav

from tests.bulk_generation_fixtures import (
    SyntheticRenderer,
    audio_samples,
    queue_item,
    write_queue,
)
from vntts.anecdote_speech import (
    ANECDOTE_LINE_PREFIX,
    ANECDOTE_SPEECH_FIELD,
    ANECDOTE_SPEECH_VERSION,
)
from vntts.audio.events import FISH_AUDIO_EVENTS_TRANSFORM
from vntts.authoring.bulk_generation import (
    audio_event_spoken_projection,
    fish_generation_text,
    load_generation_state,
    run_bulk_generation,
)
from vntts.authoring.generation_manifest import approved_manifest_entries
from vntts.chapter_voice_preload import ChapterVoicePreloader
from vntts.current_voice import CurrentVoiceSnapshot
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.reading.content.recordings import PreparedAudioSource
from vntts.reading.content.snapshot import PreparedAudioSnapshot
from vntts.reading.dialogue import ChapterDialogue
from vntts.settings import AppSettings
from vntts.speech.synthesis import SynthesisCompletion
from vntts.voice_library import VoiceLibrary


def anecdote_item(text='"Good morning!" She waves. "Are you ready?"'):
    item = queue_item(text=text)
    line_id = ANECDOTE_LINE_PREFIX + "123"
    return {
        **item,
        "line_id": line_id,
        "queue_id": f"{line_id}:{item['text_sha256'][:16]}",
        "voice_character": "Story Hero",
        ANECDOTE_SPEECH_FIELD: ANECDOTE_SPEECH_VERSION,
    }


def run_generation(queue, output, renderer, **options):
    return run_bulk_generation(
        queue,
        output,
        renderer,
        provider=renderer.name,
        model=renderer.model_name,
        **options,
    )


class KeyedRenderer(SyntheticRenderer):
    name = "moss-tts"

    def synthesis_key(self, request):
        return hashlib.sha256(
            f"{request.voice}:{request.seed}:{request.text}".encode()
        ).hexdigest()

    def render(self, request):
        self.pcm = audio_samples() * (0.5 if request.voice == "Narrator" else 1.0)
        return super().render(request)


class FishRenderer(SyntheticRenderer):
    name = "fish-s2-pro"

    def __init__(self):
        super().__init__()
        self.batches = []

    def render_batch(self, requests):
        self.batches.append(tuple(request.text for request in requests))
        return [self.render(request).collect() for request in requests]


class AnecdoteGenerationTest(unittest.TestCase):
    def test_publishes_one_canonical_wav_with_both_voices_even_after_scalar_cache_hit(
        self,
    ):
        item = anecdote_item()
        scalar = queue_item(character="Story Hero", text=item["text"])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            renderer = KeyedRenderer()
            cache = root / "audio-store"
            narrator = root / "narrator.wav"
            write_pcm16_wav(narrator, audio_samples(), 16_000)
            hero = root / "hero.wav"
            write_pcm16_wav(hero, audio_samples() * 0.5, 16_000)
            manifest = root / "voice-manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Narrator",
                                "speaker": "Narrator Reference",
                                "references": [narrator.name],
                            },
                            {
                                "character": "Story Hero",
                                "speaker": "Hero Reference",
                                "references": [hero.name],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            # The scalar row has the same text and effective character as the
            # mixed row. Its shared WAV must never satisfy the composition.
            run_generation(
                write_queue(root / "old.jsonl", [scalar]),
                root / "old",
                renderer,
                audio_store_directory=cache,
                synthesis_cache_policy="use",
            )
            renderer.requests.clear()
            queue = write_queue(root / "queue.jsonl", [queue_item(), item])
            result = run_generation(
                queue,
                root / "output",
                renderer,
                audio_store_directory=cache,
                synthesis_cache_policy="use",
                narrator_character="Narrator",
                control_files={
                    "voice_manifest": manifest,
                    "narrator_selection:Narrator": narrator,
                    "voice_reference:Story Hero": hero,
                },
                approve_validated_audio=True,
            )
            state = load_generation_state(result.state, queue)
            entries = approved_manifest_entries(state, result.state.parent)
            entry = next(row for row in entries if row["line_id"] == item["line_id"])
            self.assertEqual(entry["text_sha256"], item["text_sha256"])
            composition = entry[ANECDOTE_SPEECH_FIELD]
            self.assertEqual(composition["schema_version"], ANECDOTE_SPEECH_VERSION)
            self.assertEqual(
                composition["narrator"]["audio_sha256"], entry["audio_sha256"]
            )
            self.assertEqual(composition["narrator"]["speaker"], "Narrator Reference")
            self.assertEqual(
                composition["narrator"]["reference_sha256s"],
                [
                    hashlib.sha256(narrator.read_bytes()).hexdigest(),
                ],
            )
            voices = VoiceLibrary(root / "library")
            for role, path in (("Hero", hero), ("Narrator", narrator)):
                reference = voices.discover(role, path)
                voices.select(role, route="voice", source_sha256s=(reference.sha256,))
            line = ChapterDialogue(
                item["line_id"],
                "chapter",
                1,
                item["speaker"],
                item["text"],
                item["text_sha256"],
            )
            source = PreparedAudioSource(
                "reverse1999",
                "a" * 64,
                root / "story-index.jsonl",
                ChapterVoicePreloader((line,)),
                GeneratedAudioLibrary(result.state),
            )
            library = PreparedAudioSnapshot((source,)).library_for(
                CurrentVoiceSnapshot.capture(voices, AppSettings())
            )
            prepared = library.find(item["line_id"], item["text_sha256"])
            self.assertIsNotNone(prepared)
            with wave.open(str(result.state.parent / entry["audio"])) as wav:
                samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
            first, aside, last = np.split(samples, 3)
            self.assertEqual(first.size, audio_samples().size)
            np.testing.assert_array_equal(first, last)
            np.testing.assert_allclose(aside, first / 2, atol=1)
        self.assertEqual(
            [(request.voice, request.text) for request in renderer.requests],
            [
                ("Hero", "Exact text for one."),
                ("Story Hero", "Good morning!"),
                ("Narrator", "She waves."),
                ("Story Hero", "Are you ready?"),
            ],
        )

    def test_retries_line_as_a_unit_after_a_limited_aside(self):
        item = anecdote_item()
        renderer = SyntheticRenderer(
            [SynthesisCompletion.COMPLETE, SynthesisCompletion.LIMITED]
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(root / "queue.jsonl", [item])
            result = run_generation(queue, root / "output", renderer, retries=1)
            row = load_generation_state(result.state, queue)["items"][item["queue_id"]]
            self.assertEqual(row["attempts"], 2)
            self.assertEqual(row["status"], "generated")
            self.assertEqual(len(tuple(result.state.parent.rglob("*.wav"))), 1)
        self.assertEqual(
            [(request.voice, request.seed) for request in renderer.requests],
            [
                ("Story Hero", 0),
                ("Narrator", 0),
                ("Story Hero", 1),
                ("Narrator", 1),
                ("Story Hero", 1),
            ],
        )

    def test_cancel_between_parts_keeps_the_line_unpublished(self):
        item = anecdote_item()
        cancel = Event()
        renderer = SyntheticRenderer(inspect_state=lambda request: cancel.set())
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(root / "queue.jsonl", [item])
            result = run_generation(
                queue, root / "output", renderer, cancellation=cancel
            )
            row = load_generation_state(result.state, queue)["items"][item["queue_id"]]
            self.assertTrue(result.cancelled)
            self.assertEqual(row["failure"]["kind"], "cancelled")
            self.assertEqual(row["attempts"], 0)
            self.assertFalse(any(result.state.parent.rglob("*.wav")))
        self.assertEqual(
            [request.voice for request in renderer.requests], ["Story Hero"]
        )

    def test_spoken_projection_removes_cues_inside_their_voice_part(self):
        item = anecdote_item('"Good morning!" *Sigh* She waves. "Are you ready?"')
        renderer = SyntheticRenderer()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(root / "queue.jsonl", [item])
            result = run_generation(
                queue,
                root / "output",
                renderer,
                include_queue_ids=[item["queue_id"]],
                audio_event_spoken_projection_queue_ids=[item["queue_id"]],
                text_transform=audio_event_spoken_projection,
                text_transform_id="audio-event-spoken-projection-v1",
            )
            self.assertEqual(result.generated, 1)
            load_generation_state(result.state, queue)
        self.assertEqual(
            [(request.voice, request.text) for request in renderer.requests],
            [
                ("Story Hero", "Good morning!"),
                ("Narrator", "She waves."),
                ("Story Hero", "Are you ready?"),
            ],
        )

    def test_fish_batches_only_scalar_rows(self):
        item = anecdote_item()
        renderer = FishRenderer()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(
                root / "queue.jsonl", [queue_item(), item, queue_item("two")]
            )
            result = run_generation(
                queue,
                root / "output",
                renderer,
                batch_render=True,
                text_transform=fish_generation_text,
                text_transform_id=FISH_AUDIO_EVENTS_TRANSFORM,
            )
        self.assertEqual(result.generated, 3)
        self.assertEqual(
            renderer.batches, [("Exact text for one.", "Exact text for two.")]
        )
        self.assertEqual(
            [request.voice for request in renderer.requests],
            [
                "Hero",
                "Hero",
                "Story Hero",
                "Narrator",
                "Story Hero",
            ],
        )
