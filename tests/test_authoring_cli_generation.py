import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vntts_artifacts.voice_generation_queue import VoiceGenerationQueue

from tests.bulk_generation_fixtures import SyntheticRenderer, queue_item, write_queue
from tests.symlink_support import symlink_or_skip
from vntts import generation_database
from vntts.authoring import generation_manifest
from vntts.authoring.bulk_generation import FishBatchPrefetch
from vntts.authoring.cli import create_parser
from vntts.authoring.cli_generation import (
    _load_stable_voice_registry,
    _ready_spoken_item,
    _run_bulk_generation,
    run_generation,
)
from vntts.authoring.generation_lease import BulkGenerationError
from vntts.voices import CharacterVoiceRegistry, VoiceManifestError


class AuthoringGenerationCleanupTest(unittest.TestCase):
    def test_saved_authority_is_validated_before_backend_construction(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = root / "queue.jsonl"
            queue.write_text("captured queue")
            output = root / "output"
            output.mkdir()
            arguments = create_parser().parse_args(
                [
                    "generate",
                    "--queue",
                    str(queue),
                    "--output",
                    str(output),
                    "--voice-manifest",
                    "unused-voices.json",
                    "--backend",
                    "pocket-tts",
                ]
            )
            for payload in (b"unregistered recording", b"corrupt SQLite"):
                target = output / (
                    "paid.wav"
                    if payload.startswith(b"unregistered")
                    else "generation-state.sqlite3"
                )
                target.write_bytes(payload)
                factory = Mock()
                with self.assertRaises(BulkGenerationError):
                    run_generation(arguments, backend_factory=factory)
                factory.assert_not_called()
                target.unlink()
            generation_database.write_state(
                output / "generation-state.sqlite3",
                {
                    "schema": "vntts.authoring-generation-state",
                    "schema_version": 1,
                    "queue_sha256": "f" * 64,
                    "items": {},
                },
            )
            factory = Mock()
            with self.assertRaisesRegex(BulkGenerationError, "queue changed"):
                run_generation(arguments, backend_factory=factory)
            factory.assert_not_called()

    def test_generation_cleanup_keeps_primary_failure_and_rejects_failed_release(self):
        arguments = create_parser().parse_args(
            [
                "generate",
                "--queue",
                "unused-queue.jsonl",
                "--output",
                "unused-generated",
                "--voice-manifest",
                "unused-voices.json",
                "--backend",
                "pocket-tts",
            ]
        )
        for primary in (None, ValueError("generation failed"), KeyboardInterrupt()):
            with self.subTest(primary=primary):
                cleanup_error = RuntimeError("shutdown failed")
                backend = SimpleNamespace(
                    generation_profile="stable",
                    model_name="fake",
                    shutdown=Mock(side_effect=cleanup_error),
                )
                expected = primary if primary is not None else cleanup_error
                policy = Mock()
                observer = Mock()
                with (
                    patch(
                        "vntts.authoring.cli_generation.run_bulk_generation",
                        side_effect=primary,
                    ) as generate,
                    self.assertRaises(type(expected)) as raised,
                ):
                    _run_bulk_generation(
                        arguments,
                        Mock(return_value=backend),
                        None,
                        None,
                        Mock(),
                        lambda _path: False,
                        None,
                        {},
                        None,
                        (),
                        {},
                        {},
                        policy,
                        policy,
                        None,
                        progress_observer=observer,
                        snapshot=Mock(),
                        manifest=Mock(),
                        fresh_output=False,
                    )
                self.assertIs(raised.exception, expected)
                backend.shutdown.assert_called_once_with()
                self.assertIs(generate.call_args.kwargs["progress_observer"], observer)


class AuthoringGenerationVoiceInputTest(unittest.TestCase):
    def test_queue_replacement_cannot_publish_an_attempt_or_start_a_retry(self):
        for phase in ("startup", "render", "failure"):
            with self.subTest(phase=phase), TemporaryDirectory() as directory:
                root = Path(directory)
                queue = write_queue(
                    root / "queue.jsonl", [queue_item("one", character="Narrator")]
                )
                other = write_queue(
                    root / "other.jsonl", [queue_item("two", character="Narrator")]
                )
                manifest = root / "voices.json"
                (root / "reference.wav").write_bytes(b"voice")
                manifest.write_text(
                    json.dumps(
                        {
                            "version": 2,
                            "voices": [
                                {
                                    "character": "Narrator",
                                    "speaker": "narrator",
                                    "references": ["reference.wav"],
                                }
                            ],
                        }
                    )
                )
                output = root / "output"
                args = create_parser().parse_args(
                    [
                        "generate",
                        "--backend",
                        "moss-tts",
                        "--queue",
                        str(queue),
                        "--voice-manifest",
                        str(manifest),
                        "--output",
                        str(output),
                    ]
                )

                def render(_request):
                    other.replace(queue)
                    if phase == "failure":
                        raise RuntimeError("interrupted render")

                renderer = SyntheticRenderer(
                    inspect_state=render, diagnostics_backend="moss-tts"
                )
                renderer.name = "moss-tts"

                def start(*_args, **_kwargs):
                    if phase == "startup":
                        other.replace(queue)
                    return renderer

                with self.assertRaisesRegex(BulkGenerationError, "queue changed"):
                    run_generation(args, backend_factory=start)
                state = generation_database.state_path(output)
                if phase == "startup":
                    self.assertFalse(state.exists())
                    self.assertFalse(renderer.requests)
                else:
                    self.assertEqual(len(renderer.requests), 1)
                    self.assertEqual(generation_database.read_state(state)["items"], {})
                self.assertEqual(list(output.rglob("*.wav")), [])

    def test_new_fish_job_starts_parakeet_before_worker_and_skips_finished_resume(self):
        for names in (("one",), ("one", "two")):
            with self.subTest(names=names):
                self._check_fish_startup(names)

    def _check_fish_startup(self, names):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "reference.wav").write_bytes(b"voice")
            manifest = root / "voices.json"
            voice = {
                "character": "Narrator",
                "speaker": "narrator",
                "references": ["reference.wav"],
            }
            manifest.write_text(json.dumps({"version": 2, "voices": [voice]}))
            items = [queue_item(name, character="Narrator") for name in names]
            queue = write_queue(root / "queue.jsonl", items)
            args = create_parser().parse_args(
                [
                    "generate",
                    "--backend",
                    "fish-s2-pro",
                    "--queue",
                    str(queue),
                    "--voice-manifest",
                    str(manifest),
                    "--output",
                    str(root / "output"),
                    *(
                        arg
                        for item in items
                        for arg in ("--queue-id", item["queue_id"])
                    ),
                    "--approve-validated-audio",
                ]
            )
            events = []

            def create(*args, **kwargs):
                events.append("fish")
                renderer = SyntheticRenderer(diagnostics_backend="fish-s2-pro")
                renderer.name = "fish-s2-pro"
                renderer.render_batch = lambda requests: [
                    renderer.render(request).collect() for request in requests
                ]
                return renderer

            check = Mock(side_effect=[item["text"] for item in items])
            with patch.object(
                VoiceGenerationQueue,
                "from_bytes",
                wraps=VoiceGenerationQueue.from_bytes,
            ) as parse:
                for _ in range(2):
                    parse.reset_mock()
                    run_generation(
                        args,
                        backend_factory=create,
                        batch_render=True,
                        transcribe_fish_batch=check,
                        fish_prefetch=FishBatchPrefetch(
                            prepare_transcription=lambda: events.append("parakeet")
                        ),
                    )
                    parse.assert_called_once()
            self.assertEqual(events, ["parakeet", "fish", "fish"])
            self.assertEqual(check.call_count, len(items))

    def test_backend_startup_cannot_change_the_manifest_or_redirect_fallback(self):
        for change in ("manifest", "reference", "link", "link-without-fallback"):
            with self.subTest(change=change), TemporaryDirectory() as directory:
                root = Path(directory)
                queue = write_queue(
                    root / "queue.jsonl", [queue_item(character="Missing")]
                )
                reference = root / "narrator.wav"
                reference.write_bytes(b"voice")
                manifest = root / "voices.json"
                manifest.write_text(
                    json.dumps(
                        {
                            "voices": [
                                {
                                    "character": "Narrator",
                                    "speaker": "initial",
                                    "references": [reference.name],
                                }
                            ]
                        }
                    )
                )
                args = create_parser().parse_args(
                    [
                        "generate",
                        "--backend",
                        "moss-tts",
                        "--queue",
                        str(queue),
                        "--output",
                        str(root / "output"),
                        "--voice-manifest",
                        str(manifest),
                        *(
                            ["--narrator-fallback-all"]
                            if change != "link-without-fallback"
                            else []
                        ),
                    ]
                )
                renderer = SyntheticRenderer(diagnostics_backend="moss-tts")
                renderer.name = "moss-tts"

                def start(*_args, **_kwargs):
                    if change == "manifest":
                        manifest.write_text(
                            manifest.read_text().replace("initial", "changed")
                        )
                    elif change == "reference":
                        reference.write_bytes(b"other")
                    else:
                        other = reference.rename(root / "other.wav")
                        symlink_or_skip(reference, other)
                    return renderer

                with self.assertRaisesRegex(
                    BulkGenerationError,
                    "symlinks" if change.startswith("link") else "changed before",
                ):
                    run_generation(args, backend_factory=start)
                self.assertFalse(renderer.requests)
                self.assertFalse(generation_database.state_path(args.output).exists())

    def test_generation_skips_missing_wavs_without_replacing_a_pocket_preset(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "voices.json"
            manifest.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {"character": "Ada", "speaker": "alba"},
                            {
                                "character": "Unavailable",
                                "speaker": "unavailable",
                                "references": ["missing.wav"],
                            },
                            {"character": "Narrator", "speaker": "marius"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            queue = write_queue(
                root / "queue.jsonl",
                [
                    queue_item("preset", character="Ada"),
                    queue_item("missing", character="Unavailable"),
                    queue_item("fallback", character="Unknown"),
                ],
            )
            arguments = create_parser().parse_args(
                [
                    "generate",
                    "--queue",
                    str(queue),
                    "--output",
                    str(root / "output"),
                    "--voice-manifest",
                    str(manifest),
                    "--backend",
                    "pocket-tts",
                    "--narrator-fallback-all",
                    "--retries",
                    "0",
                    "--character",
                    "Ada",
                    "--character",
                    "Unknown",
                ]
            )
            renderer = SyntheticRenderer(diagnostics_backend="pocket-tts")
            renderer.name = "pocket-tts"
            factory = Mock(return_value=renderer)
            with patch.object(
                generation_manifest,
                "decode_json",
                wraps=generation_manifest.decode_json,
            ) as parse:
                run_generation(arguments, backend_factory=factory)
                parse.assert_called_once()
            self.assertEqual(factory.call_args.kwargs["narrator_reference"], "marius")
            self.assertEqual(
                [request.voice for request in renderer.requests], ["Ada", "Narrator"]
            )

            # A previously missing WAV must not become usable midway through a run.
            arguments.characters = None
            arguments.output = root / "second-output"
            renderer = SyntheticRenderer(diagnostics_backend="pocket-tts")
            renderer.name = "pocket-tts"

            def restore_reference(*_args, **_kwargs):
                (root / "missing.wav").write_bytes(b"restored during startup")
                return renderer

            run_generation(arguments, backend_factory=restore_reference)
            self.assertEqual(
                [request.voice for request in renderer.requests], ["Ada", "Narrator"]
            )

    def test_captured_manifest_uses_original_root_and_retains_metadata(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                path = root / "manifest.json"
                document = {
                    "voices": [
                        {
                            "character": "Voice",
                            "speaker": "original",
                            "aliases": ["Alias"],
                            "reference": "references/source.wav",
                            "vntts.source_character": " Display identity ",
                            "vntts.reference_transcript": " Exact original line. ",
                        }
                    ]
                }
                if not legacy:
                    document["version"] = 2
                payload = json.dumps(document).encode()
                path.write_bytes(payload)
                expected = CharacterVoiceRegistry.from_file(path)

                decode = generation_manifest.decode_json

                def load_captured(snapshot):
                    path.write_text("{}", encoding="utf-8")
                    return decode(snapshot)

                with patch.object(
                    generation_manifest, "decode_json", side_effect=load_captured
                ):
                    registry, captured = _load_stable_voice_registry(path)
                self.assertEqual(registry.unique_voices(), expected.unique_voices())
                self.assertEqual(captured.sha256, hashlib.sha256(payload).hexdigest())
                self.assertEqual(captured.document, document)
                self.assertEqual(captured.entries[0].character, "Voice")
                voice = registry.resolve("Alias")
                self.assertEqual(voice.reference_root, root)
                self.assertEqual(voice.source_character, "Display identity")
                self.assertEqual(voice.reference_transcript, "Exact original line.")

    def test_captured_manifest_rejects_symlinked_references(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            outside = root / "outside.wav"
            outside.write_bytes(b"reference")
            manifest_root = root / "manifest"
            manifest_root.mkdir()
            path = manifest_root / "manifest.json"
            path.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Voice",
                                "speaker": "original",
                                "reference": "linked.wav",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            symlink_or_skip(manifest_root / "linked.wav", outside)
            with self.assertRaisesRegex(VoiceManifestError, "symlink"):
                _load_stable_voice_registry(path)

    def test_readiness_preserves_spoken_and_projected_selection(self):
        for speakable, queue_id, narrator, expected in (
            (True, "spoken", "narrator.wav", True),
            (False, "projected", "narrator.wav", True),
            (False, "other", "narrator.wav", False),
            (False, "projected", None, False),
        ):
            with self.subTest(
                speakable=speakable, queue_id=queue_id, narrator=narrator
            ):
                item = SimpleNamespace(
                    document={"text": "Hello", "speakable": speakable},
                    queue_id=queue_id,
                    speaker="Narrator",
                    voice_character=None,
                )
                self.assertEqual(
                    _ready_spoken_item(
                        item,
                        backend="pocket-tts",
                        model_name=None,
                        registry=CharacterVoiceRegistry(),
                        narrator_reference=narrator,
                        projection_ids=("projected",),
                        synthesis_overrides={},
                        queue_overrides={},
                    ),
                    expected,
                )
