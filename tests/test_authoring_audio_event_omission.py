import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from vntts_artifacts.generated_audio import (
    GeneratedAudioIndex,
    write_generated_audio_manifest,
)
from vntts_artifacts.voice_generation_queue import VoiceGenerationQueue

import vntts.authoring.audio_event_omission as successor_module
from tests.audio.output_fixtures import FakeAudioOutput
from tests.authoring_fixtures import create_test_workspace
from tests.generation_state_fixtures import replace_generation_state
from tests.symlink_support import symlink_or_skip
from vntts import generation_database
from vntts.audio.playback import PlaybackStatus, PreparedPlayback, outcome_for_prepared
from vntts.authoring.audio_event_omission import (
    create_audio_event_omission_workspace,
    validate_audio_event_omission_workspace,
)
from vntts.authoring.authority import canonical_document_sha256
from vntts.authoring.bulk_generation import (
    BulkGenerationError,
    load_generation_state,
)
from vntts.authoring.game_pack import (
    _decision_records,
    _review_counts,
)
from vntts.authoring.generation_manifest import approved_manifest_entries
from vntts.authoring.workbench import AuthoringWorkbenchError, inspect_workspace
from vntts.controller import AppController
from vntts.document_identity import sha256_file
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routes import AudioEventOmissionRoute
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.tracking import SpeechChunk
from vntts.settings import AppSettings
from vntts.speech.contracts import SpeechBackendCapabilities


class AudioEventOmissionTests(unittest.TestCase):
    def _base(self, root, text="*whimper*"):
        _fixture, _imported, created = create_test_workspace(root, text=text)
        base = created.directory
        queue = VoiceGenerationQueue.load(base / "queue.jsonl")
        queue_id = queue.items[0].queue_id
        state_path = base / "generated-audio/generation-state.sqlite3"
        state = generation_database.read_state(state_path)
        state["active"] = None
        state["items"].pop(queue_id)
        replace_generation_state(state_path, state)
        approved_manifest_entries(state, base / "generated-audio")
        return base, queue.items[0]

    def _rebind_batch(self, directory, workspace, queue_id):
        batch = workspace["audio_event_omission"]
        batch["batch_id"] = canonical_document_sha256(
            {key: value for key, value in batch.items() if key != "batch_id"}
        )
        path = directory / "generated-audio/generation-state.sqlite3"
        state = generation_database.read_state(path)
        result = state["items"][queue_id]
        authority = result["audio_event_omission"]["authority"]
        for field in (
            "batch_id",
            "base_workspace_id",
            "base_workspace_sha256",
            "base_state_sha256",
            "queue_sha256",
        ):
            authority[field] = batch[field]
        replace_generation_state(path, state)

    def test_batch_versions_and_invalid_json_values_raise_workbench_errors(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, item = self._base(root / "source")
            created = create_audio_event_omission_workspace(
                base, [item.queue_id], root / "successors"
            )
            original = (created.directory / "workspace.json").read_text()
            for version in (True, 1.0):
                with self.subTest(version=version):
                    workspace = json.loads(original)
                    workspace["audio_event_omission"]["schema_version"] = version
                    self._rebind_batch(created.directory, workspace, item.queue_id)
                    with self.assertRaisesRegex(AuthoringWorkbenchError, "malformed"):
                        validate_audio_event_omission_workspace(
                            created.directory, workspace
                        )
            for value in (float("nan"), object()):
                with self.subTest(value=type(value).__name__):
                    workspace = json.loads(original)
                    workspace["audio_event_omission"]["items"] = value
                    with self.assertRaisesRegex(AuthoringWorkbenchError, "malformed"):
                        validate_audio_event_omission_workspace(
                            created.directory, workspace
                        )

    def test_bound_base_files_are_rechecked_after_state_validation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, item = self._base(root / "source")
            created = create_audio_event_omission_workspace(
                base, [item.queue_id], root / "successors"
            )
            workspace = json.loads((created.directory / "workspace.json").read_text())
            original = successor_module.load_stable_workspace_generation_state
            for field in ("base_workspace_path", "base_state_path"):
                target = created.directory / workspace["audio_event_omission"][field]
                payload = target.read_bytes()
                for removed in (False, True):
                    with self.subTest(field=field, removed=removed):

                        def load_then_mutate(*args, **kwargs):
                            value = original(*args, **kwargs)
                            if removed:
                                target.unlink()
                            else:
                                target.write_bytes(payload + b" ")
                            return value

                        try:
                            with patch.object(
                                successor_module,
                                "load_stable_workspace_generation_state",
                                load_then_mutate,
                            ):
                                with self.assertRaisesRegex(
                                    AuthoringWorkbenchError, "changed"
                                ):
                                    validate_audio_event_omission_workspace(
                                        created.directory, workspace
                                    )
                        finally:
                            target.write_bytes(payload)

    def test_base_authority_identity_and_symlinks_are_not_accepted(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, item = self._base(root / "source")
            created = create_audio_event_omission_workspace(
                base, [item.queue_id], root / "successors"
            )
            original = (created.directory / "workspace.json").read_text()
            with self.subTest(field="base_workspace_id"):
                workspace = json.loads(original)
                workspace["audio_event_omission"]["base_workspace_id"] = (
                    "wrong-workspace"
                )
                self._rebind_batch(created.directory, workspace, item.queue_id)
                with self.assertRaisesRegex(AuthoringWorkbenchError, "base.*authority"):
                    validate_audio_event_omission_workspace(
                        created.directory, workspace
                    )
            for field, value in (
                ("queue_sha256", "0" * 64),
                ("active", {"unexpected": True}),
            ):
                with self.subTest(field=field):
                    workspace = json.loads(original)
                    batch = workspace["audio_event_omission"]
                    target = created.directory / batch["base_state_path"]
                    payload = target.read_bytes()
                    document = generation_database.read_snapshot(payload)
                    document[field] = value
                    replace_generation_state(target, document)
                    batch["base_state_sha256"] = sha256_file(target)
                    self._rebind_batch(created.directory, workspace, item.queue_id)
                    try:
                        with self.assertRaisesRegex(
                            AuthoringWorkbenchError, "base.*authority"
                        ):
                            validate_audio_event_omission_workspace(
                                created.directory, workspace
                            )
                    finally:
                        target.write_bytes(payload)
            workspace = json.loads(original)
            self._rebind_batch(created.directory, workspace, item.queue_id)
            target = (
                created.directory
                / workspace["audio_event_omission"]["base_workspace_path"]
            )
            alias = target.with_name("alias.json")
            alias.write_bytes(target.read_bytes())
            target.unlink()
            symlink_or_skip(target, alias)
            with self.assertRaisesRegex(AuthoringWorkbenchError, "unsafe|symlink"):
                validate_audio_event_omission_workspace(created.directory, workspace)

    def test_exact_pure_event_omission_is_terminal_idempotent_and_runtime_safe(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, queue_item = self._base(root / "source")
            base_state = (
                base / "generated-audio/generation-state.sqlite3"
            ).read_bytes()

            first = create_audio_event_omission_workspace(
                base, (queue_item.queue_id,), root / "workspaces"
            )
            second = create_audio_event_omission_workspace(
                base, (queue_item.queue_id,), root / "workspaces"
            )
            state_path = first.directory / "generated-audio/generation-state.sqlite3"
            state = load_generation_state(state_path, first.directory / "queue.jsonl")
            summary = inspect_workspace(first.directory)
            queue = VoiceGenerationQueue.load(first.directory / "queue.jsonl")
            omission_records = _decision_records(
                state,
                queue,
                "audio_event_omission",
                "Audio-event omission",
            )
            runtime_manifest = root / "generated-audio.json"
            write_generated_audio_manifest(
                runtime_manifest,
                {
                    "vntts.authoring.audio_event_omission": {
                        "schema_version": 1,
                        "mode": "explicit",
                        "entries": omission_records,
                    }
                },
                [],
            )
            generated = GeneratedAudioIndex.load(runtime_manifest)
            library = GeneratedAudioLibrary(generated)
            live = Mock()
            live.name = "live-test"
            live.capabilities = SpeechBackendCapabilities(True, False, True)
            live.prepare_playback.return_value = PreparedPlayback(
                "live-audio", None, None, "fresh-generation", "live:live-test"
            )
            live.play_prepared.side_effect = lambda prepared, **_kwargs: (
                outcome_for_prepared(prepared, PlaybackStatus.COMPLETED, 0.0)
            )
            live.stop.return_value = False
            resolver = DialogueMatcher(
                [
                    ChapterDialogue(
                        queue_item.line_id,
                        "1",
                        1,
                        queue_item.speaker,
                        queue_item.text,
                        queue_item.text_sha256,
                    )
                ]
            )
            backend = GeneratedAudioFallbackBackend(
                live,
                library,
                resolver,
                audio_output=FakeAudioOutput(),
            )
            backend.voice_override = Mock(return_value=True)
            route = backend.prepare_route(queue_item.speaker, queue_item.text)
            outcome = backend.play_route(route)
            controller = AppController(AppSettings())
            controller.speech_backend = backend
            controller.dialogue_matcher = resolver
            controller.live_reader = Mock()
            controller.live_reader.playback.wait_until_playable.return_value = True
            chunk = SpeechChunk(
                1, queue_item.speaker, queue_item.text, line_id=queue_item.line_id
            )
            selected = controller.audio_routing.prepare_chunk(chunk)
            played = controller.dialogue_playback.play(chunk, selected)
            base_state_after = (
                base / "generated-audio/generation-state.sqlite3"
            ).read_bytes()

        self.assertTrue(first.created)
        self.assertFalse(second.created)
        self.assertEqual(first.directory, second.directory)
        self.assertEqual(summary.omitted, 1)
        self.assertEqual(state["items"][queue_item.queue_id]["status"], "omitted")
        self.assertEqual(_review_counts(state)["omitted_count"], 1)
        self.assertEqual(
            len(generated.metadata["vntts.authoring.audio_event_omission"]["entries"]),
            1,
        )
        self.assertIsInstance(route, AudioEventOmissionRoute)
        self.assertTrue(outcome.successful)
        self.assertIsInstance(selected, AudioEventOmissionRoute)
        self.assertTrue(played)
        controller.live_reader.speech.seal.assert_called_once_with(1)
        self.assertEqual(outcome.audio_source, "audio-event-omission")
        live.prepare_playback.assert_not_called()
        self.assertEqual(base_state_after, base_state)

    def test_rejects_mixed_event_and_detects_state_tampering(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            mixed, mixed_item = self._base(root / "mixed", "No! *gasp*")
            with self.assertRaisesRegex(AuthoringWorkbenchError, "pure event"):
                create_audio_event_omission_workspace(
                    mixed, (mixed_item.queue_id,), root / "workspaces"
                )

            base, queue_item = self._base(root / "pure")
            result = create_audio_event_omission_workspace(
                base, (queue_item.queue_id,), root / "workspaces"
            )
            state_path = result.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["items"][queue_item.queue_id]["audio_event_omission"][
                "plan_sha256"
            ] = "0" * 64
            replace_generation_state(state_path, state)
            with self.assertRaises(BulkGenerationError):
                load_generation_state(state_path, result.directory / "queue.jsonl")


if __name__ == "__main__":
    unittest.main()
