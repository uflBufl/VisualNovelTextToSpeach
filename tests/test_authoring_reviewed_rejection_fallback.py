import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.generated_audio import (
    GeneratedAudioIndex,
    write_generated_audio_manifest,
)
from vntts_artifacts.voice_generation_queue import VoiceGenerationQueue

import vntts.authoring.reviewed_rejection_fallback as rejection
from tests.audio.output_fixtures import FakeAudioOutput
from tests.authoring_fixtures import (
    create_audio_event_projection_fixture,
    create_carry_source_workspace,
    create_test_workspace,
)
from tests.generation_state_fixtures import replace_generation_state
from vntts import generation_database, path_safety
from vntts.audio.playback import PlaybackStatus, PreparedPlayback, outcome_for_prepared
from vntts.authoring.authority import canonical_document_sha256
from vntts.authoring.bulk_generation import BulkGenerationError, load_generation_state
from vntts.authoring.game_pack import _decision_records
from vntts.authoring.generation_manifest import approved_manifest_entries
from vntts.authoring.reviewed_rejection_fallback import (
    _downstream_overlay_queue_ids,
    _validated_rejection_batch,
    create_reviewed_rejection_fallback_workspace,
)
from vntts.authoring.workbench import (
    AuthoringWorkbenchError,
    load_workbench_projection_data,
    review_workspace_item,
)
from vntts.authoring.workspace_authority import load_workspace_voice_catalog
from vntts.authoring.workspace_state import (
    load_stable_workspace_generation_state,
    shared_workspace_state_reads,
)
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routes import LiveFallbackRoute
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.speech.contracts import SpeechBackendCapabilities


class ReviewedRejectionFallbackTests(unittest.TestCase):
    def _base(self, root):
        base, queue_item = create_audio_event_projection_fixture(
            root, text="A rejected line."
        )
        workspace = json.loads((base / "workspace.json").read_text(encoding="utf-8"))
        voice_manifest = base / workspace["voice_manifest"]["path"]
        reference = voice_manifest.parent / "rhiannon.wav"
        state_path = base / "generated-audio/generation-state.sqlite3"
        state = generation_database.read_state(state_path)
        item = state["items"][queue_item.queue_id]
        item["config_rebase"] = {
            "status": "generated",
            "review_status": "rejected",
            "audio_sha256": item["file_sha256"],
            "source_item_sha256": "1" * 64,
            "projected_item_sha256": "2" * 64,
            "source_effective_character": "Narrator",
            "target_effective_character": "Rhiannon",
            "source_reference_sha256s": [sha256_file(reference)],
            "target_reference_sha256s": [sha256_file(reference)],
            "target_route_status": "active",
            "successor_state": "carried_terminal",
        }
        replace_generation_state(state_path, state)
        approved_manifest_entries(state, state_path.parent)
        return base, queue_item

    def test_exact_rejection_is_idempotent_and_routes_current_character(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, queue_item = self._base(root / "source")
            base_state = (
                base / "generated-audio/generation-state.sqlite3"
            ).read_bytes()
            first = create_reviewed_rejection_fallback_workspace(
                base, root / "workspaces"
            )
            second = create_reviewed_rejection_fallback_workspace(
                base, root / "workspaces"
            )
            state_path = first.directory / "generated-audio/generation-state.sqlite3"
            state = load_generation_state(state_path, first.directory / "queue.jsonl")
            queue = VoiceGenerationQueue.load(first.directory / "queue.jsonl")
            records = _decision_records(
                state,
                queue,
                "live_fallback",
                "Live fallback item",
            )
            manifest = root / "generated-audio.json"
            write_generated_audio_manifest(
                manifest,
                {
                    "vntts.authoring.live_fallback": {
                        "schema_version": 1,
                        "mode": "explicit",
                        "entries": records,
                    }
                },
                [],
            )
            library = GeneratedAudioLibrary(GeneratedAudioIndex.load(manifest))
            live = Mock()
            live.name = "pocket-tts"
            live.model_name = "pocket-tts"
            live.model_identity = None
            live.generation_profile = "default"
            live.capabilities = SpeechBackendCapabilities(True, False, True)
            live.prepare_playback.return_value = PreparedPlayback(
                "live-audio", None, None, "fresh-generation", "live:pocket-tts"
            )
            live.play_prepared.side_effect = lambda prepared, **_kwargs: (
                outcome_for_prepared(prepared, PlaybackStatus.COMPLETED, 0.0)
            )
            live.stop.return_value = False
            resolver = DialogueMatcher(
                [
                    ChapterDialogue(
                        queue_item.line_id,
                        "315401",
                        7,
                        queue_item.speaker,
                        queue_item.text,
                        queue_item.text_sha256,
                    )
                ]
            )
            backend = GeneratedAudioFallbackBackend(
                live, library, resolver, audio_output=FakeAudioOutput()
            )
            route = backend.prepare_route(queue_item.speaker, queue_item.text)
            base_state_after = (
                base / "generated-audio/generation-state.sqlite3"
            ).read_bytes()

        self.assertTrue(first.created)
        self.assertFalse(second.created)
        self.assertEqual(first.directory, second.directory)
        self.assertEqual(base_state, base_state_after)
        self.assertIsInstance(route, LiveFallbackRoute)
        self.assertEqual(route.decision.schema_version, 7)
        live.prepare_playback.assert_called_once_with("Rhiannon", queue_item.text)

    def test_projection_reads_catalog_once_then_verifies_before_display(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        fixture, _, source = create_carry_source_workspace(
            root, queue_voice_override="Alternate"
        )
        review_workspace_item(source.directory, fixture["queue_id"], "rejected")
        target = create_reviewed_rejection_fallback_workspace(
            source.directory, root / "published"
        ).directory
        acquire = path_safety.open_regular_candidate
        for directory in (source.directory, target):
            folder = directory / "inputs/voice"
            files = list(folder.iterdir())
            opened = []

            def track(path, flags):
                if Path(path).is_relative_to(folder):
                    opened.append(Path(path))
                return acquire(path, flags)

            with (
                self.subTest(directory=directory.name),
                patch.object(path_safety, "open_regular_candidate", track),
                patch(
                    "vntts.authoring.workspace_authority.reusable_file_signature",
                    return_value=(1,) * 6,
                ),
                patch(
                    "vntts.authoring.workbench_contracts.reusable_file_signature",
                    return_value=(1,) * 6,
                ),
            ):
                projection = load_workbench_projection_data(directory)
                self.assertCountEqual(opened, files)
                opened.clear()
                projection.verify_voice_controls()
                self.assertCountEqual(opened, files)
        batch = projection.workspace["reviewed_rejection_live_fallback"]
        row = batch["items"][0]
        self.assertEqual(row["synthesis_character"], "Alternate")
        reference = target / "inputs/voice/rhiannon-2.wav"
        self.assertEqual(row["route_reference_sha256s"], [sha256_file(reference)])
        reference.write_bytes(b"edited")
        with self.assertRaisesRegex(AuthoringWorkbenchError, "reference"):
            projection.verify_voice_controls()

    def test_rejection_routes_require_version_and_exact_queue_membership(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        _, _, source = create_carry_source_workspace(root, queue_voice_override="Alt")
        base = source.directory
        workspace = json.loads((base / "workspace.json").read_text())
        voices = load_workspace_voice_catalog(base, workspace)
        with self.assertRaisesRegex(AuthoringWorkbenchError, "absent from the queue"):
            rejection._rejection_routes(voices, {})
        path = voices.manifest.path
        document = json.loads(path.read_text())
        document.pop("version")
        path.write_text(json.dumps(document))
        workspace["voice_manifest"]["sha256"] = sha256_file(path)
        legacy = load_workspace_voice_catalog(base, workspace)
        with self.assertRaisesRegex(AuthoringWorkbenchError, "requires version 2"):
            rejection._rejection_routes(legacy, {})

    def test_validator_binds_catalog_to_the_exact_workspace_and_current_files(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        base, _ = self._base(root / "source")
        target = create_reviewed_rejection_fallback_workspace(
            base, root / "published"
        ).directory
        workspace = json.loads((target / "workspace.json").read_text())
        checked = load_workspace_voice_catalog(target, workspace)
        validate = rejection.validate_reviewed_rejection_fallback_workspace
        validate(target, workspace)
        other = {**workspace, "voice_manifest": None}
        with self.assertRaisesRegex(AuthoringWorkbenchError, "voice manifest"):
            validate(target, other, voices=checked)
        foreign = load_workspace_voice_catalog(base, workspace)
        (target / "inputs/voice/rhiannon.wav").write_bytes(b"modified")
        for voices in (None, checked, foreign):
            with self.assertRaisesRegex(AuthoringWorkbenchError, "voice|Voice"):
                validate(target, workspace, voices=voices)

    def test_staged_and_reopened_catalog_changes_cannot_hide_behind_same_stat(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        base, _ = self._base(root / "source")
        destination = root / "published"
        capture = rejection._validate_rejection_authority_snapshots

        def change_reference(directory, batch):
            proof = capture(directory, batch)
            path = directory / "inputs/voice/rhiannon.wav"
            original = path.read_bytes()
            path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
            return proof

        for existing in (False, True):
            if existing:
                create_reviewed_rejection_fallback_workspace(base, destination)
            with (
                self.subTest(existing=existing),
                patch.object(
                    rejection,
                    "_validate_rejection_authority_snapshots",
                    change_reference,
                ),
                patch(
                    "vntts.authoring.workspace_authority.reusable_file_signature",
                    return_value=(1,) * 6,
                ),
                patch(
                    "vntts.authoring.workbench_contracts.reusable_file_signature",
                    return_value=(1,) * 6,
                ),
                self.assertRaisesRegex(AuthoringWorkbenchError, "reference snapshot"),
            ):
                create_reviewed_rejection_fallback_workspace(base, destination)
            if not existing:
                self.assertFalse(list(destination.iterdir()))

    def test_existing_fallback_rechecks_source_wav_after_shared_read(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, item = self._base(root / "source")
            destinations = root / "workspaces"
            created = create_reviewed_rejection_fallback_workspace(base, destinations)
            workspace = json.loads(
                (base / "workspace.json").read_text(encoding="utf-8")
            )
            with shared_workspace_state_reads():
                _, state, _, _ = load_stable_workspace_generation_state(
                    base, workspace, "rejection base"
                )
                recording = state["items"][item.queue_id]
                relative = Path("generated-audio") / recording["path"]
                (base / relative).write_bytes(b"changed")
                with self.assertRaisesRegex(
                    AuthoringWorkbenchError, "checksum mismatch"
                ):
                    create_reviewed_rejection_fallback_workspace(base, destinations)
            self.assertEqual(
                sha256_file(created.directory / relative), recording["file_sha256"]
            )

    def test_tampering_fails_closed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, queue_item = self._base(root / "source")
            result = create_reviewed_rejection_fallback_workspace(
                base, root / "workspaces"
            )
            state_path = result.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["items"][queue_item.queue_id]["live_fallback"]["evidence"][
                "synthesis_character"
            ] = "Centurion"
            replace_generation_state(state_path, state)
            with self.assertRaises(BulkGenerationError):
                load_generation_state(state_path, result.directory / "queue.jsonl")

    def test_rejects_non_list_batch_items(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, _queue_item = self._base(root / "source")
            result = create_reviewed_rejection_fallback_workspace(
                base, root / "workspaces"
            )
            workspace = json.loads(
                (result.directory / "workspace.json").read_text(encoding="utf-8")
            )
            batch = workspace["reviewed_rejection_live_fallback"]
            batch["items"] = 42
            batch["batch_id"] = canonical_document_sha256(
                {key: value for key, value in batch.items() if key != "batch_id"}
            )

        with self.assertRaisesRegex(AuthoringWorkbenchError, "batch is malformed"):
            _validated_rejection_batch(batch)

    def test_new_identity_uses_ordinary_manifest_character_route(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, workspace = create_test_workspace(root / "source")
            base = workspace.directory
            queue_item = VoiceGenerationQueue.load(base / "queue.jsonl").items[0]
            state_path = base / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["active"] = None
            state["items"][queue_item.queue_id].update(
                {
                    "status": "generated",
                    "review_status": "rejected",
                    "speaker": "Rhiannon",
                    "requested_voice_character": "Rhiannon",
                    "voice_character": "Rhiannon",
                }
            )
            replace_generation_state(state_path, state)
            approved_manifest_entries(state, state_path.parent)

            result = create_reviewed_rejection_fallback_workspace(
                base, root / "workspaces"
            )
            workspace = json.loads(
                (result.directory / "workspace.json").read_text(encoding="utf-8")
            )
            ledger = workspace["reviewed_rejection_live_fallback"]["items"][0]

        self.assertEqual(ledger["queue_id"], queue_item.queue_id)
        self.assertEqual(ledger["route_source"], "voice_manifest")
        self.assertEqual(ledger["synthesis_character"], "Rhiannon")
        self.assertEqual(len(ledger["route_reference_sha256s"]), 2)

    def test_invalid_config_route_references_fail_before_staging(self):
        for references in ([[]], [1], ["not-a-sha256"]):
            with self.subTest(references=references), TemporaryDirectory() as directory:
                root = Path(directory)
                base, item = self._base(root / "source")
                path = base / "generated-audio/generation-state.sqlite3"
                original = generation_database.read_state(path)
                original["items"][item.queue_id]["config_rebase"][
                    "target_reference_sha256s"
                ] = references
                replace_generation_state(path, original)
                state_bytes = path.read_bytes()
                target = root / "workspaces"
                with self.assertRaises(AuthoringWorkbenchError):
                    create_reviewed_rejection_fallback_workspace(base, target)
                self.assertEqual(path.read_bytes(), state_bytes)
                self.assertFalse(target.exists())

    def test_batch_version_requires_an_exact_integer(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, _item = self._base(root / "source")
            result = create_reviewed_rejection_fallback_workspace(
                base, root / "workspaces"
            )
            workspace = json.loads((result.directory / "workspace.json").read_text())
            batch = workspace["reviewed_rejection_live_fallback"]
            for version in (True, 1.0):
                with self.subTest(version=version):
                    forged = {**batch, "schema_version": version}
                    forged["batch_id"] = canonical_document_sha256(
                        {
                            key: value
                            for key, value in forged.items()
                            if key != "batch_id"
                        }
                    )
                    with self.assertRaisesRegex(
                        AuthoringWorkbenchError, "batch is malformed"
                    ):
                        _validated_rejection_batch(forged)

    def test_base_snapshot_cannot_change_between_hashing_and_decoding(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, _item = self._base(root / "source")
            result = create_reviewed_rejection_fallback_workspace(
                base, root / "workspaces"
            )
            workspace = json.loads((result.directory / "workspace.json").read_text())
            original = rejection._validate_rejection_authority_snapshots

            def replace_after_capture(*args):
                captured = original(*args)
                path = (
                    result.directory
                    / workspace["reviewed_rejection_live_fallback"]["base_state_path"]
                )
                document = generation_database.read_state(path)
                document["items"]["unexpected-approved-result"] = {
                    "status": "approved",
                    "review_status": "approved",
                }
                replace_generation_state(path, document)
                return captured

            with patch.object(
                rejection,
                "_validate_rejection_authority_snapshots",
                side_effect=replace_after_capture,
            ):
                with self.assertRaises(AuthoringWorkbenchError):
                    rejection.validate_reviewed_rejection_fallback_workspace(
                        result.directory, workspace
                    )

    def test_only_declared_downstream_overlay_ids_are_exempt(self):
        workspace = {
            "explicit_fallback_merge": {"items": [{"queue_id": "fallback-id"}]},
            "audio_event_omission": {"items": [{"queue_id": "omission-id"}]},
        }

        self.assertEqual(
            _downstream_overlay_queue_ids(workspace),
            {"fallback-id", "omission-id"},
        )


if __name__ == "__main__":
    unittest.main()
