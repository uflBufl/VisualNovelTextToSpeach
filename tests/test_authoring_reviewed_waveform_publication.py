import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts_artifacts.game_pack import load_game_pack

from tests.authoring_fixtures import (
    create_carry_source_workspace,
    create_reviewed_waveform_fixture,
)
from tests.generation_state_fixtures import replace_generation_state
from vntts import generation_database, path_safety
from vntts.authoring import reviewed_waveform_publication as publication_module
from vntts.authoring.bulk_generation import BulkGenerationError, load_generation_state
from vntts.authoring.game_pack import publish_final_game_pack
from vntts.authoring.generation_review import review_generation_item
from vntts.authoring.reviewed_rejection_fallback import (
    create_reviewed_rejection_fallback_workspace,
)
from vntts.authoring.reviewed_waveform_publication import (
    create_reviewed_waveform_publication_workspace,
)
from vntts.authoring.workbench import (
    AuthoringWorkbenchError,
    create_resume_workspace,
    load_workspace_authority,
)
from vntts.authoring.workspace_state import shared_workspace_state_reads
from vntts.document_identity import sha256_file


def _shared_recording_fixture(root):
    _, _, workspace = create_carry_source_workspace(root, item_count=3)
    output = workspace.directory / "generated-audio"
    database = output / "generation-state.sqlite3"
    state = generation_database.read_state(database)
    first, second, _pending = state["items"].values()
    shared = f"audio/{first['file_sha256']}.wav"
    (output / shared).write_bytes((output / first["path"]).read_bytes())
    for row in (first, second):
        row.update(path=shared, status="approved", review_status="approved")
    replace_generation_state(database, state)
    return workspace.directory, database, state


class ReviewedWaveformPublicationTests(unittest.TestCase):
    def test_reads_each_recording_once_then_rechecks_sources_before_publication(self):
        for after_rejection in (False, True):
            with (
                self.subTest(after_rejection=after_rejection),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory).resolve()
                base, database, state = _shared_recording_fixture(root / "source")
                if after_rejection:
                    pending = next(
                        row
                        for row in state["items"].values()
                        if row["review_status"] == "pending_review"
                    )
                    pending["review_status"] = "rejected"
                    replace_generation_state(database, state)
                    base = create_reviewed_rejection_fallback_workspace(
                        base, root / "fallbacks"
                    ).directory
                    database = base / "generated-audio/generation-state.sqlite3"
                    state = generation_database.read_state(database)
                items = state["items"]
                expected = {database.parent / row["path"] for row in items.values()}
                acquire = path_safety.open_regular_candidate
                publish = publication_module.publish_single_base_successor
                prepared, rechecked, staged = [], [], []
                source_catalog, staged_catalog = [], []

                def track(path, flags):
                    if Path(path).is_relative_to(base / "inputs/voice"):
                        source_catalog.append(Path(path).name)
                    elif Path(path).parent.name == "voice":
                        staged_catalog.append(Path(path).name)
                    elif Path(path) in expected:
                        opened = rechecked if final.called else prepared
                        opened.append(Path(path))
                    elif (
                        Path(path).is_relative_to(root / "workspaces")
                        and "generated-audio" in Path(path).parts
                        and Path(path).suffix == ".wav"
                    ):
                        staged.append(
                            Path(path).relative_to(root / "workspaces").parts[1:]
                        )
                    return acquire(path, flags)

                with (
                    patch.object(path_safety, "open_regular_candidate", track),
                    patch(
                        "vntts.authoring.workspace_authority.reusable_file_signature",
                        return_value=(1,) * 6,
                    ),
                    patch(
                        "vntts.authoring.workbench_contracts.reusable_file_signature",
                        return_value=(1,) * 6,
                    ),
                    patch.object(
                        publication_module,
                        "publish_single_base_successor",
                        wraps=publish,
                    ) as final,
                ):
                    result = create_reviewed_waveform_publication_workspace(
                        base, root / "workspaces"
                    )
                final.assert_called_once()
                catalog = [path.name for path in (base / "inputs/voice").iterdir()]
                # Read, copy, and verify under the publication lease.
                self.assertCountEqual(source_catalog, catalog * 3)
                self.assertCountEqual(
                    staged_catalog, catalog * (2 if after_rejection else 1)
                )
                self.assertCountEqual(rechecked, expected)
                self.assertCountEqual(prepared, expected)
                self.assertCountEqual(
                    staged, [path.relative_to(base).parts for path in expected]
                )
                workspace = load_workspace_authority(result.directory)[1]
                ledger = workspace["reviewed_waveform_publication"]["items"]
                self.assertEqual(
                    {row["queue_id"]: row["base_result"] for row in ledger},
                    {
                        key: row
                        for key, row in items.items()
                        if row["status"] == "approved"
                    },
                )
                for path in expected:
                    copied = result.directory / path.relative_to(base)
                    self.assertEqual(copied.read_bytes(), path.read_bytes())

    def test_legacy_narrator_alias_uses_distinct_sorted_reference_hashes(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        fixture, imported, source = create_carry_source_workspace(root)
        manifest = source.directory / "inputs/voice/manifest.json"
        document = json.loads(manifest.read_text())
        document.pop("version")
        document["voices"][0]["aliases"] = ["Storyteller"]
        legacy = manifest.with_name("legacy.json")
        legacy.write_text(json.dumps(document))
        base = create_resume_workspace(
            imported,
            root / "legacy-workspaces",
            story_index=fixture["job"]["story_index"],
            voice_manifest=legacy,
            narrator_character="Storyteller",
        ).directory
        review_generation_item(
            base / "generated-audio/generation-state.sqlite3",
            fixture["queue_id"],
            "approved",
        )
        published = create_reviewed_waveform_publication_workspace(
            base, root / "published"
        ).directory
        workspace = load_workspace_authority(published)[1]
        batch = workspace["reviewed_waveform_publication"]
        self.assertEqual(batch["selected_voice_manifest_sha256"], sha256_file(legacy))
        self.assertEqual(
            batch["narrator_reference_sha256s"],
            sorted(sha256_file(path) for path in legacy.parent.glob("*.wav")),
        )

    def test_checks_metrics_of_each_row_sharing_a_recording(self):
        for section, field, message in (
            ("quality", "sample_count", "quality sample_count mismatch"),
            ("speech_quality", "leading_silence_seconds", "speech quality mismatch"),
        ):
            with self.subTest(field=field), TemporaryDirectory() as directory:
                root = Path(directory)
                base, database, state = _shared_recording_fixture(root / "source")
                _, queue_id, _ = state["items"]
                state["items"][queue_id][section][field] += 1
                replace_generation_state(database, state)
                with (
                    patch.object(
                        publication_module,
                        "validate_staged_successor",
                        side_effect=AssertionError("Invalid source passed its audit"),
                    ),
                    self.assertRaisesRegex(AuthoringWorkbenchError, message) as err,
                ):
                    create_reviewed_waveform_publication_workspace(
                        base, root / "workspaces"
                    )
                self.assertIn(queue_id, str(err.exception))

    def test_rejects_source_and_staged_wav_swaps_before_publication(self):
        validate = publication_module.validate_staged_successor
        for damaged, message in (
            ("source", "changed before publication"),
            ("staged", "checksum mismatch"),
        ):
            with self.subTest(damaged=damaged), TemporaryDirectory() as directory:
                root = Path(directory)
                base, database, state = _shared_recording_fixture(root / "source")
                relative = next(iter(state["items"].values()))["path"]

                def swap(staging, workspace, label):
                    target = (
                        database.parent
                        if damaged == "source"
                        else staging / "generated-audio"
                    )
                    replacement = root / "replacement.wav"
                    replacement.write_bytes(b"changed")
                    replacement.replace(target / relative)
                    validate(staging, workspace, label)

                with (
                    patch.object(
                        publication_module,
                        "validate_staged_successor",
                        swap,
                    ),
                    self.assertRaisesRegex(AuthoringWorkbenchError, message),
                ):
                    create_reviewed_waveform_publication_workspace(
                        base, root / "workspaces"
                    )
                self.assertEqual(list((root / "workspaces").iterdir()), [])

    def test_existing_destination_rechecks_source_and_published_wavs(self):
        for damaged in ("source", "published"):
            with self.subTest(damaged=damaged), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                base, database, state = _shared_recording_fixture(root / "source")
                relative = next(iter(state["items"].values()))["path"]
                destinations = root / "workspaces"
                with shared_workspace_state_reads():
                    result = create_reviewed_waveform_publication_workspace(
                        base, destinations
                    )
                    output = (
                        database.parent
                        if damaged == "source"
                        else (result.directory / "generated-audio")
                    )
                    (output / relative).write_bytes(b"changed")
                    with self.assertRaisesRegex(
                        AuthoringWorkbenchError, "checksum mismatch"
                    ):
                        create_reviewed_waveform_publication_workspace(
                            base, destinations
                        )
                self.assertEqual(list(destinations.iterdir()), [result.directory])

    def test_existing_destination_rechecks_base_after_reading_audio(self):
        for change, message in (
            ("lease", "generation lease"),
            ("partial", "partial generation artifact"),
            ("database", "state changed"),
            ("queue", "queue.jsonl changed"),
            ("reference", "Voice reference snapshot was modified"),
        ):
            with self.subTest(change=change), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                base, database, state = _shared_recording_fixture(root / "source")
                destinations = root / "workspaces"
                published = create_reviewed_waveform_publication_workspace(
                    base, destinations
                )
                wav = database.parent / next(iter(state["items"].values()))["path"]
                acquire = path_safety.open_regular_candidate

                def start_generation(path, flags):
                    if Path(path) == wav:
                        if change == "database":
                            state["items"].pop(next(iter(state["items"])))
                            replace_generation_state(database, state)
                        elif change == "queue":
                            (base / "queue.jsonl").write_bytes(b"changed")
                        elif change == "reference":
                            (base / "inputs/voice/rhiannon.wav").write_bytes(b"changed")
                        elif change == "lease":
                            (database.parent / ".generation-lease.json").write_text(
                                "{}"
                            )
                        else:
                            (database.parent / "new.partial.wav").touch()
                    return acquire(path, flags)

                with (
                    patch.object(
                        path_safety, "open_regular_candidate", start_generation
                    ),
                    self.assertRaisesRegex(AuthoringWorkbenchError, message),
                ):
                    create_reviewed_waveform_publication_workspace(base, destinations)
                self.assertEqual(list(destinations.iterdir()), [published.directory])

    def test_migration_is_idempotent_exact_and_pack_round_trips(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, queue_item = create_reviewed_waveform_fixture(root / "source")
            base_state = (
                base / "generated-audio/generation-state.sqlite3"
            ).read_bytes()
            first = create_reviewed_waveform_publication_workspace(
                base, root / "workspaces"
            )
            second = create_reviewed_waveform_publication_workspace(
                base, root / "workspaces"
            )
            state_path = first.directory / "generated-audio/generation-state.sqlite3"
            state = load_generation_state(state_path, first.directory / "queue.jsonl")
            publication = state["reviewed_waveform_publication"]
            workspace = json.loads(
                (first.directory / "workspace.json").read_text(encoding="utf-8")
            )
            pack_result = publish_final_game_pack(
                root / "pack",
                state_path=state_path,
                queue_path=first.directory / "queue.jsonl",
                story_index_path=first.directory / workspace["story_index"]["path"],
                voice_manifest_path=first.directory
                / workspace["voice_manifest"]["path"],
                game_id="reverse-1999",
                game_version="test",
                producers=[{"name": "test", "version": "1"}],
                created_at="2026-08-29T00:00:00+00:00",
            )
            pack = load_game_pack(pack_result.manifest)
            packed_voice = json.loads(
                (pack_result.directory / "voices/voice-manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            base_state_after = (
                base / "generated-audio/generation-state.sqlite3"
            ).read_bytes()

        self.assertTrue(first.created)
        self.assertFalse(second.created)
        self.assertEqual(first.directory, second.directory)
        self.assertEqual(base_state, base_state_after)
        self.assertEqual(len(publication["items"]), 1)
        ledger = publication["items"][0]
        self.assertEqual(ledger["queue_id"], queue_item.queue_id)
        self.assertEqual(ledger["route"]["status"], "not_reproducible")
        self.assertFalse(publication["synthesis_reproducibility"])
        authoring = pack.extensions["vntts.authoring"]
        self.assertEqual(
            authoring["reviewed_waveform_publication"]["approved_count"], 1
        )
        self.assertEqual(authoring["narrator_selection"]["character"], "Centurion")
        projection = authoring["voice_reference_projection"]
        self.assertEqual(projection["schema_version"], 1)
        self.assertEqual(len(projection["entries"]), 1)
        self.assertEqual(
            packed_voice["voices"][0]["references"],
            ["centurion.vntts-pcm16.wav"],
        )

    def test_tampering_and_partial_coverage_fail_closed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, _queue_item = create_reviewed_waveform_fixture(root / "source")
            result = create_reviewed_waveform_publication_workspace(
                base, root / "workspaces"
            )
            state_path = result.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["reviewed_waveform_publication"]["items"] = []
            replace_generation_state(state_path, state)
            with self.assertRaises(BulkGenerationError):
                load_generation_state(state_path, result.directory / "queue.jsonl")

            workspace_path = result.directory / "workspace.json"
            workspace = json.loads(workspace_path.read_text(encoding="utf-8"))
            workspace["reviewed_waveform_publication"]["items"][0]["file_sha256"] = (
                "0" * 64
            )
            workspace_path.write_text(
                json.dumps(workspace, sort_keys=True), encoding="utf-8"
            )
            with self.assertRaises(AuthoringWorkbenchError):
                load_workspace_authority(result.directory)


if __name__ == "__main__":
    unittest.main()
