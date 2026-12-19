import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.hashing import text_sha256
from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
    expected_voice_generation_queue_id,
    write_voice_generation_queue,
)

import vntts.authoring.explicit_fallback_merge as fallback_merge_module
from tests.authoring_fixtures import (
    create_carry_source_workspace,
    create_explicit_fallback_merge_fixture,
)
from tests.generation_state_fixtures import replace_generation_state
from tests.symlink_support import symlink_or_skip
from vntts import generation_database, path_safety
from vntts.authoring.authority import canonical_document_sha256
from vntts.authoring.explicit_fallback_merge import (
    merge_explicit_live_fallbacks,
)
from vntts.authoring.generation_fallback import authorize_live_fallback
from vntts.authoring.queue_extension import publish_additive_generation_queue
from vntts.authoring.workbench import (
    AuthoringWorkbenchError,
    create_resume_workspace,
    inspect_workspace,
    load_workspace_authority,
)
from vntts.authoring.workspace_state import (
    load_stable_workspace_generation_state,
    shared_workspace_state_reads,
)


def _recorded_fallback(root):
    fixture, imported, created = create_carry_source_workspace(root, item_count=4)
    base = created.directory
    source = create_resume_workspace(
        imported, root / "workspaces", generation_profile="fallback-source"
    ).directory
    selected = fixture["queue_id"]
    database = source / "generated-audio/generation-state.sqlite3"
    state = generation_database.read_state(database)
    state["items"].pop(selected)
    replace_generation_state(database, state)
    authorize_live_fallback(
        database,
        source / "queue.jsonl",
        selected,
        reason="reference_unavailable_after_audit",
        model="pocket-tts",
    )
    database = base / "generated-audio/generation-state.sqlite3"
    state = generation_database.read_state(database)
    items = state["items"]
    first, second, retained = (row for key, row in items.items() if key != selected)
    shared = f"audio/{first['file_sha256']}.wav"
    (database.parent / shared).write_bytes(
        (database.parent / first["path"]).read_bytes()
    )
    first["path"] = second["path"] = shared
    for row in (items[selected], retained):
        row["status"] = "failed"
        for field in ("review_status", "quality", "speech_quality"):
            del row[field]
    replace_generation_state(database, state)
    return base, source, selected, items


class ExplicitFallbackMergeTests(unittest.TestCase):
    def test_records_are_audited_once_then_rechecked_under_lease(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            base, source, selected, items = _recorded_fallback(root)
            audio = base / "generated-audio"
            destination = root / "merged"
            originals = {audio / row["path"] for row in items.values()}
            retained = {
                Path(row["path"]) for key, row in items.items() if key != selected
            }
            acquired, rechecked, staged = [], [], []
            acquire = path_safety.open_regular_candidate

            def track(path, flags):
                wav = Path(path)
                if wav in originals:
                    reads = (
                        rechecked
                        if (audio / ".generation-lease.json").exists()
                        else acquired
                    )
                    reads.append(wav)
                elif wav.is_relative_to(destination) and wav.suffix == ".wav":
                    if "generated-audio" in wav.parts:
                        staged.append(Path(*wav.relative_to(destination).parts[2:]))
                return acquire(path, flags)

            with patch.object(path_safety, "open_regular_candidate", track):
                result = merge_explicit_live_fallbacks(
                    base, source, (selected,), destination
                )
            self.assertCountEqual(acquired, originals)
            self.assertCountEqual(rechecked, originals)
            # The staged failed take has no quality claim. The two successful
            # rows share a single, independently audited output file.
            generated = {
                Path(row["path"])
                for row in items.values()
                if row["status"] == "generated"
            }
            self.assertCountEqual(staged, generated)
            output = result.directory / "generated-audio"
            self.assertEqual(
                {wav.relative_to(output) for wav in output.rglob("*.wav")}, retained
            )
            for name in retained:
                self.assertEqual(
                    (output / name).read_bytes(), (audio / name).read_bytes()
                )
            self.assertEqual(inspect_workspace(result.directory).live_fallback, 1)

    def test_source_and_staged_recordings_are_checked_independently(self):
        for target, reason in (
            ("replaced", "changed before publication"),
            ("redirect", "changed before publication"),
            ("staged", "checksum mismatch"),
        ):
            with self.subTest(target=target), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                base, source, selected, items = _recorded_fallback(root)
                destination = root / "merged"
                validate = fallback_merge_module.validate_staged_successor
                shared = next(
                    row["path"]
                    for row in items.values()
                    if row["status"] == "generated"
                )

                def damage(staging, workspace, label):
                    if target == "staged":
                        (staging / "generated-audio" / shared).write_bytes(b"changed")
                    validate(staging, workspace, label)
                    if target == "redirect":
                        wav = base / "generated-audio" / shared
                        symlink_or_skip(wav, wav.rename(wav.with_name("another.wav")))
                    if target == "replaced":
                        (
                            base / "generated-audio" / items[selected]["path"]
                        ).write_bytes(b"changed")

                with (
                    patch.object(
                        fallback_merge_module, "validate_staged_successor", damage
                    ),
                    self.assertRaisesRegex(AuthoringWorkbenchError, reason),
                ):
                    merge_explicit_live_fallbacks(
                        base, source, (selected,), destination
                    )
                self.assertEqual(list(destination.iterdir()), [])

    def test_reading_a_workspace_does_not_authorize_an_active_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            base, source, key = create_explicit_fallback_merge_fixture(root)
            existing = merge_explicit_live_fallbacks(
                base, source, (key,), root / "first"
            ).directory
            database = existing / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(database)
            state["active"] = {
                "queue_id": key,
                "phase": "retrying",
                "attempt": 1,
                "attempt_limit": 3,
                "total_attempts": 4,
                "started_at": "2026-08-16T17:00:00+00:00",
                "updated_at": "2026-08-16T17:00:01+00:00",
            }
            replace_generation_state(database, state)
            with shared_workspace_state_reads():
                load_workspace_authority(existing)
                with self.assertRaisesRegex(
                    AuthoringWorkbenchError, "active generation attempt"
                ):
                    merge_explicit_live_fallbacks(
                        base, existing, (key,), root / "second"
                    )
            self.assertFalse((root / "second").exists())

    def _additive_queues(self, root):
        _legacy_base, source, _queue_id = create_explicit_fallback_merge_fixture(root)
        source_queue = VoiceGenerationQueue.load(source / "queue.jsonl")
        original = source_queue.items[0]
        text = "An additive line."
        line_id = "reverse1999:315401:8"
        text_hash = text_sha256(text)
        added = {
            **original.document,
            "queue_id": expected_voice_generation_queue_id(line_id, text_hash),
            "line_id": line_id,
            "text_sha256": text_hash,
            "text": text,
            "sequence": 8,
            "story_order": 1008,
        }
        extension = write_voice_generation_queue(
            root / "extension.jsonl", source_queue.metadata, [added]
        )
        combined = publish_additive_generation_queue(
            source / "queue.jsonl", extension, root / "combined.jsonl"
        )
        return source_queue, VoiceGenerationQueue.load(combined), source, combined

    def test_exact_fallback_merge_is_valid_and_idempotent(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, source, queue_id = create_explicit_fallback_merge_fixture(root)
            base_before = (
                base / "generated-audio/generation-state.sqlite3"
            ).read_bytes()
            source_before = (
                source / "generated-audio/generation-state.sqlite3"
            ).read_bytes()

            created = merge_explicit_live_fallbacks(
                base, source, (queue_id,), root / "workspaces"
            )
            repeated = merge_explicit_live_fallbacks(
                base, source, (queue_id,), root / "workspaces"
            )
            summary = inspect_workspace(created.directory)
            state = generation_database.read_state(
                created.directory / "generated-audio/generation-state.sqlite3"
            )

            self.assertTrue(created.created)
            self.assertFalse(repeated.created)
            self.assertEqual(repeated.directory, created.directory)
            self.assertEqual(summary.live_fallback, 1)
            self.assertEqual(state["items"][queue_id]["status"], "live_fallback")
            source_item = generation_database.read_snapshot(source_before)["items"][
                queue_id
            ]
            overlay = {
                "base_item_sha256": None,
                "source_item_sha256": canonical_document_sha256(source_item),
                "fallback_decision_sha256": canonical_document_sha256(
                    source_item["live_fallback"]
                ),
            }
            workspace = json.loads((created.directory / "workspace.json").read_text())
            self.assertEqual(
                workspace["explicit_fallback_merge"]["items"],
                [{"queue_id": queue_id, **overlay}],
            )
            self.assertEqual(
                state["items"][queue_id],
                {**source_item, "explicit_fallback_merge": overlay},
            )
            self.assertEqual(
                (base / "generated-audio/generation-state.sqlite3").read_bytes(),
                base_before,
            )
            self.assertEqual(
                (source / "generated-audio/generation-state.sqlite3").read_bytes(),
                source_before,
            )

    def test_publication_rejects_same_content_redirect_after_staging(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            base, source, queue_id = create_explicit_fallback_merge_fixture(root)
            validate = fallback_merge_module.validate_staged_successor

            def redirect(*args):
                validate(*args)
                manifest = base / "inputs/voice/manifest.json"
                original = manifest.rename(manifest.with_name("another.json"))
                symlink_or_skip(manifest, original)

            with (
                patch.object(
                    fallback_merge_module,
                    "validate_staged_successor",
                    redirect,
                ),
                self.assertRaisesRegex(
                    AuthoringWorkbenchError, "authority changed before publication"
                ),
            ):
                merge_explicit_live_fallbacks(
                    base, source, (queue_id,), root / "merged"
                )
            self.assertEqual(list((root / "merged").iterdir()), [])

    def test_failed_publication_leaves_shared_snapshots_unchanged(self):
        with TemporaryDirectory() as directory, shared_workspace_state_reads():
            root = Path(directory)
            base, source, queue_id = create_explicit_fallback_merge_fixture(root)
            workspaces = root / "workspaces"
            directories_before = set(workspaces.iterdir())
            states = [
                load_stable_workspace_generation_state(
                    path, json.loads((path / "workspace.json").read_text()), "input"
                )[1]
                for path in (base, source)
            ]
            before = copy.deepcopy(states)
            with (
                patch.object(
                    fallback_merge_module,
                    "write_generation_state",
                    wraps=fallback_merge_module.write_generation_state,
                ) as write,
                patch.object(
                    fallback_merge_module,
                    "rename_directory_no_replace",
                    side_effect=OSError("publication failed"),
                ),
                self.assertRaisesRegex(AuthoringWorkbenchError, "publication failed"),
            ):
                merge_explicit_live_fallbacks(base, source, (queue_id,), workspaces)
            self.assertEqual(states, before)
            self.assertEqual(set(workspaces.iterdir()), directories_before)
            staged = write.call_args.args[1]["items"][queue_id]
            self.assertIs(
                staged["live_fallback"], states[1]["items"][queue_id]["live_fallback"]
            )

    def test_rejects_terminal_base_and_tampered_fallback(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, source, queue_id = create_explicit_fallback_merge_fixture(root)
            result = merge_explicit_live_fallbacks(
                base, source, (queue_id,), root / "workspaces"
            )
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "conflicts with base authority"
            ):
                merge_explicit_live_fallbacks(
                    result.directory, source, (queue_id,), root / "workspaces"
                )

            state_path = result.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["items"][queue_id]["live_fallback"]["model"] = "changed"
            replace_generation_state(state_path, state)
            with self.assertRaises(AuthoringWorkbenchError):
                inspect_workspace(result.directory)

    def test_additive_source_requires_exact_immutable_base_item_set(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source_queue, additive_queue, source, combined = self._additive_queues(root)
            source_sha256 = sha256_file(source / "queue.jsonl")
            additive_sha256 = sha256_file(combined)
            workspace = {
                "queue_extension": {
                    "base_queue_sha256": source_sha256,
                    "queue_sha256": additive_sha256,
                }
            }

            compatible = fallback_merge_module._is_additive_source_queue(
                workspace,
                additive_queue,
                source_queue,
                additive_sha256,
                source_sha256,
            )
            workspace["queue_extension"]["base_queue_sha256"] = "0" * 64
            incompatible = fallback_merge_module._is_additive_source_queue(
                workspace,
                additive_queue,
                source_queue,
                additive_sha256,
                source_sha256,
            )

        self.assertTrue(compatible)
        self.assertFalse(incompatible)

    def test_merge_schema_version_requires_exact_integer(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, source, queue_id = create_explicit_fallback_merge_fixture(root)
            created = merge_explicit_live_fallbacks(
                base, source, (queue_id,), root / "workspaces"
            )
            workspace = json.loads(
                (created.directory / "workspace.json").read_text(encoding="utf-8")
            )
            merge = workspace["explicit_fallback_merge"]
            saved = generation_database.read_state(
                created.directory / "generated-audio/generation-state.sqlite3"
            )
            for version in (1, 2):
                state = copy.deepcopy(saved)
                compatible = dict(merge, schema_version=version)
                if version == 2:
                    compatible["base_queue_sha256"] = compatible.pop("queue_sha256")
                    compatible["source_queue_sha256"] = compatible["base_queue_sha256"]
                    state["items"][queue_id].pop("explicit_fallback_merge")
                workspace["explicit_fallback_merge"] = compatible
                fallback_merge_module.validate_explicit_fallback_merge_workspace(
                    created.directory, workspace, state=state
                )
                for malformed_version in (True, float(version), [], {}):
                    workspace["explicit_fallback_merge"] = dict(
                        compatible, schema_version=malformed_version
                    )
                    with (
                        self.subTest(version=malformed_version),
                        self.assertRaisesRegex(
                            AuthoringWorkbenchError,
                            "Workspace explicit fallback merge provenance is malformed",
                        ),
                    ):
                        fallback_merge_module.validate_explicit_fallback_merge_workspace(
                            created.directory, workspace, state=state
                        )


if __name__ == "__main__":
    unittest.main()
