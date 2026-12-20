import json
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.authoring_fixtures import (
    create_carry_source_workspace,
    create_outcome_merge_repair,
    current_carry_fields,
    tree_hashes,
    write_carry_target_manifest,
)
from tests.generation_state_fixtures import (
    corrupt_generation_item,
    replace_generation_state,
)
from tests.symlink_support import symlink_or_skip
from vntts import generation_database, path_safety
from vntts.authoring import bulk_generation, generation_state, workspace_authority
from vntts.authoring import workspace_creation as creation
from vntts.authoring.reviewed_rejection_fallback import (
    create_reviewed_rejection_fallback_workspace,
)
from vntts.authoring.workbench import (
    AuthoringWorkbenchError,
    create_resume_workspace,
    merge_reconciled_workspace_outcomes,
    merge_workspace_outcomes,
    review_workspace_item,
)
from vntts.authoring.workspace_foundation import StagedWavs
from vntts.authoring.workspace_state import (
    cached_workspace_generation_state,
    load_stable_workspace_generation_state,
    shared_workspace_state_reads,
)
from vntts.document_identity import canonical_document_sha256, sha256_file


def _database(directory):
    return directory / "generated-audio/generation-state.sqlite3"


def _reconciliation(root, *, bad_row=None):
    _, imported, created = create_carry_source_workspace(root, item_count=4)
    base = created.directory
    sources = {}
    selection = {"report_id": "a" * 64, "sources": sources}
    # The first three rows switch owners. Two sources supply the same recording.
    for role, selected in (("base", ()), ("first", (0, 1)), ("second", (2,))):
        directory = (
            base
            if role == "base"
            else create_resume_workspace(
                imported, root / "workspaces", generation_profile=role
            ).directory
        )
        database = _database(directory)
        state = generation_database.read_state(database)
        rows = list(state["items"].items())
        first = rows[0][1]
        shared = f"audio/{first['file_sha256']}.wav"
        (database.parent / shared).write_bytes(
            (database.parent / first["path"]).read_bytes()
        )
        for index, (_, row) in enumerate(rows):
            if index < (2 if role == "base" else 3):
                row["path"] = shared
            if index in selected:
                row.update(status="approved", review_status="approved")
            if bad_row == (role, index):
                row["quality"]["sample_count"] += 1
        replace_generation_state(database, state)
        document = json.loads((directory / "workspace.json").read_text("utf-8"))
        record = {
            "workspace": str(directory),
            "workspace_id": directory.name,
            "config_fingerprint": document["config_fingerprint"],
            "queue_sha256": state["queue_sha256"],
            "state_sha256": sha256_file(database),
        }
        if role == "base":
            selection["base"] = record
            continue
        sources[directory] = {}
        for index in selected:
            queue_id, row = rows[index]
            sources[directory][queue_id] = {
                "workspace": record,
                "action": {
                    "line_id": row["line_id"],
                    "text_sha256": row["text_sha256"],
                },
                "source": {
                    "workspace_id": directory.name,
                    "authority": "approved",
                    "state_item_sha256": canonical_document_sha256(row),
                },
            }
    return base, tuple(sources), selection


class ResumeTransferTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        fixture, self.imported, source = create_carry_source_workspace(
            self.root, item_count=2
        )
        self.source = source.directory
        self.destination = self.root / "resumed"
        self.key = fixture["queue_id"]
        self.story = fixture["job"]["story_index"]
        self.voices = write_carry_target_manifest(self.root)
        review_workspace_item(self.source, self.key, "approved")
        self.state = generation_database.read_state(_database(self.source))
        self.selected = self.state["items"][self.key]
        (self.other,) = (
            item for key, item in self.state["items"].items() if key != self.key
        )

    def resume(self):
        return create_resume_workspace(
            self.imported,
            self.destination,
            story_index=self.story,
            voice_manifest=self.voices,
            backend="moss-tts",
            model="model with spaces",
            generation_profile="stable",
            narrator_character="Paper Heron",
            carry_forward_from=self.source,
            carry_forward_characters=("Rhiannon",),
        ).directory

    def test_source_validates_only_changed_rows_but_rechecks_all_locations(self):
        load = creation._load_carry_forward_source

        def check_source(*args, **kwargs):
            with (
                patch.object(
                    generation_state,
                    "_validate_synthesis_identity",
                    wraps=generation_state._validate_synthesis_identity,
                ) as synthesis,
                patch.object(
                    generation_state,
                    "_validate_success_location",
                    wraps=generation_state._validate_success_location,
                ) as locations,
            ):
                source = load(*args, **kwargs)
            self.assertEqual(
                [call.args[1] for call in synthesis.call_args_list], [self.key]
            )
            self.assertCountEqual(
                [(call.args[1], call.args[2]) for call in locations.call_args_list],
                [(key, source.output) for key in self.state["items"]],
            )
            return source

        with patch.object(
            creation, "_load_carry_forward_source", side_effect=check_source
        ) as captured:
            output = self.resume()
        captured.assert_called_once()
        state = generation_database.read_state(_database(output))
        (other,) = self.state["items"].keys() - {self.key}
        self.assertEqual(state["items"][other], self.other)
        self.assertEqual(state["items"][self.key]["status"], "approved")

    def test_source_checks_unselected_json_types_even_when_values_compare_equal(self):
        self.assertIs(self.other["prompt_applied"], False)
        self.other["prompt_applied"] = 0
        replace_generation_state(_database(self.source), self.state)
        with self.assertRaisesRegex(AuthoringWorkbenchError, "prompt_applied"):
            self.resume()
        self.assertEqual(list(self.destination.iterdir()), [])

    def test_source_checks_its_own_metadata_controls_and_ledger(self):
        for field, value, error in (
            ("language", "other", "language does not match"),
            ("queue_sha256", "0" * 64, "Generation queue changed"),
            ("synthesis_controls", {"a" * 64: {}}, "control set must be a list"),
            ("reviewed_waveform_publication", {}, "publication authority"),
        ):
            with self.subTest(field=field):
                replace_generation_state(
                    _database(self.source), {**self.state, field: value}
                )
                with self.assertRaisesRegex(AuthoringWorkbenchError, error):
                    self.resume()
                self.assertEqual(list(self.destination.iterdir()), [])

    def test_seed_and_shared_source_reads_keep_independent_publication_checks(self):
        other_path = self.other["path"]
        self.other["path"] = self.selected["path"]
        replace_generation_state(_database(self.source), self.state)
        acquire = path_safety.open_regular_candidate
        opened = []

        def track(path, flags):
            candidate = Path(path)
            if candidate.suffix == ".wav" and "generated-audio" in candidate.parts:
                opened.append(candidate)
            return acquire(path, flags)

        with (
            patch.object(path_safety, "open_regular_candidate", track),
            patch.object(
                creation.VoiceGenerationQueue,
                "from_bytes",
                wraps=creation.VoiceGenerationQueue.from_bytes,
            ) as parse,
        ):
            output = self.resume()
        parse.assert_called_once()
        selected = self.selected["path"]
        # Import copy plus final check. The same WAV is audited once for
        # both source owners, then checked once at publication.
        for path in (selected, other_path):
            self.assertEqual(opened.count(_database(self.imported).parent / path), 2)
        self.assertEqual(opened.count(_database(self.source).parent / selected), 2)
        staged = [
            path.relative_to(self.destination).parts[2:]
            for path in opened
            if path.is_relative_to(self.destination)
        ]
        self.assertCountEqual(
            staged, [Path(other_path).parts, Path(selected).parts, Path(selected).parts]
        )
        result = generation_database.read_state(_database(output))
        self.assertEqual(
            result["items"][self.key]["carry_forward"]["mode"], "review-only"
        )
        self.other["quality"]["sample_count"] += 1
        replace_generation_state(_database(self.source), self.state)
        with self.assertRaisesRegex(AuthoringWorkbenchError, "quality"):
            self.resume()

    def test_publication_checks_replaced_synthesis_and_the_full_ledger(self):
        publish = creation._publish_carry_forward_staging

        def check_publication(*args):
            with (
                patch.object(
                    generation_state,
                    "_validate_synthesis_identity",
                    wraps=generation_state._validate_synthesis_identity,
                ) as synthesis,
                patch.object(
                    generation_state,
                    "_validate_reviewed_waveform_publication",
                    wraps=generation_state._validate_reviewed_waveform_publication,
                ) as ledger,
                patch.object(
                    bulk_generation,
                    "approved_manifest_entries",
                    wraps=bulk_generation.approved_manifest_entries,
                ) as manifest,
            ):
                publish(*args)
            self.assertEqual(
                [call.args[1] for call in synthesis.call_args_list], [self.key]
            )
            for check in (ledger, manifest):
                check.assert_called_once()
                self.assertEqual(
                    check.call_args.args[0]["items"].keys(), self.state["items"].keys()
                )

        with patch.object(
            creation, "_publish_carry_forward_staging", side_effect=check_publication
        ) as publication:
            self.resume()
        publication.assert_called_once()

    def test_invalid_replacement_or_changed_seed_aborts_publication(self):
        write = creation.write_generation_state
        self.destination.mkdir()
        before = tree_hashes(self.root)
        for fault, error in (
            ("replacement", "identity does not match queue item"),
            ("untouched", "expected item update"),
            ("redirect", "must stay within generation output"),
        ):
            with self.subTest(fault=fault):

                def tamper(path, state, **kwargs):
                    if fault == "replacement":
                        state["items"][self.key]["text_sha256"] = "0" * 64
                    write(path, state, **kwargs)
                    if fault == "untouched":
                        # Still a valid pending recording, with the original run revision.
                        rows = generation_database.read_state(path)["items"]
                        (other,) = rows.keys() - {self.key}
                        corrupt_generation_item(
                            path, other, {**rows[other], "external_change": True}
                        )
                    elif fault == "redirect":
                        wav = path.parent / self.other["path"]
                        wav.unlink()
                        symlink_or_skip(
                            wav, _database(self.source).parent / self.other["path"]
                        )

                with (
                    patch.object(
                        creation, "write_generation_state", side_effect=tamper
                    ),
                    self.assertRaisesRegex(AuthoringWorkbenchError, error),
                ):
                    self.resume()
                self.assertEqual(list(self.destination.iterdir()), [])
                self.assertEqual(tree_hashes(self.root), before)

    def test_changed_staged_seed_or_queue_prevents_publication(self):
        route = creation._carry_forward_routing
        for relative, error in (
            (Path("generated-audio") / self.selected["path"], "seed WAV differs"),
            (Path("queue.jsonl"), "staged generation queue changed"),
        ):
            with self.subTest(relative=relative):

                def change(staging, *args):
                    target = staging / relative
                    payload = target.read_bytes()
                    target.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
                    return route(staging, *args)

                with (
                    patch.object(creation, "_carry_forward_routing", change),
                    self.assertRaisesRegex(AuthoringWorkbenchError, error),
                ):
                    self.resume()
                self.assertEqual(list(self.destination.iterdir()), [])

    def test_replaced_import_or_reviewed_wav_still_aborts_before_publication(self):
        validate = creation.validate_generation_publication
        for directory in (self.imported, self.source):
            with self.subTest(directory=directory):
                audio = _database(directory).parent / self.selected["path"]
                before = audio.read_bytes()

                def replace_after_audit(path, state):
                    validate(path, state)
                    audio.write_bytes(before[:-1] + bytes([before[-1] ^ 1]))

                with (
                    patch.object(
                        creation, "validate_generation_publication", replace_after_audit
                    ),
                    self.assertRaisesRegex(AuthoringWorkbenchError, "changed"),
                ):
                    self.resume()
                self.assertEqual(list(self.destination.iterdir()), [])
                audio.write_bytes(before)

    def test_redirecting_import_or_source_to_identical_wavs_blocks_publication(self):
        validate = creation.validate_generation_publication
        targets = [(self.imported / "import.json", "leaves its owning")]
        for directory in (self.imported, self.source):
            audio = _database(directory).parent / self.selected["path"]
            targets.append((audio, "leaves its owning"))
            targets.append((audio.parent, "leaves its owning"))
            targets.append((directory, "directory changed"))
        for original, error in targets:
            with self.subTest(original=original):
                moved = self.root / "outside"

                def redirect(path, state):
                    validate(path, state)
                    original.rename(moved)
                    symlink_or_skip(original, moved, target_is_directory=moved.is_dir())

                with (
                    patch.object(creation, "validate_generation_publication", redirect),
                    self.assertRaisesRegex(AuthoringWorkbenchError, error),
                ):
                    self.resume()
                self.assertEqual(list(self.destination.iterdir()), [])
                original.unlink()
                moved.rename(original)

    def test_import_digest_and_database_both_bind_the_staged_recording(self):
        manifest = self.imported / "import.json"
        value = json.loads(manifest.read_text())
        relative = "generated-audio/" + self.other["path"]
        entry = next(item for item in value["artifacts"] if item["path"] == relative)
        entry["sha256"] = "0" * 64
        manifest.write_text(json.dumps(value))
        with self.assertRaisesRegex(
            AuthoringWorkbenchError, "changed during workspace copy"
        ):
            self.resume()
        self.assertEqual(list(self.destination.iterdir()), [])

    def test_plain_resume_and_unreferenced_wav_still_check_copied_bytes(self):
        original = creation.copy_regular_file
        archive = self.imported / "generated-audio" / "unused.wav"
        archive.write_bytes(b"archived")
        manifest = self.imported / "import.json"
        value = json.loads(manifest.read_text())
        value["artifacts"].append(
            {
                "path": "generated-audio/unused.wav",
                "sha256": sha256_file(archive),
                "role": "audio",
            }
        )
        manifest.write_text(json.dumps(value))
        for carry in (False, True):
            with self.subTest(carry=carry):

                def corrupt(source, target, **kwargs):
                    original(source, target, **kwargs)
                    if source == archive:
                        target.write_bytes(b"modified")

                with (
                    patch.object(creation, "copy_regular_file", corrupt),
                    self.assertRaisesRegex(
                        AuthoringWorkbenchError, "changed during workspace copy"
                    ),
                ):
                    if carry:
                        self.resume()
                    else:
                        create_resume_workspace(self.imported, self.destination)
                self.assertEqual(list(self.destination.iterdir()), [])


class MergedResumeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        fixture, base, repair, _ = create_outcome_merge_repair(self.root)
        self.job = fixture["job"]
        self.key = fixture["queue_id"]
        database = _database(repair.directory)
        state = generation_database.read_state(database)
        row = state["items"][self.key]
        # A full transfer requires the controls of the merged workspace.
        queue = creation.VoiceGenerationQueue.load(base.directory / "queue.jsonl")
        row.update(
            current_carry_fields(
                base.directory, queue.items[0], database.parent / row["path"]
            )
        )
        replace_generation_state(database, state)
        self.source = merge_workspace_outcomes(
            base.directory, (repair.directory,), self.root / "merged"
        ).directory
        self.database = _database(self.source)
        self.state = generation_database.read_state(self.database)
        self.row = self.state["items"][self.key]
        self.destination = self.root / "resumed"

    def resume(self):
        return create_resume_workspace(
            next((self.root / "imports").glob("legacy-*")),
            self.destination,
            story_index=self.job["story_index"],
            voice_manifest=self.job["voice_manifest"],
            backend="moss-tts",
            model="model with spaces",
            generation_profile="stable",
            narrator_character="Rhiannon",
            carry_forward_from=self.source,
            carry_forward_characters=("Rhiannon",),
        ).directory

    def test_merge_and_transfer_share_one_fresh_capture_and_recording_audit(self):
        document = json.loads((self.source / "workspace.json").read_text("utf-8"))
        audio = self.database.parent / self.row["path"]
        validate = workspace_authority._validate_workspace_outcome_merge
        with shared_workspace_state_reads():
            outer = load_stable_workspace_generation_state(self.source, document, "UI")

            def check_merge(directory, workspace, *, state=None):
                if directory == self.source:
                    captured = cached_workspace_generation_state(directory, workspace)
                    self.assertIsNot(captured[1], outer[1])
                    self.assertIs(captured[1], state)
                    self.assertEqual(captured[0].path, self.source / "queue.jsonl")
                    self.assertEqual(captured[2:], outer[2:])
                validate(directory, workspace, state=state)

            with (
                patch.object(
                    workspace_authority,
                    "_validate_workspace_outcome_merge",
                    check_merge,
                ),
                patch.object(
                    generation_database,
                    "snapshot_file",
                    wraps=generation_database.snapshot_file,
                ) as reads,
                patch.object(
                    path_safety,
                    "open_regular_candidate",
                    wraps=path_safety.open_regular_candidate,
                ) as opens,
                patch.object(
                    creation.VoiceGenerationQueue,
                    "from_bytes",
                    wraps=creation.VoiceGenerationQueue.from_bytes,
                ) as parse,
            ):
                output = self.resume()
            self.assertIs(
                cached_workspace_generation_state(self.source, document), outer
            )
        parse.assert_called_once()
        self.assertEqual(
            [call.args[0] for call in reads.call_args_list].count(self.database), 1
        )
        # Audit and stage together, then independently verify at publication.
        opened = [Path(call.args[0]) for call in opens.call_args_list]
        self.assertEqual(opened.count(audio), 2)
        for path in (self.source / "inputs/voice").iterdir():
            self.assertEqual(opened.count(path), 2, path.name)
        result = generation_database.read_state(_database(output))["items"][self.key]
        self.assertEqual(result["carry_forward"]["mode"], "full-outcome")
        self.assertEqual(result["outcome_merge"], self.row["outcome_merge"])

    def test_changed_merge_ledger_cannot_be_carried(self):
        self.row["outcome_merge"]["source_item_sha256"] = "0" * 64
        replace_generation_state(self.database, self.state)
        with self.assertRaisesRegex(
            AuthoringWorkbenchError, "outcome merge result changed"
        ):
            self.resume()
        self.assertEqual(list(self.destination.iterdir()), [])

    def test_commit_after_merge_validation_aborts_publication(self):
        validate = workspace_authority._validate_workspace_outcome_merge

        def commit(directory, workspace, *, state=None):
            validate(directory, workspace, state=state)
            if directory == self.source:
                self.row["updated_at"] = "2026-01-02T03:04:05+00:00"
                replace_generation_state(self.database, self.state)

        with (
            patch.object(
                workspace_authority, "_validate_workspace_outcome_merge", commit
            ),
            self.assertRaisesRegex(
                AuthoringWorkbenchError, "source state changed before"
            ),
        ):
            self.resume()
        self.assertEqual(list(self.destination.iterdir()), [])


class OutcomeTransferTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.destination = self.root / "merged"

    @contextmanager
    def assert_transfer(self, base, sources, selected):
        expected = {}
        transferred = {}
        for directory in (base, *sources):
            database = _database(directory)
            expected[directory / "queue.jsonl"] = (
                database.parent / ".generation-lease.json"
            )
            items = generation_database.read_state(database)["items"]
            for queue_id, row in items.items():
                if "path" not in row:
                    continue
                relative = Path(row["path"])
                wav = database.parent / relative
                expected[wav] = database.parent / ".generation-lease.json"
                if selected.get(queue_id, base) == directory:
                    transferred[wav] = relative

        acquire = path_safety.open_regular_candidate
        prepared, verified, staged = [], [], []

        def track(path, flags):
            wav = Path(path)
            if wav in expected:
                (verified if expected[wav].exists() else prepared).append(wav)
            elif wav.is_relative_to(self.destination) and wav.suffix == ".wav":
                relative = wav.relative_to(self.destination)
                if relative.parts[1] == "generated-audio":
                    staged.append(Path(*relative.parts[2:]))
            return acquire(path, flags)

        with (
            patch.object(path_safety, "open_regular_candidate", track),
            patch.object(
                StagedWavs, "_write", autospec=True, side_effect=StagedWavs._write
            ) as write,
        ):
            yield
        self.assertCountEqual(prepared, expected.keys())
        self.assertCountEqual(staged, set(transferred.values()))
        # Publication binds the whole base, including superseded recordings.
        self.assertCountEqual(
            verified,
            set(transferred)
            | {
                path
                for path in expected
                if path.is_relative_to(base) or path.name == "queue.jsonl"
            },
        )
        self.assertCountEqual(
            [call.args[1] for call in write.call_args_list], set(transferred.values())
        )

    def test_selected_repairs_are_checked_once_before_publication(self):
        fixture, base, repair, _ = create_outcome_merge_repair(self.root)
        queue_id = fixture["queue_id"]
        review_workspace_item(repair.directory, queue_id, "approved")
        with self.assert_transfer(
            base.directory, (repair.directory,), {queue_id: repair.directory}
        ):
            merge_workspace_outcomes(
                base.directory, (repair.directory,), self.destination
            )

    def test_reconciled_owners_share_writes_but_each_source_is_checked(self):
        base, sources, selection = _reconciliation(self.root)
        selected = {
            key: source for source, rows in selection["sources"].items() for key in rows
        }
        with self.assert_transfer(base, sources, selected):
            result = merge_reconciled_workspace_outcomes(
                base, sources, selection, self.destination
            )
        items = generation_database.read_state(_database(result.directory))["items"]
        self.assertEqual(
            {
                key: row["outcome_merge"]["source_workspace_id"]
                for key, row in items.items()
                if "outcome_merge" in row
            },
            {key: source.name for key, source in selected.items()},
        )

    def test_replaced_and_unselected_owners_of_shared_wav_still_need_valid_metrics(
        self,
    ):
        for bad_row in (("base", 1), ("first", 2)):
            with self.subTest(bad_row=bad_row):
                inputs = _reconciliation(self.root / bad_row[0], bad_row=bad_row)
                with self.assertRaisesRegex(
                    AuthoringWorkbenchError, "quality sample_count mismatch"
                ):
                    merge_reconciled_workspace_outcomes(*inputs, self.destination)
                self.assertFalse(list(self.destination.glob("*")))

    def test_staged_wav_is_audited_independently_of_source(self):
        inputs = _reconciliation(self.root)
        write = StagedWavs._write

        def corrupt(staged, relative, payload, label):
            write(staged, relative, b"changed", label)

        with (
            patch.object(StagedWavs, "_write", corrupt),
            self.assertRaisesRegex(AuthoringWorkbenchError, "checksum mismatch"),
        ):
            merge_reconciled_workspace_outcomes(*inputs, self.destination)
        self.assertFalse(list(self.destination.iterdir()))

    def test_ledger_digest_must_match_the_audited_recording(self):
        inputs = _reconciliation(self.root)
        merged = merge_reconciled_workspace_outcomes(
            *inputs, self.destination
        ).directory
        doc = json.loads((merged / "workspace.json").read_text("utf-8"))
        state = generation_database.read_state(_database(merged))
        item = doc["outcome_merge"]["items"][0]
        row = state["items"][item["queue_id"]]
        item["audio_sha256"] = row["outcome_merge"]["audio_sha256"] = "0" * 64
        with self.assertRaisesRegex(
            AuthoringWorkbenchError, "outcome merge WAV changed"
        ):
            workspace_authority._validate_workspace_outcome_merge(
                merged, doc, state=state
            )

    def test_invalid_selection_cannot_silently_drop_a_nonterminal_row(self):
        base, sources, selection = _reconciliation(self.root)
        first = selection["sources"][sources[0]]
        pending = list(generation_database.read_state(_database(sources[0]))["items"])[
            -1
        ]
        first[pending] = next(iter(first.values()))
        with self.assertRaisesRegex(
            AuthoringWorkbenchError, "terminal source is stale"
        ):
            merge_reconciled_workspace_outcomes(
                base, sources, selection, self.destination
            )
        self.assertFalse(list(self.destination.iterdir()))

    def test_replacing_every_owner_does_not_hide_a_base_path_collision(self):
        base, sources, selection = _reconciliation(self.root)
        db = _database(base)
        state = generation_database.read_state(db)
        first, second, *_ = state["items"].values()
        (db.parent / first["path"]).rename(db.parent / "shared.wav")
        first["path"] = second["path"] = "shared.wav"
        replace_generation_state(db, state)
        selection["base"]["state_sha256"] = sha256_file(db)
        with self.assertRaisesRegex(AuthoringWorkbenchError, "path collides"):
            merge_reconciled_workspace_outcomes(
                base, sources, selection, self.destination
            )
        self.assertFalse(list(self.destination.iterdir()))

    def test_failed_base_recording_is_bound_even_if_replaced(self):
        base, sources, selection = _reconciliation(self.root)
        db = _database(base)
        state = generation_database.read_state(db)
        queue_id = next(iter(selection["sources"][sources[1]]))
        row = state["items"][queue_id]
        row.update(status="failed")
        row.pop("review_status")
        row.pop("quality")
        row.pop("speech_quality")
        replace_generation_state(db, state)
        selection["base"]["state_sha256"] = sha256_file(db)
        wav = db.parent / row["path"]
        original = wav.read_bytes()
        wav.write_bytes(b"bad")
        with self.assertRaisesRegex(AuthoringWorkbenchError, "changed"):
            merge_reconciled_workspace_outcomes(
                base, sources, selection, self.destination
            )
        wav.write_bytes(original)
        acquire = path_safety.open_regular_candidate

        def swap(path, flags):
            if Path(path) == wav and (db.parent / ".generation-lease.json").exists():
                wav.write_bytes(b"bad")
            return acquire(path, flags)

        with (
            patch.object(path_safety, "open_regular_candidate", swap),
            self.assertRaisesRegex(AuthoringWorkbenchError, "changed before"),
        ):
            merge_reconciled_workspace_outcomes(
                base, sources, selection, self.destination
            )
        self.assertFalse(list(self.destination.iterdir()))

    def test_merge_binds_the_rejection_catalog_of_a_secondary_source(self):
        fixture, base, repair, _ = create_outcome_merge_repair(self.root)
        review_workspace_item(repair.directory, fixture["queue_id"], "rejected")
        source = create_reviewed_rejection_fallback_workspace(
            repair.directory, self.root / "fallback"
        ).directory
        reference = source / "inputs/voice/rhiannon.wav"
        acquire = path_safety.open_regular_candidate
        lease = _database(source).parent / ".generation-lease.json"

        def swap(path, flags):
            if Path(path) == base.directory / "workspace.json" and lease.exists():
                reference.write_bytes(b"changed")
            return acquire(path, flags)

        with (
            patch.object(path_safety, "open_regular_candidate", swap),
            self.assertRaisesRegex(AuthoringWorkbenchError, "changed before"),
        ):
            merge_workspace_outcomes(base.directory, (source,), self.destination)
        self.assertEqual(reference.read_bytes(), b"changed")
        self.assertFalse(list(self.destination.iterdir()))

    def test_source_queue_change_after_capture_aborts_publication(self):
        base, sources, selection = _reconciliation(self.root)
        queue = sources[1] / "queue.jsonl"
        payload = queue.read_bytes()
        acquire = path_safety.open_regular_candidate

        def swap(path, flags):
            if Path(path) == _database(sources[1]):
                queue.write_bytes(b" " + payload)
            return acquire(path, flags)

        with (
            patch.object(path_safety, "open_regular_candidate", swap),
            self.assertRaisesRegex(AuthoringWorkbenchError, "changed before"),
        ):
            merge_reconciled_workspace_outcomes(
                base, sources, selection, self.destination
            )
        self.assertFalse(list(self.destination.iterdir()))

    def test_source_link_cannot_be_redirected_after_capture(self):
        base, sources, selection = _reconciliation(self.root)
        source = sources[1]
        db = _database(source)
        queue_id = next(iter(selection["sources"][source]))
        wav = db.parent / generation_database.read_state(db)["items"][queue_id]["path"]
        original = wav.rename(db.parent / "original.wav")
        other = db.parent / "other.wav"
        other.write_bytes(b"bad")
        symlink_or_skip(wav, original)
        acquire = path_safety.open_regular_candidate

        def redirect(path, flags):
            if (
                Path(path) == base / "workspace.json"
                and (db.parent / ".generation-lease.json").exists()
            ):
                wav.unlink()
                symlink_or_skip(wav, other)
            return acquire(path, flags)

        with (
            patch.object(path_safety, "open_regular_candidate", redirect),
            self.assertRaisesRegex(AuthoringWorkbenchError, "changed before"),
        ):
            merge_reconciled_workspace_outcomes(
                base, sources, selection, self.destination
            )
        self.assertFalse(list(self.destination.iterdir()))

    def test_second_source_swap_aborts_publication_even_for_a_shared_output(self):
        inputs = _reconciliation(self.root)
        _, (_, second), selection = inputs
        output = _database(second).parent
        queue_id = next(iter(selection["sources"][second]))
        row = generation_database.read_state(_database(second))["items"][queue_id]
        wav = output / row["path"]
        original = wav.read_bytes()
        acquire = path_safety.open_regular_candidate

        def swap(path, flags):
            if Path(path) == wav and (output / ".generation-lease.json").exists():
                wav.write_bytes(b"changed")
            return acquire(path, flags)

        with (
            patch.object(path_safety, "open_regular_candidate", swap),
            self.assertRaisesRegex(AuthoringWorkbenchError, "changed before"),
        ):
            merge_reconciled_workspace_outcomes(*inputs, self.destination)
        self.assertFalse(list(self.destination.glob("*")))
        self.assertFalse(list(self.root.rglob(".generation-lease.json")))

        wav.write_bytes(original)
        published = merge_reconciled_workspace_outcomes(*inputs, self.destination)
        wav.write_bytes(b"changed")
        with self.assertRaisesRegex(AuthoringWorkbenchError, "checksum mismatch"):
            merge_reconciled_workspace_outcomes(*inputs, self.destination)
        self.assertEqual(list(self.destination.iterdir()), [published.directory])
