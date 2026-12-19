import io
import json
import os
import stat
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
)

from tests.authoring_fixtures import (
    create_carry_source_workspace,
    tree_hashes,
    write_legacy_fixture,
)
from tests.generation_state_fixtures import replace_generation_state
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from vntts import generation_database, path_safety
from vntts.authoring import legacy_import as legacy_module
from vntts.authoring.cli import main
from vntts.authoring.legacy_import import (
    IMPORT_SCHEMA,
    LegacyAuthoringImportError,
    discover_legacy_jobs,
    import_legacy_job,
    import_standalone_generation,
    inspect_standalone_generation,
)
from vntts.directory_publication import AtomicPublicationError


class LegacyAuthoringImportTest(unittest.TestCase):
    def test_recording_is_checked_once_before_copy_and_once_at_publication(self):
        for documents in ("both", "state", "manifest"):
            with self.subTest(documents=documents), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                fixture = write_legacy_fixture(root)
                if documents != "both":
                    fixture["manifest" if documents == "state" else "state"].unlink()
                audio = fixture["wav"]
                queue, output = fixture["queue"], fixture["state"].parent
                acquire = path_safety.open_regular_candidate
                direct = io.open
                reads = []

                def track(path, flags):
                    if Path(path).suffix == ".wav":
                        reads.append(Path(path))
                    return acquire(path, flags)

                def track_direct(path, mode="r", *args, **kwargs):
                    if path == audio and "r" in mode:
                        self.fail("WAV read bypassed regular-file admission")
                    return direct(path, mode, *args, **kwargs)

                with (
                    patch.object(path_safety, "open_regular_candidate", track),
                    patch.object(io, "open", track_direct),
                ):
                    with patch.object(
                        legacy_module,
                        "_load_json_optional",
                        wraps=legacy_module._load_json_optional,
                    ) as fallback:
                        discover_legacy_jobs(fixture["jobs"])
                    self.assertNotIn(
                        (fixture["job_directory"] / "job.json",),
                        [call.args for call in fallback.call_args_list],
                    )
                    self.assertEqual(reads, [audio, audio])
                    reads.clear()
                    inspect_standalone_generation(queue, output)
                    self.assertEqual(reads, [audio, audio])
                    for importer, args in (
                        (import_legacy_job, (fixture["job_directory"],)),
                        (import_standalone_generation, (queue, output)),
                    ):
                        destination = root / importer.__name__
                        reads.clear()
                        first = importer(*args, destination)
                        # Source audit, copy, check of staged bytes, final source check.
                        self.assertEqual(reads[:2], [audio, audio])
                        self.assertTrue(reads[2].is_relative_to(destination))
                        self.assertEqual(reads[3:], [audio])
                        reads.clear()
                        repeated = importer(*args, destination)
                        copied = (
                            first.destination
                            / "generated-audio"
                            / audio.relative_to(output)
                        )
                        self.assertFalse(repeated.created)
                        self.assertEqual(reads, [audio, copied, audio])
                self.assertEqual(copied.read_bytes(), audio.read_bytes())

    def test_shared_recording_audits_each_owners_quality_from_one_capture(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            fixture, _, _ = create_carry_source_workspace(root, item_count=2)
            state = generation_database.read_state(fixture["state"])
            first, second = state["items"].values()
            second["path"] = first["path"]
            replace_generation_state(fixture["state"], state)
            with patch.object(
                legacy_module,
                "capture_generated_wav",
                wraps=legacy_module.capture_generated_wav,
            ) as capture:
                result = import_legacy_job(fixture["job_directory"], root / "new")
            capture.assert_called_once()
            copied = result.destination / "generated-audio"
            self.assertEqual(
                generation_database.read_state(copied / "generation-state.sqlite3"),
                state,
            )
            self.assertEqual(
                (copied / first["path"]).read_bytes(), fixture["wav"].read_bytes()
            )
            second["quality"]["sample_count"] += 1
            replace_generation_state(fixture["state"], state)
            with self.assertRaisesRegex(LegacyAuthoringImportError, "quality"):
                inspect_standalone_generation(fixture["queue"], fixture["state"].parent)

    def test_manifest_must_match_each_path_even_if_state_has_the_same_digest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            manifest = fixture["manifest"]
            document = json.loads(manifest.read_text())
            entry = document["entries"][0]
            digest = entry["audio_sha256"]
            entry["audio_sha256"] = "0" * 64
            manifest.write_text(json.dumps(document))
            with self.assertRaisesRegex(
                LegacyAuthoringImportError, "missing or modified"
            ):
                import_legacy_job(fixture["job_directory"], root / "new")
            entry.update(audio_sha256=digest, audio="audio/other.wav")
            manifest.write_text(json.dumps(document))
            other = manifest.parent / entry["audio"]
            other.write_bytes(b"modified")
            with self.assertRaisesRegex(
                LegacyAuthoringImportError, "missing or modified"
            ):
                inspect_standalone_generation(fixture["queue"], manifest.parent)
            other.write_bytes(fixture["wav"].read_bytes())
            result = import_standalone_generation(
                fixture["queue"], manifest.parent, root / "new"
            )
            self.assertEqual(
                result.manifest["summary"]["generated_manifest_state"], "stale"
            )
            self.assertEqual(
                (result.destination / "generated-audio/audio/other.wav").read_bytes(),
                other.read_bytes(),
            )

    def test_changed_wav_copy_is_rejected_even_when_original_stays_intact(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            fixture = write_legacy_fixture(root)
            original = legacy_module.copy_regular_file

            def damage_copy(source, destination, **kwargs):
                original(source, destination, **kwargs)
                if source == fixture["wav"]:
                    destination.write_bytes(b"wrong copy")

            with (
                patch.object(legacy_module, "copy_regular_file", damage_copy),
                self.assertRaisesRegex(
                    LegacyAuthoringImportError, "Copied artifact changed"
                ),
            ):
                import_standalone_generation(
                    fixture["queue"], fixture["state"].parent, root / "imports"
                )
            self.assertEqual(list((root / "imports").iterdir()), [])

    def test_existing_import_and_inspection_recheck_source_after_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            fixture = write_legacy_fixture(root)
            job = fixture["job_directory"]
            imported = import_legacy_job(job, root / "imports").destination
            before = tree_hashes(imported)
            source = fixture["wav"]
            original = source.read_bytes()
            validate = legacy_module._validate_generated_manifest

            def replace_after_manifest(*args, **kwargs):
                result = validate(*args, **kwargs)
                source.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
                return result

            with patch.object(
                legacy_module, "_validate_generated_manifest", replace_after_manifest
            ):
                for operation, args in (
                    (import_legacy_job, (job, root / "imports")),
                    (
                        inspect_standalone_generation,
                        (fixture["queue"], fixture["state"].parent),
                    ),
                ):
                    source.write_bytes(original)
                    with self.assertRaisesRegex(
                        LegacyAuthoringImportError, "retry when idle"
                    ):
                        operation(*args)
            self.assertEqual(tree_hashes(imported), before)

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_public_hash_acquisitions_refuse_fifo_clean_up_and_recover(self):
        for importer in (import_legacy_job, import_standalone_generation):
            for phase in ("initial", "prepublication"):
                with (
                    self.subTest(importer=importer.__name__, phase=phase),
                    TemporaryDirectory() as directory,
                ):
                    root = Path(directory).resolve()
                    fixture = write_legacy_fixture(root)
                    arguments = (
                        (fixture["job_directory"],)
                        if importer is import_legacy_job
                        else (fixture["queue"], fixture["state"].parent)
                    )
                    source = fixture["queue"]
                    destination = root / "app-data"
                    before = tree_hashes(root)
                    original = legacy_module.sha256_file
                    refused = []

                    def checksum(path):
                        staged_manifest = any(destination.glob(".*/import.json"))
                        if Path(path) != source or (
                            phase == "prepublication" and not staged_manifest
                        ):
                            return original(path)
                        self.assertEqual(staged_manifest, phase == "prepublication")
                        gate: RegularFileGate = {"path": source, "armed": True}
                        with (
                            swap_at_acquisition(self, gate),
                            self.assertRaisesRegex(OSError, "regular file") as caught,
                        ):
                            original(path)
                        refused.append(caught.exception)
                        raise caught.exception

                    with (
                        patch.object(legacy_module, "sha256_file", checksum),
                        self.assertRaisesRegex(
                            LegacyAuthoringImportError, "regular file"
                        ) as caught,
                    ):
                        importer(*arguments, destination)
                    self.assertEqual(len(refused), 1)
                    self.assertIs(caught.exception.__cause__, refused[0])
                    self.assertEqual(tree_hashes(root), before)
                    if destination.exists():
                        self.assertEqual(list(destination.iterdir()), [])
                    recovered = importer(*arguments, destination)
                    artifact = next(
                        item
                        for item in recovered.manifest["artifacts"]
                        if Path(item["source_path"]) == source
                    )
                    self.assertEqual(
                        (recovered.destination / artifact["path"]).read_bytes(),
                        source.read_bytes(),
                    )
                    recovered_tree = tree_hashes(root)
                    repeated = importer(*arguments, destination)
                    self.assertTrue(recovered.created)
                    self.assertFalse(repeated.created)
                    self.assertEqual(repeated.destination, recovered.destination)
                    self.assertEqual(repeated.manifest, recovered.manifest)
                    self.assertEqual(tree_hashes(root), recovered_tree)

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_public_copy_sources_refuse_swapped_acquisition_and_recover(self):
        for importer in (import_legacy_job, import_standalone_generation):
            for source_name in ("queue", "wav"):
                with (
                    self.subTest(importer=importer.__name__, source=source_name),
                    TemporaryDirectory() as directory,
                ):
                    root = Path(directory).resolve()
                    fixture = write_legacy_fixture(root)
                    arguments = (
                        (fixture["job_directory"],)
                        if importer is import_legacy_job
                        else (fixture["queue"], fixture["state"].parent)
                    )
                    source = fixture[source_name]
                    destination = root / "app-data"
                    before = tree_hashes(root)
                    original_copy = legacy_module.copy_regular_file
                    refused = []

                    def copy(path, target, **kwargs):
                        if Path(path) != source:
                            return original_copy(path, target, **kwargs)
                        gate: RegularFileGate = {"path": source, "armed": True}
                        with (
                            swap_at_acquisition(self, gate),
                            self.assertRaisesRegex(OSError, "regular file") as caught,
                        ):
                            original_copy(path, target, **kwargs)
                        self.assertFalse(Path(target).exists())
                        refused.append(caught.exception)
                        raise caught.exception

                    with (
                        patch.object(legacy_module, "copy_regular_file", copy),
                        self.assertRaisesRegex(
                            LegacyAuthoringImportError, "regular file"
                        ) as caught,
                    ):
                        importer(*arguments, destination)
                    self.assertEqual(len(refused), 1)
                    self.assertIs(caught.exception.__cause__, refused[0])
                    self.assertEqual(tree_hashes(root), before)
                    self.assertEqual(list(destination.iterdir()), [])
                    recovered = importer(*arguments, destination)
                    recovered_tree = tree_hashes(root)
                    repeated = importer(*arguments, destination)
                    self.assertTrue(recovered.created)
                    self.assertFalse(repeated.created)
                    self.assertEqual(repeated.destination, recovered.destination)
                    self.assertEqual(repeated.manifest, recovered.manifest)
                    self.assertEqual(tree_hashes(root), recovered_tree)
                    artifact = next(
                        item
                        for item in recovered.manifest["artifacts"]
                        if Path(item["source_path"]) == source
                    )
                    self.assertEqual(
                        (recovered.destination / artifact["path"]).read_bytes(),
                        source.read_bytes(),
                    )

    def test_public_imports_preserve_copied_artifact_mode_and_mtime(self):
        for importer in (import_legacy_job, import_standalone_generation):
            with (
                self.subTest(importer=importer.__name__),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory).resolve()
                fixture = write_legacy_fixture(root / "source")
                sources = (
                    fixture["job_directory"] / "job.json",
                    fixture["queue"],
                    fixture["state"],
                    fixture["manifest"],
                    fixture["wav"],
                )
                for source in sources:
                    source.chmod(0o600)
                    os.utime(source, ns=(1_650_000_000_000_000_000,) * 2)
                metadata = {
                    source: (
                        stat.S_IMODE(source.stat().st_mode),
                        source.stat().st_mtime_ns,
                    )
                    for source in sources
                }
                before = tree_hashes(root / "source")
                arguments = (
                    (fixture["job_directory"],)
                    if importer is import_legacy_job
                    else (fixture["queue"], fixture["state"].parent)
                )
                result = importer(*arguments, root / "app-data")
                self.assertTrue(result.created)
                for artifact in result.manifest["artifacts"]:
                    original = Path(artifact["source_path"])
                    target = result.destination / artifact["path"]
                    for path in (original, target):
                        self.assertEqual(
                            (
                                stat.S_IMODE(path.stat().st_mode),
                                path.stat().st_mtime_ns,
                            ),
                            metadata[original],
                        )
                    self.assertEqual(target.read_bytes(), original.read_bytes())
                self.assertEqual(tree_hashes(root / "source"), before)

    def test_final_inspection_read_failure_is_a_domain_error_and_discovery_diagnostic(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            before = tree_hashes(root)
            failure = PermissionError("Final legacy source read was blocked")
            original_check = legacy_module._verify_source_controls_unchanged

            def fail_final_read(plan):
                with patch.object(legacy_module, "sha256_file", side_effect=failure):
                    return original_check(plan)

            with patch.object(
                legacy_module,
                "_verify_source_controls_unchanged",
                side_effect=fail_final_read,
            ):
                with self.assertRaises(LegacyAuthoringImportError) as caught:
                    inspect_standalone_generation(
                        fixture["queue"], fixture["state"].parent
                    )
                self.assertIs(caught.exception.__cause__, failure)
                candidates = discover_legacy_jobs(fixture["job_directory"].parent)
                selected = next(
                    item
                    for item in candidates
                    if item.job_directory.resolve()
                    == fixture["job_directory"].resolve()
                )
                self.assertIn(str(failure), selected.compatibility_error)
                stdout, stderr = io.StringIO(), io.StringIO()
                with (
                    redirect_stdout(stdout),
                    redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as exited,
                ):
                    main(
                        [
                            "inspect-standalone",
                            "--queue",
                            str(fixture["queue"]),
                            "--output",
                            str(fixture["state"].parent),
                        ]
                    )
                self.assertEqual(exited.exception.code, 2)
                self.assertIn(str(failure), stderr.getvalue())
                self.assertEqual(stdout.getvalue(), "")
            self.assertEqual(tree_hashes(root), before)

    def test_initial_standalone_read_failure_preserves_cause_cli_and_discovery_error(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            before = tree_hashes(root)
            failure = PermissionError("Initial standalone source read was blocked")
            with patch.object(legacy_module, "sha256_file", side_effect=failure):
                with self.assertRaises(LegacyAuthoringImportError) as caught:
                    inspect_standalone_generation(
                        fixture["queue"], fixture["state"].parent
                    )
                self.assertIs(caught.exception.__cause__, failure)
                candidates = discover_legacy_jobs(fixture["jobs"])
                selected = next(
                    item
                    for item in candidates
                    if item.job_directory.resolve()
                    == fixture["job_directory"].resolve()
                )
                self.assertFalse(selected.compatible)
                self.assertIn(str(failure), selected.compatibility_error)
                stdout, stderr = io.StringIO(), io.StringIO()
                with (
                    redirect_stdout(stdout),
                    redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as exited,
                ):
                    main(
                        [
                            "inspect-standalone",
                            "--queue",
                            str(fixture["queue"]),
                            "--output",
                            str(fixture["state"].parent),
                        ]
                    )
                self.assertEqual(exited.exception.code, 2)
                self.assertIn(str(failure), stderr.getvalue())
                self.assertEqual(stdout.getvalue(), "")
            self.assertEqual(tree_hashes(root), before)

    def test_atomic_publication_failure_is_translated_and_cleans_staging(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            for importer, arguments in (
                (import_legacy_job, (fixture["job_directory"],)),
                (
                    import_standalone_generation,
                    (fixture["queue"], fixture["state"].parent),
                ),
            ):
                with self.subTest(importer=importer.__name__):
                    failure = AtomicPublicationError("Atomic publication unavailable")
                    with (
                        patch.object(
                            legacy_module,
                            "rename_directory_no_replace",
                            side_effect=failure,
                        ),
                        self.assertRaisesRegex(
                            LegacyAuthoringImportError, "Atomic publication unavailable"
                        ) as caught,
                    ):
                        importer(*arguments, root / "app-data")
                    self.assertIs(caught.exception.__cause__, failure)
                    self.assertEqual(list((root / "app-data").iterdir()), [])

    def test_optional_metadata_ignores_invalid_encoding(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.json"
            path.write_bytes(b"\xff")
            for load in (
                legacy_module._load_json_optional,
                legacy_module._load_jsonl_metadata_optional,
            ):
                with self.subTest(reader=load.__name__):
                    self.assertEqual(load(path), {})

    def test_preserves_validated_source_job_timestamps(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)

            result = import_legacy_job(fixture["job_directory"], root / "app-data")

        self.assertEqual(
            result.manifest["legacy_job"]["created_at"],
            "2026-08-16T16:00:00+00:00",
        )
        self.assertEqual(
            result.manifest["legacy_job"]["updated_at"],
            "2026-08-16T17:00:00+00:00",
        )

    def test_optional_source_job_update_timestamp_is_strict_and_backward_compatible(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root / "missing")
            job_path = fixture["job_directory"] / "job.json"
            job = json.loads(job_path.read_text(encoding="utf-8"))
            job.pop("updated_at")
            job_path.write_text(json.dumps(job, sort_keys=True), encoding="utf-8")

            result = import_legacy_job(
                fixture["job_directory"], root / "missing-app-data"
            )

            invalid = write_legacy_fixture(root / "invalid")
            invalid_path = invalid["job_directory"] / "job.json"
            invalid_job = json.loads(invalid_path.read_text(encoding="utf-8"))
            invalid_job["updated_at"] = "2026-08-16T17:00:00"
            invalid_path.write_text(
                json.dumps(invalid_job, sort_keys=True), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                LegacyAuthoringImportError, "updated_at must include a timezone"
            ):
                import_legacy_job(invalid["job_directory"], root / "invalid-app-data")

            reversed_fixture = write_legacy_fixture(root / "reversed")
            reversed_path = reversed_fixture["job_directory"] / "job.json"
            reversed_job = json.loads(reversed_path.read_text(encoding="utf-8"))
            reversed_job["updated_at"] = "2026-08-16T15:59:59+00:00"
            reversed_path.write_text(
                json.dumps(reversed_job, sort_keys=True), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                LegacyAuthoringImportError, "must not precede created_at"
            ):
                import_legacy_job(
                    reversed_fixture["job_directory"], root / "reversed-app-data"
                )

        self.assertNotIn("updated_at", result.manifest["legacy_job"])

    def test_version_one_import_without_job_timestamps_remains_idempotent(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            first = import_legacy_job(fixture["job_directory"], root / "app-data")
            manifest_path = first.destination / "import.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["schema_version"] = 1
            manifest["legacy_job"].pop("created_at")
            manifest["legacy_job"].pop("updated_at")
            manifest_path.write_text(
                json.dumps(manifest, sort_keys=True), encoding="utf-8"
            )

            second = import_legacy_job(fixture["job_directory"], root / "app-data")

        self.assertFalse(second.created)
        self.assertEqual(second.manifest["schema_version"], 1)
        self.assertNotIn("created_at", second.manifest["legacy_job"])

    def test_malformed_existing_import_versions_are_skipped_or_rejected(self):
        for version in (True, 1.0, [], {}):
            with self.subTest(version=version), TemporaryDirectory() as directory:
                root = Path(directory)
                fixture = write_legacy_fixture(root)
                unrelated = root / "app-data" / "unrelated"
                unrelated.mkdir(parents=True)
                (unrelated / "import.json").write_text(
                    json.dumps({"schema": IMPORT_SCHEMA, "schema_version": version}),
                    encoding="utf-8",
                )

                imported = import_legacy_job(
                    fixture["job_directory"], root / "app-data"
                )
                manifest_path = imported.destination / "import.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["schema_version"] = version
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

                with self.assertRaisesRegex(
                    LegacyAuthoringImportError, "unsupported manifest"
                ):
                    import_legacy_job(fixture["job_directory"], root / "app-data")

    def test_job_and_state_schema_versions_require_exact_integer(self):
        for artifact in ("job", "state"):
            for version in (True, 1.0, [], {}, None, "1"):
                with (
                    self.subTest(artifact=artifact, version=version),
                    TemporaryDirectory() as directory,
                ):
                    root = Path(directory)
                    fixture = write_legacy_fixture(root)
                    path = (
                        fixture["job_directory"] / "job.json"
                        if artifact == "job"
                        else fixture["state"]
                    )
                    document = (
                        json.loads(path.read_text(encoding="utf-8"))
                        if artifact == "job"
                        else generation_database.read_state(path)
                    )
                    document["schema_version"] = version
                    if artifact == "job":
                        path.write_text(json.dumps(document), encoding="utf-8")
                    else:
                        replace_generation_state(path, document)
                    original = path.read_bytes()

                    with self.assertRaisesRegex(
                        LegacyAuthoringImportError, "Unsupported"
                    ):
                        import_legacy_job(fixture["job_directory"], root / "app-data")

                    self.assertEqual(path.read_bytes(), original)
                    self.assertFalse((root / "app-data").exists())

    def test_reimport_rejects_forged_manifest_inventory_and_identity(self):
        for mutation in ("artifacts", "identity", "summary"):
            with self.subTest(mutation=mutation), TemporaryDirectory() as directory:
                root = Path(directory)
                fixture = write_legacy_fixture(root)
                first = import_legacy_job(fixture["job_directory"], root / "app-data")
                manifest_path = first.destination / "import.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if mutation == "artifacts":
                    manifest["artifacts"] = []
                elif mutation == "identity":
                    manifest["identities"][0]["review_status"] = "rejected"
                else:
                    manifest["summary"]["generated_items"] = 0
                manifest_path.write_text(
                    json.dumps(manifest, sort_keys=True), encoding="utf-8"
                )

                with self.assertRaisesRegex(
                    LegacyAuthoringImportError, "manifest was modified"
                ):
                    import_legacy_job(fixture["job_directory"], root / "app-data")

    def test_active_state_change_after_import_is_not_idempotent(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            first = import_legacy_job(fixture["job_directory"], root / "app-data")
            imported_state = (
                first.destination / "generated-audio/generation-state.sqlite3"
            )
            imported_hash = sha256_file(imported_state)
            state = generation_database.read_state(fixture["state"])
            state["active"]["last_error"] = "new crash diagnostic"
            replace_generation_state(fixture["state"], state)

            with self.assertRaisesRegex(LegacyAuthoringImportError, "source changed"):
                import_legacy_job(fixture["job_directory"], root / "app-data")

            self.assertEqual(sha256_file(imported_state), imported_hash)

    def test_queue_record_extensions_participate_in_cross_import_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first_fixture = write_legacy_fixture(root / "first")
            second_fixture = write_legacy_fixture(root / "second")
            rows = [
                json.loads(line)
                for line in second_fixture["queue"]
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            rows[1]["voice_character"] = "Different Voice"
            second_fixture["queue"].write_text(
                "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
                encoding="utf-8",
            )
            queue_hash = sha256_file(second_fixture["queue"])
            state = generation_database.read_state(second_fixture["state"])
            state["queue_sha256"] = queue_hash
            replace_generation_state(second_fixture["state"], state)
            manifest = json.loads(
                second_fixture["manifest"].read_text(encoding="utf-8")
            )
            manifest["source_queue_sha256"] = queue_hash
            second_fixture["manifest"].write_text(
                json.dumps(manifest, sort_keys=True), encoding="utf-8"
            )
            import_legacy_job(first_fixture["job_directory"], root / "app-data")

            with self.assertRaisesRegex(LegacyAuthoringImportError, "conflicts"):
                import_legacy_job(second_fixture["job_directory"], root / "app-data")

    def test_queue_extension_utf8_admission_preserves_job_and_standalone_sources(self):
        for importer in (import_legacy_job, import_standalone_generation):
            for label in ("\ud800", "сохранить 音声"):
                with (
                    self.subTest(importer=importer.__name__, label=label),
                    TemporaryDirectory() as directory,
                ):
                    root = Path(directory)
                    fixture = write_legacy_fixture(root)
                    rows = [
                        json.loads(line)
                        for line in fixture["queue"]
                        .read_text(encoding="utf-8")
                        .splitlines()
                    ]
                    rows[1]["provider_extension"]["label"] = label
                    fixture["queue"].write_text(
                        "\n".join(json.dumps(row, sort_keys=True) for row in rows)
                        + "\n",
                        encoding="utf-8",
                    )
                    queue_hash = sha256_file(fixture["queue"])
                    for name, field in (
                        ("state", "queue_sha256"),
                        ("manifest", "source_queue_sha256"),
                    ):
                        document = (
                            generation_database.read_state(fixture[name])
                            if name == "state"
                            else json.loads(fixture[name].read_text(encoding="utf-8"))
                        )
                        document[field] = queue_hash
                        if name == "state":
                            replace_generation_state(fixture[name], document)
                        else:
                            fixture[name].write_text(
                                json.dumps(document, sort_keys=True), encoding="utf-8"
                            )
                    arguments = (
                        (fixture["job_directory"],)
                        if importer is import_legacy_job
                        else (fixture["queue"], fixture["state"].parent)
                    )
                    destination = root / "app-data"
                    destination.mkdir()
                    (destination / "keep.txt").write_text("keep", encoding="utf-8")
                    before = tree_hashes(root)
                    if label == "\ud800":
                        with self.assertRaisesRegex(
                            LegacyAuthoringImportError, "invalid UTF-8 text"
                        ) as caught:
                            importer(*arguments, destination)
                        self.assertIsInstance(
                            caught.exception.__cause__, UnicodeEncodeError
                        )
                        self.assertIn(fixture["queue_id"], str(caught.exception))
                        self.assertEqual(tree_hashes(root), before)
                        self.assertEqual(
                            list(destination.iterdir()), [destination / "keep.txt"]
                        )
                    else:
                        imported = importer(*arguments, destination)
                        repeated = importer(*arguments, destination)
                        self.assertTrue(imported.created)
                        self.assertFalse(repeated.created)
                        self.assertEqual(
                            (imported.destination / "queue.jsonl").read_bytes(),
                            fixture["queue"].read_bytes(),
                        )
                        self.assertEqual(
                            {
                                path: digest
                                for path, digest in tree_hashes(root).items()
                                if not path.startswith("app-data/")
                            },
                            {
                                path: digest
                                for path, digest in before.items()
                                if not path.startswith("app-data/")
                            },
                        )
                        self.assertEqual((destination / "keep.txt").read_text(), "keep")

    def test_active_job_and_source_mutation_during_copy_are_deferred(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            job_path = fixture["job_directory"] / "job.json"
            job = json.loads(job_path.read_text(encoding="utf-8"))
            job["status"] = "running"
            job["pid"] = os.getpid()
            job_path.write_text(json.dumps(job, sort_keys=True), encoding="utf-8")
            with self.assertRaisesRegex(LegacyAuthoringImportError, "active"):
                import_legacy_job(fixture["job_directory"], root / "app-data")

            job["status"] = "complete"
            job["pid"] = None
            job_path.write_text(json.dumps(job, sort_keys=True), encoding="utf-8")
            original_copy = legacy_module.copy_regular_file
            mutated = False

            def mutate_after_queue_copy(source, destination, **kwargs):
                nonlocal mutated
                result = original_copy(source, destination, **kwargs)
                if Path(source).resolve() == fixture["queue"].resolve() and not mutated:
                    state = generation_database.read_state(fixture["state"])
                    state["active"]["updated_at"] = "2026-08-16T17:00:02+00:00"
                    replace_generation_state(fixture["state"], state)
                    mutated = True
                return result

            with (
                patch(
                    "vntts.authoring.legacy_import.copy_regular_file",
                    side_effect=mutate_after_queue_copy,
                ),
                self.assertRaisesRegex(LegacyAuthoringImportError, "retry when idle"),
            ):
                import_legacy_job(fixture["job_directory"], root / "app-data")

            self.assertEqual(list((root / "app-data").iterdir()), [])

    def test_running_job_with_proven_dead_pid_imports_as_interrupted_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            job_path = fixture["job_directory"] / "job.json"
            job = json.loads(job_path.read_text(encoding="utf-8"))
            job["status"] = "running"
            job["pid"] = 2_147_483_647
            job_path.write_text(json.dumps(job, sort_keys=True), encoding="utf-8")

            with patch(
                "vntts.authoring.legacy_import.inspect_process_status",
                return_value="dead",
            ):
                candidate = next(
                    item
                    for item in discover_legacy_jobs(fixture["jobs"])
                    if item.kind == "pregeneration-job"
                )
                result = import_legacy_job(fixture["job_directory"], root / "app-data")

        self.assertTrue(candidate.compatible)
        self.assertEqual(candidate.status, "interrupted")
        self.assertTrue(candidate.diagnostics)
        self.assertTrue(result.created)
        self.assertEqual(result.manifest["legacy_job"]["status"], "running")
        self.assertEqual(
            result.manifest["legacy_job"]["snapshot_status"], "interrupted"
        )
        self.assertTrue(result.manifest["source"]["diagnostics"])

    def test_running_job_with_unknown_pid_fails_closed(self):
        for pid in (None, "bad", 2_147_483_647):
            with self.subTest(pid=pid), TemporaryDirectory() as directory:
                root = Path(directory)
                fixture = write_legacy_fixture(root)
                job_path = fixture["job_directory"] / "job.json"
                job = json.loads(job_path.read_text(encoding="utf-8"))
                job["status"] = "running"
                job["pid"] = pid
                job_path.write_text(json.dumps(job, sort_keys=True), encoding="utf-8")
                context = patch(
                    "vntts.authoring.legacy_import.inspect_process_status",
                    return_value="unknown",
                )

                with (
                    context,
                    self.assertRaisesRegex(
                        LegacyAuthoringImportError,
                        "missing, invalid, or cannot be inspected",
                    ),
                ):
                    import_legacy_job(fixture["job_directory"], root / "app-data")

                self.assertFalse((root / "app-data").exists())

    def test_generated_wav_mutation_during_copy_aborts_before_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            original_copy = legacy_module.copy_regular_file
            mutated = False

            def mutate_after_wav_copy(source, destination, **kwargs):
                nonlocal mutated
                result = original_copy(source, destination, **kwargs)
                if Path(source).resolve() == fixture["wav"].resolve() and not mutated:
                    fixture["wav"].write_bytes(b"changed after copy")
                    mutated = True
                return result

            with (
                patch(
                    "vntts.authoring.legacy_import.copy_regular_file",
                    side_effect=mutate_after_wav_copy,
                ),
                self.assertRaisesRegex(LegacyAuthoringImportError, "retry when idle"),
            ):
                import_legacy_job(fixture["job_directory"], root / "app-data")

            self.assertEqual(list((root / "app-data").iterdir()), [])

    def test_job_semantics_are_bound_to_the_exact_snapshotted_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            job_path = fixture["job_directory"] / "job.json"

            def mutate_after_validation(job):
                mutated = dict(job)
                mutated["title"] = "Mutated after semantic read"
                job_path.write_text(
                    json.dumps(mutated, sort_keys=True), encoding="utf-8"
                )

            with (
                patch(
                    "vntts.authoring.legacy_import._validate_job",
                    side_effect=mutate_after_validation,
                ),
                self.assertRaisesRegex(LegacyAuthoringImportError, "changed"),
            ):
                import_legacy_job(fixture["job_directory"], root / "app-data")

            self.assertFalse((root / "app-data").exists())

    def test_state_validated_wav_hash_is_bound_without_a_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            fixture["manifest"].unlink()
            original_validate = __import__(
                "vntts.authoring.legacy_import", fromlist=["_validate_state"]
            )._validate_state

            def mutate_after_state_validation(*args, **kwargs):
                result = original_validate(*args, **kwargs)
                with fixture["wav"].open("ab") as stream:
                    stream.write(b"changed after validation")
                return result

            with (
                patch(
                    "vntts.authoring.legacy_import._validate_state",
                    side_effect=mutate_after_state_validation,
                ),
                self.assertRaisesRegex(LegacyAuthoringImportError, "changed"),
            ):
                import_legacy_job(fixture["job_directory"], root / "app-data")

            self.assertFalse((root / "app-data").exists())

    def test_standalone_import_requires_and_preserves_exact_queue_output_pair(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            source_hashes = {
                name: sha256_file(fixture[name])
                for name in ("queue", "state", "manifest", "wav")
            }

            plan = inspect_standalone_generation(
                fixture["queue"], fixture["state"].parent
            )
            first = import_standalone_generation(
                fixture["queue"], fixture["state"].parent, root / "app-data"
            )
            imported_paths = {
                "queue": first.destination / "queue.jsonl",
                "state": first.destination / "generated-audio/generation-state.sqlite3",
                "manifest": first.destination / "generated-audio/manifest.json",
                "wav": first.destination / "generated-audio/audio/rhiannon/line.wav",
            }
            self.assertEqual(
                {name: sha256_file(path) for name, path in imported_paths.items()},
                source_hashes,
            )
            self.assertEqual(
                generation_database.read_state(imported_paths["state"]),
                generation_database.read_state(fixture["state"]),
            )
            before_reimport = tree_hashes(first.destination)
            second = import_standalone_generation(
                fixture["queue"], fixture["state"].parent, root / "app-data"
            )

            self.assertEqual(plan.summary["generated_items"], 1)
            self.assertTrue(first.created)
            self.assertFalse(second.created)
            self.assertEqual(first.destination, second.destination)
            self.assertEqual(tree_hashes(first.destination), before_reimport)
            self.assertFalse((first.destination / "legacy/job.json").exists())
            self.assertEqual(
                source_hashes,
                {
                    name: sha256_file(fixture[name])
                    for name in ("queue", "state", "manifest", "wav")
                },
            )

    def test_standalone_pairing_rejects_different_full_queue_hash(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            other = write_legacy_fixture(root / "other", title="same-prefix-name")
            queue_text = other["queue"].read_text(encoding="utf-8")
            other["queue"].write_text(
                queue_text.replace(
                    "2026-08-16T17:00:00+00:00", "2026-08-16T17:00:01+00:00"
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(LegacyAuthoringImportError, "full SHA-256"):
                inspect_standalone_generation(other["queue"], fixture["state"].parent)

    def test_manifest_only_standalone_output_is_preserved_as_unconfirmed_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            fixture["state"].unlink()

            result = import_standalone_generation(
                fixture["queue"], fixture["manifest"].parent, root / "app-data"
            )

            self.assertEqual(
                result.manifest["summary"]["generated_manifest_state"], "stale"
            )
            self.assertTrue(
                (
                    result.destination / "legacy/stale-generated-audio-manifest.json"
                ).is_file()
            )

    def test_import_preserves_identity_attempts_review_and_valid_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            source_hashes = {
                name: sha256_file(fixture[name])
                for name in ("queue", "state", "manifest", "wav")
            }

            result = import_legacy_job(fixture["job_directory"], root / "app-data")
            imported_queue = VoiceGenerationQueue.load(
                result.destination / "queue.jsonl"
            )
            imported_state = generation_database.read_state(
                result.destination / "generated-audio/generation-state.sqlite3"
            )
            imported_wav = (
                result.destination / "generated-audio/audio/rhiannon/line.wav"
            )
            identity = result.manifest["identities"][0]

            self.assertTrue(result.created)
            self.assertEqual(result.manifest["schema"], IMPORT_SCHEMA)
            self.assertEqual(imported_queue.items[0].queue_id, fixture["queue_id"])
            self.assertEqual(imported_queue.items[0].line_id, fixture["line_id"])
            self.assertEqual(imported_queue.items[0].text_sha256, fixture["text_hash"])
            self.assertTrue(
                imported_queue.items[0].document["provider_extension"]["keep"]
            )
            self.assertEqual(identity["attempts"], 3)
            self.assertEqual(identity["seed"], 11)
            self.assertEqual(identity["status"], "approved")
            self.assertEqual(identity["review_status"], "approved")
            imported_item = imported_state["items"][fixture["queue_id"]]
            self.assertEqual(imported_item["attempts"], 3)
            self.assertEqual(imported_item["seed"], 11)
            self.assertEqual(imported_item["status"], "approved")
            self.assertEqual(imported_item["review_status"], "approved")
            self.assertEqual(imported_state["active"]["phase"], "retrying")
            self.assertEqual(sha256_file(imported_wav), source_hashes["wav"])
            self.assertEqual(
                source_hashes,
                {
                    name: sha256_file(fixture[name])
                    for name in ("queue", "state", "manifest", "wav")
                },
            )

    def test_duplicate_registered_job_is_idempotent_by_queue_and_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            duplicate = fixture["jobs"] / "registered-copy"
            duplicate.mkdir()
            duplicate_job = dict(fixture["job"])
            duplicate_job.update(
                title="Registered existing Patch 3.7",
                registered_existing_job=True,
            )
            (duplicate / "job.json").write_text(
                json.dumps(duplicate_job, sort_keys=True), encoding="utf-8"
            )

            first = import_legacy_job(fixture["job_directory"], root / "app-data")
            second = import_legacy_job(duplicate, root / "app-data")

        self.assertTrue(first.created)
        self.assertFalse(second.created)
        self.assertEqual(first.destination, second.destination)
        self.assertEqual(first.manifest["imported_at"], second.manifest["imported_at"])

    def test_registered_job_accepts_historical_missing_model_and_empty_targets(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            job_path = fixture["job_directory"] / "job.json"
            job = json.loads(job_path.read_text(encoding="utf-8"))
            job.pop("model")
            job["targets"] = []
            job["registered_existing_job"] = True
            job_path.write_text(json.dumps(job, sort_keys=True), encoding="utf-8")

            result = import_legacy_job(fixture["job_directory"], root / "app-data")

        self.assertTrue(result.created)
        self.assertIsNone(result.manifest["legacy_job"]["model"])

    def test_older_target_accepts_missing_or_null_episode_count(self):
        for episode_count in (None, "missing"):
            with self.subTest(episode_count=episode_count):
                with TemporaryDirectory() as directory:
                    root = Path(directory)
                    fixture = write_legacy_fixture(root)
                    job_path = fixture["job_directory"] / "job.json"
                    job = json.loads(job_path.read_text(encoding="utf-8"))
                    if episode_count == "missing":
                        job["targets"][0].pop("episode_count")
                    else:
                        job["targets"][0]["episode_count"] = episode_count
                    job_path.write_text(
                        json.dumps(job, sort_keys=True), encoding="utf-8"
                    )

                    result = import_legacy_job(
                        fixture["job_directory"], root / "app-data"
                    )

                self.assertTrue(result.created)

    def test_changed_source_is_a_hard_collision_and_does_not_overwrite(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            first = import_legacy_job(fixture["job_directory"], root / "app-data")
            imported_state = (
                first.destination / "generated-audio/generation-state.sqlite3"
            )
            imported_hash = sha256_file(imported_state)
            state = generation_database.read_state(fixture["state"])
            state["items"][fixture["queue_id"]]["seed"] = 12
            replace_generation_state(fixture["state"], state)
            manifest = json.loads(fixture["manifest"].read_text(encoding="utf-8"))
            manifest["entries"][0]["seed"] = 12
            fixture["manifest"].write_text(
                json.dumps(manifest, sort_keys=True), encoding="utf-8"
            )

            with self.assertRaisesRegex(LegacyAuthoringImportError, "source changed"):
                import_legacy_job(fixture["job_directory"], root / "app-data")

            self.assertEqual(sha256_file(imported_state), imported_hash)

    def test_same_queue_record_can_coexist_in_distinct_generation_histories(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first_fixture = write_legacy_fixture(root / "first")
            second_fixture = write_legacy_fixture(root / "second")
            state = generation_database.read_state(second_fixture["state"])
            state["items"][second_fixture["queue_id"]]["provider"] = "other-provider"
            replace_generation_state(second_fixture["state"], state)
            manifest = json.loads(
                second_fixture["manifest"].read_text(encoding="utf-8")
            )
            manifest["entries"][0]["provider"] = "other-provider"
            second_fixture["manifest"].write_text(
                json.dumps(manifest, sort_keys=True), encoding="utf-8"
            )
            first = import_legacy_job(first_fixture["job_directory"], root / "app-data")
            second = import_legacy_job(
                second_fixture["job_directory"], root / "app-data"
            )

        self.assertTrue(first.created)
        self.assertTrue(second.created)
        self.assertNotEqual(first.destination, second.destination)
        self.assertEqual(
            first.manifest["identities"][0]["queue_item_sha256"],
            second.manifest["identities"][0]["queue_item_sha256"],
        )
        self.assertNotEqual(
            first.manifest["identities"][0]["provider"],
            second.manifest["identities"][0]["provider"],
        )

    def test_tampered_source_wav_is_rejected_before_writing_app_data(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            fixture["wav"].write_bytes(b"tampered")

            with self.assertRaisesRegex(
                LegacyAuthoringImportError, "checksum mismatch"
            ):
                import_legacy_job(fixture["job_directory"], root / "app-data")

            self.assertFalse((root / "app-data").exists())

    def test_state_bound_to_different_queue_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            state = generation_database.read_state(fixture["state"])
            state["queue_sha256"] = "0" * 64
            replace_generation_state(fixture["state"], state)

            with self.assertRaisesRegex(
                LegacyAuthoringImportError, "Generation queue changed"
            ):
                import_legacy_job(fixture["job_directory"], root / "app-data")

    def test_state_audio_path_cannot_escape_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            state = generation_database.read_state(fixture["state"])
            state["items"][fixture["queue_id"]]["path"] = "../outside.wav"
            replace_generation_state(fixture["state"], state)

            with self.assertRaisesRegex(LegacyAuthoringImportError, "must stay within"):
                import_legacy_job(fixture["job_directory"], root / "app-data")

    def test_modified_import_is_never_overwritten(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            first = import_legacy_job(fixture["job_directory"], root / "app-data")
            imported_queue = first.destination / "queue.jsonl"
            imported_queue.write_text("modified", encoding="utf-8")

            with self.assertRaisesRegex(
                LegacyAuthoringImportError, "missing or modified"
            ):
                import_legacy_job(fixture["job_directory"], root / "app-data")

            self.assertEqual(imported_queue.read_text(encoding="utf-8"), "modified")

    def test_approved_state_imports_when_derived_manifest_is_missing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            fixture["manifest"].unlink()

            result = import_legacy_job(fixture["job_directory"], root / "app-data")
            imported_manifest_exists = (
                result.destination / "generated-audio/manifest.json"
            ).exists()

        self.assertEqual(result.manifest["summary"]["generated_items"], 1)
        self.assertEqual(result.manifest["summary"]["review_counts"], {"approved": 1})
        self.assertFalse(imported_manifest_exists)

    def test_stale_manifest_is_quarantined_without_losing_newer_state(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            state = generation_database.read_state(fixture["state"])
            state_item = state["items"][fixture["queue_id"]]
            state_item["status"] = "generated"
            state_item["review_status"] = "rejected"
            state_item["seed"] = 12
            replace_generation_state(fixture["state"], state)
            original_manifest = fixture["manifest"].read_bytes()
            original_audio = fixture["wav"].read_bytes()

            candidate = next(
                value
                for value in discover_legacy_jobs(fixture["jobs"])
                if value.kind == "pregeneration-job"
            )
            result = import_legacy_job(fixture["job_directory"], root / "app-data")
            self.assertEqual(
                (
                    result.destination / "legacy/stale-generated-audio-manifest.json"
                ).read_bytes(),
                original_manifest,
            )
            current_manifest_exists = (
                result.destination / "generated-audio/manifest.json"
            ).exists()
            self.assertEqual(
                (
                    result.destination / "generated-audio/audio/rhiannon/line.wav"
                ).read_bytes(),
                original_audio,
            )
            imported_state = generation_database.read_state(
                result.destination / "generated-audio/generation-state.sqlite3"
            )
            imported_item = imported_state["items"][fixture["queue_id"]]
            self.assertEqual(imported_item["status"], "generated")
            self.assertEqual(imported_item["review_status"], "rejected")
            self.assertEqual(imported_item["seed"], 12)

        self.assertEqual(result.manifest["identities"][0]["review_status"], "rejected")
        self.assertEqual(result.manifest["identities"][0]["seed"], 12)
        self.assertEqual(
            result.manifest["summary"]["generated_manifest_state"], "stale"
        )
        self.assertTrue(result.manifest["summary"]["generated_manifest_diagnostics"])
        self.assertTrue(candidate.compatible)
        self.assertTrue(candidate.diagnostics)
        self.assertFalse(current_manifest_exists)

    def test_discovery_keeps_actionable_incompatibility_errors(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            broken = fixture["jobs"] / "future-job"
            broken.mkdir()
            future_job = dict(fixture["job"])
            future_job["schema_version"] = 99
            (broken / "job.json").write_text(json.dumps(future_job), encoding="utf-8")

            candidates = discover_legacy_jobs(fixture["jobs"])

        self.assertEqual(len(candidates), 2)
        self.assertEqual(sum(candidate.compatible for candidate in candidates), 1)
        incompatible = next(
            candidate for candidate in candidates if not candidate.compatible
        )
        self.assertIn(
            "expected 'r1999.pregeneration-job' version 1",
            incompatible.compatibility_error,
        )

    def test_discovery_reports_unsupported_standalone_and_listening_work(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            standalone_queue = root / "standalone-generation-queue.jsonl"
            standalone_queue.write_bytes(fixture["queue"].read_bytes())
            standalone_output = root / "standalone-output"
            standalone_output.mkdir()
            standalone_state = generation_database.read_state(fixture["state"])
            replace_generation_state(
                standalone_output / "generation-state.sqlite3", standalone_state
            )
            listening = root / "model-benchmark" / "listening-session"
            listening.mkdir(parents=True)
            (listening / "session.json").write_text(
                json.dumps(
                    {
                        "schema": "r1999.model-listening-session",
                        "schema_version": 1,
                    }
                ),
                encoding="utf-8",
            )
            (listening / ".blind-key.json").write_text("{}", encoding="utf-8")
            (listening / "report.json").write_text("{}", encoding="utf-8")

            candidates = discover_legacy_jobs(fixture["jobs"])

        kinds = {candidate.kind for candidate in candidates}
        self.assertIn("pregeneration-job", kinds)
        self.assertIn("standalone-generation-queue", kinds)
        self.assertIn("standalone-generation-output", kinds)
        self.assertIn("model-listening-session", kinds)
        for candidate in candidates:
            if candidate.kind.startswith("standalone-"):
                self.assertFalse(candidate.compatible)
                self.assertIn("explicit", candidate.compatibility_error)
            if candidate.kind == "model-listening-session":
                self.assertFalse(candidate.compatible)
                self.assertIn("Unsupported", candidate.compatibility_error)

    def test_cli_import_reports_idempotent_destination(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root)
            first_output = io.StringIO()
            second_output = io.StringIO()

            with redirect_stdout(first_output):
                self.assertEqual(
                    main(
                        [
                            "import-legacy",
                            str(fixture["job_directory"]),
                            "--destination-root",
                            str(root / "app-data"),
                        ]
                    ),
                    0,
                )
            with redirect_stdout(second_output):
                self.assertEqual(
                    main(
                        [
                            "import-legacy",
                            str(fixture["job_directory"]),
                            "--destination-root",
                            str(root / "app-data"),
                        ]
                    ),
                    0,
                )

        self.assertTrue(json.loads(first_output.getvalue())["created"])
        self.assertFalse(json.loads(second_output.getvalue())["created"])


if __name__ == "__main__":
    unittest.main()
