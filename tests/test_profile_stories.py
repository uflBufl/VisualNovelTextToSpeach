import io
import json
import os
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import profile_stories as profile
from tests.bulk_generation_fixtures import SyntheticRenderer, queue_item, write_queue
from tests.test_generation_database import state
from vntts import generation_database as db
from vntts.authoring.bulk_generation import run_bulk_generation
from vntts.generation_profile import (
    FISH_SCALAR_PREFETCH,
    PROFILE_DIRECTORY,
    write_sample,
)


class StoriesProfileTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.samples = self.root / "private directory"
        self.samples.mkdir()
        self.enterContext(patch.object(profile, "ROOT", self.root))
        self.stdout = self.enterContext(redirect_stdout(io.StringIO()))
        self.stderr = self.enterContext(redirect_stderr(io.StringIO()))

    def test_selected_batches_measure_actual_opens_without_logging_inputs(self):
        for reuse in (False, True):
            with self.subTest(reuse=reuse), TemporaryDirectory() as directory:
                db_path = db.state_path(self.root)
                db.write_state(db_path, state())
                with (
                    patch.dict(os.environ, {PROFILE_DIRECTORY: directory}),
                    patch.object(db, "can_reuse_stat", return_value=reuse),
                    db.measure_generation_run(),
                    db.generation_batch_session(db_path),
                ):
                    for _ in range(3):
                        with db.measure_generation_run(selected=2):
                            with db.measure_generation_phase("private-phase"):
                                db.read_progress_queue_sha256(db_path)
                            db.write_state(db_path, state())
                counts = profile.collect(Path(directory))
                self.assertEqual(counts["total_count"], 1)
                self.assertEqual(counts["selected_batches"], 3)
                self.assertEqual(counts["selected_items"], 6)
                self.assertEqual(counts["sqlite-open-read_count"], 0 if reuse else 3)
                self.assertEqual(counts["sqlite-open-write_count"], 1 if reuse else 3)
                self.assertEqual(counts["sqlite-close_count"], 1 if reuse else 6)
                self.assertEqual(counts["sqlite-verify_count"], 6)
                self.assertEqual(counts["sqlite-commit_count"], 6)
                self.assertNotIn("private", json.dumps(counts))

    def test_application_records_only_selected_generation_in_opt_in_session(self):
        item = queue_item(text="Private dialogue")
        queue = write_queue(self.root / "queue.jsonl", [item])

        def generate(name, selected):
            run_bulk_generation(
                queue,
                self.root / name,
                SyntheticRenderer(),
                provider="synthetic",
                model="synthetic-v1",
                generation_profile="stable",
                include_queue_ids=selected,
            )

        with patch.dict(os.environ, {PROFILE_DIRECTORY: str(self.samples)}):
            generate("unselected", None)
            self.assertEqual(list(self.samples.iterdir()), [])
            generate("selected", [item["queue_id"]])
            generate("another", [item["queue_id"]])
        data = profile.collect(self.samples)
        self.assertEqual(data["selected_items"], 2)
        self.assertEqual(data["total_count"], 2)
        self.assertEqual(data["failed_runs"], 0)
        self.assertGreater(data["sqlite-open-write_count"], 0)
        self.assertEqual(data["render-wait_count"] + data["saved-wav-reuse_count"], 2)
        self.assertNotIn("Private", json.dumps(data))
        self.assertTrue(
            all(type(value) is int and value >= 0 for value in data.values())
        )

    def test_session_never_sends_empty_or_stale_results(self):
        report = self.root / "logs" / "stories-measurements.json"
        report.parent.mkdir()
        report.write_text("previous")
        with (
            patch.object(profile, "build"),
            patch.object(profile.subprocess, "run") as run,
            patch.object(profile, "publish") as publish,
        ):
            self.assertEqual(profile.main(["--send"]), 1)
            self.assertIn(PROFILE_DIRECTORY, run.call_args.kwargs["env"])
            self.assertNotIn("env", run.call_args_list[0].kwargs)
            publish.assert_not_called()
        self.assertEqual(report.read_text(), "previous")

    def test_overlap_only_affects_the_new_app_process_and_exports_numeric_phases(self):
        def launch(_args, *, env=None, **_kwargs):
            if env is not None:
                write_sample(
                    Path(env[PROFILE_DIRECTORY]),
                    2,
                    2,
                    {
                        "sqlite-open-write": (1, 0.01),
                        "fish-prefetch-hit": (1, 0.0),
                        "fish-prefetch-wait": (1, 0.125),
                        "fish-scalar-overlap": (1, 0.2),
                        "private": (1, 0.01),
                    },
                    failed=False,
                )

        with (
            patch.dict(
                os.environ,
                {FISH_SCALAR_PREFETCH: "inherited", "VNTTS_FISH_GGUF_BATCH_SIZE": "2"},
            ),
            patch.object(profile, "build"),
            patch.object(profile.subprocess, "run", side_effect=launch) as run,
            patch.object(profile, "publish") as publish,
        ):
            for args, value in ((["--overlap", "--send"], "1"), ([], "0")):
                self.assertEqual(profile.main(args), 0)
                self.assertEqual(
                    run.call_args.kwargs["env"][FISH_SCALAR_PREFETCH], value
                )
                self.assertEqual(os.environ[FISH_SCALAR_PREFETCH], "inherited")
                self.assertEqual(
                    run.call_args.kwargs["env"]["VNTTS_FISH_GGUF_BATCH_SIZE"], "1"
                )
                self.assertEqual(os.environ["VNTTS_FISH_GGUF_BATCH_SIZE"], "2")
            self.assertIn("Background results used: 1", self.stdout.getvalue())
            self.assertIn("Use --overlap", self.stdout.getvalue())
            publish.assert_called_once()
            report = publish.call_args.args[0]
            metrics = json.loads(report.read_bytes())
            self.assertEqual(metrics["fish-prefetch-hit_count"], 1)
            self.assertEqual(metrics["fish-prefetch-wait_us"], 125000)
            self.assertEqual(metrics["fish-scalar-overlap_count"], 1)
            self.assertNotIn("private", metrics)
            previous = {
                key: value
                for key, value in metrics.items()
                if not key.startswith("fish-scalar-")
            }
            report.write_text(json.dumps(previous))
            self.assertEqual(profile.read_metrics(report), previous)
            del metrics["fish-prefetch-hit_us"]
            report.write_text(json.dumps(metrics))
            with self.assertRaises(ValueError):
                profile.read_metrics(report)
            legacy = {
                key: value
                for key, value in metrics.items()
                if not key.startswith("fish-")
            }
            report.write_text(json.dumps(legacy))
            self.assertEqual(profile.read_metrics(report), legacy)

    def test_overlap_distinguishes_inactive_mode_from_no_eligible_pair(self):
        for enabled, warning in (
            (0, "No single-line Fish session"),
            (1, "no background result"),
        ):
            with (
                self.subTest(enabled=enabled),
                patch.object(profile, "build"),
                patch.object(profile.subprocess, "run"),
                patch.object(
                    profile,
                    "collect",
                    return_value={
                        "fish-scalar-overlap_count": enabled,
                        "fish-prefetch-hit_count": 0,
                    },
                ),
                redirect_stderr(io.StringIO()) as stderr,
            ):
                profile.measure(overlap=True)
                self.assertIn(warning, stderr.getvalue())

    def test_retry_rejects_modified_report_before_git(self):
        write_sample(self.samples, 1, 1, {"sqlite-open-write": (1, 0.1)}, failed=False)
        valid = profile.collect(self.samples)
        report = self.root / "logs" / "stories-measurements.json"
        report.parent.mkdir()
        with patch.object(profile, "_git") as git:
            for change in (
                {"hostname": 1},
                {"selected_items": "private"},
                {"selected_items": -1},
                {"selected_items": True},
                {"selected_items": 1.1},
                {"total_us": float("nan")},
                {"sqlite-open-write_count": 0},
            ):
                with self.subTest(change=change):
                    report.write_text(json.dumps(valid | change))
                    self.assertEqual(profile.main(["--retry"]), 1)
            git.assert_not_called()

    def test_send_publishes_only_canonical_numbers_and_no_history(self):
        remote = self.root / "local.git"

        def git(*args):
            return subprocess.check_output(
                ["git", *args], cwd=self.root, text=True
            ).strip()

        git("init", "--quiet", "--initial-branch=main")
        git("init", "--bare", "--quiet", str(remote))
        git("remote", "add", "origin", str(remote))
        git("config", "user.name", "Private Name")
        git("config", "user.email", "private@example.invalid")
        git("config", "commit.gpgsign", "false")
        git("config", "push.followTags", "true")
        (self.root / "secret").write_text("private")
        git("add", "secret")
        git("commit", "-qm", "private history")
        (self.root / "secret").write_text("staged")
        git("add", "secret")
        original = git("rev-parse", "HEAD"), git("write-tree")
        write_sample(
            self.samples, 1, 3, {"sqlite-open-read": (2, 0.000123)}, failed=False
        )
        metrics = profile.collect(self.samples)
        with patch.object(profile, "measure", return_value=metrics):
            self.assertEqual(profile.main([]), 0)
            self.assertFalse(git("--git-dir", str(remote), "branch", "--list"))
            self.assertEqual(profile.main(["--retry"]), 0)
            self.assertEqual(profile.main(["--send"]), 0)
        self.assertEqual(original, (git("rev-parse", "HEAD"), git("write-tree")))
        self.assertEqual(git("branch", "--show-current"), "main")
        refs = git(
            "--git-dir", str(remote), "for-each-ref", "--format=%(refname)"
        ).splitlines()
        self.assertEqual(len(refs), 2)
        for ref in refs:
            self.assertRegex(ref, "^refs/heads/stories-measurements-[0-9a-f]{12}$")
            self.assertEqual(
                git("--git-dir", str(remote), "ls-tree", "--name-only", ref),
                "measurements.json",
            )
            commit = git("--git-dir", str(remote), "cat-file", "commit", ref)
            self.assertNotIn("parent ", commit)
            self.assertNotIn("private", commit.lower())
            self.assertEqual(
                commit.count("<profile@example.invalid> 946684800 +0000"), 2
            )
            payload = git("--git-dir", str(remote), "show", f"{ref}:measurements.json")
            self.assertEqual(json.loads(payload), metrics)
            self.assertEqual(metrics["sqlite-open-read_us"], 123)
