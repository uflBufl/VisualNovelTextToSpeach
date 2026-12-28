import io
import json
import os
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from scripts import compare_stories as runner
from scripts import profile_stories as profile
from scripts import stories_report as report
from tests.bulk_generation_fixtures import SyntheticRenderer
from tests.pregeneration.jobs.test_generation import RunningProcess
from tests.test_stories_sample import _write_saved_job
from vntts.document_identity import sha256_file
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.speech.asr_model import ManagedAsrModelError


def _backend(name, registry, cache_root, *, model_name, **options):
    renderer = SyntheticRenderer(diagnostics_backend=name)
    renderer.name = name
    renderer.model_name = model_name
    renderer.synthesis_key = lambda request: request.text
    renderer.process = RunningProcess()
    renderer.shutdown = Mock()
    return renderer


class StoriesComparisonTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.jobs = self.root / "jobs"
        self.enterContext(
            patch("scripts.stories_sample.fish_gguf_ready", return_value=True)
        )
        self.work = self.root / "work"
        self.work.mkdir()
        self.result = self.root / "logs" / "stories-comparison.json"
        self.partial = self.result.with_suffix(".partial.json")
        self.result.parent.mkdir()
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(patch.dict(os.environ, {"VNTTS_FISH_GGUF_BATCH_SIZE": "2"}))
        self.enterContext(
            patch(
                "scripts.stories_sample.PregenerationJobStore",
                return_value=PregenerationJobStore(self.jobs),
            )
        )
        self.enterContext(patch.object(profile, "ROOT", self.root))
        self.enterContext(patch.object(runner, "create_backend", side_effect=_backend))
        self.transcribe = self.enterContext(
            patch.object(runner, "_load_fish_asr", return_value=lambda wav: "Sample")
        )
        _write_saved_job(self.jobs, "a" * 24, modified=1_700_000_000, ordinary_count=11)

    def test_comparison_through_scheduler_and_anonymous_git_retry(self):
        def originals():
            return {p: sha256_file(p) for p in self.jobs.rglob("*") if p.is_file()}

        before = originals()
        runner.compare(self.work, self.result, self.partial)
        self.assertFalse(self.partial.exists())
        self.assertEqual(originals(), before)
        trials = report.read_comparison(self.result)
        self.assertEqual(len(trials), 16)
        for case in (report.FRESH, report.RESUME):
            group = [r for r in trials if r["case"] == case]
            self.assertEqual(sum(r["overlap"] for r in group[::2]), len(group) // 4)
            for row in group:
                expected = 9 if case == report.FRESH else 5
                self.assertEqual(row["lines"], expected)
                self.assertEqual(row["preserved"], 9 - expected)
                self.assertEqual(
                    row["fish-prefetch-hit_count"], row["overlap"] * (expected - 1)
                )
                self.assertEqual(row["verified"], expected)
                self.assertEqual(row["saved-wav-reuse_count"], 0)
                self.assertFalse(
                    any(row[key] or row["repeat_" + key] for key in report.DIFFERENCES)
                )
        self.assertEqual([r["saved-wav-reuse_count"] for r in trials[:4]], [0, 0, 2, 2])
        remote = self.root / "export.git"

        def git(*args):
            return subprocess.check_output(
                ["git", *args], cwd=self.root, text=True
            ).strip()

        git("init", "-q", "--initial-branch=main")
        git("init", "-q", "--bare", str(remote))
        git("remote", "add", "origin", str(remote))
        self.assertEqual(profile.main(["--compare", "--retry"]), 0)
        ref = git("--git-dir", str(remote), "for-each-ref", "--format=%(refname)")
        body = git("--git-dir", str(remote), "show", ref + ":measurements.json")
        self.assertEqual(json.loads(body), json.loads(self.result.read_bytes()))
        self.assertNotIn("Sample", body)
        self.assertNotIn("apple", body)
        self.assertTrue(all(type(v) is int for row in trials for v in row.values()))
        with patch.object(profile, "_git") as send:
            for change in (
                {"private": 1},
                {"overlap": True},
                {"verified": 0},
                {"total_us": -1},
                {"case": 1},
                {"fish-prefetch-hit_count": 0},
                {"speech-content_count": 0},
                {"wav_diffs": 99},
                {"first_us": "private"},
            ):
                data = json.loads(body)
                data["trials"][1].update(change)
                self.result.write_text(json.dumps(data))
                self.assertEqual(profile.main(["--compare", "--retry"]), 1)
            for bad in (trials[:-1], trials[::-1]):
                self.result.write_text(
                    json.dumps({"comparison_version": 1, "trials": bad})
                )
                self.assertEqual(profile.main(["--compare", "--retry"]), 1)
            send.assert_not_called()
        cached = trials[2]
        cached.update(retries=1)
        cached["render-wait_count"] = 1
        report.check_trial(cached, report.CACHED, 1, 9)
        # A failed first seed for the second line can run in the background
        # before the worker finds the accepted retry in the shared store.
        for event in ("hit", "render", "wait"):
            cached[f"fish-prefetch-{event}_count"] = 1
        report.check_trial(cached, report.CACHED, 1, 9)
        cached["render-wait_count"] = 2
        with self.assertRaises(ValueError):
            report.check_trial(cached, report.CACHED, 1, 9)

    def test_publications_and_total_share_the_scheduler_clock(self):
        template, plan = runner.prepare_sample(self.work)
        trial = self.work / "pilot"
        trial.mkdir()
        source = runner._copy_input(template, trial, pilot=True)
        # A long delay before the first publication must count towards the
        # same total, independently of the inner phase profiler's duration.
        with patch.object(
            runner,
            "perf_counter_ns",
            side_effect=(1_000_000_000, 6_000_000_000, 6_002_000_000, 6_003_000_000),
        ):
            row, _ = runner._trial(source, plan, report.PROBE, 0, {})
        self.assertEqual(row["first_us"], 5_000_000)
        self.assertEqual(row["last_us"], 5_002_000)
        self.assertEqual(row["total_us"], 5_003_000)
        self.assertEqual(row["max_gap_us"], 2_000)
        report.check_trial(row, report.PROBE, 0, template.queue_items - 2)
        with self.assertRaisesRegex(ValueError, "Unusable"):
            report.check_trial(
                row | {"total_us": row["last_us"] - 1},
                report.PROBE,
                0,
                template.queue_items - 2,
            )

    def test_missing_parakeet_stops_before_timed_generation(self):
        self.transcribe.side_effect = ManagedAsrModelError("unavailable")
        with self.assertRaisesRegex(RuntimeError, "Parakeet"):
            runner.compare(self.work, self.result, self.partial)
        self.assertFalse(self.result.exists())
        self.assertFalse((self.work / "run-2").exists())

    def test_interruption_saves_only_completed_pairs_locally(self):
        trial = runner._trial

        def interrupt(source, plan, case, mode, saved):
            if case == report.CACHED:
                raise KeyboardInterrupt
            return trial(source, plan, case, mode, saved)

        with (
            patch.object(runner, "_trial", side_effect=interrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            runner.compare(self.work, self.result, self.partial)
        self.assertFalse(self.result.exists())
        self.assertEqual(len(json.loads(self.partial.read_bytes())["trials"]), 2)
        with self.assertRaises(ValueError):
            report.read_comparison(self.partial)

    def test_failed_comparison_preserves_previous_report_and_does_not_send_it(self):
        self.result.write_text("previous")
        with (
            patch.object(profile, "publish") as send,
            patch.object(profile, "_git") as git,
            patch.object(profile.subprocess, "run") as run,
        ):
            self.assertEqual(profile.main(["--compare", "--send"]), 1)
            self.assertEqual(self.result.read_text(), "previous")
            send.assert_not_called()
            git.assert_called_once()
            self.assertIn("--no-install-project", run.call_args_list[0].args[0])
            self.assertIn("--no-sync", run.call_args.args[0])
            self.assertEqual(
                run.call_args.kwargs["env"]["VNTTS_FISH_GGUF_BATCH_SIZE"], "1"
            )
            self.assertIn("scripts.compare_stories", run.call_args.args[0])
            self.assertNotIn("vntts-app", run.call_args.args[0])

    def test_timing_vote_requires_consistency_and_equivalent_results(self):
        trials = []
        for case, first in report.PAIRS:
            for mode in (first, 1 - first):
                cost = 800 if mode else 1000
                row = dict.fromkeys(report._FIELDS, 0)
                row.update(
                    case=case,
                    overlap=mode,
                    first_us=100,
                    last_us=cost - 10,
                    total_us=cost,
                )
                row["fish-prefetch-hit_count"] = row["fish-prefetch-render_count"] = (
                    int(mode and case != report.CACHED)
                )
                trials.append(row)
        self.assertIn("Overlap consistently faster", report.summarize(trials))
        # A small difference of medians can conceal a consistent paired cost.
        delayed = [row.copy() for row in trials]
        fresh = [row for row in delayed if row["case"] == report.FRESH]
        for row, start in zip(
            fresh, (100, 160, 220, 200, 320, 300, 400, 460), strict=True
        ):
            row["first_us"] = start * 1000
            row["last_us"] *= 1000
            row["total_us"] *= 1000
        summary = report.summarize(delayed)
        self.assertIn("No clear winner", summary)
        self.assertIn("overlap finishes sooner", summary)
        self.assertIn("first recording in every pair (median +40.0 ms", summary)
        for change in (
            {"first_us": 400},
            {"total_us": 1100},
            {"last_us": 995},
            {"max_gap_us": 200},
        ):
            altered = [
                r | change if r["overlap"] and r["case"] == report.RESUME else r
                for r in trials
            ]
            self.assertIn("No clear winner", report.summarize(altered))
        for key in (
            "wav_diffs",
            "repeat_wav_diffs",
            "settings_diffs",
            "transcript_diffs",
            "attempt_diffs",
            "recovery_actions",
            "speech-content_count",
            "audio_us",
            "fish-prefetch-render_count",
        ):
            altered = [*trials[:-1], trials[-1] | {key: 2}]
            self.assertIn("No recommendation", report.summarize(altered))
        for r in trials:
            r["overlap"] ^= 1
            r["fish-prefetch-hit_count"] = r["fish-prefetch-render_count"] = int(
                r["overlap"] and r["case"] != report.CACHED
            )
        self.assertIn("Sequential consistently faster", report.summarize(trials))
