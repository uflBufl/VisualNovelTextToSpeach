import json
import subprocess
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts import dependency_audit
from scripts.dependency_audit import locked_git_commits, query_osv


class _Response(BytesIO):
    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


class DependencyAuditTests(unittest.TestCase):
    def test_imagemath_and_serve_exceptions_are_scoped_to_affected_locks(self):
        def projects_ignoring(advisory):
            return {
                name
                for name, ignores in dependency_audit.IGNORES.items()
                if advisory in ignores
            }

        self.assertEqual(
            projects_ignoring("GHSA-rr9w-vmjp-9cg9"),
            {
                ".",
                "backends/chatterbox-nano",
                "backends/chatterbox-nano-mlx",
                "backends/moss-soundeffect-v2",
            },
        )
        self.assertEqual(
            projects_ignoring("GHSA-p9cj-vqc4-6qf6"), {"backends/qwen-tts"}
        )

    def test_fish_audits_only_the_macos_python_runtime(self):
        fish = dependency_audit.ROOT / "backends/fish-s2-pro"
        with (
            patch.object(dependency_audit, "projects", return_value=(fish,)),
            patch.object(dependency_audit, "query_osv", return_value={}),
            patch.object(
                dependency_audit,
                "run_process",
                side_effect=subprocess.CalledProcessError(1, "uv"),
            ) as run,
            self.assertRaisesRegex(SystemExit, r"fish-s2-pro \[darwin\]"),
        ):
            dependency_audit.main()
        self.assertEqual(
            [call.args[0][7:9] for call in run.call_args_list],
            [["--python-platform", "macos"]],
        )

    @patch("scripts.dependency_audit.query_osv", return_value={})
    @patch("scripts.dependency_audit.run_process")
    def test_qwen_exceptions_do_not_hide_new_findings_or_other_projects(
        self, run: MagicMock, _osv: MagicMock
    ) -> None:
        root = dependency_audit.ROOT
        qwen = root / "backends/qwen-tts"
        other = root / "backends/pocket-tts"
        with patch("scripts.dependency_audit.projects", return_value=(qwen, other)):
            # uv still fails for any finding outside its explicit --ignore IDs.
            run.side_effect = subprocess.CalledProcessError(1, "uv")
            with self.assertRaisesRegex(SystemExit, "backends/qwen-tts"):
                dependency_audit.main()
        qwen_command, *other_commands = (call.args[0] for call in run.call_args_list)
        self.assertEqual(qwen_command[7:9], ["--python-platform", "windows"])
        self.assertEqual(
            qwen_command[9:],
            [
                value
                for advisory in dependency_audit.IGNORES["backends/qwen-tts"]
                for value in ("--ignore", advisory)
            ],
        )
        self.assertTrue(other_commands)
        for command in other_commands:
            self.assertEqual(command[3], str(other))
            self.assertNotIn("--ignore", command)
        self.assertNotIn("--ignore-until-fixed", qwen_command)

    @patch("scripts.dependency_audit.query_osv")
    @patch("scripts.dependency_audit.locked_git_commits")
    @patch("scripts.dependency_audit.projects")
    @patch("scripts.dependency_audit.run_process")
    def test_main_audits_projects_and_git_for_all_results(
        self,
        run: MagicMock,
        resolved_projects: MagicMock,
        git_commits: MagicMock,
        osv: MagicMock,
    ) -> None:
        root = dependency_audit.ROOT
        backend = root / "backends/pocket-tts"
        lock_paths = (root / "uv.lock", backend / "uv.lock")
        commits = ("a" * 40, "b" * 40)
        resolved_projects.return_value = (root, backend)
        git_commits.return_value = commits
        expected_commands = [
            [
                "uv",
                "audit",
                "--project",
                str(project),
                "--frozen",
                "--preview-features",
                "audit-command",
                "--python-platform",
                platform,
                *(["--ignore", "GHSA-rr9w-vmjp-9cg9"] if project == root else []),
            ]
            for project in (root, backend)
            for platform in ("macos", "linux", "windows")
        ]
        for name, first_result, git_result in (
            (
                "package and git findings",
                subprocess.CalledProcessError(1, "uv"),
                {commits[0]: ("OSV-1",)},
            ),
            ("git-only finding", None, {commits[0]: ("OSV-1",)}),
            ("clean result", None, {}),
        ):
            with self.subTest(name=name):
                run.reset_mock()
                git_commits.reset_mock()
                osv.reset_mock()
                run.side_effect = [first_result] + [None] * (len(expected_commands) - 1)
                osv.return_value = git_result
                with patch("builtins.print") as print_output:
                    if name == "clean result":
                        dependency_audit.main()
                        print_output.assert_called_once_with(
                            "Audited 2 locks and 2 Git revisions"
                        )
                    else:
                        with self.assertRaisesRegex(
                            SystemExit, "Dependency audit failed"
                        ) as raised:
                            dependency_audit.main()
                        if name == "package and git findings":
                            self.assertIn(
                                "Package audit failures: . [darwin] (exit status 1)",
                                str(raised.exception),
                            )
                        self.assertEqual(
                            "Vulnerable Git dependencies: " + commits[0]
                            in str(raised.exception),
                            bool(git_result),
                        )
                self.assertEqual(
                    [call.args[0] for call in run.call_args_list], expected_commands
                )
                git_commits.assert_called_once_with(lock_paths)
                osv.assert_called_once_with(commits)

    def test_script_imports_and_reads_locks_without_installed_project(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "uv.lock"
            commit = "a" * 40
            lock.write_text(
                'package = [{ source = { git = "https://example.test/repo#'
                + commit
                + '" } }]',
                encoding="utf-8",
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-c",
                    "import runpy, sys; "
                    "from pathlib import Path; "
                    "sys.path.insert(0, str(Path(sys.argv[1]).parent)); "
                    "audit = runpy.run_path(sys.argv[1]); "
                    "print(audit['locked_git_commits']((Path(sys.argv[2]),)))",
                    str(Path(dependency_audit.__file__).resolve()),
                    str(lock),
                ],
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            self.assertEqual(result.stdout.strip(), repr((commit,)))

    def test_requires_an_exact_git_commit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "uv.lock"
            lock.write_text(
                'package = [{ source = { git = "https://example.test/repo?rev=main#main" } }]'
            )
            with self.assertRaisesRegex(ValueError, "not locked to a commit"):
                locked_git_commits((lock,))

    @patch("scripts.dependency_audit.urllib.request.urlopen")
    def test_reports_osv_findings_by_commit(self, urlopen: MagicMock) -> None:
        commits = ("a" * 40, "b" * 40)
        urlopen.return_value = _Response(
            json.dumps({"results": [{}, {"vulns": [{"id": "OSV-1"}]}]}).encode()
        )

        self.assertEqual(query_osv(commits), {"b" * 40: ("OSV-1",)})


if __name__ == "__main__":
    unittest.main()
