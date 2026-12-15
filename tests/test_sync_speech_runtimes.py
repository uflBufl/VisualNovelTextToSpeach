import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import sync_speech_runtimes as sync
from tests.symlink_support import symlink_or_skip
from vntts import application_bundle


class SyncSpeechRuntimesTest(unittest.TestCase):
    def setUp(self):
        self.root = (
            Path(self.enterContext(TemporaryDirectory())).resolve() / "with spaces"
        )
        self.enterContext(
            patch.object(
                application_bundle,
                "__file__",
                str(self.root / "vntts/application_bundle.py"),
            )
        )
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.run = self.enterContext(patch.object(subprocess, "run"))
        self.install = self.enterContext(patch.object(sync, "ensure_speech_runtime"))
        self.enterContext(
            patch(
                "vntts.application_directories.get_local_data_directory",
                return_value=self.root / "data",
            )
        )

    def project(self, name):
        project = self.root / "backends" / name
        project.mkdir(parents=True)
        (project / "pyproject.toml").touch()
        (project / "uv.lock").touch()
        return project

    def test_windows_syncs_existing_environments_without_targeting_app_or_new_engines(
        self,
    ):
        os.environ.update(VIRTUAL_ENV="active", UV_PROJECT_ENVIRONMENT="app")
        pocket = self.project("pocket-tts")
        fish = self.project("fish-s2-pro")
        for project in (pocket, fish, self.project("zonos3-mini")):
            (project / ".venv").mkdir()
        self.project("qwen-tts")
        with (
            patch.object(sync.sys, "platform", "win32"),
            patch("platform.machine", return_value="AMD64"),
            patch("vntts.speech.runtime.installation.shutil.which", return_value="uv"),
        ):
            self.assertEqual(sync.main(), 0)
        self.run.assert_called_once()
        call = self.run.call_args
        command = call.args[0]
        self.assertEqual(command[:4], ["uv", "sync", "--project", str(pocket)])
        self.assertIn("--locked", command)
        self.assertIn("--inexact", command)
        self.assertEqual(command[command.index("--python") + 1], "3.14")
        self.assertTrue(call.kwargs["check"])
        self.assertEqual(
            call.kwargs["env"]["UV_PROJECT_ENVIRONMENT"], str(pocket / ".venv")
        )
        self.assertNotIn("VIRTUAL_ENV", call.kwargs["env"])
        self.assertEqual(os.environ["UV_PROJECT_ENVIRONMENT"], "app")
        self.install.assert_not_called()

    def test_apple_silicon_updates_only_current_chatterbox_recipe(self):
        (self.project("chatterbox-nano") / ".venv").mkdir()
        mlx = self.project("chatterbox-nano-mlx")
        (mlx / ".venv").mkdir()
        with (
            patch.object(sync.sys, "platform", "darwin"),
            patch("platform.machine", return_value="arm64"),
        ):
            sync.sync_installed_runtimes()
        self.run.assert_called_once()
        command = self.run.call_args.args[0]
        self.assertIn(str(mlx), command)
        self.assertEqual(command[command.index("--python") + 1], "3.12")

    def test_explicit_and_linked_environments_are_preserved(self):
        project = self.project("pocket-tts")
        (project / ".venv").mkdir()
        os.environ["VNTTS_POCKET_TTS_RUNTIME"] = "external"
        sync.sync_installed_runtimes()
        self.run.assert_not_called()
        self.install.assert_not_called()
        del os.environ["VNTTS_POCKET_TTS_RUNTIME"]
        (project / ".venv").rename(project / "external")
        symlink_or_skip(
            project / ".venv", project / "external", target_is_directory=True
        )
        sync.sync_installed_runtimes()
        self.run.assert_not_called()
        self.install.assert_not_called()

    def test_sync_failure_is_reported_to_build(self):
        (self.project("pocket-tts") / ".venv").mkdir()
        self.run.side_effect = subprocess.CalledProcessError(5, ["uv", "sync"])
        self.assertEqual(sync.main(), 5)
