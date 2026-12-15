import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from huggingface_hub import constants

from vntts import huggingface_auth as auth
from vntts.speech.backends.pocket.model_worker import main
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.runtime.preparation import RuntimePreparationCancelled


class HuggingFaceAuthTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.home = self.root / "models/huggingface"
        self.home.mkdir(parents=True)
        self.token = self.home / "token"
        self.stored = self.home / "stored_tokens"
        self.enterContext(
            patch.dict(
                os.environ, {"XDG_CACHE_HOME": str(self.root / "cli")}, clear=True
            )
        )
        self.enterContext(
            patch.object(auth, "get_local_data_directory", return_value=self.root)
        )
        self.enterContext(
            patch("vntts.model_assets.get_local_data_directory", return_value=self.root)
        )
        self.enterContext(
            patch.multiple(
                constants,
                ENDPOINT="https://huggingface.co",
                HF_HUB_DISABLE_IMPLICIT_TOKEN=False,
                HF_TOKEN_PATH=str(self.token),
                HF_STORED_TOKENS_PATH=str(self.stored),
            )
        )

    def test_device_login_persists_a_shared_refreshable_grant_without_model_access(
        self,
    ):
        output = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO('{"sign_in_only":true}\n')),
            patch(
                "huggingface_hub.utils._oauth_device.request_device_code",
                return_value={
                    "verification_uri_complete": "https://huggingface.co/oauth/device",
                    "user_code": "display-code",
                    "expires_in": 600,
                    "device_code": "private-device",
                },
            ),
            patch(
                "huggingface_hub.utils._oauth_device.poll_device_token",
                return_value={
                    "access_token": "private-access",
                    "refresh_token": "private-refresh",
                    "expires_in": 200000,
                },
            ),
            patch("huggingface_hub.hf_api.whoami", return_value={"name": "example"}),
            patch(
                "vntts.speech.backends.pocket.model_worker._download_originals"
            ) as download,
            redirect_stdout(output),
        ):
            main()
        download.assert_not_called()
        self.assertNotIn("private-", output.getvalue())
        events = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(
            [event["kind"] for event in events],
            ["authorize", "authorization_pending", "ready"],
        )
        self.assertEqual(events[0]["code"], "display-code")
        self.assertEqual(auth.hub_account_status(), "signed-in")
        self.assertEqual(auth.hub_download_token(), "private-access")
        self.assertIn("private-refresh", self.stored.read_text())
        cache = self.home / "hub"
        cache.mkdir()
        auth.sign_out_of_hub()
        self.assertFalse(self.token.exists())
        self.assertFalse(self.stored.exists())
        self.assertTrue(cache.is_dir())
        self.assertEqual(auth.hub_account_status(), "anonymous")
        self.assertIs(auth.hub_download_token(), False)

    def test_sign_in_only_worker_does_not_export_sdk_errors_or_pocket_instructions(
        self,
    ):
        output = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO('{"sign_in_only":true}\n')),
            patch(
                "vntts.speech.backends.pocket.model_worker._authorize",
                side_effect=ValueError("private-response"),
            ),
            redirect_stdout(output),
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertNotIn("private-response", output.getvalue())
        self.assertNotIn("Pocket", output.getvalue())
        self.assertEqual(json.loads(output.getvalue())["kind"], "error")

    def test_login_is_resolved_after_sdk_import_and_on_each_request(self):
        with patch.object(constants, "HF_TOKEN_PATH", str(self.root / "other")):
            self.assertIs(auth.hub_download_token(), False)
            self.token.write_text("pocket-grant\n")
            self.assertEqual(auth.hub_download_token(), "pocket-grant")
            self.token.write_text("new-login")
            self.assertEqual(auth.hub_download_token(), "new-login")
        with patch("huggingface_hub.get_token", return_value="refreshed") as refresh:
            self.assertEqual(auth.hub_account_status(), "signed-in")
            refresh.assert_not_called()
            self.assertEqual(auth.hub_download_token(), "refreshed")

    def test_external_credentials_are_respected_and_never_deleted(self):
        external = self.root / "external"
        external.write_text("external-file")
        self.token.write_text("local")
        for environment, expected in (
            ({"HF_TOKEN_PATH": str(external)}, "external-file"),
            ({"HF_TOKEN": "override"}, "override"),
            ({"HUGGING_FACE_HUB_TOKEN": "legacy"}, "legacy"),
        ):
            with (
                self.subTest(environment=list(environment)),
                patch.dict(os.environ, environment),
            ):
                self.assertEqual(auth.hub_account_status(), "external")
                self.assertEqual(auth.hub_download_token(), expected)
                auth.sign_out_of_hub()
                self.assertEqual(self.token.read_text(), "local")
                self.assertEqual(external.read_text(), "external-file")
                worker = auth._setup_environment(sign_in_only=True)
                self.assertNotIn("HF_TOKEN", worker)
                self.assertNotIn("HUGGING_FACE_HUB_TOKEN", worker)
                self.assertNotIn("HF_TOKEN_PATH", worker)
                self.assertEqual(Path(worker["HF_HOME"]), self.home)

    def test_custom_hub_cache_does_not_change_where_the_app_saves_its_login(self):
        external = self.root / "other-hub"
        external.mkdir()
        with patch.dict(os.environ, {"HF_HOME": str(external)}):
            worker = auth._setup_environment(sign_in_only=True)
            self.assertEqual(worker["HF_HOME"], str(external))
            self.assertEqual(worker["HF_TOKEN_PATH"], str(self.token))
            self.token.write_text("app")
            self.assertEqual(auth.hub_download_token(), "app")
            self.assertEqual(auth.hub_account_status(), "signed-in")
            (external / "token").write_text("cli")
            worker = auth._setup_environment(sign_in_only=False)
            self.assertEqual(worker["HF_TOKEN"], "cli")
            self.assertEqual(worker["HF_TOKEN_PATH"], str(self.token))
            self.assertEqual(auth.hub_account_status(), "external")

    def test_linked_login_files_cannot_redirect_sign_in_or_sign_out(self):
        external = self.root / "other-login"
        external.write_text("external")
        try:
            self.token.symlink_to(external)
        except OSError:
            self.skipTest("File symlinks are unavailable")
        self.assertIs(auth.hub_download_token(), False)
        for standalone in (True, False):
            with self.assertRaisesRegex(TTSConfigurationError, "link"):
                auth._setup_environment(sign_in_only=standalone)
        auth.sign_out_of_hub()
        self.assertEqual(external.read_text(), "external")
        self.assertTrue(self.token.is_symlink())

    def test_standard_cli_login_is_read_only_and_app_login_takes_precedence(self):
        cli = self.root / "cli/huggingface/token"
        cli.parent.mkdir(parents=True)
        cli.write_text("cli-login")
        self.assertEqual(auth.hub_account_status(), "external")
        self.assertEqual(auth.hub_download_token(), "cli-login")
        self.token.write_text("app")
        self.assertEqual(auth.hub_download_token(), "app")
        auth.sign_out_of_hub()
        self.assertEqual(cli.read_text(), "cli-login")

    def test_opt_out_and_custom_endpoints_never_receive_the_credential(self):
        self.token.write_text("app")
        for environment in (
            {"HF_HUB_DISABLE_IMPLICIT_TOKEN": "yes"},
            {"HF_ENDPOINT": "https://huggingface.co.example.org"},
            {"HUGGINGFACE_CO_STAGING": "1"},
        ):
            with (
                self.subTest(environment=environment),
                patch.dict(os.environ, environment),
            ):
                self.assertEqual(auth.hub_account_status(), "disabled")
                self.assertIs(auth.hub_download_token(), False)
        with patch.object(constants, "ENDPOINT", "https://example.org"):
            self.assertIs(auth.hub_download_token(), False)

    def test_standalone_sign_in_in_source_and_bundle_does_not_install_pocket(self):
        for bundle in (None, self.root / "bundle"):
            process = SimpleNamespace(
                stdin=Mock(),
                stdout=io.StringIO(
                    '{"kind":"authorize","url":"https://huggingface.co/oauth/device","code":"ABC","expires_in":90}\n{"kind":"ready"}\n'
                ),
                wait=Mock(side_effect=lambda **_: self.token.write_text("app")),
                returncode=0,
                poll=lambda: 0,
            )
            authorize = Mock()
            with (
                self.subTest(bundle=bundle),
                patch("vntts.application_bundle.get_bundle_root", return_value=bundle),
                patch.object(auth, "launch_process", return_value=process) as launch,
                patch(
                    "vntts.speech.runtime.installation.ensure_speech_runtime"
                ) as install,
            ):
                auth.sign_in_to_hub(
                    cancel_event=Event(), progress=Mock(), authorize=authorize
                )
            install.assert_not_called()
            authorize.assert_called_once_with(
                "https://huggingface.co/oauth/device", "ABC", 90
            )
            self.assertEqual(
                json.loads(process.stdin.write.call_args.args[0]),
                {"sign_in_only": True},
            )
            command = launch.call_args.args[0]
            self.assertEqual(command[0], sys.executable)
            self.assertIn("--huggingface-sign-in" if bundle else "-I", command)
            self.token.unlink()

    def test_cancel_before_start_and_reject_foreign_browser_url(self):
        cancelled = Event()
        cancelled.set()
        with (
            patch.object(auth, "launch_process") as launch,
            self.assertRaises(RuntimePreparationCancelled),
        ):
            auth.sign_in_to_hub(
                cancel_event=cancelled, progress=Mock(), authorize=Mock()
            )
        launch.assert_not_called()
        process = SimpleNamespace(
            stdin=Mock(),
            stdout=io.StringIO('{"kind":"authorize","url":"https://example.org/"}\n'),
            poll=lambda: 0,
        )
        authorize = Mock()
        with (
            patch.object(auth, "launch_process", return_value=process),
            self.assertRaisesRegex(TTSConfigurationError, "address"),
        ):
            auth.sign_in_to_hub(
                cancel_event=Event(), progress=Mock(), authorize=authorize
            )
        authorize.assert_not_called()
