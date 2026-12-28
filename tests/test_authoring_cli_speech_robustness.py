import argparse
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from tests.symlink_support import symlink_or_skip
from tests.test_authoring_robustness_asr_publication import _report
from vntts.authoring.cli import create_parser
from vntts.authoring.cli_speech_robustness import (
    SpeechRobustnessCommandError,
    handle,
)
from vntts.speech.asr_model import ManagedAsrModelError


class SpeechRobustnessCliFamilyTest(unittest.TestCase):
    def test_model_commands_use_parakeet_with_or_without_the_model_option(self):
        parser = create_parser()
        with (
            patch(
                "vntts.authoring.cli_speech_robustness.install_managed_asr_model"
            ) as install,
            patch("vntts.authoring.cli_speech_robustness.managed_asr_status") as status,
            patch("vntts.authoring.cli_speech_robustness.print_json"),
        ):
            for model_option in ([], ["--model", "parakeet"]):
                with self.subTest(model_option=model_option):
                    status.reset_mock()
                    install.reset_mock()
                    handle(parser.parse_args(["asr-model-status", *model_option]))
                    status.assert_called_once_with()
                    install.assert_not_called()
                    handle(
                        parser.parse_args(
                            ["asr-model-install", *model_option, "--source", "snapshot"]
                        )
                    )
                    install.assert_called_once_with(source=Path("snapshot"))

    def test_asr_rejects_removed_model_and_non_cpu_device(self):
        parser = create_parser()
        for arguments in (
            ["asr-model-status", "--model", "whisper"],
            ["asr-model-install", "--model", "whisper"],
            [
                "speech-robustness-asr",
                "corpus",
                "--output",
                "report",
                "--device",
                "cuda",
            ],
        ):
            with (
                self.subTest(arguments=arguments),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as failure,
            ):
                parser.parse_args(arguments)
            self.assertEqual(failure.exception.code, 2)

    def test_asr_accepts_offline_corpus_without_an_explicit_model(self):
        parser = create_parser()
        arguments = parser.parse_args(
            [
                "speech-robustness-asr",
                "corpus",
                "--output",
                "report.json",
                "--offline",
            ]
        )
        self.assertEqual(arguments.corpus, Path("corpus"))
        self.assertIsNone(arguments.model)
        self.assertTrue(arguments.offline)

    @patch("vntts.authoring.cli_speech_robustness.install_managed_asr_model")
    def test_corpus_containment_is_rejected_before_installing_model(self, install):
        for output in (
            "corpus",
            "corpus/sub/report.json",
            "corpus/../corpus/report.json",
        ):
            with (
                self.subTest(output=output),
                self.assertRaisesRegex(
                    SpeechRobustnessCommandError, "outside the immutable corpus"
                ),
            ):
                handle(
                    argparse.Namespace(
                        command="speech-robustness-asr",
                        corpus=Path("corpus"),
                        model=None,
                        output=Path(output),
                        device="cpu",
                        offline=False,
                        progress=None,
                    )
                )
        install.assert_not_called()

    @patch("vntts.authoring.cli_speech_robustness.build_speech_robustness_asr_report")
    @patch("vntts.authoring.cli_speech_robustness.resolve_managed_asr_model")
    def test_model_containment_is_rejected_before_asr_with_external_progress(
        self, resolve, build
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model = root / "model"
            model.mkdir()
            resolve.return_value = model
            for selected_model in (model, None):
                with (
                    self.subTest(model=selected_model),
                    self.assertRaisesRegex(
                        SpeechRobustnessCommandError, "outside the immutable model"
                    ),
                ):
                    handle(
                        argparse.Namespace(
                            command="speech-robustness-asr",
                            corpus=root / "corpus",
                            model=selected_model,
                            output=model / "report.json",
                            device="cpu",
                            offline=True,
                            progress=root / "progress.json",
                        )
                    )
            self.assertEqual(list(model.iterdir()), [])
            self.assertFalse((root / "progress.json").exists())
        build.assert_not_called()

    @patch("vntts.authoring.cli_speech_robustness.build_speech_robustness_asr_report")
    def test_dangling_output_symlink_cannot_publish_to_its_target(self, build):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            report = _report(root)
            build.return_value = report
            output = root / "report.json"
            target = root / "target.json"
            symlink_or_skip(output, target)
            with self.assertRaisesRegex(SpeechRobustnessCommandError, "output exists"):
                handle(
                    argparse.Namespace(
                        command="speech-robustness-asr",
                        corpus=report.corpus_directory,
                        model=report.model_directory,
                        output=output,
                        device="cpu",
                        offline=True,
                        progress=root / "progress.json",
                    )
                )
            self.assertTrue(output.is_symlink())
            self.assertFalse(target.exists())

    @patch("vntts.authoring.cli_speech_robustness.resolve_managed_asr_model")
    @patch("vntts.authoring.cli_speech_robustness.write_speech_robustness_asr_report")
    @patch("vntts.authoring.cli_speech_robustness.build_speech_robustness_asr_report")
    def test_offline_asr_resolves_managed_model_and_preserves_report_contract(
        self,
        build,
        write,
        resolve,
    ):
        resolve.return_value = Path("/managed/model")
        build.return_value = SimpleNamespace(
            report_id="report-id",
            document={"summary": {"sample_count": 2}},
        )
        arguments = argparse.Namespace(
            command="speech-robustness-asr",
            corpus=Path("corpus"),
            model=None,
            output=Path("report.json"),
            device="cpu",
            offline=True,
            progress=None,
        )
        output = io.StringIO()

        with redirect_stdout(output):
            result = handle(arguments)

        self.assertEqual(result, 0)
        resolve.assert_called_once_with()
        build.assert_called_once_with(
            Path("corpus"),
            Path("/managed/model"),
            device="cpu",
            progress_path=Path("report.json.progress.json"),
        )
        write.assert_called_once_with(build.return_value, Path("report.json").resolve())
        self.assertEqual(json.loads(output.getvalue())["report_id"], "report-id")

    @patch("vntts.authoring.cli_speech_robustness.managed_asr_status")
    def test_family_translates_domain_error_for_top_level_parser(self, status):
        status.side_effect = ManagedAsrModelError("checksum changed")

        with self.assertRaisesRegex(SpeechRobustnessCommandError, "checksum changed"):
            handle(create_parser().parse_args(["asr-model-status"]))


if __name__ == "__main__":
    unittest.main()
