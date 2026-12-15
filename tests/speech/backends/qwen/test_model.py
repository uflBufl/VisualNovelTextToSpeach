"""Qwen admission must follow the runtime and recheck local pinned assets."""

import json
import os
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from vntts.speech.backends.qwen.model import (
    QWEN_CUDA_MODEL,
    QWEN_CUDA_REVISION,
    QWEN_MODEL,
    QWEN_REVISION,
    ensure_qwen_runtime,
    qwen_assets_status,
    resolve_qwen_runtime_paths,
)
from vntts.speech.errors import TTSConfigurationError


class QwenModelTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("VNTTS_QWEN_RUNTIME", None)

    def test_runtime_resolution_matches_macos_shared_moss_and_windows_qwen(self):
        for platform, expected in (("darwin", "moss-tts"), ("win32", "qwen-tts")):
            with (
                self.subTest(platform=platform),
                patch("vntts.speech.backends.qwen.model.sys.platform", platform),
                patch(
                    "vntts.speech.worker.runtime.resolve_speech_runtime_paths"
                ) as resolve,
            ):
                resolve_qwen_runtime_paths()
                resolve.assert_called_once_with(expected, None)

    def test_explicit_runtime_and_qwen_override_precede_shared_moss_runtime(self):
        with (
            patch("vntts.speech.backends.qwen.model.sys.platform", "darwin"),
            patch(
                "vntts.speech.worker.runtime.resolve_speech_runtime_paths"
            ) as resolve,
        ):
            os.environ["VNTTS_QWEN_RUNTIME"] = str(self.root / "configured")
            resolve_qwen_runtime_paths()
            resolve.assert_called_with("qwen-tts", str(self.root / "configured"))
            resolve_qwen_runtime_paths(self.root / "explicit")
            resolve.assert_called_with("qwen-tts", self.root / "explicit")

    def test_runtime_preparation_uses_the_same_selection_and_cancellation(self):
        cancelled = Event()
        progress = Mock()
        with (
            patch("vntts.speech.backends.qwen.model.sys.platform", "darwin"),
            patch("vntts.runtime_installation.ensure_speech_runtime") as ensure,
        ):
            ensure_qwen_runtime(cancellation=cancelled, progress=progress)
        ensure.assert_called_once_with(
            "moss-tts",
            runtime_directory=None,
            cancellation=cancelled,
            progress=progress,
        )

    def _cached_model(self, source, revision):
        metadata = self.root / ".vntts-metadata"
        metadata.mkdir(exist_ok=True)
        manifest = (
            metadata / f"{sha256(f'{source}@{revision}'.encode()).hexdigest()}.json"
        )
        manifest.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "source": source,
                    "revision": revision,
                    "files": [["config.json", 2], ["model.safetensors", 7]],
                }
            )
        )
        snapshot = (
            self.root / f"models--{source.replace('/', '--')}" / "snapshots" / revision
        )
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_bytes(b"{}")
        (snapshot / "model.safetensors").write_bytes(b"weights")
        return snapshot

    def test_offline_readiness_rechecks_files_after_removal_or_size_change(self):
        for platform, source, revision in (
            ("darwin", QWEN_MODEL, QWEN_REVISION),
            ("win32", QWEN_CUDA_MODEL, QWEN_CUDA_REVISION),
        ):
            with self.subTest(platform=platform):
                snapshot = self._cached_model(source, revision)
                with (
                    patch("vntts.speech.backends.qwen.model.sys.platform", platform),
                    patch(
                        "vntts.speech.backends.qwen.model.resolve_qwen_runtime_paths"
                    ),
                    patch(
                        "huggingface_hub.HfApi.repo_info",
                        side_effect=AssertionError("network"),
                    ),
                ):
                    self.assertTrue(qwen_assets_status(cache_dir=self.root).ready)
                    (snapshot / "model.safetensors").write_bytes(b"short")
                    self.assertFalse(qwen_assets_status(cache_dir=self.root).ready)
                    (snapshot / "model.safetensors").unlink()
                    self.assertFalse(qwen_assets_status(cache_dir=self.root).ready)

    def test_cached_weights_do_not_admit_a_missing_runtime(self):
        self._cached_model(QWEN_MODEL, QWEN_REVISION)
        with (
            patch("vntts.speech.backends.qwen.model.sys.platform", "darwin"),
            patch(
                "vntts.speech.backends.qwen.model.resolve_qwen_runtime_paths",
                side_effect=TTSConfigurationError("missing runtime"),
            ),
            patch(
                "vntts.speech.backends.qwen.model.inspect_snapshot",
                side_effect=AssertionError("unnecessary inspection"),
            ),
        ):
            status = qwen_assets_status(cache_dir=self.root)
        self.assertFalse(status.ready)
        self.assertIn("runtime", status.reason)

    def test_removing_an_installed_shared_runtime_invalidates_ready_assets(self):
        self._cached_model(QWEN_MODEL, QWEN_REVISION)
        runtime = self.root / "runtime"
        interpreter = runtime / "bin" / "python"
        interpreter.parent.mkdir(parents=True)
        interpreter.write_bytes(b"runtime")
        (runtime / "lib" / "python3.14" / "site-packages").mkdir(parents=True)
        with (
            patch("vntts.speech.backends.qwen.model.sys.platform", "darwin"),
            patch.dict(os.environ, {"VNTTS_MOSS_RUNTIME": str(runtime)}),
            patch(
                "huggingface_hub.HfApi.repo_info", side_effect=AssertionError("network")
            ),
        ):
            self.assertTrue(qwen_assets_status(cache_dir=self.root).ready)
            interpreter.unlink()
            self.assertFalse(qwen_assets_status(cache_dir=self.root).ready)

    def test_missing_local_metadata_is_not_a_network_probe(self):
        with (
            patch("vntts.speech.backends.qwen.model.sys.platform", "darwin"),
            patch("vntts.speech.backends.qwen.model.resolve_qwen_runtime_paths"),
            patch(
                "huggingface_hub.HfApi.repo_info", side_effect=AssertionError("network")
            ),
        ):
            self.assertFalse(qwen_assets_status(cache_dir=self.root).ready)
