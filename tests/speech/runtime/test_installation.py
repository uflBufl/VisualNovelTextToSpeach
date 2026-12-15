import json
import os
import subprocess
import sys
import tomllib
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import sync_speech_runtimes
from tests.symlink_support import symlink_or_skip
from vntts.authoring.advisory_lock import exclusive_advisory_lock
from vntts.speech.errors import TTSConfigurationError, TTSSynthesisError
from vntts.speech.runtime.installation import (
    _nvidia_driver_status,
    _runtime_install_progress,
    ensure_speech_runtime,
    runtime_installation_available,
)
from vntts.speech.runtime.layout import runtime_storage_location
from vntts.speech.runtime.ownership import (
    OWNER_SCHEMA,
    RuntimeUse,
    claim_runtime,
    cleanup_managed_runtimes,
    read_record,
)
from vntts.speech.runtime.paths import (
    find_managed_speech_runtime,
    managed_runtime_location,
    resolve_speech_runtime_paths,
)
from vntts.speech.worker.bootstrap import write_frame
from vntts.speech.worker.protocol import _read_frame
from vntts.speech.worker.runtime import probe_speech_runtime
from vntts.speech.worker.server import worker_main


class RuntimeInstallationTest(unittest.TestCase):
    def test_uv_activity_reports_real_stages_and_only_known_package_sizes(self):
        messages = []
        for line in (
            "Using CPython 3.14.6 interpreter at: /private/environment/python",
            "Creating virtual environment at: /private/environment",
            "Resolved 5 packages in 20ms",
            "Downloading torch (58.2MiB)",
            "Downloading safetensors",
            "Downloaded torch",
            "Prepared 2 packages in 1.5s",
            "Installed 5 packages in 20ms",
            "warning: token=private-response",
            "Building /private/source",
        ):
            _runtime_install_progress(line, messages.append)
        self.assertEqual(
            messages,
            [
                "Preparing Python for the speech runtime...",
                "Creating the speech runtime environment...",
                "Resolved 5 speech runtime packages",
                "Downloading speech dependency: torch (58.2MiB)",
                "Downloading speech dependency: safetensors",
                "Downloaded speech dependency: torch",
                "Prepared 2 speech runtime packages",
                "Installed 5 speech runtime packages",
            ],
        )

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.project = self.root / "backends/pocket-tts"
        self.project.mkdir(parents=True)
        (self.project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
        (self.project / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
        for patcher in (
            patch(
                "vntts.application_bundle.__file__",
                str(self.root / "vntts/application_bundle.py"),
            ),
            patch("vntts.speech.runtime.paths.get_bundle_root", return_value=None),
            patch(
                "vntts.speech.runtime.installation.get_bundle_root", return_value=None
            ),
            patch(
                "vntts.application_directories.get_local_data_directory",
                return_value=self.root / "data",
            ),
            patch("vntts.speech.runtime.installation.shutil.which", return_value="uv"),
            patch(
                "vntts.speech.runtime.installation._nvidia_driver_status",
                return_value="unknown",
            ),
            patch.dict(os.environ, {}, clear=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def make_environment(self, root):
        interpreter = root / ("python.exe" if sys.platform == "win32" else "bin/python")
        site = root / (
            "Lib/site-packages"
            if sys.platform == "win32"
            else "lib/python3.14/site-packages"
        )
        interpreter.parent.mkdir(parents=True, exist_ok=True)
        interpreter.touch()
        site.mkdir(parents=True, exist_ok=True)
        return root, interpreter, site

    def install(self, _command, *, environment, **_options):
        self.make_environment(Path(environment["UV_PROJECT_ENVIRONMENT"]))
        return b""

    def prepared_runtime(self):
        with (
            patch(
                "vntts.speech.runtime.installation.run_runtime_command",
                side_effect=self.install,
            ),
            patch("vntts.speech.worker.runtime.probe_speech_runtime", return_value={}),
        ):
            return ensure_speech_runtime("pocket-tts")

    def test_source_update_replaces_only_a_previously_installed_managed_runtime(self):
        with (
            patch("vntts.speech.runtime.layout.sys.platform", "win32"),
            patch(
                "vntts.speech.runtime.installation.platform.machine",
                return_value="AMD64",
            ),
            patch(
                "vntts.speech.runtime.installation.run_runtime_command",
                side_effect=self.install,
            ) as sync,
            patch("vntts.speech.worker.runtime.probe_speech_runtime", return_value={}),
        ):
            sync_speech_runtimes.sync_installed_runtimes()
            sync.assert_not_called()
            previous = ensure_speech_runtime("pocket-tts")[0]
            sync.reset_mock()
            (self.project / "uv.lock").write_text("version = 2\n", encoding="utf-8")
            self.assertIsNone(find_managed_speech_runtime("pocket-tts"))
            sync_speech_runtimes.sync_installed_runtimes()
            current = find_managed_speech_runtime("pocket-tts")
            self.assertIsNotNone(current)
            self.assertNotEqual(current, previous)
            self.assertTrue(previous.is_dir())
            sync_speech_runtimes.sync_installed_runtimes()
            sync.assert_called_once()

    def test_incomplete_managed_installation_does_not_opt_in_on_source_update(self):
        runtime = self.prepared_runtime()[0]
        (runtime.parent / "owner.json").unlink()
        (self.project / "uv.lock").write_text("version = 2\n", encoding="utf-8")
        with patch.object(sync_speech_runtimes, "ensure_speech_runtime") as install:
            sync_speech_runtimes.sync_installed_runtimes()
        install.assert_not_called()

    def test_active_runtime_and_unconfirmed_child_are_preserved_until_shutdown(self):
        old = self.prepared_runtime()
        use = claim_runtime("pocket-tts", old[0])
        self.assertIsNotNone(use)
        child = Mock(pid=999999, poll=Mock(return_value=None))
        use.begin_launch()
        use.launched(child)
        old[1].unlink()
        new = self.prepared_runtime()
        self.assertTrue(old[0].is_dir())
        use.close()
        self.assertTrue(use.path.exists())
        cleanup_managed_runtimes("pocket-tts", new[0])
        self.assertTrue(old[0].is_dir())
        child.poll.return_value = 0
        use.close()
        with self.assertLogs("vntts.speech.runtime.ownership", level="INFO") as logged:
            cleanup_managed_runtimes("pocket-tts", new[0])
        self.assertFalse(old[0].exists())
        self.assertIn("Removed 1", logged.output[-1])
        self.assertTrue((old[0].parents[2] / "installation.lock").is_file())

    def test_orphan_child_and_uncertain_launch_block_cleanup(self):
        old = self.prepared_runtime()
        use = claim_runtime("pocket-tts", old[0])
        use.begin_launch()
        old[1].unlink()
        new = self.prepared_runtime()
        with patch(
            "vntts.speech.runtime.ownership.inspect_process_status", return_value="dead"
        ):
            cleanup_managed_runtimes("pocket-tts", new[0])
        self.assertTrue(old[0].exists())
        child = Mock(pid=987654, poll=Mock(return_value=0))
        use.launched(child)
        with patch(
            "vntts.speech.runtime.ownership.inspect_process_status",
            side_effect=lambda pid: "live" if pid == child.pid else "dead",
        ):
            cleanup_managed_runtimes("pocket-tts", new[0])
        self.assertTrue(old[0].exists())
        with patch(
            "vntts.speech.runtime.ownership.inspect_process_status", return_value="dead"
        ):
            cleanup_managed_runtimes("pocket-tts", new[0])
        self.assertFalse(old[0].exists())

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX FIFO admission")
    def test_special_runtime_records_fail_closed_without_blocking_cleanup(self):
        old = self.prepared_runtime()
        use = claim_runtime("pocket-tts", old[0])
        old[1].unlink()
        new = self.prepared_runtime()
        native_open = os.open
        native_path_open = Path.open
        markers = (
            use.path,
            new[0].parent / "owner.json",
            new[0].parents[2] / "verified.json",
        )
        for marker in markers:
            with self.subTest(marker=marker.name):
                payload = marker.read_bytes()
                marker.unlink()
                os.mkfifo(marker)
                descriptors = []

                def observe_open(path, flags, *args, **kwargs):
                    if Path(path) == marker:
                        self.assertTrue(
                            flags & os.O_NONBLOCK,
                            "record admission must not wait for a writer",
                        )
                    descriptor = native_open(path, flags, *args, **kwargs)
                    if Path(path) == marker:
                        descriptors.append(descriptor)
                    return descriptor

                def reject_blocking_path_open(path, *args, **kwargs):
                    if path == marker:
                        self.fail("special record must not use blocking Path.open")
                    return native_path_open(path, *args, **kwargs)

                try:
                    with (
                        patch("vntts.path_safety.os.open", side_effect=observe_open),
                        patch.object(Path, "open", reject_blocking_path_open),
                    ):
                        self.assertEqual(read_record(marker), {})
                        if marker == use.path:
                            with patch(
                                "vntts.speech.runtime.ownership.inspect_process_status",
                                return_value="dead",
                            ):
                                cleanup_managed_runtimes("pocket-tts", new[0])
                            self.assertTrue(old[0].is_dir())
                        elif marker.name == "owner.json":
                            self.assertIsNone(claim_runtime("pocket-tts", new[0]))
                        else:
                            self.assertIsNone(find_managed_speech_runtime("pocket-tts"))
                    self.assertTrue(descriptors)
                    for descriptor in descriptors:
                        with self.assertRaises(OSError):
                            os.fstat(descriptor)
                finally:
                    marker.unlink()
                    marker.write_bytes(payload)
        use.close()
        cleanup_managed_runtimes("pocket-tts", new[0])
        self.assertFalse(old[0].exists())
        self.assertEqual(find_managed_speech_runtime("pocket-tts"), new[0])

    def test_runtime_claim_rejects_invalid_child_pids_before_recording_and_recovers(
        self,
    ):
        for native_os, maximum in (("posix", 0x7FFFFFFF), ("nt", 0xFFFFFFFF)):
            for pid in (True, False, 0, -1, maximum + 1, 42.0, "42", None):
                with self.subTest(native_os=native_os, pid=pid):
                    use = RuntimeUse(self.root / "claim-control")
                    use.begin_launch()
                    previous = use.path.read_bytes()
                    child = Mock(pid=pid, poll=Mock(return_value=0))
                    with patch("vntts.authoring.generation_lease.native_os", native_os):
                        with self.assertRaisesRegex(TTSConfigurationError, "malformed"):
                            use.launched(child)
                    self.assertEqual(use.path.read_bytes(), previous)
                    self.assertEqual(use.processes, [])
                    child.poll.assert_not_called()
                    use.close()
                    self.assertTrue(use.path.exists())
                    use.launched(None)
                    self.assertEqual(read_record(use.path)["children"], [])
                    use.close()
                    self.assertFalse(use.path.exists())

    def test_runtime_claim_accepts_platform_pid_limits_and_releases_exited_children(
        self,
    ):
        for native_os, maximum in (("posix", 0x7FFFFFFF), ("nt", 0xFFFFFFFF)):
            for pid in (1, maximum):
                with self.subTest(native_os=native_os, pid=pid):
                    use = RuntimeUse(self.root / "claim-control")
                    use.begin_launch()
                    child = Mock(pid=pid, poll=Mock(return_value=0))
                    with patch("vntts.authoring.generation_lease.native_os", native_os):
                        use.launched(child)
                    self.assertEqual(read_record(use.path)["children"], [pid])
                    self.assertFalse(read_record(use.path)["launching"])
                    self.assertEqual(use.processes, [child])
                    use.close()
                    child.poll.assert_called_once_with()
                    self.assertFalse(use.path.exists())

    def test_dead_windows_dword_pid_does_not_hold_runtime(self):
        old = self.prepared_runtime()
        use = claim_runtime("pocket-tts", old[0])
        use.document["parent_pid"] = 0x80000000
        use._save()
        old[1].unlink()
        new = self.prepared_runtime()

        with (
            patch("vntts.authoring.generation_lease.native_os", "nt"),
            patch(
                "vntts.speech.runtime.ownership.inspect_process_status",
                return_value="dead",
            ),
        ):
            cleanup_managed_runtimes("pocket-tts", new[0])

        self.assertFalse(old[0].exists())

    def test_failed_repair_keeps_previous_selection_and_removes_incomplete_copy(self):
        old = self.prepared_runtime()
        selected = old[0].parents[2] / "verified.json"
        original = selected.read_bytes()
        with (
            patch(
                "vntts.speech.runtime.installation.run_runtime_command",
                side_effect=self.install,
            ),
            patch(
                "vntts.speech.worker.runtime.probe_speech_runtime",
                side_effect=TTSConfigurationError("dependency import failed"),
            ),
            self.assertRaisesRegex(TTSConfigurationError, "dependency import failed"),
        ):
            ensure_speech_runtime("pocket-tts")
        self.assertEqual(selected.read_bytes(), original)
        self.assertEqual(list(old[0].parents[1].iterdir()), [old[0].parent])
        self.assertTrue(old[0].is_dir())

    def test_broken_dependencies_repair_beside_an_active_copy(self):
        old = self.prepared_runtime()
        use = claim_runtime("pocket-tts", old[0])
        self.addCleanup(use.close)

        def probe(_backend, paths, **_options):
            if paths == old:
                raise TTSConfigurationError("broken torch import")
            return {}

        with (
            patch(
                "vntts.speech.runtime.installation.run_runtime_command",
                side_effect=self.install,
            ),
            patch(
                "vntts.speech.worker.runtime.probe_speech_runtime", side_effect=probe
            ),
        ):
            new = ensure_speech_runtime("pocket-tts")
        self.assertNotEqual(new[0], old[0])
        self.assertEqual(find_managed_speech_runtime("pocket-tts"), new[0])
        self.assertTrue(old[0].is_dir())
        use.close()
        cleanup_managed_runtimes("pocket-tts", new[0])
        self.assertFalse(old[0].exists())

    def test_windows_compact_repair_preserves_claimed_legacy_v2_generation(self):
        with (
            patch("vntts.speech.runtime.layout.sys.platform", "win32"),
            patch(
                "vntts.speech.runtime.installation.platform.machine",
                return_value="AMD64",
            ),
        ):
            location = managed_runtime_location("pocket-tts")
            generation = location / "generations" / ("0123456789abcdef" * 2)
            old = self.make_environment(generation / "environment")
            owner = {
                "schema": OWNER_SCHEMA,
                "backend": "pocket-tts",
                "recipe": location.name,
                "generation": generation.name,
            }
            (generation / "owner.json").write_text(json.dumps(owner), encoding="utf-8")
            (location / "verified.json").write_text(
                json.dumps({**owner, "schema": "vntts.speech-runtime-installation-v2"}),
                encoding="utf-8",
            )
            self.assertEqual(find_managed_speech_runtime("pocket-tts"), old[0])
            self.assertEqual(resolve_speech_runtime_paths("pocket-tts"), old)
            with (
                patch("vntts.speech.runtime.installation.run_runtime_command") as run,
                patch(
                    "vntts.speech.worker.runtime.probe_speech_runtime", return_value={}
                ),
            ):
                self.assertEqual(ensure_speech_runtime("pocket-tts"), old)
                run.assert_not_called()
            old_use = claim_runtime("pocket-tts", old[0])
            self.assertIsNotNone(old_use)
            self.addCleanup(old_use.close)

            def probe(_backend, paths, **_options):
                if paths == old:
                    raise TTSConfigurationError("broken torch import")
                return {}

            with (
                patch(
                    "vntts.speech.runtime.installation.run_runtime_command",
                    side_effect=self.install,
                ),
                patch(
                    "vntts.speech.worker.runtime.probe_speech_runtime",
                    side_effect=probe,
                ),
            ):
                new = ensure_speech_runtime("pocket-tts")
            storage = runtime_storage_location(location)
            self.assertEqual(storage, location.with_name(location.name[:24]))
            self.assertEqual(new[0].parent.parent, storage / "generations")
            self.assertRegex(new[0].parent.name, r"^w-[a-z0-9_]{8}$")
            self.assertEqual(new[0].name, "e")
            marker = storage / "verified.json"
            verified = marker.read_bytes()
            receipt = read_record(marker)
            self.assertEqual(receipt["recipe"], location.name)
            self.assertEqual(
                read_record(new[0].parent / "owner.json")["recipe"], storage.name
            )
            self.assertEqual(find_managed_speech_runtime("pocket-tts"), new[0])
            suffix = "0" if location.name[-1] != "0" else "1"
            receipt["recipe"] = location.name[:-1] + suffix
            marker.write_text(json.dumps(receipt), encoding="utf-8")
            self.assertEqual(find_managed_speech_runtime("pocket-tts"), old[0])
            legacy_marker = location / "verified.json"
            legacy_verified = legacy_marker.read_bytes()
            legacy_marker.unlink()
            self.assertIsNone(find_managed_speech_runtime("pocket-tts"))
            legacy_marker.write_bytes(legacy_verified)
            marker.write_bytes(verified)
            self.assertEqual(find_managed_speech_runtime("pocket-tts"), new[0])
            new_use = claim_runtime("pocket-tts", new[0])
            self.assertIsNotNone(new_use)
            self.addCleanup(new_use.close)
            self.assertEqual(new_use.path.parent.parent, new[0].parent)
            self.assertTrue(new_use.path.is_file())
            cleanup_managed_runtimes("pocket-tts", new[0])
            self.assertTrue(old[0].is_dir())
            self.assertTrue(old_use.path.is_file())
            old_use.close()
            cleanup_managed_runtimes("pocket-tts", new[0])
            self.assertTrue(generation.is_dir())
            legacy_marker.unlink()
            cleanup_managed_runtimes("pocket-tts", new[0])
            self.assertFalse(generation.exists())
            self.assertTrue(new[0].is_dir())
            self.assertTrue(new_use.path.is_file())
            new_use.close()
            self.assertFalse(new_use.path.exists())

    def test_cancel_or_publication_failure_preserves_previous_selection(self):
        from vntts_artifacts.atomic_io import atomic_write_json

        old = self.prepared_runtime()
        selected = old[0].parents[2] / "verified.json"
        original = selected.read_bytes()
        for failure in ("cancel", "publish"):
            with self.subTest(failure=failure):
                cancellation = Event()

                def probe(_backend, paths, **_options):
                    if paths == old:
                        raise TTSConfigurationError("broken import")
                    if failure == "cancel":
                        cancellation.set()
                    return {}

                def publish(path, document):
                    if path == selected:
                        raise PermissionError("cannot publish")
                    atomic_write_json(path, document)

                with (
                    patch(
                        "vntts.speech.runtime.installation.run_runtime_command",
                        side_effect=self.install,
                    ),
                    patch(
                        "vntts.speech.worker.runtime.probe_speech_runtime",
                        side_effect=probe,
                    ),
                    patch(
                        "vntts.speech.runtime.installation.atomic_write_json",
                        side_effect=publish,
                    ),
                    self.assertRaises((TTSSynthesisError, PermissionError)),
                ):
                    ensure_speech_runtime("pocket-tts", cancellation=cancellation)
                self.assertEqual(selected.read_bytes(), original)
                self.assertEqual(list(old[0].parents[1].iterdir()), [old[0].parent])

    def test_worker_claim_is_released_after_shutdown_or_startup_failure(self):
        from tests.speech.worker.process_fixtures import FakeProcess
        from vntts.speech.worker.client import IsolatedSpeechBackend
        from vntts.voices import CharacterVoiceRegistry

        paths = self.prepared_runtime()
        for fail in (False, True):
            with self.subTest(fail=fail):
                process = FakeProcess(
                    {"type": "error", "message": "model unavailable"}
                    if fail
                    else {
                        "type": "health",
                        "backend": "pocket-tts",
                        "interpreter": str(paths[1]),
                        "prefix": str(paths[0]),
                        "runtime_site": str(paths[2]),
                        "sample_rate": 24000,
                        "modules": {},
                    }
                )
                process.pid = os.getpid()
                with (
                    patch(
                        "vntts.speech.runtime.installation.ensure_speech_runtime",
                        return_value=paths,
                    ),
                    patch(
                        "vntts.speech.backends.pocket.model.cache_roots",
                        return_value=(self.root / "models",),
                    ),
                ):
                    if fail:
                        with self.assertRaises(TTSConfigurationError):
                            IsolatedSpeechBackend(
                                "pocket-tts",
                                CharacterVoiceRegistry(),
                                process_factory=lambda *_a, **_k: process,
                            )
                    else:
                        backend = IsolatedSpeechBackend(
                            "pocket-tts",
                            CharacterVoiceRegistry(),
                            process_factory=lambda *_a, **_k: process,
                        )
                        self.assertTrue(list((paths[0].parent / "users").iterdir()))
                        backend.shutdown()
                self.assertIsNotNone(process.poll())
                self.assertEqual(list((paths[0].parent / "users").iterdir()), [])

    def test_qwen_worker_claims_reused_moss_runtime_before_launch(self):
        from vntts.speech.worker.client import IsolatedSpeechBackend

        project = self.root / "backends/moss-tts"
        project.mkdir(parents=True)
        (project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
        (project / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
        with (
            patch(
                "vntts.speech.runtime.installation.sys",
                SimpleNamespace(platform="darwin"),
            ),
            patch("platform.machine", return_value="arm64"),
            patch(
                "vntts.speech.runtime.installation.run_runtime_command",
                side_effect=self.install,
            ),
            patch("vntts.speech.worker.runtime.probe_speech_runtime", return_value={}),
        ):
            old = ensure_speech_runtime("moss-tts")
            worker = object.__new__(IsolatedSpeechBackend)
            worker._initialize_worker_state()
            worker.deferred_startup = False
            worker.name = "qwen-tts"
            worker.runtime_root = old[0]
            with (
                patch(
                    "vntts.speech.worker.client.sys", SimpleNamespace(platform="darwin")
                ),
                patch.object(IsolatedSpeechBackend, "_launch_worker"),
            ):
                worker._start_worker()
            self.assertIsNotNone(worker._runtime_use)

            old[1].unlink()
            new = ensure_speech_runtime("moss-tts")
            self.assertTrue(old[0].exists())

            worker._runtime_use.close()
            cleanup_managed_runtimes("moss-tts", new[0])
            self.assertFalse(old[0].exists())

    def test_qwen_worker_keeps_an_explicit_qwen_runtime_claim(self):
        from vntts.speech.worker.client import IsolatedSpeechBackend

        worker = object.__new__(IsolatedSpeechBackend)
        worker._initialize_worker_state()
        worker.deferred_startup = False
        worker.name = "qwen-tts"
        worker.runtime_root = Path("/runtime")
        use = Mock()
        with (
            patch("vntts.speech.worker.client.sys", SimpleNamespace(platform="darwin")),
            patch(
                "vntts.speech.runtime.ownership.claim_runtime", return_value=use
            ) as claim,
            patch.object(IsolatedSpeechBackend, "_launch_worker"),
        ):
            worker._start_worker()
        self.assertIs(worker._runtime_use, use)
        claim.assert_called_once_with("qwen-tts", worker.runtime_root)

    def test_missing_interpreter_is_repaired(self):
        old = self.prepared_runtime()
        old[1].unlink()
        new = self.prepared_runtime()
        self.assertTrue(new[1].is_file())
        self.assertNotEqual(new[0], old[0])
        self.assertFalse(old[0].exists())

    def test_cleanup_failures_do_not_reject_a_good_runtime(self):
        old = self.prepared_runtime()
        old[1].unlink()
        messages = []
        with (
            patch(
                "vntts.speech.runtime.installation.run_runtime_command",
                side_effect=self.install,
            ),
            patch("vntts.speech.worker.runtime.probe_speech_runtime", return_value={}),
            patch(
                "vntts.speech.runtime.ownership.shutil.rmtree",
                side_effect=PermissionError("in use"),
            ),
            self.assertLogs("vntts.speech.runtime.ownership", level="INFO") as logged,
        ):
            new = ensure_speech_runtime("pocket-tts", progress=messages.append)
        self.assertTrue(new[0].exists())
        self.assertTrue(old[0].exists())
        self.assertTrue(
            any("cleanup deferred: in use" in message for message in logged.output)
        )
        self.assertFalse(any("cleanup" in message for message in messages))

    def test_external_generations_behind_storage_links_are_not_managed(self):
        for name in ("speech-runtimes", "speech-runtimes/pocket-tts"):
            with (
                self.subTest(storage=name),
                TemporaryDirectory(dir=self.root) as folder,
            ):
                data = Path(folder) / "data"
                with patch(
                    "vntts.application_directories.get_local_data_directory",
                    return_value=data,
                ):
                    old, interpreter, _ = self.prepared_runtime()
                    use = claim_runtime("pocket-tts", old)
                    try:
                        interpreter.unlink()
                        current = self.prepared_runtime()[0]
                    finally:
                        use.close()
                    storage = data / name
                    external = storage.rename(Path(folder) / "external")
                    symlink_or_skip(storage, external, target_is_directory=True)

                    # An explicit override can name the physical location directly.
                    selected = current.resolve()
                    cleanup_managed_runtimes("pocket-tts", selected)
                    self.assertTrue(old.is_dir())
                    self.assertIsNone(claim_runtime("pocket-tts", selected))
                    self.assertIsNone(find_managed_speech_runtime("pocket-tts"))

    def test_cleanup_skips_unknown_ownership_and_junctions(self):
        old = self.prepared_runtime()
        use = claim_runtime("pocket-tts", old[0])
        old[1].unlink()
        new = self.prepared_runtime()
        use.close()
        with patch.object(Path, "is_junction", lambda path: path == old[0]):
            cleanup_managed_runtimes("pocket-tts", new[0])
        self.assertTrue(old[0].is_dir())
        with patch.object(Path, "is_junction", lambda path: path == use.path.parent):
            with self.assertRaisesRegex(TTSConfigurationError, "usage directory"):
                claim_runtime("pocket-tts", old[0])
        use.path.write_text("{broken", encoding="utf-8")
        cleanup_managed_runtimes("pocket-tts", new[0])
        self.assertTrue(old[0].is_dir())
        use.path.unlink()
        (old[0].parent / "owner.json").write_text("{}", encoding="utf-8")
        cleanup_managed_runtimes("pocket-tts", new[0])
        self.assertTrue(old[0].is_dir())

    def test_cleanup_skips_recipe_under_installation(self):
        old = self.prepared_runtime()
        use = claim_runtime("pocket-tts", old[0])
        old[1].unlink()
        self.prepared_runtime()  # Supersede old while its process is still active.
        with (self.project / "uv.lock").open("a", encoding="utf-8") as stream:
            stream.write("# another recipe\n")
        new = self.prepared_runtime()
        use.close()
        with exclusive_advisory_lock(old[0].parents[2] / "installation.lock"):
            cleanup_managed_runtimes("pocket-tts", new[0])
        self.assertTrue(old[0].is_dir())
        cleanup_managed_runtimes("pocket-tts", new[0])
        self.assertFalse(old[0].exists())

    def test_real_other_process_claim_protects_runtime(self):
        old = self.prepared_runtime()
        script = (
            "import sys; from pathlib import Path; "
            "from vntts import application_directories; "
            "application_directories.get_local_data_directory=lambda:Path(sys.argv[1]); "
            "from vntts.speech.runtime.ownership import claim_runtime; "
            "use=claim_runtime('pocket-tts',Path(sys.argv[2])); "
            "assert use is not None; print('ready',flush=True); "
            "sys.stdin.readline(); use.close()"
        )
        child = subprocess.Popen(
            [sys.executable, "-c", script, str(self.root / "data"), str(old[0])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            from threading import Thread

            lines = []
            ready = Event()

            def read_ready():
                lines.append(child.stdout.readline())
                ready.set()

            Thread(target=read_ready, daemon=True).start()
            self.assertTrue(ready.wait(15), "runtime claimant did not start")
            self.assertEqual(lines, ["ready\n"])
            old[1].unlink()
            new = self.prepared_runtime()
            self.assertTrue(old[0].is_dir())
            _out, error = child.communicate("stop\n", timeout=10)
            self.assertEqual(child.returncode, 0, error)
            cleanup_managed_runtimes("pocket-tts", new[0])
            self.assertFalse(old[0].exists())
        finally:
            if child.poll() is None:
                child.kill()
            child.communicate()

    def test_direct_import_keeps_runtime_claim_for_process_lifetime(self):
        from vntts.speech.runtime.activation import activate_backend_runtime

        old = self.prepared_runtime()
        with (
            patch("vntts.speech.runtime.activation._managed_runtime_uses", {}) as uses,
            patch("sys.path", list(sys.path)),
        ):
            activate_backend_runtime(
                old[0],
                environment_variable="TEST_RUNTIME",
                backend_directory="pocket-tts",
                missing_message="missing",
            )
            old[1].unlink()
            new = self.prepared_runtime()
            self.assertTrue(old[0].exists())
            self.assertEqual(len(uses), 1)
            for use in uses.values():
                use.close()
        cleanup_managed_runtimes("pocket-tts", new[0])
        self.assertFalse(old[0].exists())

    def test_install_probe_remember_reuse_and_recipe_change(self):
        progress = []
        with (
            patch(
                "vntts.speech.runtime.installation.run_runtime_command",
                side_effect=self.install,
            ) as run,
            patch(
                "vntts.speech.worker.runtime.probe_speech_runtime",
                return_value={"modules": {}},
            ) as probe,
        ):
            paths = ensure_speech_runtime("pocket-tts", progress=progress.append)
            self.assertEqual(resolve_speech_runtime_paths("pocket-tts"), paths)
            self.assertEqual(ensure_speech_runtime("pocket-tts"), paths)
            run.assert_called_once()
            self.assertEqual(probe.call_count, 2)
            command = run.call_args.args[0]
            self.assertIn("--locked", command)
            self.assertIn("3.14", command)
            self.assertNotIn("VIRTUAL_ENV", run.call_args.kwargs["environment"])
            self.assertTrue(any("Checking" in message for message in progress))
            report = run.call_args.kwargs["stderr_progress"]
            report("Downloading torch (58.2MiB)")
            self.assertEqual(
                progress[-1], "Downloading speech dependency: torch (58.2MiB)"
            )
            self.assertTrue((paths[0].parents[2] / "verified.json").is_file())
            (self.project / "uv.lock").write_text("version = 2\n", encoding="utf-8")
            self.assertIsNone(find_managed_speech_runtime("pocket-tts"))
            updated = ensure_speech_runtime("pocket-tts")
            self.assertNotEqual(paths[0], updated[0])
            self.assertTrue(paths[0].is_dir())
            old_use = claim_runtime("pocket-tts", paths[0])
            self.assertIsNotNone(old_use)
            old_use.close()

    def test_legacy_runtime_alias_outside_managed_storage_is_rejected(self):
        from vntts_artifacts.atomic_io import atomic_write_json

        location = managed_runtime_location("pocket-tts")
        location.mkdir(parents=True)
        outside = self.root / "outside-runtime"
        outside.mkdir()
        symlink_or_skip(
            location / "environment",
            outside,
            target_is_directory=True,
        )
        atomic_write_json(
            location / "verified.json",
            {
                "schema": "vntts.speech-runtime-installation-v1",
                "backend": "pocket-tts",
                "recipe": location.name,
            },
        )

        self.assertIsNone(find_managed_speech_runtime("pocket-tts"))

    def test_aliased_verification_marker_is_rejected(self):
        runtime = self.prepared_runtime()[0]
        marker = runtime.parents[2] / "verified.json"
        outside = self.root / "outside-verification.json"
        outside.write_bytes(marker.read_bytes())
        marker.unlink()
        symlink_or_skip(marker, outside)

        self.assertIsNone(find_managed_speech_runtime("pocket-tts"))

    def test_aliased_generation_owner_marker_is_rejected(self):
        runtime = self.prepared_runtime()[0]
        marker = runtime.parent / "owner.json"
        outside = self.root / "outside-owner.json"
        outside.write_bytes(marker.read_bytes())
        marker.unlink()
        symlink_or_skip(marker, outside)

        self.assertIsNone(find_managed_speech_runtime("pocket-tts"))

    def test_oversized_verification_marker_is_rejected(self):
        runtime = self.prepared_runtime()[0]
        marker = runtime.parents[2] / "verified.json"
        report = json.loads(marker.read_text(encoding="utf-8"))
        report["padding"] = "x" * (64 * 1024)
        marker.write_text(json.dumps(report), encoding="utf-8")

        self.assertIsNone(find_managed_speech_runtime("pocket-tts"))

    def test_oversized_generation_owner_marker_is_rejected(self):
        runtime = self.prepared_runtime()[0]
        marker = runtime.parent / "owner.json"
        marker.write_text(
            " " * (64 * 1024) + marker.read_text(encoding="utf-8"),
            encoding="utf-8",
        )

        self.assertIsNone(find_managed_speech_runtime("pocket-tts"))

    def test_failed_probe_is_not_discovered_and_retry_can_finish(self):
        with (
            patch(
                "vntts.speech.runtime.installation.run_runtime_command",
                side_effect=self.install,
            ),
            patch(
                "vntts.speech.worker.runtime.probe_speech_runtime",
                side_effect=TTSConfigurationError("bad import"),
            ) as probe,
        ):
            with self.assertRaisesRegex(TTSConfigurationError, "bad import"):
                ensure_speech_runtime("pocket-tts")
            self.assertIsNone(find_managed_speech_runtime("pocket-tts"))
            probe.side_effect = None
            probe.return_value = {}
            self.assertEqual(
                ensure_speech_runtime("pocket-tts")[0],
                find_managed_speech_runtime("pocket-tts"),
            )

    def test_cancelled_install_does_not_publish_ready_marker(self):
        cancellation = Event()

        def cancelled(*args, **kwargs):
            self.install(*args, **kwargs)
            cancellation.set()

        with (
            patch(
                "vntts.speech.runtime.installation.run_runtime_command",
                side_effect=cancelled,
            ),
            patch("vntts.speech.worker.runtime.probe_speech_runtime", return_value={}),
            self.assertRaisesRegex(TTSSynthesisError, "cancelled"),
        ):
            ensure_speech_runtime("pocket-tts", cancellation=cancellation)
        self.assertIsNone(find_managed_speech_runtime("pocket-tts"))

    def test_recipe_changed_during_sync_is_not_published(self):
        def changed(*args, **kwargs):
            self.install(*args, **kwargs)
            (self.project / "uv.lock").write_text("version = 3\n", encoding="utf-8")

        location = runtime_storage_location(managed_runtime_location("pocket-tts"))
        with (
            patch(
                "vntts.speech.runtime.installation.run_runtime_command",
                side_effect=changed,
            ),
            patch("vntts.speech.worker.runtime.probe_speech_runtime", return_value={}),
            self.assertRaisesRegex(TTSConfigurationError, "recipe changed"),
        ):
            ensure_speech_runtime("pocket-tts")
        self.assertFalse((location / "verified.json").exists())

    def test_legacy_environment_is_preserved_while_replacement_is_published(self):
        location = managed_runtime_location("pocket-tts")
        location.mkdir(parents=True)
        legacy = self.make_environment(location / "environment")
        (location / "verified.json").write_text("{}", encoding="utf-8")
        with (
            patch(
                "vntts.speech.runtime.installation.run_runtime_command",
                side_effect=self.install,
            ),
            patch("vntts.speech.worker.runtime.probe_speech_runtime", return_value={}),
        ):
            replacement = ensure_speech_runtime("pocket-tts")
        self.assertNotEqual(replacement, legacy)
        self.assertTrue(legacy[0].is_dir())

    def test_already_cancelled_preparation_never_launches_a_child(self):
        cancellation = Event()
        cancellation.set()
        with patch("vntts.speech.runtime.preparation.launch_process") as popen:
            with self.assertRaisesRegex(TTSSynthesisError, "cancelled"):
                ensure_speech_runtime("pocket-tts", cancellation=cancellation)
            popen.assert_not_called()

    def test_user_source_explicit_and_packaged_environments_are_not_modified(self):
        with patch("vntts.speech.runtime.installation.run_runtime_command") as run:
            source = self.make_environment(self.project / ".venv")
            self.assertEqual(ensure_speech_runtime("pocket-tts"), source)
            explicit = self.make_environment(self.root / "explicit")
            self.assertEqual(
                ensure_speech_runtime("pocket-tts", runtime_directory=explicit[0]),
                explicit,
            )
            with self.assertRaises(TTSConfigurationError):
                ensure_speech_runtime(
                    "pocket-tts", runtime_directory=self.root / "missing"
                )
            with patch.dict(
                os.environ, {"VNTTS_POCKET_TTS_RUNTIME": str(self.root / "missing")}
            ):
                with self.assertRaises(TTSConfigurationError):
                    ensure_speech_runtime("pocket-tts")
            with (
                patch(
                    "vntts.speech.runtime.paths.get_bundle_root",
                    return_value=self.root / "bundle",
                ),
                patch(
                    "vntts.speech.runtime.paths.find_bundled_speech_runtime",
                    return_value=None,
                ),
                patch(
                    "vntts.speech.runtime.installation.get_bundle_root",
                    return_value=self.root / "bundle",
                ),
                self.assertRaisesRegex(
                    TTSConfigurationError, "complete release package"
                ) as error,
            ):
                ensure_speech_runtime("pocket-tts")
            self.assertNotIn("uv sync", str(error.exception))
            run.assert_not_called()

    def test_qualification_never_promotes_cuda_or_unsupported_hosts(self):
        for host, machine, backend, expected in (
            ("win32", "AMD64", "pocket-tts", True),
            ("linux", "x86_64", "pocket-tts", True),
            ("darwin", "arm64", "pocket-tts", True),
            ("darwin", "x86_64", "pocket-tts", False),
            ("win32", "arm64", "pocket-tts", False),
            ("win32", "AMD64", "moss-tts-delay", False),
            ("win32", "AMD64", "moss-tts", False),
            ("win32", "AMD64", "qwen-tts", True),
            ("darwin", "arm64", "qwen-tts", False),
            ("darwin", "arm64", "moss-tts", True),
            ("darwin", "arm64", "fish-s2-pro", True),
            ("darwin", "x86_64", "fish-s2-pro", False),
            ("win32", "AMD64", "fish-s2-pro", False),
            ("win32", "x86_64", "fish-s2-pro", False),
            ("win32", "arm64", "fish-s2-pro", False),
            ("linux", "x86_64", "fish-s2-pro", False),
        ):
            with (
                self.subTest(host=host, machine=machine, backend=backend),
                patch(
                    "vntts.speech.runtime.installation.sys",
                    SimpleNamespace(platform=host),
                ),
                patch(
                    "vntts.speech.runtime.platform.sys", SimpleNamespace(platform=host)
                ),
                patch(
                    "vntts.speech.runtime.installation.platform.machine",
                    return_value=machine,
                ),
                patch(
                    "vntts.speech.runtime.installation.source_runtime_project",
                    return_value=self.project,
                ),
            ):
                self.assertEqual(runtime_installation_available(backend), expected)

    def test_qwen_windows_install_requires_an_nvidia_driver(self):
        self.project.rename(self.root / "backends/qwen-tts")
        with (
            patch("sys.platform", "win32"),
            patch("platform.machine", return_value="AMD64"),
            patch(
                "vntts.speech.runtime.installation._nvidia_driver_status",
                return_value="not-detected",
            ),
            patch("vntts.speech.runtime.installation.run_runtime_command") as run,
            self.assertRaisesRegex(
                TTSConfigurationError,
                "Qwen3-TTS requires a working NVIDIA driver on Windows",
            ),
        ):
            ensure_speech_runtime("qwen-tts")
        run.assert_not_called()

    def test_fish_windows_ignores_existing_python_runtime(self):
        with (
            patch("sys.platform", "win32"),
            patch("platform.machine", return_value="AMD64"),
            patch("vntts.speech.worker.runtime.probe_speech_runtime") as probe,
            patch("vntts.speech.runtime.installation.run_runtime_command") as run,
        ):
            runtime = self.make_environment(self.root / "fish")[0]
            with self.assertRaisesRegex(TTSConfigurationError, "GGUF"):
                ensure_speech_runtime("fish-s2-pro", runtime_directory=runtime)
            self.assertTrue(runtime.is_dir())
            probe.assert_not_called()
            run.assert_not_called()

    def test_fish_apple_install_preserves_locked_recipe_and_python(self):
        self.project = self.project.rename(self.root / "backends/fish-s2-pro")
        with (
            patch("sys.platform", "darwin"),
            patch("platform.machine", return_value="arm64"),
            patch(
                "vntts.speech.runtime.installation.run_runtime_command",
                side_effect=self.install,
            ) as run,
            patch(
                "vntts.speech.worker.runtime.probe_speech_runtime", return_value={}
            ) as probe,
            self.assertLogs(
                "vntts.speech.runtime.installation", level="INFO"
            ) as logged,
        ):
            paths = ensure_speech_runtime("fish-s2-pro")
        command = run.call_args.args[0]
        self.assertIn("--locked", command)
        self.assertEqual(command[command.index("--python") + 1], "3.14")
        self.assertEqual(command[command.index("--project") + 1], str(self.project))
        self.assertEqual(probe.call_args.args, ("fish-s2-pro", paths))
        self.assertIn("Fish S2 Pro runtime for Apple Silicon", logged.output[0])
        self.assertNotIn("Pocket TTS", logged.output[0])

    def test_apple_chatterbox_install_selects_python312_without_using_legacy_venv(self):
        from vntts.speech.runtime.platform import runtime_python_version

        with (
            patch("vntts.speech.runtime.platform.sys.platform", "darwin"),
            patch(
                "vntts.speech.runtime.platform.platform.machine", return_value="arm64"
            ),
            patch(
                "vntts.speech.runtime.installation.source_runtime_project",
                return_value=self.project,
            ),
        ):
            self.assertTrue(runtime_installation_available("chatterbox-nano"))
            self.assertEqual(runtime_python_version("chatterbox-nano"), "3.12")
            with patch(
                "vntts.speech.runtime.platform.platform.machine", return_value="x86_64"
            ):
                self.assertFalse(runtime_installation_available("chatterbox-nano"))
                self.assertEqual(runtime_python_version("chatterbox-nano"), "3.14")

    def test_concurrent_installation_does_not_start_another_sync(self):
        location = runtime_storage_location(managed_runtime_location("pocket-tts"))
        with (
            exclusive_advisory_lock(location / "installation.lock"),
            patch("vntts.speech.runtime.installation.run_runtime_command") as run,
            self.assertRaisesRegex(TTSConfigurationError, "Another window"),
        ):
            ensure_speech_runtime("pocket-tts")
        run.assert_not_called()

    def test_nvidia_discovery_is_bounded_and_never_swallows_cancellation(self):
        with (
            patch(
                "vntts.speech.runtime.installation.sys",
                SimpleNamespace(platform="win32"),
            ),
            patch(
                "vntts.speech.runtime.installation.run_runtime_command",
                return_value=b"580.88\n",
            ) as run,
        ):
            self.assertEqual(_nvidia_driver_status(None), "detected")
            self.assertEqual(run.call_args.kwargs["timeout"], 5)
            run.side_effect = TTSConfigurationError("driver unavailable")
            self.assertEqual(_nvidia_driver_status(None), "unknown")
            run.side_effect = TTSSynthesisError("cancelled")
            with self.assertRaises(TTSSynthesisError):
                _nvidia_driver_status(None)
            with patch(
                "vntts.speech.runtime.installation.shutil.which", return_value=None
            ):
                self.assertEqual(_nvidia_driver_status(None), "unknown")

    def test_worker_runtime_probe_never_constructs_model(self):
        source, output = BytesIO(), BytesIO()
        write_frame(
            source,
            {
                "type": "runtime_probe",
                "backend": "pocket-tts",
                "runtime_site": str(self.root),
            },
        )
        source.seek(0)
        factory = Mock(side_effect=AssertionError("model must not load"))
        with patch(
            "vntts.speech.worker.server._module_health",
            return_value={"torch": {"version": "test"}},
        ):
            code = worker_main(
                input_stream=source,
                output_stream=output,
                backend_classes={"pocket-tts": factory},
            )
        self.assertEqual(code, 0)
        output.seek(0)
        self.assertEqual(_read_frame(output)[0]["type"], "runtime_health")
        factory.assert_not_called()

    def test_probe_rejects_wrong_environment(self):
        paths = self.make_environment(self.root / "environment")
        output = BytesIO()
        write_frame(
            output,
            {
                "type": "runtime_health",
                "backend": "pocket-tts",
                "prefix": str(self.root),
            },
        )
        with (
            patch(
                "vntts.speech.runtime.preparation.run_runtime_command",
                return_value=output.getvalue(),
            ),
            self.assertRaisesRegex(TTSConfigurationError, "verification failed"),
        ):
            probe_speech_runtime("pocket-tts", paths)

    def test_probe_caches_imports_only_for_managed_source_runtimes(self):
        managed = self.prepared_runtime()
        external = self.make_environment(self.root / "external")
        for paths, bundle, cache_imports in (
            (managed, None, True),
            (external, None, False),
            (managed, self.root / "bundle", False),
        ):
            root, interpreter, site = paths
            output = BytesIO()
            write_frame(
                output,
                {
                    "type": "runtime_health",
                    "backend": "pocket-tts",
                    "interpreter": str(interpreter),
                    "prefix": str(root),
                    "runtime_site": str(site),
                },
            )
            with (
                self.subTest(runtime=root, bundle=bundle),
                patch(
                    "vntts.speech.worker.runtime.get_bundle_root", return_value=bundle
                ),
                patch(
                    "vntts.speech.runtime.preparation.run_runtime_command",
                    return_value=output.getvalue(),
                ) as run,
            ):
                probe_speech_runtime("pocket-tts", paths)
                command = run.call_args.args[0]
                self.assertIn("-I", command)
                self.assertEqual("-B" not in command, cache_imports)
                self.assertEqual(command[-1], "" if bundle else str(self.root))

    def test_pocket_lock_is_cpu_only(self):
        project = Path(__file__).resolve().parents[3] / "backends/pocket-tts"
        lock = tomllib.loads((project / "uv.lock").read_text(encoding="utf-8"))
        torch = [package for package in lock["package"] if package["name"] == "torch"]
        self.assertTrue(torch)
        self.assertTrue(
            all(
                package["source"]["registry"] == "https://download.pytorch.org/whl/cpu"
                for package in torch
            )
        )
        self.assertFalse(
            any(
                package["name"].startswith(("nvidia-", "cuda-"))
                for package in lock["package"]
            )
        )
