import errno
import json
import os
import shutil
import stat
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from importlib.machinery import EXTENSION_SUFFIXES
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.authoring_fixtures import tree_hashes
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from tests.symlink_support import symlink_or_skip
from vntts import release_runtime as runtime_module
from vntts.release_runtime import (
    PROBE_MODULES,
    QWEN_PROBE_MODULES,
    _find_managed_interpreter,
    _probe_relocated_runtime,
    _probe_script,
    _promote_windows_runtime,
    _prune_managed_runtime,
    _prune_runtime_entrypoints,
    _replace_posix_interpreter_link,
    _runtime_interpreter,
    _runtime_site,
    stage_pocket_runtime,
    stage_speech_runtime,
)


class ReleaseRuntimeTest(unittest.TestCase):
    def test_windows_fish_probe_keeps_origins_when_driver_is_unavailable(self):
        model_name = "mlx_audio.tts.models.fish_qwen3_omni.fish_speech"
        with TemporaryDirectory() as directory:
            site = Path(directory)
            model = site / "mlx_audio/tts/models/fish_qwen3_omni/fish_speech.py"
            model.parent.mkdir(parents=True)
            model.write_text("raise AssertionError('MLX import needs a GPU')")
            core = site / "mlx" / ("core" + EXTENSION_SUFFIXES[0])
            core.parent.mkdir()
            core.touch()
            output = StringIO()
            with (
                patch("sys.platform", "win32"),
                patch("sysconfig.get_path", return_value=str(site)),
                patch(
                    "vntts.fish_cuda.prepare_fish_cuda", return_value=False
                ) as prepare,
                patch(
                    "importlib.import_module",
                    return_value=SimpleNamespace(
                        __file__=str(site / "numpy/__init__.py")
                    ),
                ) as load,
                redirect_stdout(output),
            ):
                exec(
                    _probe_script(
                        ("mlx.core", model_name, "numpy"), backend="fish-s2-pro"
                    ),
                    {},
                )
            report = json.loads(output.getvalue())
            self.assertEqual(report["status"], "hardware-unavailable")
            self.assertIn("unavailable_cuda", report)
            self.assertEqual(report["modules"]["mlx.core"], str(core))
            self.assertEqual(report["modules"][model_name], str(model))
            load.assert_called_once_with("numpy")
            prepare.assert_called_once_with()

    def test_windows_fish_probe_does_not_hide_dll_errors(self):
        with (
            patch("sys.platform", "win32"),
            patch(
                "vntts.fish_cuda.prepare_fish_cuda",
                side_effect=ImportError("CUDA DLL is missing"),
            ),
            self.assertRaisesRegex(ImportError, "CUDA DLL is missing"),
        ):
            exec(_probe_script(backend="fish-s2-pro"), {})

    def test_windows_fish_probe_imports_mlx_when_driver_is_available(self):
        output = StringIO()
        with (
            patch("sys.platform", "win32"),
            patch("vntts.fish_cuda.prepare_fish_cuda", return_value=True) as prepare,
            patch("vntts.fish_cuda.probe_fish_cuda_kernel") as probe,
            patch(
                "importlib.import_module",
                return_value=SimpleNamespace(__file__="runtime/mlx/core.pyd"),
            ) as load,
            redirect_stdout(output),
        ):
            exec(_probe_script(("mlx.core",), backend="fish-s2-pro"), {})
        self.assertEqual(json.loads(output.getvalue())["status"], "passed")
        load.assert_called_once_with("mlx.core")
        prepare.assert_called_once_with()
        probe.assert_called_once_with()

    def _promotion_fixture(self, root):
        managed = root / "_python"
        distribution = managed / "cpython"
        for relative, payload, mode in (
            ("python.exe", b"interpreter", 0o755),
            ("Lib/example.py", b"module", 0o644),
        ):
            path = distribution / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            path.chmod(mode)
            os.utime(path, ns=(1_600_000_000_000_000_000,) * 2)
        return managed, distribution / "python.exe", root / "pocket-tts"

    def test_windows_promotion_renames_without_copying(self):
        with TemporaryDirectory() as directory:
            managed, interpreter, destination = self._promotion_fixture(Path(directory))
            inode = interpreter.stat().st_ino
            with patch.object(runtime_module, "copy_regular_file") as copy:
                promoted = _promote_windows_runtime(managed, interpreter, destination)
            copy.assert_not_called()
            self.assertEqual(promoted, destination / "python.exe")
            self.assertEqual(promoted.stat().st_ino, inode)
            self.assertEqual(promoted.read_bytes(), b"interpreter")
            self.assertFalse(managed.exists())

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_windows_promotion_copy_fallback_refuses_and_recovers(self):
        for relative in ("python.exe", "Lib/example.py"):
            with self.subTest(member=relative), TemporaryDirectory() as directory:
                managed, interpreter, destination = self._promotion_fixture(
                    Path(directory)
                )
                distribution = interpreter.parent
                source = distribution / relative
                before = tree_hashes(managed)
                original_copy = runtime_module.copy_regular_file
                refused = []

                def copy(original, target, **options):
                    if Path(original) != source:
                        return original_copy(original, target, **options)
                    gate: RegularFileGate = {"path": source, "armed": True}
                    with (
                        swap_at_acquisition(self, gate),
                        self.assertRaisesRegex(OSError, "regular file") as caught,
                    ):
                        original_copy(original, target, **options)
                    self.assertFalse(Path(target).exists())
                    refused.append(caught.exception)
                    raise caught.exception

                with (
                    patch.object(
                        runtime_module.os,
                        "rename",
                        side_effect=OSError(errno.EXDEV, "cross-device move"),
                    ),
                    patch.object(runtime_module, "copy_regular_file", copy),
                    self.assertRaises(shutil.Error) as caught,
                ):
                    _promote_windows_runtime(managed, interpreter, destination)
                self.assertEqual(len(refused), 1)
                self.assertEqual(len(caught.exception.args[0]), 1)
                original, target, message = caught.exception.args[0][0]
                self.assertEqual(Path(original), source)
                self.assertEqual(Path(target), destination / relative)
                self.assertIn("regular file", message)
                self.assertEqual(tree_hashes(managed), before)
                self.assertTrue(destination.is_dir())
                shutil.rmtree(destination)
                self._assert_promotion_copy_recovery(managed, interpreter, destination)

    def _assert_promotion_copy_recovery(self, managed, interpreter, destination):
        expected = {
            path.relative_to(interpreter.parent): (
                path.read_bytes(),
                stat.S_IMODE(path.stat().st_mode),
                path.stat().st_mtime_ns,
            )
            for path in interpreter.parent.rglob("*")
            if path.is_file()
        }
        with patch.object(
            runtime_module.os,
            "rename",
            side_effect=OSError(errno.EXDEV, "cross-device move"),
        ):
            promoted = _promote_windows_runtime(managed, interpreter, destination)
        self.assertEqual(promoted, destination / "python.exe")
        self.assertFalse(managed.exists())
        for relative, (payload, mode, mtime) in expected.items():
            target = destination / relative
            self.assertEqual(target.read_bytes(), payload)
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), mode)
            self.assertEqual(target.stat().st_mtime_ns, mtime)

    def _relocation_fixture(self, root):
        runtimes = root / "speech-runtimes"
        managed = runtimes / "_python/cpython/bin/python3.14"
        module = runtimes / "pocket-tts/lib/python3.14/site-packages/example.py"
        for path, payload, mode in (
            (managed, b"interpreter", 0o755),
            (module, b"module", 0o644),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            path.chmod(mode)
            os.utime(path, ns=(1_600_000_000_000_000_000,) * 2)
        interpreter = runtimes / "pocket-tts/bin/python"
        interpreter.parent.mkdir()
        symlink_or_skip(interpreter, Path("../../_python/cpython/bin/python3.14"))
        return runtimes, managed, module

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_relocation_refuses_member_acquisition_cleans_up_and_recovers(self):
        for phase in ("interpreter", "module"):
            with self.subTest(phase=phase), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                runtimes, managed, module = self._relocation_fixture(root)
                source = managed if phase == "interpreter" else module
                before = tree_hashes(runtimes)
                original_copy = runtime_module.copy_regular_file
                refused = []
                targets = []

                def copy(original, target, **options):
                    target = Path(target)
                    targets.append(target)
                    if Path(original) != source:
                        return original_copy(original, target, **options)
                    gate: RegularFileGate = {"path": source, "armed": True}
                    with (
                        swap_at_acquisition(self, gate),
                        self.assertRaisesRegex(OSError, "regular file") as caught,
                    ):
                        original_copy(original, target, **options)
                    self.assertFalse(target.exists())
                    refused.append(caught.exception)
                    raise caught.exception

                runner = Mock()
                with (
                    patch.object(runtime_module, "copy_regular_file", copy),
                    self.assertRaises(shutil.Error) as caught,
                ):
                    _probe_relocated_runtime(
                        runtimes, platform_name="darwin", run=runner
                    )
                self.assertEqual(len(refused), 1)
                self.assertEqual(len(caught.exception.args[0]), 1)
                original, target, message = caught.exception.args[0][0]
                self.assertEqual(Path(original), source)
                self.assertIn(Path(target), targets)
                self.assertIn("regular file", message)
                self.assertTrue(targets)
                for destination in targets:
                    relocated = next(
                        parent
                        for parent in destination.parents
                        if parent.name == "speech-runtimes"
                    )
                    self.assertFalse(relocated.parent.exists())
                runner.assert_not_called()
                self.assertEqual(tree_hashes(runtimes), before)
                self._assert_relocation_metadata_and_provenance(runtimes)
                self.assertEqual(tree_hashes(runtimes), before)

    def _assert_relocation_metadata_and_provenance(self, runtimes):
        def runner(command, **options):
            interpreter = Path(command[0])
            relocated = interpreter.parents[2]
            runtime = relocated / "pocket-tts"
            self.assertEqual(command[1:4], ["-I", "-B", "-c"])
            self.assertTrue(options["check"])
            for original in runtimes.rglob("*"):
                copied = relocated / original.relative_to(runtimes)
                if original.is_symlink():
                    self.assertTrue(copied.is_symlink())
                    self.assertEqual(os.readlink(copied), os.readlink(original))
                else:
                    self.assertEqual(
                        copied.stat().st_mtime_ns, original.stat().st_mtime_ns
                    )
                    if os.name != "nt":
                        self.assertEqual(
                            stat.S_IMODE(copied.stat().st_mode),
                            stat.S_IMODE(original.stat().st_mode),
                        )
                    if original.is_file():
                        self.assertEqual(copied.read_bytes(), original.read_bytes())
            self.assertTrue(interpreter.resolve().is_file())
            return SimpleNamespace(
                stdout=json.dumps(
                    {
                        "executable": str(interpreter),
                        "prefix": str(runtime),
                        "base_prefix": str(relocated / "_python/cpython"),
                        "modules": {
                            "example": str(
                                runtime / "lib/python3.14/site-packages/example.py"
                            )
                        },
                    }
                )
            )

        report = _probe_relocated_runtime(
            runtimes,
            platform_name="darwin",
            run=runner,
            probe_modules=("example",),
        )
        self.assertEqual(set(report["modules"]), {"example"})
        self.assertFalse(Path(report["prefix"]).parent.parent.exists())

    def test_relocation_preserves_tree_metadata_and_symlinks(self):
        with TemporaryDirectory() as directory:
            runtimes, _managed, module = self._relocation_fixture(Path(directory))
            symlink_or_skip(
                runtimes / "site-alias", module.parent, target_is_directory=True
            )
            symlink_or_skip(runtimes / "missing-library", Path("absent-library"))
            module.parent.chmod(0o750)
            os.utime(module.parent, ns=(1_600_000_000_000_000_000,) * 2)
            self._assert_relocation_metadata_and_provenance(runtimes)

    def test_staging_rejects_aliased_destination_before_removing_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "project"
            backend = project / "backends" / "pocket-tts"
            backend.mkdir(parents=True)
            (backend / "uv.lock").write_text("locked", encoding="utf-8")
            outside = root / "outside"
            outside.mkdir()
            sentinel = outside / "keep.txt"
            sentinel.write_text("keep", encoding="utf-8")
            destination = root / "build" / "speech-runtimes"
            destination.parent.mkdir()
            symlink_or_skip(destination, outside, target_is_directory=True)
            run = Mock()

            with self.assertRaisesRegex(RuntimeError, "alias"):
                stage_pocket_runtime(project, destination, run=run)

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            run.assert_not_called()

    def _assert_append_rejects_aliases(
        self, make_alias, *, target_exists=True, platform_name="darwin"
    ):
        for name in ("_python", "pocket-tts"):
            with self.subTest(directory=name), TemporaryDirectory() as directory:
                root = Path(directory)
                project = root / "project"
                backend = project / "backends/pocket-tts"
                backend.mkdir(parents=True)
                (backend / "uv.lock").write_text("locked", encoding="utf-8")
                destination = root / "speech-runtimes"
                destination.mkdir()
                retained = destination / "keep.txt"
                retained.write_bytes(b"keep")
                outside = root / "outside"
                external = outside / "cpython/include/keep.txt"
                if target_exists:
                    external.parent.mkdir(parents=True)
                    external.write_bytes(b"outside")
                    interpreter = outside / "cpython/bin/python3.14"
                    interpreter.parent.mkdir()
                    interpreter.write_bytes(b"python")
                if name == "_python":
                    previous = destination / "pocket-tts/previous.txt"
                    previous.parent.mkdir()
                    previous.write_bytes(b"previous")
                make_alias(destination / name, outside)
                run = Mock()

                with self.assertRaisesRegex(RuntimeError, "must not be an alias"):
                    stage_speech_runtime(
                        project,
                        destination,
                        append=True,
                        platform_name=platform_name,
                        run=run,
                    )

                run.assert_not_called()
                self.assertEqual(retained.read_bytes(), b"keep")
                if target_exists:
                    self.assertEqual(external.read_bytes(), b"outside")
                else:
                    self.assertFalse(outside.exists())
                if name == "_python":
                    self.assertEqual(previous.read_bytes(), b"previous")

    def test_append_rejects_directory_links_before_mutating_destination(self):
        for target_exists in (True, False):
            with self.subTest(target_exists=target_exists):
                self._assert_append_rejects_aliases(
                    lambda link, target: symlink_or_skip(
                        link, target, target_is_directory=True
                    ),
                    target_exists=target_exists,
                )

    @unittest.skipUnless(sys.platform == "win32", "Windows junctions require Windows")
    def test_append_rejects_junctions_before_mutating_destination(self):
        def make_junction(link, target):
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(target)],
                check=True,
                capture_output=True,
            )
            self.assertTrue(link.is_junction())

        self._assert_append_rejects_aliases(make_junction, platform_name="win32")

    def test_staging_rejects_destination_containing_source_project(self):
        with TemporaryDirectory() as directory:
            project = Path(directory) / "project"
            backend = project / "backends" / "pocket-tts"
            backend.mkdir(parents=True)
            (backend / "uv.lock").write_text("locked", encoding="utf-8")
            sentinel = project / "source.txt"
            sentinel.write_text("keep", encoding="utf-8")
            run = Mock()

            with self.assertRaisesRegex(RuntimeError, "contains the source project"):
                stage_speech_runtime(project, project, run=run)

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            run.assert_not_called()

    def test_stages_locked_runtime_and_requires_relocation_probe(self):
        with TemporaryDirectory() as directory:
            project = Path(directory) / "project"
            backend = project / "backends" / "pocket-tts"
            backend.mkdir(parents=True)
            (backend / "uv.lock").write_text("locked", encoding="utf-8")
            (project / "pyproject.toml").write_text("[project]", encoding="utf-8")
            destination = Path(directory) / "build" / "speech-runtimes"
            outside = Path(directory) / "outside"
            outside.mkdir()
            retained = outside / "keep.txt"
            retained.write_bytes(b"keep")
            destination.mkdir(parents=True)
            symlink_or_skip(destination / "_python", outside, target_is_directory=True)
            calls = []

            def runner(command, **options):
                calls.append((command, options))
                if command[1:3] == ["python", "install"]:
                    managed_root = Path(command[command.index("--install-dir") + 1])
                    managed_python = (
                        managed_root / "cpython-3.14-test" / "bin" / "python3.14"
                    )
                    managed_python.parent.mkdir(parents=True)
                    managed_python.write_bytes(b"python")
                    return SimpleNamespace(stdout="")
                if command[1] == "venv":
                    runtime = Path(command[-1])
                    interpreter = runtime / "bin/python"
                    interpreter.parent.mkdir(parents=True)
                    interpreter.write_bytes(b"launcher")
                    (runtime / "lib/python3.14/site-packages").mkdir(parents=True)
                    return SimpleNamespace(stdout="")
                if command[1] == "sync" or command[1:3] == ["pip", "install"]:
                    return SimpleNamespace(stdout="")
                interpreter = Path(command[0])
                speech_runtimes = interpreter.parents[2]
                runtime = speech_runtimes / "pocket-tts"
                site = runtime / "lib/python3.14/site-packages"
                report = {
                    "executable": str(interpreter),
                    "prefix": str(runtime),
                    "base_prefix": str(
                        speech_runtimes / "_python" / "cpython-3.14-test"
                    ),
                    "modules": {
                        name: str(site / name / "__init__.py")
                        for name in (
                            "durable_file",
                            "numpy",
                            "platformdirs",
                            "pocket_tts",
                            "safetensors",
                            "scipy",
                            "torch",
                            "tokenizers",
                            "vntts",
                            "vntts_artifacts",
                        )
                    },
                }
                return SimpleNamespace(stdout=json.dumps(report))

            manifest_path = stage_speech_runtime(
                project,
                destination,
                platform_name="darwin",
                run=runner,
            )

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            interpreter = destination / "pocket-tts/bin/python"
            self.assertEqual(manifest["backend"], "pocket-tts")
            self.assertEqual(retained.read_bytes(), b"keep")
            self.assertTrue(interpreter.is_symlink())
            self.assertFalse(os.readlink(interpreter).startswith("/"))
            flattened = [part for command, _options in calls for part in command]
            self.assertIn("--no-bin", flattened)
            self.assertIn("--no-registry", flattened)
            self.assertIn("--frozen", flattened)
            self.assertEqual(
                sum("vntts-runtime-relocation-" in part for part in flattened),
                1,
            )

    def test_windows_stage_installs_into_the_portable_base_distribution(self):
        with TemporaryDirectory() as directory:
            project = Path(directory) / "project"
            backend = project / "backends" / "pocket-tts"
            backend.mkdir(parents=True)
            (backend / "uv.lock").write_text("locked", encoding="utf-8")
            (project / "pyproject.toml").write_text("[project]", encoding="utf-8")
            destination = Path(directory) / "build" / "speech-runtimes"
            calls = []

            def runner(command, **options):
                calls.append((command, options))
                if command[1:3] == ["python", "install"]:
                    managed_root = Path(command[command.index("--install-dir") + 1])
                    distribution = managed_root / "cpython-3.14-test"
                    (distribution / "Lib/site-packages").mkdir(parents=True)
                    (distribution / "python.exe").write_bytes(b"python")
                    return SimpleNamespace(stdout="")
                if command[1] == "export":
                    requirements = Path(command[command.index("--output-file") + 1])
                    requirements.write_text("locked==1\n", encoding="utf-8")
                    return SimpleNamespace(stdout="")
                if command[1:3] in (["pip", "sync"], ["pip", "install"]):
                    runtime = destination / "pocket-tts"
                    scripts = runtime / "Scripts"
                    scripts.mkdir(exist_ok=True)
                    (scripts / "generated.exe").write_bytes(b"entrypoint")
                    return SimpleNamespace(stdout="")
                interpreter = Path(command[0])
                runtime = interpreter.parent
                site = runtime / "Lib/site-packages"
                report = {
                    "executable": str(interpreter),
                    "prefix": str(runtime),
                    "base_prefix": str(runtime),
                    "modules": {
                        name: str(site / name / "__init__.py")
                        for name in (
                            "durable_file",
                            "numpy",
                            "platformdirs",
                            "pocket_tts",
                            "safetensors",
                            "scipy",
                            "torch",
                            "tokenizers",
                            "vntts",
                            "vntts_artifacts",
                        )
                    },
                }
                return SimpleNamespace(stdout=json.dumps(report))

            manifest_path = stage_speech_runtime(
                project,
                destination,
                platform_name="win32",
                run=runner,
            )

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            commands = [command for command, _options in calls]
            self.assertTrue((destination / "pocket-tts/python.exe").is_file())
            self.assertFalse((destination / "pocket-tts/Scripts").exists())
            self.assertFalse((destination / "_python").exists())
            self.assertEqual(
                manifest["probe"]["base_prefix"],
                manifest["probe"]["prefix"],
            )
            self.assertTrue(any(command[1] == "export" for command in commands))
            self.assertTrue(
                any(command[1:3] == ["pip", "sync"] for command in commands)
            )
            windows_installs = [
                command
                for command in commands
                if command[1:3] in (["pip", "sync"], ["pip", "install"])
            ]
            self.assertEqual(len(windows_installs), 2)
            self.assertTrue(
                all(
                    "--break-system-packages" in command for command in windows_installs
                )
            )
            self.assertFalse(any(command[1] == "venv" for command in commands))

    def test_qwen_windows_stage_keeps_pocket_and_uses_cuda_index(self):
        with TemporaryDirectory() as directory:
            project = Path(directory) / "project"
            backend = project / "backends/qwen-tts"
            backend.mkdir(parents=True)
            (backend / "uv.lock").write_text("locked", encoding="utf-8")
            (project / "pyproject.toml").write_text("[project]", encoding="utf-8")
            destination = Path(directory) / "speech-runtimes"
            (destination / "pocket-tts").mkdir(parents=True)
            pocket = destination / "pocket-tts/python.exe"
            pocket.write_bytes(b"pocket")
            calls = []

            def runner(command, **_options):
                calls.append(command)
                if command[1:3] == ["python", "install"]:
                    managed = Path(command[command.index("--install-dir") + 1])
                    distribution = managed / "cpython-3.14-test"
                    (distribution / "Lib/site-packages").mkdir(parents=True)
                    (distribution / "python.exe").write_bytes(b"python")
                elif command[1] == "export":
                    Path(command[command.index("--output-file") + 1]).write_text(
                        "torch==2.11.0+cu126", encoding="utf-8"
                    )
                return SimpleNamespace(stdout="")

            with patch(
                "vntts.release_runtime._probe_relocated_runtime", return_value={}
            ):
                manifest = stage_speech_runtime(
                    project,
                    destination,
                    backend="qwen-tts",
                    python_version="3.14",
                    platform_name="win32",
                    append=True,
                    run=runner,
                )

            self.assertEqual(pocket.read_bytes(), b"pocket")
            self.assertTrue((destination / "qwen-tts/python.exe").is_file())
            self.assertEqual(json.loads(manifest.read_text())["backend"], "qwen-tts")
            self.assertTrue(
                any(
                    command[1:3] == ["pip", "sync"]
                    and "https://download.pytorch.org/whl/cu126" in command
                    for command in calls
                )
            )

    def test_chatterbox_apple_stage_copies_standalone_worker_and_keeps_other_python(
        self,
    ):
        with (
            TemporaryDirectory() as directory,
            patch("vntts.runtime_platform.sys.platform", "darwin"),
            patch("vntts.runtime_platform.platform.machine", return_value="arm64"),
            patch("vntts.release_runtime._probe_relocated_runtime", return_value={}),
        ):
            root = Path(directory).resolve()
            project = root / "project"
            recipe = project / "backends/chatterbox-nano-mlx"
            recipe.mkdir(parents=True)
            (recipe / "uv.lock").write_text("locked")
            (project / "pyproject.toml").write_text("[project]")
            (project / "vntts").mkdir()
            names = (
                "__init__.py",
                "chatterbox_mlx_worker.py",
                "speech_worker_bootstrap.py",
            )
            for name in names:
                (project / "vntts" / name).write_text("# standalone")
            destination = root / "speech-runtimes"
            existing = destination / "_python/cpython-3.14-test/bin/python3.14"
            existing.parent.mkdir(parents=True)
            existing.write_bytes(b"old interpreter")
            existing.chmod(0o755)
            previous = destination / "pocket-tts"
            previous.mkdir()
            (previous / "model-cache").write_bytes(b"keep")
            commands = []

            def run(command, **_options):
                commands.append(command)
                if command[1:3] == ["python", "install"]:
                    self.assertEqual(command[-1], "3.12")
                    managed = destination / "_python/cpython-3.12-test/bin/python3.12"
                    managed.parent.mkdir(parents=True)
                    managed.write_bytes(b"new interpreter")
                elif command[1] == "venv":
                    runtime = Path(command[-1])
                    (runtime / "bin").mkdir(parents=True)
                    (runtime / "bin/python").write_bytes(b"venv")
                    (runtime / "lib/python3.12/site-packages").mkdir(parents=True)
                return SimpleNamespace(stdout="")

            manifest = stage_speech_runtime(
                project,
                destination,
                backend="chatterbox-nano",
                append=True,
                platform_name="darwin",
                run=run,
            )
            self.assertEqual(json.loads(manifest.read_text())["python_request"], "3.12")
            self.assertEqual(existing.read_bytes(), b"old interpreter")
            if os.name != "nt":
                self.assertTrue(existing.stat().st_mode & 0o111)
            self.assertEqual((previous / "model-cache").read_bytes(), b"keep")
            package = destination / "chatterbox-nano/lib/python3.12/site-packages/vntts"
            self.assertEqual({path.name for path in package.iterdir()}, set(names))
            sync = next(command for command in commands if command[1] == "sync")
            self.assertEqual(Path(sync[sync.index("--project") + 1]), recipe)
            self.assertFalse(
                any(command[1:3] == ["pip", "install"] for command in commands)
            )

    def test_fish_apple_stage_includes_license_and_keeps_weights_out(self):
        with (
            TemporaryDirectory() as directory,
            patch("vntts.release_runtime.platform.machine", return_value="arm64"),
            patch(
                "vntts.release_runtime._probe_relocated_runtime", return_value={}
            ) as probe,
        ):
            root = Path(directory).resolve()
            project = root / "project"
            recipe = project / "backends/fish-s2-pro"
            recipe.mkdir(parents=True)
            (recipe / "uv.lock").write_text("locked")
            (recipe / "LICENSE.md").write_text("Fish Audio Research License")
            (recipe / "Notice").write_text("Built with Fish Audio")
            (project / "pyproject.toml").write_text("[project]")
            destination = root / "speech-runtimes"
            previous = destination / "pocket-tts"
            previous.mkdir(parents=True)
            (previous / "keep").write_bytes(b"existing runtime")

            def run(command, **_options):
                if command[1:3] == ["python", "install"]:
                    managed = destination / "_python/cpython-3.14-test/bin/python3.14"
                    managed.parent.mkdir(parents=True)
                    managed.write_bytes(b"interpreter")
                elif command[1] == "venv":
                    runtime = Path(command[-1])
                    (runtime / "bin").mkdir(parents=True)
                    (runtime / "bin/python").write_bytes(b"venv")
                    (runtime / "lib/python3.14/site-packages").mkdir(parents=True)
                return SimpleNamespace(stdout="")

            manifest = stage_speech_runtime(
                project,
                destination,
                backend="fish-s2-pro",
                append=True,
                platform_name="darwin",
                run=run,
            )
            self.assertEqual(json.loads(manifest.read_text())["backend"], "fish-s2-pro")
            self.assertEqual((previous / "keep").read_bytes(), b"existing runtime")
            notices = destination / "fish-s2-pro/third-party-licenses/fish-audio"
            for name in ("LICENSE.md", "Notice"):
                self.assertEqual(
                    (notices / name).read_bytes(), (recipe / name).read_bytes()
                )
            self.assertFalse(list(destination.rglob("*.safetensors")))
            self.assertEqual(probe.call_args.kwargs["backend"], "fish-s2-pro")
            self.assertIn(
                "mlx_audio.tts.models.fish_qwen3_omni.fish_speech",
                probe.call_args.kwargs["probe_modules"],
            )
            with self.assertRaisesRegex(ValueError, "Apple Silicon or Windows x64"):
                stage_speech_runtime(
                    project,
                    destination,
                    backend="fish-s2-pro",
                    platform_name="linux",
                    run=run,
                )

    def test_fish_windows_stage_uses_shared_lock_and_keeps_notices(self):
        with (
            TemporaryDirectory() as directory,
            patch("vntts.release_runtime.platform.machine", return_value="AMD64"),
            patch(
                "vntts.release_runtime._probe_relocated_runtime", return_value={}
            ) as probe,
        ):
            root = Path(directory).resolve()
            project = root / "project"
            recipe = project / "backends/fish-s2-pro"
            recipe.mkdir(parents=True)
            (recipe / "uv.lock").write_text("locked")
            (recipe / "LICENSE.md").write_text("Fish Audio Research License")
            (recipe / "Notice").write_text("Built with Fish Audio")
            (project / "pyproject.toml").write_text("[project]")
            destination = root / "speech-runtimes"
            existing = destination / "pocket-tts/python.exe"
            existing.parent.mkdir(parents=True)
            existing.write_bytes(b"existing runtime")
            commands = []

            def run(command, **_options):
                commands.append(command)
                if command[1:3] == ["python", "install"]:
                    distribution = destination / "_python/cpython-3.14-test"
                    (distribution / "Lib/site-packages").mkdir(parents=True)
                    (distribution / "python.exe").write_bytes(b"interpreter")
                elif command[1] == "export":
                    Path(command[command.index("--output-file") + 1]).write_text(
                        "mlx-cuda-12==0.32.5", encoding="utf-8"
                    )
                return SimpleNamespace(stdout="")

            manifest = stage_speech_runtime(
                project,
                destination,
                backend="fish-s2-pro",
                append=True,
                platform_name="win32",
                run=run,
            )
            self.assertEqual(existing.read_bytes(), b"existing runtime")
            self.assertTrue((destination / "fish-s2-pro/python.exe").is_file())
            self.assertEqual(json.loads(manifest.read_text())["python_request"], "3.14")
            export = next(command for command in commands if command[1] == "export")
            self.assertEqual(Path(export[export.index("--project") + 1]), recipe)
            self.assertIn("--frozen", export)
            sync = next(
                command for command in commands if command[1:3] == ["pip", "sync"]
            )
            self.assertNotIn("--index", sync)
            notices = destination / "fish-s2-pro/third-party-licenses/fish-audio"
            for name in ("LICENSE.md", "Notice"):
                self.assertEqual(
                    (notices / name).read_bytes(), (recipe / name).read_bytes()
                )
            self.assertFalse(list(destination.rglob("*.safetensors")))
            self.assertEqual(probe.call_args.kwargs["backend"], "fish-s2-pro")

    def test_fish_windows_stage_rejects_arm_before_touching_destination(self):
        run = Mock()
        with (
            patch("vntts.release_runtime.platform.machine", return_value="ARM64"),
            self.assertRaisesRegex(ValueError, "Windows x64"),
        ):
            stage_speech_runtime(
                Path("project"),
                Path("destination"),
                backend="fish-s2-pro",
                platform_name="win32",
                run=run,
            )
        run.assert_not_called()

    def test_runtime_paths_are_platform_specific(self):
        root = Path("runtime")

        self.assertEqual(_runtime_interpreter(root, "win32"), root / "python.exe")
        self.assertEqual(_runtime_interpreter(root, "darwin"), root / "bin/python")

    def test_promotes_managed_windows_distribution_without_a_venv(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            managed_root = root / "_python"
            distribution = managed_root / "cpython-3.14-test"
            interpreter = distribution / "python.exe"
            site = distribution / "Lib/site-packages"
            site.mkdir(parents=True)
            interpreter.write_bytes(b"python")
            (site / "package.py").write_text("value = 1", encoding="utf-8")
            runtime = root / "pocket-tts"

            promoted = _promote_windows_runtime(
                managed_root,
                interpreter,
                runtime,
            )

            self.assertEqual(promoted, runtime / "python.exe")
            self.assertTrue(promoted.is_file())
            self.assertTrue((runtime / "Lib/site-packages/package.py").is_file())
            self.assertFalse(managed_root.exists())

    def test_managed_interpreter_must_be_unique_and_contained(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            interpreter = root / "cpython-3.14-test/bin/python3.14"
            interpreter.parent.mkdir(parents=True)
            interpreter.write_bytes(b"python")
            alias = root / "cpython-3.14-alias/bin/python3.14"
            alias.parent.mkdir(parents=True)
            symlink_or_skip(alias, interpreter)

            self.assertEqual(
                _find_managed_interpreter(root, "darwin", "3.14"),
                interpreter.resolve(),
            )

    def test_replaces_posix_interpreter_with_relative_managed_python_link(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = root / "speech-runtimes" / "pocket-tts"
            interpreter = runtime / "bin" / "python"
            interpreter.parent.mkdir(parents=True)
            interpreter.write_bytes(b"old")
            managed = (
                root / "speech-runtimes" / "_python" / "cpython" / "bin/python3.14"
            )
            managed.parent.mkdir(parents=True)
            managed.write_bytes(b"python")

            _replace_posix_interpreter_link(runtime, managed)

            self.assertTrue(interpreter.is_symlink())
            self.assertFalse(os.readlink(interpreter).startswith("/"))
            self.assertEqual(interpreter.resolve(), managed.resolve())

    def test_prunes_only_managed_python_development_metadata(self):
        with TemporaryDirectory() as directory:
            managed_root = Path(directory) / "_python"
            distribution = managed_root / "cpython-3.14-test"
            interpreter = distribution / "bin/python3.14"
            interpreter.parent.mkdir(parents=True)
            interpreter.write_bytes(b"python")
            standard_library = distribution / "lib/python3.14/os.py"
            standard_library.parent.mkdir(parents=True)
            standard_library.write_text("runtime", encoding="utf-8")
            for relative in (
                "include/Python.h",
                "share/man/python.1",
                "lib/pkgconfig/python.pc",
            ):
                path = distribution / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("development", encoding="utf-8")
            alias = managed_root / "cpython-3.14-alias"
            symlink_or_skip(alias, distribution)

            _prune_managed_runtime(managed_root, interpreter)

            self.assertTrue(interpreter.is_file())
            self.assertTrue(standard_library.is_file())
            self.assertFalse(alias.exists())
            self.assertFalse((distribution / "include").exists())
            self.assertFalse((distribution / "share").exists())
            self.assertFalse((distribution / "lib/pkgconfig").exists())

    def test_prunes_unused_entrypoints_and_executable_data_bits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            managed_root = root / "_python"
            managed_interpreter = managed_root / "cpython/bin/python3.14"
            managed_interpreter.parent.mkdir(parents=True)
            managed_interpreter.write_bytes(b"python")
            managed_interpreter.chmod(0o755)
            managed_lock = managed_root / ".lock"
            managed_lock.write_bytes(b"")
            managed_temp = managed_root / ".temp"
            managed_temp.mkdir()
            managed_script = managed_interpreter.parent / "pydoc3"
            managed_script.write_text("script", encoding="utf-8")
            managed_script.chmod(0o755)
            runtime = root / "pocket-tts"
            runtime_lock = runtime / ".lock"
            runtime_lock.parent.mkdir(parents=True)
            runtime_lock.write_bytes(b"")
            interpreter = runtime / "bin/python"
            interpreter.parent.mkdir(parents=True)
            symlink_or_skip(interpreter, managed_interpreter)
            entrypoint = runtime / "bin/vntts"
            entrypoint.write_text("script", encoding="utf-8")
            entrypoint.chmod(0o755)
            executable_data = runtime / "lib/python3.14/example.py"
            executable_data.parent.mkdir(parents=True)
            executable_data.write_text("data", encoding="utf-8")
            executable_data.chmod(0o755)
            outside = root / "outside"
            outside.mkdir()
            sentinel = outside / "keep.txt"
            sentinel.write_text("keep", encoding="utf-8")
            discarded_link = runtime / "bin" / "discarded-link"
            symlink_or_skip(discarded_link, outside, target_is_directory=True)

            _prune_runtime_entrypoints(
                managed_root,
                managed_interpreter,
                runtime,
                "darwin",
            )

            self.assertTrue(interpreter.is_symlink())
            self.assertFalse(entrypoint.exists())
            self.assertFalse(managed_script.exists())
            self.assertFalse(managed_lock.exists())
            self.assertFalse(managed_temp.exists())
            self.assertFalse(runtime_lock.exists())
            self.assertFalse(discarded_link.is_symlink())
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            if os.name != "nt":
                self.assertTrue(managed_interpreter.stat().st_mode & 0o111)
                self.assertFalse(executable_data.stat().st_mode & 0o111)

    def test_windows_entrypoint_pruning_preserves_distribution_root(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            managed_root = root / "removed-managed-root"
            runtime = root / "pocket-tts"
            managed_interpreter = runtime / "python.exe"
            managed_interpreter.parent.mkdir(parents=True)
            managed_interpreter.write_bytes(b"python")
            runtime_library = managed_interpreter.parent / "python314.dll"
            runtime_library.write_bytes(b"library")
            entrypoint = runtime / "Scripts/vntts.exe"
            entrypoint.parent.mkdir(parents=True)
            entrypoint.write_bytes(b"entrypoint")

            _prune_runtime_entrypoints(
                managed_root,
                managed_interpreter,
                runtime,
                "win32",
            )

            self.assertTrue(managed_interpreter.exists())
            self.assertFalse(entrypoint.exists())
            self.assertFalse(entrypoint.parent.exists())
            self.assertTrue(runtime_library.exists())

    def test_entrypoint_pruning_removes_directory_links_without_visiting_targets(self):
        for platform_name, scripts_folder in (("darwin", "bin"), ("win32", "Scripts")):
            with (
                self.subTest(platform=platform_name),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                managed = root / "_python/cpython/bin/python3.14"
                managed.parent.mkdir(parents=True)
                managed.write_bytes(b"python")
                runtime = root / "runtime"
                runtime.mkdir()
                outside = root / "outside"
                outside.mkdir()
                sentinel = outside / "keep.txt"
                sentinel.write_bytes(b"keep")
                scripts = runtime / scripts_folder
                symlink_or_skip(scripts, outside, target_is_directory=True)

                _prune_runtime_entrypoints(
                    root / "_python", managed, runtime, platform_name
                )

                self.assertEqual(sentinel.read_bytes(), b"keep")
                self.assertFalse(scripts.is_symlink())
                self.assertFalse(scripts.exists())

    @unittest.skipUnless(sys.platform == "win32", "Windows junctions require Windows")
    def test_entrypoint_pruning_removes_junctions_without_visiting_targets(self):
        for platform_name, scripts_folder in (("darwin", "bin"), ("win32", "Scripts")):
            with (
                self.subTest(platform=platform_name),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                managed = root / "_python/cpython/bin/python3.14"
                managed.parent.mkdir(parents=True)
                managed.write_bytes(b"python")
                runtime = root / "runtime"
                runtime.mkdir()
                outside = root / "outside"
                outside.mkdir()
                sentinel = outside / "keep.txt"
                sentinel.write_bytes(b"keep")
                scripts = runtime / scripts_folder
                subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(scripts), str(outside)],
                    check=True,
                    capture_output=True,
                )
                self.assertTrue(scripts.is_junction())

                _prune_runtime_entrypoints(
                    root / "_python", managed, runtime, platform_name
                )

                self.assertEqual(sentinel.read_bytes(), b"keep")
                self.assertFalse(scripts.is_junction())
                self.assertFalse(scripts.exists())

    def test_runtime_site_rejects_ambiguous_posix_layout(self):
        with TemporaryDirectory() as directory:
            runtime = Path(directory)
            for version in ("python3.14", "python3.15"):
                (runtime / "lib" / version / "site-packages").mkdir(parents=True)

            with self.assertRaisesRegex(RuntimeError, "Expected one site-packages"):
                _runtime_site(runtime, "darwin")

    def test_relocation_requires_complete_valid_runtime_origins(self):
        cases = (
            ("missing modules", "modules", None),
            ("empty modules", "modules", {}),
            ("empty executable", "executable", ""),
            ("invalid prefix", "prefix", []),
            ("empty base prefix", "base_prefix", ""),
            ("missing torch origin", "torch", None),
            ("empty torch origin", "torch", ""),
            ("invalid torch origin", "torch", 42),
        )
        with TemporaryDirectory() as directory:
            speech_runtimes = Path(directory) / "speech-runtimes"
            speech_runtimes.mkdir()
            for backend, modules in (
                ("pocket-tts", PROBE_MODULES),
                ("qwen-tts", QWEN_PROBE_MODULES),
            ):
                for label, field, value in cases:
                    with self.subTest(backend=backend, case=label):

                        def runner(command, **_options):
                            runtime = Path(command[0]).parents[1]
                            report = {
                                "executable": command[0],
                                "prefix": str(runtime),
                                "base_prefix": str(runtime),
                                "modules": {
                                    name: str(runtime / "site" / name / "__init__.py")
                                    for name in modules
                                },
                            }
                            if field == "torch":
                                report["modules"][field] = value
                            else:
                                report[field] = value
                            return SimpleNamespace(stdout=json.dumps(report))

                        with self.assertRaisesRegex(RuntimeError, "origins|provenance"):
                            _probe_relocated_runtime(
                                speech_runtimes,
                                platform_name="darwin",
                                run=runner,
                                backend=backend,
                                probe_modules=modules,
                            )

    def test_relocation_probe_rejects_dependency_outside_bundle(self):
        with TemporaryDirectory() as directory:
            speech_runtimes = Path(directory) / "speech-runtimes"
            runtime = speech_runtimes / "pocket-tts"
            interpreter = runtime / "bin/python"
            interpreter.parent.mkdir(parents=True)
            interpreter.write_bytes(b"python")
            report = {
                "executable": str(interpreter),
                "prefix": str(runtime),
                "base_prefix": str(speech_runtimes / "_python"),
                "modules": {"numpy": "/developer/.venv/numpy/__init__.py"},
            }
            runner = Mock()
            runner.return_value.stdout = json.dumps(report)

            with self.assertRaisesRegex(
                RuntimeError, "provenance failed.*module:numpy"
            ):
                _probe_relocated_runtime(
                    speech_runtimes,
                    platform_name="darwin",
                    run=runner,
                )
            self.assertIn("-B", runner.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
