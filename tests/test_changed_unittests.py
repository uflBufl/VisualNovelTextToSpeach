import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.run_changed_unittests import changed_paths, select_test_modules


class ChangedUnittestsTest(unittest.TestCase):
    def test_non_python_changes_do_not_enumerate_or_parse_modules(self):
        for changed in (
            set(),
            {"todo.md", "docs/usage.md"},
            {"uv.lock"},
            {"unknown.fixture"},
        ):
            with (
                self.subTest(changed=changed),
                patch("scripts.run_changed_unittests._module_files") as files,
                patch("scripts.run_changed_unittests._reverse_dependencies") as imports,
            ):
                selected, reason = select_test_modules(changed)
                if changed & {"uv.lock", "unknown.fixture"}:
                    self.assertIsNone(selected)
                    self.assertIsNotNone(reason)
                else:
                    self.assertEqual((selected, reason), ([], None))
                files.assert_not_called()
                imports.assert_not_called()

    def test_changed_python_import_errors_still_require_full_suite(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bad.py"
            path.write_text("def unfinished(\n", encoding="utf-8")
            selected, reason = select_test_modules(
                {"vntts/bad.py"}, {"vntts.bad": path}
            )
        self.assertIsNone(selected)
        self.assertIn("cannot map Python imports", reason)

    def test_nested_tests_follow_package_fixture_and_source_changes(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("scripts.run_changed_unittests.ROOT", root))
        sources = {
            "vntts/reading/live.py": "VALUE = 1",
            "tests/reading/__init__.py": "",
            "tests/reading/helpers.py": "from vntts.reading.live import VALUE",
            "tests/reading/test_runtime.py": "from .helpers import VALUE",
            "tests/reading/test_session.py": "",
            "tests/test_session.py": "",
        }
        for name, source in sources.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source, encoding="utf-8")

        for changed in (
            "vntts/reading/live.py",
            "tests/reading/helpers.py",
            "tests/reading/test_runtime.py",
        ):
            with self.subTest(changed=changed):
                self.assertEqual(
                    select_test_modules({changed}),
                    (["tests.reading.test_runtime"], None),
                )
        self.assertEqual(
            select_test_modules({"tests/reading/__init__.py"}),
            (["tests.reading.test_runtime", "tests.reading.test_session"], None),
        )

    def test_import_cache_reuses_only_unchanged_sources_and_module_inventory(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("scripts.run_changed_unittests.ROOT", root))
        (root / "vntts").mkdir()
        (root / "tests").mkdir()
        (root / "vntts/one.py").touch()
        (root / "vntts/two.py").touch()
        consumer = root / "tests/test_import.py"
        consumer.write_text("import vntts.one", encoding="utf-8")
        expected = (["tests.test_import"], None)
        self.assertEqual(select_test_modules({"vntts/one.py"}), expected)
        with patch("scripts.run_changed_unittests._imports") as parse:
            self.assertEqual(select_test_modules({"vntts/one.py"}), expected)
            parse.assert_not_called()

        consumer.write_text("import vntts.two", encoding="utf-8")
        self.assertEqual(select_test_modules({"vntts/two.py"}), expected)
        self.assertIsNone(select_test_modules({"vntts/one.py"})[0])
        consumer.write_text("import vntts.new", encoding="utf-8")
        self.assertIsNone(select_test_modules({"vntts/two.py"})[0])
        (root / "vntts/new.py").touch()
        self.assertEqual(select_test_modules({"vntts/new.py"}), expected)

        cache = root / "__pycache__/changed-unittests.cache"
        cache.write_bytes(b"truncated")
        self.assertEqual(select_test_modules({"vntts/new.py"}), expected)
        consumer.write_text("import (", encoding="utf-8")
        self.assertIsNone(select_test_modules({"vntts/new.py"})[0])

    def test_local_imports_follow_callers_and_whole_module_consumers(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        sources = {
            "vntts": "",
            "vntts.backend": "VALUE = 1",
            "vntts.api": (
                "def _load():\n"
                "    from .backend import VALUE\n"
                "    return VALUE\n"
                "async def fetch(): return _load()\n"
                "class Reader:\n"
                "    def read(self): return _load()\n"
                "def unrelated(): pass\n"
            ),
            "vntts.facade": "from .api import fetch as read",
            "tests.test_alias": "from vntts.facade import read",
            "tests.test_class": "from vntts.api import Reader",
            "tests.test_module": "from vntts import api",
            "tests.test_import": "import vntts.api as service",
            "tests.test_star": "from vntts.api import *",
            "tests.test_child": "command = ['python', '-m', 'vntts.api']",
            "tests.test_inline": (
                "probe = '    from vntts.api import fetch'\n"
                "command = ['python', '-c', probe]"
            ),
            "vntts.probe": (
                "module = 'vntts.api'\n"
                "command = ['python', '-c', f'from {module} import fetch']"
            ),
            "tests.test_dynamic": "from vntts.probe import command",
            "tests.test_unrelated": "from vntts.api import unrelated",
            "tests.fixture": "def helper(): from vntts.api import fetch",
            "tests.test_fixture": "from .fixture import helper",
        }
        modules = {}
        for module, source in sources.items():
            path = root / f"{module}.py"
            path.write_text(source, encoding="utf-8")
            modules[module] = path

        consumers = sorted(name for name in modules if name.startswith("tests.test_"))
        self.assertEqual(
            select_test_modules({"vntts/api.py"}, modules), (consumers, None)
        )
        self.assertEqual(
            select_test_modules({"vntts/__init__.py"}, modules), (consumers, None)
        )
        consumers.remove("tests.test_unrelated")
        self.assertEqual(
            select_test_modules({"vntts/backend.py"}, modules), (consumers, None)
        )

    def test_local_module_names_and_inline_probes_follow_only_their_callers(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        sources = {
            "vntts.backend": "VALUE = 1",
            "vntts.api": (
                "import sys\n"
                "from importlib import import_module as load\n"
                "def fingerprint(): return sys.modules.get('vntts.backend')\n"
                "async def direct(): return load('vntts.backend')\n"
                "def command(): return ['python', '-c', 'from vntts.backend import VALUE']\n"
                "def _bootstrap():\n"
                "    name = 'vntts.backend'\n"
                "    return f'from {name} import VALUE'\n"
                "def probe(): return ['python', '-c', _bootstrap()]\n"
                "def unrelated(): pass\n"
            ),
            "tests.test_backend": "import vntts.backend",
            "tests.test_identity": "from vntts.api import fingerprint",
            "tests.test_dynamic": "from vntts.api import direct",
            "tests.test_command": "from vntts.api import command",
            "tests.test_generated": "from vntts.api import probe",
            "tests.test_whole": "import vntts.api",
            "tests.test_unrelated": "from vntts.api import unrelated",
        }
        modules = {}
        for module, source in sources.items():
            path = root / f"{module}.py"
            path.write_text(source)
            modules[module] = path

        self.assertEqual(
            select_test_modules({"vntts/backend.py"}, modules),
            (
                [
                    "tests.test_backend",
                    "tests.test_command",
                    "tests.test_dynamic",
                    "tests.test_generated",
                    "tests.test_identity",
                    "tests.test_whole",
                ],
                None,
            ),
        )

    def test_eager_and_shared_module_names_reach_every_named_import(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        modules = {
            name: root / f"{name}.py"
            for name in (
                "vntts.backend",
                "vntts.api",
                "tests.test_backend",
                "tests.test_consumer",
            )
        }
        modules["vntts.backend"].write_text("VALUE = 1")
        modules["tests.test_backend"].write_text("import vntts.backend")
        modules["tests.test_consumer"].write_text("from vntts.api import read")
        for binding in (
            "class Config: backend = load('vntts.backend')",
            "def unused(backend=load('vntts.backend')): pass",
            "def call(fn): return fn()\n@call\ndef setup(): return load('vntts.backend')",
            "def setup():\n    global NAME\n    NAME = 'vntts.backend'",
            "COMMAND = ['python', '-c', 'import vntts.backend']",
        ):
            with self.subTest(binding=binding):
                modules["vntts.api"].write_text(
                    "from importlib import import_module as load\n"
                    "NAME = 'sys'\n"
                    f"{binding}\n"
                    "def read(): return load(NAME)\n"
                )
                self.assertEqual(
                    select_test_modules({"vntts/backend.py"}, modules),
                    (["tests.test_backend", "tests.test_consumer"], None),
                )

    def test_script_dependencies_reach_commands_and_main_but_not_library_imports(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        sources = {
            "vntts": "",
            "vntts.ui": "def launch(): pass",
            "vntts.api": (
                "def read(): pass\n"
                "def main():\n"
                "    from .ui import launch\n"
                "    launch()\n"
                "if __name__ == '__main__': main()"
            ),
            "tests.test_library": "from vntts.api import read",
            "tests.test_main": "from vntts.api import main",
            "tests.test_module": "import vntts.api",
            "tests.test_command": "cmd = ['python', '-m', 'vntts.api']",
            "tests.test_dynamic": "import runpy; runpy.run_module('vntts.api')",
        }
        modules = {}
        for module, source in sources.items():
            path = root / f"{module}.py"
            path.write_text(source, encoding="utf-8")
            modules[module] = path

        self.assertEqual(
            select_test_modules({"vntts/ui.py"}, modules),
            (
                [
                    "tests.test_command",
                    "tests.test_dynamic",
                    "tests.test_main",
                    "tests.test_module",
                ],
                None,
            ),
        )
        modules["vntts.api"].write_text(
            sources["vntts.api"] + "\nelse: main()", encoding="utf-8"
        )
        selected, _ = select_test_modules({"vntts/ui.py"}, modules)
        self.assertIn("tests.test_library", selected)

    def test_sample_inventory_does_not_depend_on_the_named_test_modules(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        runner = Path(__file__).with_name("test_ci_unittest_runner.py")
        modules = {f"tests.{runner.stem}": runner}
        for name in (
            "test_app",
            "test_asset_ui",
            "ocr.test_review",
            "test_settings",
            "pregeneration.ui.test_journey",
            "test_ui_catalog",
            "test_ui_catalog_schema",
        ):
            path = root / f"{name}.py"
            path.touch()
            modules[f"tests.{name}"] = path
        for name in sorted(modules):
            with self.subTest(module=name):
                changed = name.replace(".", "/") + ".py"
                self.assertEqual(
                    select_test_modules({changed}, modules), ([name], None)
                )

    def test_child_package_walk_follows_descendants_but_not_sibling_packages(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        sources = {
            "vntts.jobs.nested.worker": "def run(): pass",
            "vntts.jobs_ui.window": "",
            "tests.test_worker": "import vntts.jobs.nested.worker",
            "tests.test_window": "import vntts.jobs_ui.window",
            "tests.test_boundary": (
                "probe = 'import pkgutil; pkgutil.walk_packages(jobs.__path__, \"vntts.jobs.\")'\n"
                "command = ['python', '-c', probe]"
            ),
            "scripts.runner": "labels = ('tests.test_worker', 'tests.test_window.')",
            "tests.test_runner": "import scripts.runner",
            "tests.test_direct": "import tests.test_worker",
            "tests.test_patch": "target = 'tests.test_worker.helper'",
        }
        modules = {}
        for module, source in sources.items():
            path = root / f"{module}.py"
            path.write_text(source, encoding="utf-8")
            modules[module] = path

        self.assertEqual(
            select_test_modules({"vntts/jobs/nested/worker.py"}, modules),
            (
                [
                    "tests.test_boundary",
                    "tests.test_direct",
                    "tests.test_patch",
                    "tests.test_worker",
                ],
                None,
            ),
        )
        self.assertEqual(
            select_test_modules({"vntts/jobs_ui/window.py"}, modules),
            (["tests.test_window"], None),
        )
        self.assertEqual(
            select_test_modules(
                {"tests/test_worker.py", "tests/test_window.py"}, modules
            ),
            (
                [
                    "tests.test_direct",
                    "tests.test_patch",
                    "tests.test_window",
                    "tests.test_worker",
                ],
                None,
            ),
        )

    def test_typing_guard_preserves_runtime_branches_and_uncovered_fallback(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("scripts.run_changed_unittests.ROOT", root))
        sources = {
            "vntts/types.py": "class Model: pass",
            "vntts/live.py": "VALUE = 1",
            "vntts/api.py": (
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n"
                "    from .types import Model\n"
                "else:\n"
                "    from .live import VALUE\n"
            ),
            "tests/test_api.py": "import vntts.api",
            "tests/test_other.py": (
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING or __package__: import vntts.live"
            ),
        }
        for name, source in sources.items():
            path = root / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(source, encoding="utf-8")

        self.assertEqual(
            select_test_modules({"vntts/live.py"}),
            (["tests.test_api", "tests.test_other"], None),
        )
        self.assertEqual(
            select_test_modules({"vntts/types.py", "vntts/live.py"}),
            (None, "no mapped tests for changed module: vntts.types"),
        )
        (root / "tests/test_types.py").write_text(
            "import vntts.types", encoding="utf-8"
        )
        self.assertEqual(
            select_test_modules({"vntts/types.py"}), (["tests.test_types"], None)
        )

    def test_branch_local_changes_and_transitive_imports(self):
        with patch(
            "scripts.run_changed_unittests._git",
            side_effect=(
                b"base-commit\n",
                b"vntts/base.py\0",
                b"tests/test_follow.py\0",
            ),
        ):
            self.assertEqual(
                changed_paths("origin/main"),
                {"vntts/base.py", "tests/test_follow.py"},
            )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            sources = {
                "vntts.base": "VALUE = 1\n",
                "vntts.consumer": "from vntts.base import VALUE\n",
                "tests.test_consumer": "from vntts.consumer import VALUE\n",
                "tests.test_follow": "from tests.test_consumer import VALUE\n",
                "vntts.gui": "from vntts.base import VALUE\n",
                "vntts.platform": (
                    "def launch(): return ['python', '-m', 'vntts.gui']\n"
                    "def permissions(): return True\n"
                ),
                "tests.test_launch": "from vntts.platform import launch\n",
                "tests.test_permissions": "from vntts.platform import permissions\n",
                "vntts.metadata": "FIELD = 'vntts.gui'\n",
                "tests.test_metadata": "from vntts.metadata import FIELD\n",
                "vntts.facade": (
                    "from importlib import import_module as load\n"
                    "MODULES = {'screen': 'vntts.gui'}\n"
                    "def __getattr__(name): return load(MODULES[name])\n"
                ),
                "vntts.facade.other": "VALUE = 2\n",
                "tests.test_export": "from vntts.facade import screen\n",
                "tests.test_other": "from vntts.facade.other import VALUE\n",
                "tests.test_child": "COMMAND = ['python', '-m', 'vntts.gui']\n",
                "tests.test_ci": "WORKFLOW = '.github/workflows/example.yml'\n",
            }
            modules = {}
            for module, source in sources.items():
                path = root / f"{module}.py"
                path.write_text(source, encoding="utf-8")
                modules[module] = path

            self.assertEqual(
                select_test_modules({"vntts/base.py"}, modules),
                (
                    [
                        "tests.test_child",
                        "tests.test_consumer",
                        "tests.test_export",
                        "tests.test_follow",
                        "tests.test_launch",
                    ],
                    None,
                ),
            )
            self.assertEqual(
                select_test_modules({"tests/test_consumer.py"}, modules),
                (["tests.test_consumer", "tests.test_follow"], None),
            )
            self.assertIsNone(select_test_modules({"uv.lock"}, modules)[0])
            self.assertEqual(
                select_test_modules({"vntts/gui.py"}, modules),
                (
                    [
                        "tests.test_child",
                        "tests.test_export",
                        "tests.test_launch",
                        "tests.test_metadata",
                    ],
                    None,
                ),
            )
            self.assertEqual(
                select_test_modules({".github/workflows/example.yml"}, modules),
                (["tests.test_ci"], None),
            )


if __name__ == "__main__":
    unittest.main()
