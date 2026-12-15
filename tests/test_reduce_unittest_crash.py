import json
import signal
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.reduce_unittest_crash import _reduce, _signature, main

PREFIX = "tests.test_example.DialogTest."
TARGET = PREFIX + "test_replay"
OWNER = PREFIX + "test_owner"
LOG = f"""test_owner ({OWNER}) ... ok
test_replay ({TARGET}) ... Qt warning
Fatal Python error: Segmentation fault

Current thread's C stack trace (most recent call first):
  Binary file "/lib/system", at _sigtramp+0x38 [0x1000]
  Binary file "/lib/shiboken", at mainThreadDeletionHandler+0x44 [0x2000]
  Binary file "/bin/python", at _make_pending_calls+0x10c [0x3000]
"""


class ReduceCrashTest(unittest.TestCase):
    def setUp(self):
        self.bundle = Path(self.enterContext(TemporaryDirectory()))
        self.order = [PREFIX + "test_unused", OWNER, TARGET, PREFIX + "test_after"]
        (self.bundle / "test-ids.json").write_text(json.dumps(self.order))
        (self.bundle / "unittest.log").write_text(LOG)
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))

    def test_native_frames_ignore_addresses_but_distinguish_the_fault(self):
        self.assertEqual(
            _signature(LOG),
            (TARGET, "mainThreadDeletionHandler+0x44", "_make_pending_calls+0x10c"),
        )
        self.assertEqual(_signature(LOG), _signature(LOG.replace("0x2000", "0x8765")))
        self.assertNotEqual(
            _signature(LOG), _signature(LOG.replace("Deletion", "Other"))
        )
        self.assertIsNone(_signature(LOG.split("_sigtramp")[0]))

    def test_reduces_across_non_adjacent_dependencies_and_imports(self):
        required = [OWNER, TARGET, self.order[-1]]
        order = [
            self.order[0],
            OWNER,
            PREFIX + "test_middle",
            TARGET,
            PREFIX + "test_later",
            self.order[-1],
        ]
        self.assertEqual(
            _reduce(order, TARGET, lambda ids: all(i in ids for i in required)),
            required,
        )

    def test_saves_only_a_matching_observed_replay(self):
        attempts = []

        def run(command, **kwargs):
            ids = json.loads(Path(command[-1]).read_text())
            attempts.append(ids)
            if attempts.count(ids) == 1:
                return subprocess.CompletedProcess(command, 0, "ok")
            log = LOG if OWNER in ids else LOG.replace("Deletion", "Other")
            return subprocess.CompletedProcess(command, -signal.SIGSEGV, log)

        with patch("scripts.reduce_unittest_crash.subprocess.run", side_effect=run):
            self.assertEqual(main([str(self.bundle)]), 0)
        (saved,) = self.bundle.glob("reduced-*")
        self.assertEqual(
            json.loads((saved / "test-ids.json").read_text()), [OWNER, TARGET]
        )
        self.assertEqual((saved / "unittest.log").read_text(), LOG)
        self.assertEqual(
            json.loads((self.bundle / "test-ids.json").read_text()), self.order
        )

    def test_budget_keeps_last_matching_result(self):
        with patch(
            "scripts.reduce_unittest_crash.subprocess.run",
            return_value=subprocess.CompletedProcess([], -signal.SIGSEGV, LOG),
        ) as run:
            self.assertEqual(main([str(self.bundle), "--max-runs", "1"]), 0)
        self.assertEqual(run.call_count, 1)
        (saved,) = self.bundle.glob("reduced-*")
        self.assertEqual(
            json.loads((saved / "test-ids.json").read_text()), self.order[:3]
        )

    def test_timeout_other_test_and_ordinary_failure_are_not_reproductions(self):
        with patch(
            "scripts.reduce_unittest_crash.subprocess.run",
            side_effect=[
                subprocess.TimeoutExpired([], 1),
                subprocess.CompletedProcess(
                    [], -signal.SIGSEGV, LOG.replace(TARGET, OWNER)
                ),
                subprocess.CompletedProcess([], 1, LOG),
            ],
        ) as run:
            self.assertEqual(main([str(self.bundle), "--max-runs", "3"]), 1)
        self.assertEqual(run.call_count, 3)
        self.assertFalse(list(self.bundle.glob("reduced-*")))

    def test_invalid_bundle_never_starts_children(self):
        (self.bundle / "test-ids.json").write_text(json.dumps(["os.system", TARGET]))
        with patch("scripts.reduce_unittest_crash.subprocess.run") as run:
            with self.assertRaises(SystemExit):
                main([str(self.bundle)])
        run.assert_not_called()
