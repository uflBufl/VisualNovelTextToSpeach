import unittest
from dataclasses import replace

from vntts.huggingface_assets import AssetProgress, SnapshotSize
from vntts.speech.ui.progress import PreparationSnapshot, cloning_state


class DownloadProgressTest(unittest.TestCase):
    def test_only_owned_transfers_can_be_cancelled(self):
        observed = PreparationSnapshot(
            kind="standard",
            activity=AssetProgress("resolving", "Model"),
        )
        shared = observed.presentation()
        self.assertTrue(shared.busy)
        self.assertFalse(shared.action)
        self.assertFalse(shared.cancel_on_action)

        owned = replace(observed, operation="download")
        active = owned.presentation()
        self.assertEqual(active.title, "Downloading model files")
        self.assertEqual(active.action, "Cancel download")
        self.assertTrue(active.cancel_on_action)

        stopping = replace(
            owned,
            cancelled=True,
            activity=AssetProgress("downloading", "Model", model_bytes=(9, 10)),
        ).presentation()
        self.assertEqual(stopping.title, "Stopping download")
        self.assertTrue(stopping.busy)
        self.assertFalse(stopping.action)
        self.assertFalse(stopping.cancel_on_action)
        self.assertIsNone(stopping.percent)

    def test_repair_keeps_reason_and_offers_retry_after_failure(self):
        repair = PreparationSnapshot(
            kind="pocket", repair_reason="Runtime missing", operation="download"
        )
        active = repair.presentation()
        self.assertEqual(active.action, "Cancel repair")
        self.assertTrue(active.cancel_on_action)
        self.assertIn("Runtime missing", active.detail)
        stopped = replace(repair, cancelled=True).presentation()
        self.assertEqual(stopped.title, "Stopping runtime repair")
        failed = replace(repair, operation=None, issue="Offline").presentation()
        self.assertEqual(failed.detail, "Runtime missing\nOffline")
        self.assertEqual(failed.action, "Retry repair")
        self.assertFalse(failed.cancel_on_action)

    def test_cloning_and_model_window_share_aggregate_progress(self):
        activity = AssetProgress(
            "downloading",
            "Weights",
            completed_bytes=1,
            total_bytes=4,
            percent=25,
            model_bytes=(3072, 4096),
        )
        state = PreparationSnapshot(kind="standard", activity=activity).presentation()
        self.assertEqual(cloning_state(activity), state)
        self.assertEqual(state.percent, 75)
        self.assertEqual(state.progress_amount, "3 KiB / 4 KiB")
        self.assertEqual(state.progress_caption, "1 KiB left")

    def test_partial_cache_becomes_one_disk_size_when_ready(self):
        partial = PreparationSnapshot(
            kind="standard",
            checked=True,
            size=SnapshotSize("rev", 4096, 1024, 3072, 2, 1),
        )
        self.assertEqual(partial.presentation().transfer_sizes(), ("4 KiB", "1 KiB"))
        ready = replace(
            partial,
            ready=True,
            pending=True,
            size=SnapshotSize("rev", 4096, None, 0, 2, 2),
        ).presentation()
        self.assertEqual(ready.transfer_sizes(), ("", "4 KiB"))
        self.assertEqual(ready.action, "Use model")
        self.assertFalse(ready.cancel_on_action)
