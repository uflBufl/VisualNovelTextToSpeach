import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from vntts import fish_cuda_memory


class FishCudaMemoryTests(unittest.TestCase):
    def setUp(self):
        self.mx = SimpleNamespace(
            default_device=Mock(return_value="gpu"),
            device_info=Mock(return_value={"total_memory": 8 * 1024**3}),
            get_memory_limit=Mock(return_value=7 * 1024**3),
            get_active_memory=Mock(return_value=4 * 1024**3),
            get_cache_memory=Mock(return_value=128 * 1024**2),
            get_peak_memory=Mock(return_value=6 * 1024**3),
            set_cache_limit=Mock(return_value=7 * 1024**3),
        )
        self.runtime = SimpleNamespace(platform="win32", modules={"mlx.core": self.mx})
        self.enterContext(patch.object(fish_cuda_memory, "sys", self.runtime))
        self.enterContext(
            patch.object(fish_cuda_memory, "_configured_cache_limit", None)
        )
        self.driver = self.enterContext(
            patch.object(fish_cuda_memory, "_cuda_driver")
        ).return_value

    def test_pool_samples_use_the_current_context_and_skip_missing_counters(self):
        def set_value(pointer, value):
            pointer._obj.value = value
            return 0

        self.driver.cuCtxGetDevice.side_effect = lambda out: set_value(out, 1)
        self.driver.cuDeviceGetMemPool.side_effect = lambda out, device: set_value(
            out, 2**40 + device.value
        )

        def read(pool, attribute, out):
            if pool.value != 2**40 + 1 or attribute == 8:
                return 1
            return set_value(out, attribute * 1024**3)

        self.driver.cuMemPoolGetAttribute.side_effect = read
        metrics = fish_cuda_memory.fish_cuda_memory_metrics()
        self.assertEqual(metrics["cuda_pool_reserved_bytes"], 5 * 1024**3)
        self.assertEqual(metrics["cuda_pool_peak_reserved_bytes"], 6 * 1024**3)
        self.assertEqual(metrics["cuda_pool_used_bytes"], 7 * 1024**3)
        self.assertNotIn("cuda_pool_peak_used_bytes", metrics)
        self.driver.cuCtxGetDevice.side_effect = OSError("no driver")
        metrics = fish_cuda_memory.fish_cuda_memory_metrics()
        self.assertNotIn("cuda_pool_reserved_bytes", metrics)
        self.assertIn("mlx_active_bytes", metrics)

    def test_small_gpu_reduces_only_unused_allocator_cache(self):
        for gib in (4, 8):
            with self.subTest(gib=gib):
                self.mx.set_cache_limit.reset_mock()
                self.mx.device_info.return_value = {"total_memory": gib * 1024**3}
                fish_cuda_memory.configure_fish_cuda_memory(self.mx)
                limit = gib * 1024**3 // 16
                self.mx.set_cache_limit.assert_called_once_with(limit)
                self.assertEqual(fish_cuda_memory._configured_cache_limit, limit)

    def test_preserves_an_existing_smaller_cache_limit(self):
        self.mx.set_cache_limit.return_value = 64 * 1024**2
        fish_cuda_memory.configure_fish_cuda_memory(self.mx)
        self.assertEqual(
            self.mx.set_cache_limit.call_args_list,
            [call(512 * 1024**2), call(64 * 1024**2)],
        )
        self.assertEqual(fish_cuda_memory._configured_cache_limit, 64 * 1024**2)

    def test_leaves_large_or_unavailable_device_capacity_untouched(self):
        for total in (12 * 1024**3, 0):
            with self.subTest(total=total):
                self.mx.device_info.return_value = {"total_memory": total}
                fish_cuda_memory.configure_fish_cuda_memory(self.mx)
                self.mx.set_cache_limit.assert_not_called()
        self.mx.device_info.side_effect = RuntimeError("device unavailable")
        fish_cuda_memory.configure_fish_cuda_memory(self.mx)
        self.mx.set_cache_limit.assert_not_called()

    def test_unsupported_allocator_tuning_does_not_prevent_model_loading(self):
        self.mx.set_cache_limit.side_effect = RuntimeError("unsupported")
        fish_cuda_memory.configure_fish_cuda_memory(self.mx)
        self.assertIsNone(fish_cuda_memory._configured_cache_limit)

    def test_other_platforms_and_unloaded_workers_do_not_probe_mlx(self):
        for platform in ("darwin", "linux"):
            self.runtime.platform = platform
            fish_cuda_memory.configure_fish_cuda_memory(self.mx)
            self.assertEqual(fish_cuda_memory.fish_cuda_memory_metrics(), {})
        self.runtime.platform = "win32"
        self.runtime.modules = {}
        self.assertEqual(fish_cuda_memory.fish_cuda_memory_metrics(), {})
        self.mx.device_info.assert_not_called()

    def test_reports_allocator_and_fresh_device_metrics_in_integer_bytes(self):
        fish_cuda_memory.configure_fish_cuda_memory(self.mx)
        self.mx.device_info.return_value = {
            "total_memory": 8 * 1024**3,
            "free_memory": 2 * 1024**3,
            "uuid": "private",
        }
        metrics = fish_cuda_memory.fish_cuda_memory_metrics()
        self.mx.device_info.assert_called_with("gpu")
        self.assertEqual(
            metrics,
            {
                "device_total_bytes": 8 * 1024**3,
                "device_free_bytes": 2 * 1024**3,
                "mlx_memory_limit_bytes": 7 * 1024**3,
                "mlx_active_bytes": 4 * 1024**3,
                "mlx_cache_bytes": 128 * 1024**2,
                "mlx_peak_bytes": 6 * 1024**3,
                "mlx_cache_limit_bytes": 512 * 1024**2,
            },
        )
        self.assertTrue(all(type(value) is int for value in metrics.values()))

    def test_failure_of_optional_counter_preserves_other_metrics(self):
        self.mx.get_active_memory.side_effect = RuntimeError("unavailable")
        self.mx.device_info.side_effect = RuntimeError("unavailable")
        self.mx.get_memory_limit.side_effect = OSError("driver")
        self.assertEqual(
            fish_cuda_memory.fish_cuda_memory_metrics(),
            {"mlx_cache_bytes": 128 * 1024**2, "mlx_peak_bytes": 6 * 1024**3},
        )
