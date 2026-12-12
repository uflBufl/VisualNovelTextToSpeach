import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from vntts import fish_cuda


class FishCudaTests(unittest.TestCase):
    def test_driver_absence_is_distinct_from_a_broken_library(self):
        with (
            patch.object(fish_cuda, "sys", SimpleNamespace(platform="win32")),
            patch("ctypes.WinDLL", create=True) as load,
        ):
            self.assertTrue(fish_cuda.has_nvidia_driver())
            load.assert_called_once_with("nvcuda.dll", winmode=0x800)
            load.side_effect = FileNotFoundError()
            self.assertFalse(fish_cuda.has_nvidia_driver())
            load.side_effect = OSError("incompatible DLL")
            with self.assertRaisesRegex(OSError, "incompatible DLL"):
                fish_cuda.has_nvidia_driver()

    def test_registers_only_worker_directories_and_requires_bundled_libraries(self):
        fish_cuda._cuda_dll_directories.cache_clear()
        self.addCleanup(fish_cuda._cuda_dll_directories.cache_clear)
        with (
            TemporaryDirectory() as root,
            patch.object(fish_cuda, "sys", SimpleNamespace(platform="win32")),
            patch("sysconfig.get_path", return_value=root),
            patch("ctypes.WinDLL", create=True) as kernel,
            patch("os.add_dll_directory", create=True) as register,
            patch("vntts.fish_cuda.has_nvidia_driver", return_value=False) as driver,
        ):
            site = Path(root)
            (site / "mlx").mkdir()
            for name in ("mlx.dll", "libopenblas.dll"):
                (site / "mlx" / name).touch()
            for package, names in fish_cuda._CUDA_LIBRARIES.items():
                directory = site / "nvidia" / package / "bin"
                directory.mkdir(parents=True)
                for name in names:
                    (directory / name).touch()
            library = site / "nvidia/cublas/bin/cublasLt64_12.dll"
            library.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "cublasLt64_12.dll"):
                fish_cuda.prepare_fish_cuda()
            driver.assert_not_called()
            register.assert_not_called()
            library.touch()
            toolkit = site / "CUDA/v13.1"
            (toolkit / "include").mkdir(parents=True)
            for name in ("cuda_fp8.h", "cuda_fp8.hpp"):
                (toolkit / "include" / name).touch()
            include = site / "nvidia/cuda_runtime/include"
            include.mkdir(parents=True)
            with patch.dict(os.environ, CUDA_PATH=str(toolkit), CUDA_HOME=str(toolkit)):
                for name in ("cuda_fp8.h", "cuda_fp8.hpp"):
                    with self.assertRaisesRegex(FileNotFoundError, name):
                        fish_cuda.prepare_fish_cuda()
                    driver.assert_not_called()
                    register.assert_not_called()
                    (include / name).touch()
                self.assertFalse(fish_cuda.prepare_fish_cuda())
                self.assertEqual(os.environ["CUDA_PATH"], str(toolkit))
                self.assertEqual(os.environ["CUDA_HOME"], str(toolkit))
            kernel.return_value.SetDefaultDllDirectories.assert_called_once_with(0x1000)
            paths = [Path(call.args[0]) for call in register.call_args_list]
            self.assertIn(library.parent, paths)
            self.assertIn(site / "nvidia/cudnn/bin", paths)
            self.assertNotIn(include, paths)
            self.assertTrue(all(path.is_relative_to(site) for path in paths))

    def test_kernel_probe_evaluates_int32_gather_with_uint32_indices_on_gpu(self):
        mx = Mock()
        values, indices = object(), object()
        mx.array.side_effect = [values, indices]
        with patch.dict(sys.modules, {"mlx": SimpleNamespace(core=mx), "mlx.core": mx}):
            fish_cuda.probe_fish_cuda_kernel()
        self.assertEqual(
            mx.array.call_args_list,
            [call([1, 2], dtype=mx.int32), call([1, 0], dtype=mx.uint32)],
        )
        mx.take.assert_called_once_with(values, indices, axis=0, stream=mx.gpu)
        mx.eval.assert_called_once_with(mx.take.return_value)
