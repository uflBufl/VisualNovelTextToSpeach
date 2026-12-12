import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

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
            self.assertFalse(fish_cuda.prepare_fish_cuda())
            kernel.return_value.SetDefaultDllDirectories.assert_called_once_with(0x1000)
            paths = [Path(call.args[0]) for call in register.call_args_list]
            self.assertIn(library.parent, paths)
            self.assertIn(site / "nvidia/cudnn/bin", paths)
            self.assertTrue(all(path.is_relative_to(site) for path in paths))
