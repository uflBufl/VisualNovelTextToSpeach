"""Windows CUDA setup for the isolated Fish MLX runtime and its build probes."""

import ctypes
import os
import sys
import sysconfig
from functools import cache
from importlib.machinery import PathFinder
from pathlib import Path

# MLX 0.32.5 imports the CUDA 12 libraries from separate NVIDIA wheels.
# cuDNN and NVRTC also load their own components during inference.
_CUDA_LIBRARIES = {
    "cublas": ("cublas64_12.dll", "cublasLt64_12.dll"),
    "cuda_nvrtc": ("nvrtc64_120_0.dll", "nvrtc-builtins64_129.dll"),
    "cudnn": ("cudnn64_9.dll", "cudnn_graph64_9.dll"),
    "cufft": ("cufft64_11.dll",),
    "cusolver": ("cusolver64_11.dll",),
    "cusparse": ("cusparse64_12.dll",),
    "nvjitlink": ("nvJitLink_120_0.dll",),
}


def has_nvidia_driver() -> bool:
    if sys.platform != "win32":
        return False
    try:
        ctypes.WinDLL("nvcuda.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    except FileNotFoundError:
        return False
    return True


def require_fish_cuda_headers(site: Path) -> None:
    # Without this wheel MLX falls back to the system toolkit, which may
    # supply CUDA 13 headers to the worker's CUDA 12.9 runtime compiler.
    include = site / "nvidia" / "cuda_runtime" / "include"
    for header in ("cuda_fp8.h", "cuda_fp8.hpp"):
        if not (include / header).is_file():
            raise FileNotFoundError(
                f"Fish S2 Pro is missing {header} from nvidia-cuda-runtime-cu12. "
                "Update the Fish S2 Pro runtime to install its CUDA 12.9 headers."
            )


@cache
def _cuda_dll_directories() -> tuple[object, ...]:
    # Keep the directory handles alive for the lifetime of this worker.
    if sys.platform != "win32":
        raise OSError("The Fish CUDA runtime requires Windows")
    site = Path(sysconfig.get_path("platlib"))
    directories = {
        site / "mlx": ("mlx.dll", "libopenblas.dll"),
        **{
            site / "nvidia" / name / "bin": libs
            for name, libs in _CUDA_LIBRARIES.items()
        },
    }
    for directory, libraries in directories.items():
        for library in libraries:
            path = directory / library
            if not path.is_file():
                raise FileNotFoundError(f"Fish S2 Pro runtime is missing {path}")
    require_fish_cuda_headers(site)
    # Native delay loads (cuDNN, NVRTC) also need these directories after
    # Python finishes importing the extension. This affects only the worker.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    if not kernel.SetDefaultDllDirectories(0x1000):  # LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
        raise ctypes.WinError(ctypes.get_last_error())
    return tuple(os.add_dll_directory(str(path)) for path in directories)


def prepare_fish_cuda() -> bool:
    """Prepare imports even on build hosts where only the driver may be absent."""
    _cuda_dll_directories()
    return has_nvidia_driver()


def probe_fish_cuda_kernel() -> None:
    """Exercise the MLX gather JIT used by Fish before loading model weights."""
    import mlx.core as mx

    values = mx.array([1, 2], dtype=mx.int32)
    indices = mx.array([1, 0], dtype=mx.uint32)
    mx.eval(mx.take(values, indices, axis=0, stream=mx.gpu))


def fish_module_origins() -> dict[str, str]:
    """Locate the two GPU-dependent modules without executing them on CI."""
    site = Path(sysconfig.get_path("platlib"))
    core = PathFinder.find_spec("mlx.core", [str(site / "mlx")])
    if core is None or core.origin is None:
        raise ImportError("Fish S2 Pro runtime is missing mlx.core")
    model = "mlx_audio.tts.models.fish_qwen3_omni.fish_speech"
    source = site.joinpath(*model.split(".")).with_suffix(".py")
    if not source.is_file():
        raise ImportError(f"Fish S2 Pro model module is missing: {source}")
    return {"mlx.core": core.origin, model: str(source)}
