"""Best-effort memory accounting for the loaded Windows Fish CUDA worker."""

import ctypes
import sys
from functools import cache
from typing import Any

_SMALL_GPU_BYTES = 8 * 1024**3
_configured_cache_limit: int | None = None

# CUmemPool_attribute values for the driver's uint64 byte counters.
_POOL_COUNTERS = {
    5: "cuda_pool_reserved_bytes",
    6: "cuda_pool_peak_reserved_bytes",
    7: "cuda_pool_used_bytes",
    8: "cuda_pool_peak_used_bytes",
}


@cache
def _cuda_driver() -> Any:
    if sys.platform != "win32":
        raise OSError("The Windows CUDA driver is unavailable")
    return ctypes.WinDLL("nvcuda.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32


def _sample_cuda_pool(metrics: dict[str, int]) -> None:
    # Query the pool used by cudaMallocAsync without switching devices,
    # creating a context or synchronizing outstanding work.
    driver = _cuda_driver()
    device = ctypes.c_int()
    pool = ctypes.c_void_p()
    if driver.cuCtxGetDevice(ctypes.byref(device)) != 0:
        return
    if driver.cuDeviceGetMemPool(ctypes.byref(pool), device) != 0:
        return
    for attribute, name in _POOL_COUNTERS.items():
        value = ctypes.c_uint64()
        if driver.cuMemPoolGetAttribute(pool, attribute, ctypes.byref(value)) == 0:
            metrics[name] = value.value


def configure_fish_cuda_memory(mx: Any) -> None:
    """Retain fewer unused buffers on small GPUs without limiting live arrays."""
    global _configured_cache_limit
    if sys.platform != "win32":
        return
    try:
        total = int(mx.device_info(mx.default_device())["total_memory"])
        if 0 < total <= _SMALL_GPU_BYTES:
            # MLX 0.32.5 otherwise retains up to 95% of device memory as cache.
            # This controls reusable buffers, not model or graph allocations.
            limit = total // 16
            previous = mx.set_cache_limit(limit)
            if previous < limit:
                mx.set_cache_limit(previous)
            _configured_cache_limit = min(previous, limit)
    except Exception:
        # Optional allocator tuning must not prevent loading a usable model.
        pass


def fish_cuda_memory_metrics() -> dict[str, int]:
    """Sample the loaded worker between render steps, without importing MLX.

    MLX allocator counters can include host buffers and omit CUDA libraries.
    Device info reads free/total via NVML or the CUDA runtime on the selected GPU.
    """
    if sys.platform != "win32":
        return {}
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return {}
    metrics: dict[str, int] = {}
    if _configured_cache_limit is not None:
        metrics["mlx_cache_limit_bytes"] = _configured_cache_limit
    try:
        info = mx.device_info(mx.default_device())
        metrics["device_total_bytes"] = int(info["total_memory"])
        metrics["device_free_bytes"] = int(info["free_memory"])
    except Exception:
        pass
    try:
        _sample_cuda_pool(metrics)
    except Exception:
        # A driver without pool support can still report allocator metrics.
        pass
    for metric, getter in (
        ("mlx_active_bytes", "get_active_memory"),
        ("mlx_cache_bytes", "get_cache_memory"),
        ("mlx_peak_bytes", "get_peak_memory"),
        ("mlx_memory_limit_bytes", "get_memory_limit"),
    ):
        try:
            metrics[metric] = int(getattr(mx, getter)())
        except Exception:
            pass
    return metrics
