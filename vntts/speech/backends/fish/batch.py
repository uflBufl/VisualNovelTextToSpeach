"""Fish batch limits shared by Stories and the isolated speech runtime."""

import sys

FISH_BASE_BATCH_SIZE = 3
FISH_MAX_BATCH_SIZE = 6


def fish_batch_capacity(*, model_loaded: bool) -> int:
    """Budget unified memory in the Stories process, outside the MLX runtime."""
    if sys.platform == "win32":
        # Host RAM does not measure the discrete GPU's available VRAM.
        return 1

    import psutil

    try:
        memory = psutil.virtual_memory()
    except OSError:
        return FISH_BASE_BATCH_SIZE
    # Six short lanes peaked near 14 GiB, about 3 GiB above three lanes.
    # Recheck the extra headroom just before a wide render, including prefetch.
    reserve = 4 if model_loaded else 8
    if memory.total >= 32 * 2**30 and memory.available >= reserve * 2**30:
        return FISH_MAX_BATCH_SIZE
    return FISH_BASE_BATCH_SIZE
