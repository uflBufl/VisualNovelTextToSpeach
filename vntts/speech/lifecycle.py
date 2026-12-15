"""Invalidate backend state and release resources without losing errors."""

from vntts.cleanup import attempt_cleanup


def clear_voice_memory_caches(backend: object) -> None:
    """Invalidate local voice state without stopping an active speech worker."""
    for name in ("audio_cache", "voice_states", "prompt_audio_codes", "conditionals"):
        clear = getattr(getattr(backend, name, None), "clear", None)
        if callable(clear):
            clear()


def shutdown_speech_backend(
    backend: object, *, primary_error: BaseException | None = None
) -> None:
    """Release a backend without replacing an earlier operation failure."""

    def release() -> None:
        shutdown = getattr(backend, "shutdown", None)
        if callable(shutdown):
            shutdown()
        else:
            stop = getattr(backend, "stop", None)
            if callable(stop):
                stop()

    attempt_cleanup(
        release,
        description="Speech backend shutdown",
        primary_error=primary_error,
    )
