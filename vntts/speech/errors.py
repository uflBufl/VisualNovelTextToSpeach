"""Failures shared by speech configuration, model runtimes and playback."""


class TTSError(Exception):
    pass


class TTSConfigurationError(TTSError, ValueError):
    pass


class SpeechRuntimeError(TTSConfigurationError):
    """The isolated interpreter or its required dependencies failed validation."""


class TTSSynthesisError(TTSError, RuntimeError):
    pass


class TTSInputError(TTSSynthesisError):
    """The backend rejected the input and a different seed cannot fix it."""


def is_fatal_cuda_message(message: str) -> bool:
    """Recognize errors that make the current process's CUDA context unusable."""
    message = message.lower()
    return "cuda" in message and any(
        marker in message
        for marker in (
            "device-side assert",
            "illegal memory access",
            "misaligned address",
            "launch failure",
            "context is destroyed",
        )
    )


class AudioPlaybackError(RuntimeError):
    pass
