"""Storage and playback contracts for prepared story audio."""


class PregenerationSetupError(RuntimeError):
    """Player-selected story content cannot be prepared safely."""
