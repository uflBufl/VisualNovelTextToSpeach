"""Optional Reverse: 1999 support. Window layouts work without game data."""

from importlib.util import find_spec

GAME_ID = "reverse1999"
GAME_NAME = "Reverse: 1999"


def extractor_available() -> bool:
    """Check the package without loading it or its native dependencies."""
    try:
        return find_spec("r1999extractor") is not None
    except ImportError, ValueError:
        return False
