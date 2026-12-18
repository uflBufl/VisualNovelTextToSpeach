"""Application data locations without importing desktop input dependencies."""

import json
import sys
from pathlib import Path

from platformdirs import user_config_path, user_data_path

application_name = "Visual Novel Text to Speech"
application_directory_name = "VisualNovelTextToSpeech"


def _platform_app_name() -> str:
    return (
        application_directory_name if sys.platform in {"darwin", "win32"} else "vntts"
    )


def get_config_directory() -> Path:
    return user_config_path(_platform_app_name(), appauthor=False, roaming=True)


def default_data_directory() -> Path:
    return user_data_path(_platform_app_name(), appauthor=False)


def get_local_data_directory() -> Path:
    return default_data_directory().resolve()


def data_folder_control_directory() -> Path:
    default = default_data_directory()
    return default.parent / f".{default.name}-storage"


def resolve_data_reference(value: str | Path) -> Path:
    """Resolve saved app files after a previously used drive is disconnected."""
    path = Path(value).expanduser()
    if not path.is_absolute() or path.exists():
        return path.resolve()
    return relocated_data_reference(path) or path.resolve()


def relocated_data_reference(path: Path) -> Path | None:
    if not path.is_absolute() or ".." in path.parts:
        return None
    try:
        roots = json.loads(
            (data_folder_control_directory() / "previous-folders.json").read_text(
                encoding="utf-8"
            )
        )
    except OSError, ValueError:
        return None
    if isinstance(roots, list):
        for root in roots:
            if isinstance(root, str) and path.is_relative_to(Path(root)):
                current = get_local_data_directory()
                moved = (current / path.relative_to(Path(root))).resolve()
                if moved.is_relative_to(current) and moved.exists():
                    return moved
    return None
