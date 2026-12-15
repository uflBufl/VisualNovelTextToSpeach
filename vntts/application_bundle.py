"""Application source root and frozen resources shared by OCR, speech and media."""

import os
import sys
from pathlib import Path
from typing import TypeAlias

PathInput: TypeAlias = str | Path


def source_root() -> Path:
    """Root containing the application package and source backend projects."""
    return Path(__file__).resolve().parents[1]


def get_bundle_root() -> Path | None:
    if not getattr(sys, "frozen", False):
        return None
    bundle_root = getattr(sys, "_MEIPASS", None)
    return Path(bundle_root).resolve() if bundle_root else None


def is_bundled_path(path: Path, bundle_root: Path) -> bool:
    root = bundle_root.resolve()
    target = path.resolve()
    if target.is_relative_to(root):
        return True
    # PyInstaller cross-links bundled data from Frameworks to Resources on macOS.
    return (
        sys.platform == "darwin"
        and root.parts[-2:] == ("Contents", "Frameworks")
        and root.parent.parent.suffix == ".app"
        and target.is_relative_to(root.parent / "Resources")
    )


def find_bundled_espeak(
    bundle_root: PathInput | None = None,
) -> tuple[Path, Path] | None:
    bundle_root = get_bundle_root() if bundle_root is None else Path(bundle_root)
    if bundle_root is None:
        return None
    bundle_root = bundle_root.absolute()
    espeak_root = bundle_root / "espeak-ng"
    executables = [
        executable
        for name in ("espeak-ng.exe", "espeak-ng")
        for executable in espeak_root.rglob(name)
        if executable.is_file() and is_bundled_path(executable, bundle_root)
    ]
    data_directories = [
        directory
        for directory in espeak_root.rglob("espeak-ng-data")
        if directory.is_dir() and is_bundled_path(directory, bundle_root)
    ]
    if not executables or not data_directories:
        return None
    return executables[0], data_directories[0]


def configure_bundled_dependencies(bundle_root: PathInput | None = None) -> Path | None:
    bundle_root = get_bundle_root() if bundle_root is None else Path(bundle_root)
    if bundle_root is None:
        return None
    bundle_root = bundle_root.absolute()

    bundled_espeak = find_bundled_espeak(bundle_root)
    if bundled_espeak is not None:
        espeak_executable, espeak_data = bundled_espeak
        current_path = os.environ.get("PATH", "")
        path_entries = [str(espeak_executable.parent)]
        if current_path:
            path_entries.append(current_path)
        os.environ["PATH"] = os.pathsep.join(path_entries)
        os.environ["ESPEAK_DATA_PATH"] = str(espeak_data)

    tesseract_directory = bundle_root / "tesseract"
    tesseract_executable = next(
        (
            candidate
            for name in ("tesseract.exe", "tesseract")
            if (candidate := tesseract_directory / name).is_file()
            and is_bundled_path(candidate, bundle_root)
        ),
        None,
    )
    tessdata_directory = tesseract_directory / "tessdata"
    if tesseract_executable is None:
        return None
    language_data = tessdata_directory / "eng.traineddata"
    if not (language_data.is_file() and is_bundled_path(language_data, bundle_root)):
        return None

    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = str(tesseract_executable)
    os.environ["TESSDATA_PREFIX"] = str(tessdata_directory)
    return tesseract_executable
