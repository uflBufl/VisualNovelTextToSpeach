"""Resolve shared Hugging Face model snapshots without importing an engine."""

import os
from pathlib import Path


def asset_path(cache: Path, asset: tuple[str, str, str]) -> Path:
    repo, revision, filename = asset
    return (
        cache / f"models--{repo.replace('/', '--')}" / "snapshots" / revision / filename
    )


def cache_roots() -> tuple[Path, ...]:
    from vntts.application_directories import get_local_data_directory

    # The speech runtime deliberately has no desktop input/GUI dependencies.
    environment = dict(os.environ)
    environment.setdefault(
        "HF_HOME", str(get_local_data_directory() / "models" / "huggingface")
    )
    managed = Path(environment["HF_HOME"]) / "hub"
    standard_home = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"
    )
    roots = (
        Path(
            environment.get("HF_HUB_CACHE")
            or environment.get("HUGGINGFACE_HUB_CACHE")
            or managed
        ),
        managed,
        standard_home / "hub",
    )
    return tuple(dict.fromkeys(root.expanduser().absolute() for root in roots))
