"""Pinned Fish S2 Pro MLX weights and codec; loading never downloads assets."""

from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

from vntts.huggingface_assets import SnapshotSize
from vntts.path_safety import open_regular_binary
from vntts.services.tts_engine import TTSConfigurationError

MODEL_REPO = "mlx-community/fish-audio-s2-pro-8bit"
MODEL_REVISION = "c8d4481b3f7cbfe64d855c8b7cda7739502fc3ff"
MODEL_IDENTITY = f"{MODEL_REPO}@{MODEL_REVISION}:mlx-audio-0.6.10:clone-v1"
MODEL_FILES = {
    "codec.safetensors": 1870921167,
    "config.json": 2315,
    "model.safetensors": 4847260185,
    "model.safetensors.index.json": 53694,
    "special_tokens_map.json": 101864,
    "tokenizer.json": 12217872,
    "tokenizer_config.json": 860832,
}
# Publisher LFS digests and checksums of the small files at the pinned revision.
MODEL_SHA256 = {
    "codec.safetensors": "c2096e27a1bb69a05151ccb502649a88744712270d9b029a68a3c9305f2b1edf",
    "config.json": "363895eff17c1f15a18e9bbc8ffddf3d5546219378cc37d96862892d4f93aace",
    "model.safetensors": "bf31b4e5fb713a565750e120ebadd54de245eb1214e46d14fc5108f1e79171a1",
    "model.safetensors.index.json": "8cbd2420af13f5f43738d86ad072be982dc4e36e6081aacd6a5549d4b635bc7d",
    "special_tokens_map.json": "c2ff18fde6e43b7408435bc8ed079af74531befba549358a97cbc59ce606bc6b",
    "tokenizer.json": "f24e08099d45a8adf3f52f5f0b03276e433bb9d689bb15fcbcc48ce58744588b",
    "tokenizer_config.json": "b8d149343ae425b0da67e6708686aceb51be7815d9792f265fc12ff04d5e9856",
}
LICENSE_URL = "https://huggingface.co/fishaudio/s2-pro/blob/1de9996b6be38b745688de084d87a5633f714e4e/LICENSE.md"


def _identity(path: Path) -> tuple[int, ...]:
    info = path.stat()
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


@lru_cache(maxsize=32)
def _digest(path: Path, _identity: tuple[int, ...]) -> str:
    with open_regular_binary(path) as stream:
        return file_digest(stream, "sha256").hexdigest()


def fish_model_source(source: str | None) -> str:
    """Use one source key for the pinned model and preserve explicit paths."""
    return MODEL_REPO if not source or source == MODEL_IDENTITY else source


def fish_model_directory(source: str | None = None, *, verify: bool = True) -> Path:
    """Resolve the supported pinned model or an identical user-supplied local copy."""
    from vntts.speech_catalog import cached_remote_model

    source = fish_model_source(source)
    local_directory = Path(source).expanduser()
    directory: Path | None = local_directory
    if not local_directory.is_dir():
        directory = cached_remote_model(MODEL_REPO) if source == MODEL_REPO else None
    try:
        if directory is not None:
            for name, size in MODEL_FILES.items():
                path = directory / name
                identity = _identity(path)
                if not path.is_file() or identity[2] != size:
                    break
                if verify and (
                    _digest(path.resolve(), identity) != MODEL_SHA256[name]
                    or _identity(path) != identity
                ):
                    break
            else:
                return directory.resolve()
    except OSError:
        pass
    raise TTSConfigurationError(
        "Fish S2 Pro model files are missing or damaged. "
        "Download Fish S2 Pro in Settings > Models, or select a complete pinned MLX copy."
    )


def fish_assets_size() -> SnapshotSize:
    """Inspect cached byte sizes without hashing large weights on the UI thread."""
    from vntts.pocket_model import asset_path, cache_roots
    from vntts.speech_catalog import hub_cache

    cached: dict[str, int] = {}
    for cache in dict.fromkeys((hub_cache(), *cache_roots())):
        candidate: dict[str, int] = {}
        for name, size in MODEL_FILES.items():
            path = asset_path(cache, (MODEL_REPO, MODEL_REVISION, name))
            try:
                if path.is_file() and path.stat().st_size == size:
                    candidate[name] = size
            except OSError:
                pass
        # The MLX loader needs one complete directory, unlike per-file backends.
        if sum(candidate.values()) > sum(cached.values()):
            cached = candidate
    total = sum(MODEL_FILES.values())
    complete = sum(cached.values())
    return SnapshotSize(
        MODEL_REVISION,
        total,
        complete,
        total - complete,
        len(MODEL_FILES),
        len(cached),
    )
