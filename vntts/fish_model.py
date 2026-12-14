"""Pinned Fish S2 Pro variants and local MLX weight admission."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from vntts.huggingface_assets import (
    AssetProgress,
    SnapshotSize,
    with_model_download_progress,
)
from vntts.path_safety import copy_regular_file, open_regular_binary
from vntts.release_backends import FISH_GGUF_CHOICE, FISH_GGUF_Q8_CHOICE
from vntts.runtime_platform import is_windows_x64
from vntts.services.tts_engine import TTSConfigurationError

MODEL_GGUF = FISH_GGUF_CHOICE
MODEL_GGUF_Q8 = FISH_GGUF_Q8_CHOICE
GGUF_REVISION = "d10b30545a7488e023baf7e34833c26a431734d7"
GGUF_VERSION = "0.9.8"
MODEL_GGUF_IDENTITY = f"{MODEL_GGUF}@{GGUF_REVISION}:audio.cpp-{GGUF_VERSION}:clone-v1"
MODEL_GGUF_Q8_IDENTITY = (
    f"{MODEL_GGUF_Q8}@{GGUF_REVISION}:audio.cpp-{GGUF_VERSION}:clone-v1"
)
_GGUF_IDENTITIES = {
    MODEL_GGUF: MODEL_GGUF_IDENTITY,
    MODEL_GGUF_Q8: MODEL_GGUF_Q8_IDENTITY,
}
MODEL_REPO = "mlx-community/fish-audio-s2-pro-8bit"
MODEL_REVISION = "c8d4481b3f7cbfe64d855c8b7cda7739502fc3ff"
MODEL_IDENTITY = f"{MODEL_REPO}@{MODEL_REVISION}:mlx-audio-0.6.10:clone-v1"
MODEL_4BIT_REPO = "majentik/fishaudio-s2-pro-MLX-4bit"
MODEL_4BIT_REVISION = "dda28aa6e33fe946826792e3feb643e9c463b75f"
# The 4-bit release ships a PyTorch codec. Pick just the converted MLX codec
# from its original upload. A separate snapshot lets either model be removed
# independently while the Hub can share the same underlying codec blob.
CODEC_REVISION = "a0c7abf8dcbd0013939531ad1294dba9138ab515"
CODEC_FILE = "codec.safetensors"
MODEL_4BIT_IDENTITY = f"{MODEL_4BIT_REPO}@{MODEL_4BIT_REVISION}:codec-{CODEC_REVISION}:mlx-audio-0.6.10:clone-v1"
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
MODEL_4BIT_FILES = {**MODEL_FILES, "model.safetensors": 2566443153}
MODEL_4BIT_SHA256 = {
    **MODEL_SHA256,
    "config.json": "04a6afe6a550a46a3fd616cbad33f3382f737628434896eef1fa4eb6eba13376",
    "model.safetensors": "1cbb30334f1b265a601dd46a8429c7889d240095cf2a39e55e82d4a2c0e934c2",
    "model.safetensors.index.json": "0a3a55c4051c60b83f9e4e77be6b1ce33d2a975f22cb3ead0b22dfdecd16baac",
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


def fish_gguf_requested(source: object) -> bool:
    return isinstance(source, str) and fish_model_source(source) in _GGUF_IDENTITIES


def fish_model_source(source: str | None) -> str:
    """Use one source key for the pinned model and preserve explicit paths."""
    for model, identity in _GGUF_IDENTITIES.items():
        if source == identity:
            return model
    if source == MODEL_4BIT_IDENTITY:
        return MODEL_4BIT_REPO
    return MODEL_REPO if not source or source == MODEL_IDENTITY else source


def fish_runtime_source(source: str | None) -> str:
    """Resolve active synthesis separately from recorded model identities."""
    model = fish_model_source(source)
    if is_windows_x64() and model not in _GGUF_IDENTITIES:
        return MODEL_GGUF
    return model


def local_fish_bits(source: str | None) -> int | None:
    """Classify a local copy cheaply. Admission checks every file before loading."""
    if not source or fish_model_source(source) in {
        MODEL_REPO,
        MODEL_4BIT_REPO,
        *_GGUF_IDENTITIES,
    }:
        return None
    try:
        size = (Path(source).expanduser() / "model.safetensors").stat().st_size
    except OSError, ValueError, RuntimeError:
        return None
    if size == MODEL_4BIT_FILES["model.safetensors"]:
        return 4
    return 8 if size == MODEL_FILES["model.safetensors"] else None


def fish_model_bits(source: str | None) -> int:
    if fish_model_source(source) in {MODEL_4BIT_REPO, MODEL_GGUF}:
        return 4
    return local_fish_bits(source) or 8


def fish_model_identity(source: str | None) -> str:
    if identity := _GGUF_IDENTITIES.get(fish_model_source(source)):
        return identity
    return MODEL_4BIT_IDENTITY if fish_model_bits(source) == 4 else MODEL_IDENTITY


def fish_model_snapshots(source: str | None) -> set[tuple[str, str]]:
    source = fish_model_source(source)
    if source == MODEL_4BIT_REPO:
        return {(source, MODEL_4BIT_REVISION), (MODEL_REPO, CODEC_REVISION)}
    return {(source, MODEL_REVISION)} if source == MODEL_REPO else set()


def _split_snapshot(directory: Path) -> bool:
    return (
        directory.name == MODEL_4BIT_REVISION
        and directory.parent.name == "snapshots"
        and directory == _four_bit_directory(directory.parents[2])
    )


def _model_files(directory: Path, files: dict[str, int]) -> Iterator[tuple[str, Path]]:
    from vntts.pocket_model import asset_path

    for name in files:
        if name == CODEC_FILE and _split_snapshot(directory):
            yield (
                name,
                asset_path(
                    directory.parents[2], (MODEL_REPO, CODEC_REVISION, CODEC_FILE)
                ),
            )
        else:
            yield name, directory / name


def _four_bit_directory(cache: Path) -> Path:
    from vntts.pocket_model import asset_path

    return asset_path(
        cache, (MODEL_4BIT_REPO, MODEL_4BIT_REVISION, "config.json")
    ).parent


def _cached_files(directory: Path, files: dict[str, int]) -> dict[str, int]:
    cached = {}
    for name, path in _model_files(directory, files):
        try:
            if path.is_file() and path.stat().st_size == files[name]:
                cached[name] = files[name]
        except OSError:
            pass
    return cached


def cached_four_bit_model(cache: Path) -> Path | None:
    directory = _four_bit_directory(cache)
    if _cached_files(directory, MODEL_4BIT_FILES) == MODEL_4BIT_FILES:
        return directory
    return None


def prepare_four_bit_model(
    cache: Path, cancelled: Event, progress: Callable[[AssetProgress], None]
) -> None:
    from vntts.model_download_worker import download_model_snapshot

    directory = _four_bit_directory(cache)
    total = sum(MODEL_4BIT_FILES.values())
    cached = _cached_files(directory, MODEL_4BIT_FILES)

    def report(event: AssetProgress) -> None:
        progress(
            with_model_download_progress(
                event, complete_bytes=sum(cached.values()), model_total_bytes=total
            )
        )

    for repo, revision, names in (
        (
            MODEL_4BIT_REPO,
            MODEL_4BIT_REVISION,
            [n for n in MODEL_4BIT_FILES if n != CODEC_FILE],
        ),
        (MODEL_REPO, CODEC_REVISION, [CODEC_FILE]),
    ):
        missing = [name for name in names if name not in cached]
        if missing:
            download_model_snapshot(
                repo,
                revision=revision,
                cache_dir=cache,
                cancelled=cancelled,
                progress=report,
                allow_patterns=missing,
                asset="Fish S2 Pro (4-bit)",
            )
            cached = _cached_files(directory, MODEL_4BIT_FILES)


@contextmanager
def fish_load_directory(directory: Path) -> Iterator[Path]:
    """Present the two read-only snapshots to MLX as a single model directory."""
    if not _split_snapshot(directory):
        yield directory
        return
    # MLX resolves the tokenizer and codec alongside model.safetensors.
    with TemporaryDirectory(prefix="vntts-fish-") as temp:
        root = Path(temp)
        for name, path in _model_files(directory, MODEL_4BIT_FILES):
            try:
                (root / name).symlink_to(path.resolve())
            except OSError:
                copy_regular_file(path.resolve(), root / name)
        yield root


def fish_model_directory(source: str | None = None, *, verify: bool = True) -> Path:
    """Resolve pinned MLX weights or an identical user-supplied local copy."""
    from vntts.speech_catalog import cached_remote_model

    if fish_gguf_requested(source):
        raise TTSConfigurationError("Fish S2 Pro GGUF requires the audio.cpp runtime.")
    source = fish_model_source(source)
    four_bit = fish_model_bits(source) == 4
    files = MODEL_4BIT_FILES if four_bit else MODEL_FILES
    checksums = MODEL_4BIT_SHA256 if four_bit else MODEL_SHA256
    managed = source in {MODEL_REPO, MODEL_4BIT_REPO}
    directory = cached_remote_model(source) if managed else Path(source).expanduser()
    try:
        if directory is not None:
            for name, path in _model_files(directory, files):
                identity = _identity(path)
                if not path.is_file() or identity[2] != files[name]:
                    break
                if verify and (
                    _digest(path.resolve(), identity) != checksums[name]
                    or _identity(path) != identity
                ):
                    break
            else:
                return directory.resolve()
    except OSError:
        pass
    raise TTSConfigurationError(
        f"Fish S2 Pro {'4-bit' if four_bit else '8-bit'} model files are missing or damaged. "
        "Download Fish S2 Pro in Settings > Models, or select a complete pinned MLX copy."
    )


def fish_assets_size(source: str | None = None) -> SnapshotSize:
    """Inspect cached byte sizes without hashing large weights on the UI thread."""
    if fish_gguf_requested(source):
        from vntts.fish_gguf_installation import fish_gguf_assets_size

        return fish_gguf_assets_size(source)

    from vntts.pocket_model import asset_path, cache_roots
    from vntts.speech_catalog import hub_cache

    four_bit = fish_model_bits(source) == 4
    files = MODEL_4BIT_FILES if four_bit else MODEL_FILES
    repo = MODEL_4BIT_REPO if four_bit else MODEL_REPO
    revision = MODEL_4BIT_REVISION if four_bit else MODEL_REVISION
    cached: dict[str, int] = {}
    for cache in dict.fromkeys((hub_cache(), *cache_roots())):
        directory = asset_path(cache, (repo, revision, "config.json")).parent
        candidate = _cached_files(directory, files)
        # All files for the model and its codec must come from the same cache.
        if sum(candidate.values()) > sum(cached.values()):
            cached = candidate
    total = sum(files.values())
    complete = sum(cached.values())
    return SnapshotSize(
        revision,
        total,
        complete,
        total - complete,
        len(files),
        len(cached),
    )
