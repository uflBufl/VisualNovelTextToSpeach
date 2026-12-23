"""Pinned Fish models and local MLX weight admission."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from vntts.asset_integrity import model_file_identity, model_file_sha256
from vntts.huggingface_assets import (
    AssetProgress,
    SnapshotSize,
    with_model_download_progress,
)
from vntts.path_safety import copy_regular_file
from vntts.release_backends import (
    FISH_DRAMA_CHOICE,
    FISH_GGUF_CHOICE,
    FISH_GGUF_Q8_CHOICE,
)
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.runtime.platform import is_windows_x64

FISH_NARRATOR = "Fish Audio reference voice"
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

DRAMA_REPO = "mlx-community/fish-audio-drama-3-3bit"
FISH_MODEL_SOURCES = (MODEL_REPO, MODEL_4BIT_REPO, DRAMA_REPO, *_GGUF_IDENTITIES)
DRAMA_REVISION = "7120e8b11630aa6ae614224074457ef9bb4f48c0"
DRAMA_IDENTITY = f"{DRAMA_REPO}@{DRAMA_REVISION}:mlx-audio-0.6.10:clone-v1"
DRAMA_LICENSE_URL = f"https://huggingface.co/{DRAMA_REPO}/blob/{DRAMA_REVISION}/LICENSE"
_DRAMA_FIRST_SHARD = "model-00001.safetensors"
# Publisher LFS digests and checksums of the small files at the pinned revision.
_DRAMA_MANIFEST = {
    "LICENSE": (
        19685,
        "733a32442087acbda12ecafe8e71eb8ee5890c89b50ce7ac4ea3777faa3c823e",
    ),
    "NOTICE": (514, "09374ad46eb37ce1ec23e15e3bf628133ee98e0610c9920d61da83d2ea67a224"),
    "chat_template.jinja": (
        7756,
        "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    ),
    CODEC_FILE: (
        1572080341,
        "6ff9d6f07920b2155e3a48ada21956004b96df9114d255ed9f0788484ba73040",
    ),
    "config.json": (
        53444,
        "a53ca61944793f4f874ecc76666a89344485b07d2a768dec71639b757496cd60",
    ),
    _DRAMA_FIRST_SHARD: (
        4315585035,
        "d2f638bc8bad47c6b808a75a70ca67dff4e2a8d3f66d2e1317fed76dcbc302d0",
    ),
    "model-00002.safetensors": (
        4386263574,
        "cfb4a47317c757f6409c1f83d0cd91bbf45cc2be688da4a1e4b65497e8fdfa46",
    ),
    "model-00003.safetensors": (
        4334840381,
        "4d81d7a926b4af488c57ab219be2b288c0dee25cf18bc0dac6c625253cc50afc",
    ),
    "model-00004.safetensors": (
        4305337082,
        "7b950e3a7bf4959d47fce8216cfe075ea145674386c076199704c78e494d4219",
    ),
    "model-00005.safetensors": (
        819396490,
        "c2cac79fa7e3af806d5552de312490afb296495a798b6dce1564fded2c8f7f43",
    ),
    "special_tokens_map.json": (
        102779,
        "08aed9e321dc05275ac68cf883bfa96006b3fc09ff5cccadf262b6bce0873adb",
    ),
    "tokenizer.json": (
        20791070,
        "0e9b9db76b2f0389b04b6ef057a2ac3b89100b7e96f2dd7034d19580a09654d6",
    ),
    "tokenizer_config.json": (
        103580,
        "00e800279d8436c324b924e97872c7eacd2b19406aa0fe71eeb557b4cd53aa3e",
    ),
}
DRAMA_FILES = {name: size for name, (size, _) in _DRAMA_MANIFEST.items()}
DRAMA_SHA256 = {name: digest for name, (_, digest) in _DRAMA_MANIFEST.items()}


def fish_gguf_requested(source: object) -> bool:
    return isinstance(source, str) and fish_model_source(source) in _GGUF_IDENTITIES


def fish_model_source(source: str | None) -> str:
    """Use one source key for the pinned model and preserve explicit paths."""
    for model, identity in _GGUF_IDENTITIES.items():
        if source == identity:
            return model
    if source in (FISH_DRAMA_CHOICE, DRAMA_IDENTITY):
        return DRAMA_REPO
    if source == MODEL_4BIT_IDENTITY:
        return MODEL_4BIT_REPO
    return MODEL_REPO if not source or source == MODEL_IDENTITY else source


def fish_runtime_source(source: str | None) -> str:
    """Resolve active synthesis separately from recorded model identities."""
    model = fish_model_source(source)
    if is_windows_x64() and model not in _GGUF_IDENTITIES and not is_fish_drama(model):
        return MODEL_GGUF
    return model


def local_fish_bits(source: str | None) -> int | None:
    """Classify a local copy cheaply. Admission checks every file before loading."""
    if not source or fish_model_source(source) in FISH_MODEL_SOURCES:
        return None
    try:
        directory = Path(source).expanduser()
    except RuntimeError:
        return None
    try:
        shard_size = (directory / _DRAMA_FIRST_SHARD).stat().st_size
        if shard_size == DRAMA_FILES[_DRAMA_FIRST_SHARD]:
            return 3
    except OSError, ValueError:
        pass
    try:
        size = (directory / "model.safetensors").stat().st_size
    except OSError, ValueError, RuntimeError:
        return None
    if size == MODEL_4BIT_FILES["model.safetensors"]:
        return 4
    return 8 if size == MODEL_FILES["model.safetensors"] else None


def is_fish_drama(source: str | None) -> bool:
    return fish_model_source(source) == DRAMA_REPO or local_fish_bits(source) == 3


def fish_supports_scene_instructions(source: str | None) -> bool:
    """Only S2 Pro on MLX accepts directions separately from spoken text."""
    return not fish_gguf_requested(source) and not is_fish_drama(source)


def fish_model_bits(source: str | None) -> int:
    model = fish_model_source(source)
    if model == DRAMA_REPO:
        return 3
    if model in {MODEL_4BIT_REPO, MODEL_GGUF}:
        return 4
    return local_fish_bits(source) or 8


def fish_model_identity(source: str | None) -> str:
    if identity := _GGUF_IDENTITIES.get(fish_model_source(source)):
        return identity
    return {3: DRAMA_IDENTITY, 4: MODEL_4BIT_IDENTITY, 8: MODEL_IDENTITY}[
        fish_model_bits(source)
    ]


def fish_model_snapshots(source: str | None) -> set[tuple[str, str]]:
    source = fish_model_source(source)
    if source == MODEL_4BIT_REPO:
        return {(source, MODEL_4BIT_REVISION), (MODEL_REPO, CODEC_REVISION)}
    if source == DRAMA_REPO:
        return {(source, DRAMA_REVISION)}
    return {(source, MODEL_REVISION)} if source == MODEL_REPO else set()


def _split_snapshot(directory: Path) -> bool:
    return (
        directory.name == MODEL_4BIT_REVISION
        and directory.parent.name == "snapshots"
        and directory == _four_bit_directory(directory.parents[2])
    )


def _model_files(directory: Path, files: dict[str, int]) -> Iterator[tuple[str, Path]]:
    from vntts.speech.backends.model_cache import asset_path

    for name in files:
        if (
            name == CODEC_FILE
            and files is MODEL_4BIT_FILES
            and _split_snapshot(directory)
        ):
            yield (
                name,
                asset_path(
                    directory.parents[2], (MODEL_REPO, CODEC_REVISION, CODEC_FILE)
                ),
            )
        else:
            yield name, directory / name


def _four_bit_directory(cache: Path) -> Path:
    from vntts.speech.backends.model_cache import asset_path

    return asset_path(
        cache, (MODEL_4BIT_REPO, MODEL_4BIT_REVISION, "config.json")
    ).parent


def _snapshot(bits: int) -> tuple[dict[str, int], dict[str, str], str, str]:
    if bits == 3:
        return DRAMA_FILES, DRAMA_SHA256, DRAMA_REPO, DRAMA_REVISION
    if bits == 4:
        return MODEL_4BIT_FILES, MODEL_4BIT_SHA256, MODEL_4BIT_REPO, MODEL_4BIT_REVISION
    return MODEL_FILES, MODEL_SHA256, MODEL_REPO, MODEL_REVISION


def _cached_files(
    directory: Path, files: dict[str, int], checksums: dict[str, str] | None = None
) -> dict[str, int]:
    cached = {}
    for name, path in _model_files(directory, files):
        try:
            identity = model_file_identity(path)
            if identity.size != files[name] or not path.is_file():
                continue
            if checksums is not None and (
                model_file_sha256(path.resolve(), identity) != checksums[name]
                or model_file_identity(path) != identity
            ):
                continue
            cached[name] = files[name]
        except OSError:
            pass
    return cached


def cached_fish_model(cache: Path, source: str) -> Path | None:
    from vntts.speech.backends.model_cache import asset_path

    files, _, repo, revision = _snapshot(fish_model_bits(source))
    directory = asset_path(cache, (repo, revision, "config.json")).parent
    return directory if _cached_files(directory, files) == files else None


def prepare_fish_model(
    source: str,
    cache: Path,
    cancelled: Event,
    progress: Callable[[AssetProgress], None],
) -> None:
    """Reuse a verified snapshot or repair only the files in the download cache."""
    from vntts.model_download_worker import download_model_snapshot
    from vntts.speech.backends.model_cache import asset_path
    from vntts.speech.catalog import cached_remote_model

    files, checksums, repo, revision = _snapshot(fish_model_bits(source))
    directory = asset_path(cache, (repo, revision, "config.json")).parent
    other = cached_remote_model(source)
    if (
        other is not None
        and other != directory
        and _cached_files(other, files, checksums) == files
    ):
        return

    cached = _cached_files(directory, files, checksums)
    complete = sum(cached.values())
    total = sum(files.values())

    def report(event: AssetProgress) -> None:
        progress(
            with_model_download_progress(
                event, complete_bytes=complete, model_total_bytes=total
            )
        )

    # Resume missing downloads normally. The Hub will reuse even a corrupt
    # completed blob unless we explicitly request a fresh copy of that file.
    transfers: dict[tuple[str, str, bool], list[str]] = {}
    for name, path in _model_files(directory, files):
        if name not in cached:
            origin = (
                (MODEL_REPO, CODEC_REVISION)
                if repo == MODEL_4BIT_REPO and name == CODEC_FILE
                else (repo, revision)
            )
            transfers.setdefault((*origin, path.is_file()), []).append(name)
    for (model, commit, repair), names in transfers.items():
        download_model_snapshot(
            model,
            revision=commit,
            cache_dir=cache,
            cancelled=cancelled,
            progress=report,
            allow_patterns=names,
            asset=source,
            force_download=repair,
        )
        complete += sum(files[name] for name in names)


@contextmanager
def fish_load_directory(directory: Path) -> Iterator[Path]:
    """Give MLX a directory containing only the admitted files when needed."""
    if local_fish_bits(str(directory)) == 3:
        # MLX loads every .safetensors file in the directory, including extra shards.
        files = DRAMA_FILES
    elif _split_snapshot(directory):
        files = MODEL_4BIT_FILES
    else:
        yield directory
        return
    # MLX resolves the tokenizer and codec alongside model.safetensors.
    with TemporaryDirectory(prefix="vntts-fish-") as temp:
        root = Path(temp)
        for name, path in _model_files(directory, files):
            try:
                (root / name).symlink_to(path.resolve())
            except OSError:
                if files is DRAMA_FILES:
                    raise
                copy_regular_file(path.resolve(), root / name)
        yield root


def fish_model_directory(source: str | None = None, *, verify: bool = True) -> Path:
    """Resolve pinned MLX weights or an identical user-supplied local copy."""
    from vntts.speech.catalog import cached_remote_model

    if fish_gguf_requested(source):
        raise TTSConfigurationError("Fish S2 Pro GGUF requires the audio.cpp runtime.")
    source = fish_model_source(source)
    bits = fish_model_bits(source)
    label = "Fish Drama 3" if bits == 3 else "Fish S2 Pro"
    files, checksums, repo, _ = _snapshot(bits)
    directory = (
        cached_remote_model(source) if source == repo else Path(source).expanduser()
    )
    if (
        directory is not None
        and _cached_files(directory, files, checksums if verify else None) == files
    ):
        return directory.resolve()
    raise TTSConfigurationError(
        f"{label} {bits}-bit model files are missing or damaged. "
        f"Download {label} in Settings > Models, or select a complete pinned MLX copy."
    )


def fish_assets_size(source: str | None = None) -> SnapshotSize:
    """Inspect cached byte sizes without hashing large weights on the UI thread."""
    if fish_gguf_requested(source):
        from vntts.speech.backends.fish.gguf_installation import fish_gguf_assets_size

        return fish_gguf_assets_size(source)

    from vntts.speech.backends.model_cache import asset_path, cache_roots
    from vntts.speech.catalog import hub_cache

    source = fish_model_source(source)
    bits = fish_model_bits(source)
    files, _, repo, revision = _snapshot(bits)
    cached: dict[str, int] = {}
    if bits == 3 and source != repo:
        cached = _cached_files(Path(source).expanduser(), files)
    else:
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
