"""Speech catalogue admission uses local files; installation is always explicit."""

import importlib.util
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from durable_file import atomic_write_json

from vntts.application_directories import get_local_data_directory
from vntts.asset_integrity import AssetError, asset_manifest_name
from vntts.huggingface_assets import (
    AssetProgress,
    inspect_snapshot,
    with_model_download_progress,
)
from vntts.model_assets import ModelAssetManager, load_coqui_model_asset
from vntts.path_safety import read_regular_bytes
from vntts.release_backends import (
    FISH_4BIT_CHOICE,
    FISH_DRAMA_CHOICE,
    FISH_GGUF_CHOICES,
    POCKET_18M_MODEL,
    SPEECH_BACKEND_LABELS,
    SPEECH_MODEL_LABELS,
    packaged_speech_backend_available,
    speech_model_choice,
    speech_model_selection,
)
from vntts.speech.backends.coqui.models import COQUI_MODEL_SOURCES, XTTS_V2_SPEAKERS
from vntts.speech.backends.coqui.models import DEFAULT_XTTS as DEFAULT_XTTS
from vntts.speech.backends.fish.model import (
    DRAMA_FILES,
    DRAMA_LICENSE_URL,
    DRAMA_REPO,
    DRAMA_REVISION,
    MODEL_4BIT_FILES,
    MODEL_4BIT_REPO,
    MODEL_GGUF,
    cached_fish_model,
    fish_gguf_requested,
    fish_model_bits,
    fish_model_directory,
    fish_model_snapshots,
    fish_model_source,
    fish_runtime_source,
    is_fish_drama,
    prepare_fish_model,
)
from vntts.speech.backends.fish.model import (
    LICENSE_URL as FISH_LICENSE_URL,
)
from vntts.speech.backends.fish.model import (
    MODEL_FILES as FISH_MODEL_FILES,
)
from vntts.speech.backends.fish.model import (
    MODEL_REPO as DEFAULT_FISH,
)
from vntts.speech.backends.fish.model import (
    MODEL_REVISION as FISH_REVISION,
)
from vntts.speech.backends.moss.cpp_installation import (
    moss_cpp_paths,
    moss_cpp_requested,
)
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.runtime.platform import runtime_project_name, uses_chatterbox_mlx

if TYPE_CHECKING:
    from huggingface_hub.utils import DeleteCacheStrategy

    from vntts.settings import AppSettings

DEFAULT_MOSS = "shraey/MOSS-TTS-Local-Transformer-v1.5-MLX-int8"
CHATTERBOX_REPO = "ResembleAI/chatterbox-nano"
# LFS digest at the pinned revision; validate before the SDK unpickles this file.
CHATTERBOX_CONDITIONALS_SHA256 = (
    "b1852099306fd6a7814eb9d0bd10186caba7249596cc23868f78a0eefbfa5033"
)
DEFAULT_CODEC = "OpenMOSS-Team/MOSS-Audio-Tokenizer"
PINNED_REVISIONS = {
    DEFAULT_FISH: FISH_REVISION,
    DRAMA_REPO: DRAMA_REVISION,
    CHATTERBOX_REPO: "71ccd1d0081b430592cea481f4307e764e07bc64",
    DEFAULT_MOSS: "d6bd9f7d63d0416fc89e3db7c05766060395e9d2",
    "shraey/MOSS-Audio-Tokenizer-v2-MLX-int8": "adcbaf63992be657d29a1a90c5900edac3519077",
    DEFAULT_CODEC: "3cd226ba2947efa357ef453bcad111b6eafba782",
}
MODEL_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.py",
    "*.model",
    "*.tiktoken",
    "*.txt",
    "*.jinja",
    "*.jsonl",
    "*.yaml",
    "*.npz",
    "*.pth",
    "*.pt",
]

# Published file sizes admit matching snapshots installed before catalogue metadata.
PINNED_FILES = {
    "ResembleAI/chatterbox-nano": {
        "added_tokens.json": 418,
        "conds.pt": 169454,
        "merges.txt": 456318,
        "s3gen.safetensors": 1056484620,
        "s3gen_meanflow.safetensors": 1064875036,
        "special_tokens_map.json": 470,
        "t3_nano_v1.safetensors": 869899204,
        "t3_nano_v1.yaml": 8488,
        "tokenizer_config.json": 3878,
        "ve.safetensors": 5695784,
        "vocab.json": 999186,
    },
    "shraey/MOSS-TTS-Local-Transformer-v1.5-MLX-int8": {
        "__init__.py": 254,
        "added_tokens.json": 790,
        "chat_template.jinja": 4168,
        "config.json": 10307,
        "configuration_moss_tts.py": 7160,
        "gpt2_decoder.py": 30896,
        "merges.txt": 1671853,
        "model.safetensors": 4864630369,
        "model.safetensors.index.json": 73968,
        "modeling_moss_tts.py": 26379,
        "processing_moss_tts.py": 37496,
        "processor_config.json": 210,
        "qwen3_decoder.py": 25473,
        "special_tokens_map.json": 394,
        "tokenizer.json": 11423220,
        "tokenizer_config.json": 5727,
        "vocab.json": 2776833,
    },
    "shraey/MOSS-Audio-Tokenizer-v2-MLX-int8": {
        "config.json": 10249,
        "model.safetensors": 2397008800,
    },
    "OpenMOSS-Team/MOSS-Audio-Tokenizer": {
        "__init__.py": 52,
        "config.json": 6601,
        "configuration_moss_audio_tokenizer.py": 12933,
        "model-00001-of-00002.safetensors": 4998259168,
        "model-00002-of-00002.safetensors": 2100202560,
        "model.safetensors.index.json": 148113,
        "modeling_moss_audio_tokenizer.py": 70906,
    },
}


_mac_comparison_hardware = "Apple M3 Pro, 36 GB"
_cloned_voice_comparison = (
    "Two English lines with three cloned voices. Median of three warm runs."
)


@dataclass(frozen=True)
class SpeechModelMemory:
    loaded_gib: float
    pool: str = "RAM"
    source: str = f"Measured on {_mac_comparison_hardware} after loading."
    startup_peak_gib: float | None = None


@dataclass(frozen=True)
class SpeechModelDetails:
    languages: str
    hardware: str
    size: str
    built_in_voices: str
    voice_cloning: str
    custom_model: str | None = None
    voice_notes: str | None = None
    memory: SpeechModelMemory | None = None
    attribution: str | None = None
    license_url: str | None = None
    setup_notice: str | None = None


@dataclass(frozen=True)
class SpeechModelThroughput:
    seconds_per_audio_minute: float
    hardware: str
    voice: str = "Voice recording"


# Uncached synthesis of the comparison dialogue. XTTS averages both voice modes.
_model_throughput: dict[tuple[str, str, str | None], SpeechModelThroughput] = {
    ("darwin", "pocket-tts", POCKET_18M_MODEL): SpeechModelThroughput(
        3.4, _mac_comparison_hardware, _cloned_voice_comparison
    ),
    ("darwin", "pocket-tts", None): SpeechModelThroughput(
        8.9, _mac_comparison_hardware, _cloned_voice_comparison
    ),
    ("darwin", "coqui-xtts", DEFAULT_XTTS): SpeechModelThroughput(
        52.8, _mac_comparison_hardware, "Ana Florence and a clone"
    ),
    ("darwin", "chatterbox-nano", None): SpeechModelThroughput(
        31.7, _mac_comparison_hardware
    ),
    ("darwin", "chatterbox-nano-mlx", None): SpeechModelThroughput(
        15.6, _mac_comparison_hardware, _cloned_voice_comparison
    ),
    ("darwin", "qwen-tts", None): SpeechModelThroughput(32.9, _mac_comparison_hardware),
    ("darwin", "moss-tts", DEFAULT_MOSS): SpeechModelThroughput(
        57.5, _mac_comparison_hardware, _cloned_voice_comparison
    ),
    ("darwin", "zonos3-mini", None): SpeechModelThroughput(
        11.2, _mac_comparison_hardware, _cloned_voice_comparison
    ),
    ("darwin", "fish-s2-pro", DEFAULT_FISH): SpeechModelThroughput(
        128.0, _mac_comparison_hardware, _cloned_voice_comparison
    ),
}


def speech_model_throughput(
    backend: str, model_name: str | None
) -> SpeechModelThroughput | None:
    if backend == "fish-s2-pro":
        if fish_gguf_requested(model_name) or fish_model_bits(model_name) != 8:
            return None
        model_name = DEFAULT_FISH
    elif model_name is None:
        model_name = {"moss-tts": DEFAULT_MOSS, "coqui-xtts": DEFAULT_XTTS}.get(backend)
    if backend == "moss-tts" and moss_cpp_requested(model_name):
        return None
    return _model_throughput.get(
        (sys.platform, runtime_project_name(backend), model_name)
    )


def speech_model_details(backend: str, model_name: str | None) -> SpeechModelDetails:
    """Compare the model files and speech capabilities of the configured runtime."""
    hardware = "CPU" if sys.platform == "darwin" else "CPU or NVIDIA CUDA"
    if backend == "pocket-tts":
        from vntts.speech.backends.pocket.model import (
            PINNED_ASSET_SIZES,
            public_model_assets,
        )
        from vntts.voices import pocket_tts_preset_voices

        size_bytes = sum(
            PINNED_ASSET_SIZES[asset] for asset in public_model_assets(model_name)
        )
        return SpeechModelDetails(
            "English",
            "CPU",
            f"~{size_bytes / 1e6:.0f} MB",
            f"{len(pocket_tts_preset_voices)} voices",
            "Optional download",
            memory=SpeechModelMemory(0.4 if model_name == POCKET_18M_MODEL else 0.7),
        )
    if backend == "coqui-xtts":
        if model_name not in {None, DEFAULT_XTTS}:
            return SpeechModelDetails(
                "Unknown", hardware, "Unknown", "Unknown", "Unknown", model_name
            )
        return SpeechModelDetails(
            "17 languages",
            hardware,
            "~1.9 GB",
            f"{len(XTTS_V2_SPEAKERS)} voices",
            "Included",
            voice_notes="Transfers emotion and speaking style from the recording.",
            memory=SpeechModelMemory(2.1, "RAM (CPU)", startup_peak_gib=3.7),
        )
    if backend == "chatterbox-nano":
        return SpeechModelDetails(
            "English",
            "Apple Silicon (Metal)" if uses_chatterbox_mlx() else hardware,
            f"~{sum(_chatterbox_files().values()) / 1e9:.1f} GB",
            "1 narrator",
            "Included",
            voice_notes="Voice cloning requires a recording longer than 5 seconds.",
            memory=SpeechModelMemory(
                2.0,
                "unified memory",
                f"Measured on {_mac_comparison_hardware}. The worker used about 3 GiB after warm-up and peaked at 4.8 GiB during synthesis.",
                startup_peak_gib=2.5,
            )
            if uses_chatterbox_mlx()
            else SpeechModelMemory(2.2, "RAM (CPU)"),
        )
    if backend == "qwen-tts":
        hardware, size = (
            ("NVIDIA Turing or newer (CUDA)", "~2.5 GB")
            if sys.platform == "win32"
            else ("Apple Silicon", "~3.1 GB")
        )
        return SpeechModelDetails(
            "English",
            hardware,
            size,
            "None",
            "Included",
            voice_notes="A transcript can help preserve the recording's intonation and rhythm.",
            memory=(
                # https://github.com/cheahkhing/qwen3-tts-api#verifying-the-installation
                SpeechModelMemory(
                    2,
                    "VRAM",
                    "Model allocations reported in a CUDA startup example on an RTX 4070 Ti SUPER. "
                    "The driver and synthesis can use additional VRAM.",
                )
                if sys.platform == "win32"
                else SpeechModelMemory(3.3, "unified memory")
            ),
        )
    if backend == "zonos3-mini":
        from vntts.speech.backends.zonos.model import MODEL_FILES

        return SpeechModelDetails(
            "English",
            "Apple Silicon (Metal)",
            f"~{sum(size for _name, _digest, size in MODEL_FILES) / 1e9:.2f} GB",
            "None",
            "Included",
            voice_notes="Clones a voice recording or generates a voice automatically.",
            memory=SpeechModelMemory(
                1.49,
                "unified memory",
                f"Measured on {_mac_comparison_hardware}: 1.49 GiB after loading; "
                "4.25 GiB with reference voices. Synthesis may use additional memory.",
            ),
        )
    if backend == "fish-s2-pro":
        model_name = fish_runtime_source(model_name)
        if is_fish_drama(model_name):
            return SpeechModelDetails(
                "80+ languages",
                "Apple Silicon (MLX)",
                f"~{sum(DRAMA_FILES.values()) / 1e9:.1f} GB",
                "None",
                "Included",
                voice_notes="Clones voices from recordings and their transcripts.",
                memory=SpeechModelMemory(
                    18.7,
                    "unified memory",
                    f"Measured on {_mac_comparison_hardware} after loading. "
                    "Sample synthesis peaked at about 24.4 GB of unified memory.",
                ),
                attribution="Built with Fish Audio. MLX conversion by Nav8ha.",
                license_url=DRAMA_LICENSE_URL,
            )
        if fish_gguf_requested(model_name):
            from vntts.speech.backends.fish.gguf_installation import (
                fish_gguf_download_bytes,
                fish_gguf_required_bytes,
            )

            setup = (
                "Setup converts weights locally and needs"
                if model_name == MODEL_GGUF
                else "Setup needs"
            )
            return SpeechModelDetails(
                "80+ languages",
                "NVIDIA CUDA (audio.cpp)",
                f"~{fish_gguf_download_bytes(model_name) / 1e9:.1f} GB download",
                "None",
                "Included",
                voice_notes="Clones a voice from a recording with an optional transcript.",
                setup_notice=(
                    "Scene context is unavailable in this version of audio.cpp. "
                    f"{setup} {fish_gguf_required_bytes(model_name) / 1e9:g} GB of free space."
                ),
                attribution="Built with Fish Audio",
                license_url=FISH_LICENSE_URL,
            )
        four_bit = fish_model_bits(model_name) == 4
        files = MODEL_4BIT_FILES if four_bit else FISH_MODEL_FILES
        return SpeechModelDetails(
            "80+ languages",
            "Apple Silicon (MLX)",
            f"~{sum(files.values()) / 1e9:.1f} GB",
            "None",
            "Included",
            voice_notes="Clones a voice from a recording with an optional transcript.",
            memory=None if four_bit else SpeechModelMemory(7.4, "unified memory"),
            attribution="Built with Fish Audio",
            license_url=FISH_LICENSE_URL,
        )
    if backend == "moss-tts":
        native = moss_cpp_requested(model_name)
        hardware, size = (
            ("CPU or Vulkan GPU", "~9.1 GB")
            if native
            else ("Apple Silicon (MLX)", "~7.3 GB")
        )
        if model_name not in {None, DEFAULT_MOSS}:
            return SpeechModelDetails(
                "Unknown", hardware, "Unknown", "Unknown", "Unknown", model_name
            )
        return SpeechModelDetails(
            "31 languages",
            hardware,
            size,
            "None",
            "Included",
            voice_notes="Handles short lines from longer voice recordings.",
            memory=None if native else SpeechModelMemory(7, "unified memory"),
        )
    raise ValueError(f"Unknown speech model {backend}")


def configurable_model(backend: str, model: str | None) -> str | None:
    """Resolve the model field for engines with an editable model in Settings."""
    if backend == "coqui-xtts":
        return model or DEFAULT_XTTS
    if backend == "moss-tts":
        return model or DEFAULT_MOSS
    return None


def speech_catalog_entries(
    settings: "AppSettings | None" = None,
) -> dict[str, tuple[str, str | None]]:
    models = {
        "coqui-xtts": DEFAULT_XTTS,
        "moss-tts": DEFAULT_MOSS,
        "fish-s2-pro": DEFAULT_FISH,
        FISH_4BIT_CHOICE: MODEL_4BIT_REPO,
        FISH_DRAMA_CHOICE: DRAMA_REPO,
    }
    if settings is not None:
        # A default live model is a distinct choice from a custom Story model.
        for backend, source in (
            (settings.offline_speech_backend, settings.offline_tts_model),
            (
                settings.speech_backend,
                configurable_model(settings.speech_backend, settings.tts_model)
                or settings.tts_model,
            ),
        ):
            if backend in models and source:
                choice = speech_model_choice(backend, source)
                selected = speech_model_selection(choice, source)[1]
                if selected:
                    models[choice] = selected
    entries: dict[str, tuple[str, str | None]] = {}
    for backend in SPEECH_BACKEND_LABELS:
        if backend == "fish-s2-pro":
            if packaged_speech_backend_available(FISH_4BIT_CHOICE):
                for choice in (backend, FISH_4BIT_CHOICE):
                    entries[choice] = (SPEECH_MODEL_LABELS[choice], models[choice])
            if packaged_speech_backend_available(FISH_DRAMA_CHOICE):
                entries[FISH_DRAMA_CHOICE] = (
                    SPEECH_MODEL_LABELS[FISH_DRAMA_CHOICE],
                    models[FISH_DRAMA_CHOICE],
                )
            for choice in FISH_GGUF_CHOICES:
                if packaged_speech_backend_available(choice):
                    entries[choice] = (SPEECH_MODEL_LABELS[choice], choice)
        elif packaged_speech_backend_available(backend):
            entries[backend] = (SPEECH_MODEL_LABELS[backend], models.get(backend))
            if backend == "pocket-tts":
                entries[POCKET_18M_MODEL] = (
                    SPEECH_MODEL_LABELS[POCKET_18M_MODEL],
                    POCKET_18M_MODEL,
                )
    return entries


def hub_cache() -> Path:
    environment = ModelAssetManager().huggingface_environment()
    return Path(
        environment.get("HF_HUB_CACHE")
        or environment.get("HUGGINGFACE_HUB_CACHE")
        or Path(environment["HF_HOME"]) / "hub"
    ).expanduser()


def _record_path(source: str) -> Path:
    return (
        get_local_data_directory()
        / "models"
        / "catalog"
        / f"{sha256(source.encode()).hexdigest()}.json"
    )


def _revision(source: str) -> str | None:
    if source in PINNED_REVISIONS:
        return PINNED_REVISIONS[source]
    try:
        value = json.loads(_record_path(source).read_text(encoding="utf-8"))
        revision = value["revision"]
        if (
            value["source"] == source
            and isinstance(revision, str)
            and len(revision) == 40
            and all(c in "0123456789abcdef" for c in revision)
        ):
            return revision
    except OSError, ValueError, KeyError, TypeError:
        pass
    return None


def cached_remote_model(source: str) -> Path | None:
    from huggingface_hub.utils import HFValidationError, validate_repo_id

    from vntts.speech.backends.model_cache import cache_roots

    if source in (DEFAULT_FISH, MODEL_4BIT_REPO, DRAMA_REPO):
        for cache in dict.fromkeys((hub_cache(), *cache_roots())):
            if (directory := cached_fish_model(cache, source)) is not None:
                return directory
        return None

    try:
        validate_repo_id(source)
    except HFValidationError:
        return None
    revision = _revision(source)
    if not revision:
        return None
    expected = PINNED_FILES.get(source)
    for cache in dict.fromkeys((hub_cache(), *cache_roots())):
        path = cache / f"models--{source.replace('/', '--')}" / "snapshots" / revision
        try:
            status = inspect_snapshot(
                source,
                revision=revision,
                cache_dir=cache,
                allow_patterns=MODEL_PATTERNS,
                local_files_only=True,
                token=False,
            )
            if status.total_files and status.cached_files == status.total_files:
                return path
        except OSError, ValueError:
            pass
        if expected:
            try:
                if all(
                    (path / name).is_file() and (path / name).stat().st_size == size
                    for name, size in expected.items()
                ):
                    return path
            except OSError:
                pass
    return None


def _chatterbox_files() -> dict[str, int]:
    # Nano uses the meanflow vocoder; the older plain s3gen file is unnecessary.
    return {
        name: size
        for name, size in PINNED_FILES[CHATTERBOX_REPO].items()
        if name != "s3gen.safetensors"
    }


def cached_chatterbox_model() -> Path | None:
    """Find complete pinned Nano files without Hub requests or copying weights."""
    from vntts.speech.backends.model_cache import cache_roots

    expected = _chatterbox_files()
    for cache in dict.fromkeys((hub_cache(), *cache_roots())):
        path = (
            cache
            / "models--ResembleAI--chatterbox-nano"
            / "snapshots"
            / PINNED_REVISIONS[CHATTERBOX_REPO]
        )
        try:
            if (
                all(
                    (path / name).is_file() and (path / name).stat().st_size == size
                    for name, size in expected.items()
                )
                and sha256(read_regular_bytes(path / "conds.pt")).hexdigest()
                == CHATTERBOX_CONDITIONALS_SHA256
            ):
                return path
        except OSError:
            pass
    return None


def _model_directory(source: str) -> Path | None:
    path = Path(source).expanduser()
    return path if path.is_dir() else cached_remote_model(source)


def _valid_weights(directory: Path) -> bool:
    try:
        indices = list(directory.glob("*.safetensors.index.json"))
        if indices:
            names = set()
            for index in indices:
                names.update(
                    json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()
                )
            if not names or any(
                not isinstance(name, str) or Path(name).name != name for name in names
            ):
                return False
            weights = [directory / name for name in names]
        else:
            weights = list(directory.glob("*.safetensors"))
        return bool(weights) and all(
            path.is_file() and path.stat().st_size > 0 for path in weights
        )
    except OSError, ValueError, KeyError, TypeError:
        return False


def _moss_codec(directory: Path) -> str:
    for candidate in (directory / "audio_tokenizer", directory):
        if (candidate / "config.json").is_file() and _valid_weights(candidate):
            try:
                config = json.loads(
                    (candidate / "config.json").read_text(encoding="utf-8")
                )
                if (
                    isinstance(config, dict)
                    and "encoder_kwargs" in config
                    and "decoder_kwargs" in config
                ):
                    return str(candidate)
            except OSError, ValueError:
                pass
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("MOSS configuration must be an object")
    return str(config.get("audio_tokenizer_pretrained_name_or_path") or DEFAULT_CODEC)


def _coqui_ready(model: str) -> bool:
    if importlib.util.find_spec("TTS") is None:
        return False
    assets = ModelAssetManager()
    path = assets.model_path(model)
    asset = load_coqui_model_asset(model)
    assets._check_model_path(path)
    manifest = assets._read_checksum_manifest(path / asset_manifest_name)
    files = assets._validate_checksum_manifest(manifest, model, asset)
    # Loading verifies checksums; catalogue refresh only reads installed metadata.
    for filename, metadata in files.items():
        item = path / filename
        assets._check_model_file(item, filename)
        if (
            not isinstance(metadata, dict)
            or not item.is_file()
            or item.stat().st_size != metadata.get("size")
        ):
            return False
    return True


def configured_speech_ready(backend: str | None, model_name: str | None = None) -> bool:
    if backend == "fish-s2-pro":
        model_name = fish_runtime_source(model_name)
    if backend is None or not packaged_speech_backend_available(
        speech_model_choice(backend, model_name)
    ):
        return False
    try:
        if backend == "fish-s2-pro":
            if fish_gguf_requested(model_name):
                from vntts.speech.backends.fish.gguf_installation import fish_gguf_ready

                return fish_gguf_ready(model_name)

            from vntts.speech.runtime.paths import resolve_speech_runtime_paths

            resolve_speech_runtime_paths(backend)
            fish_model_directory(model_name, verify=False)
            return True
        if backend == "zonos3-mini":
            from vntts.speech.backends.zonos.model import (
                MODEL_REPO,
                zonos_files_match_record,
            )
            from vntts.speech.runtime.paths import resolve_speech_runtime_paths

            resolve_speech_runtime_paths(backend)
            record = json.loads(_record_path(MODEL_REPO).read_text(encoding="utf-8"))
            return zonos_files_match_record(record)
        if backend == "coqui-xtts":
            return _coqui_ready(model_name or DEFAULT_XTTS)
        if backend == "moss-tts" and moss_cpp_requested(model_name):
            from vntts.speech.backends.moss.cpp_installation import (
                MODEL_REVISION,
                MODELS,
                installation_root,
            )

            paths = moss_cpp_paths(model_name)
            if not all(path.stat().st_size > 0 for path in paths):
                return False
            expected = {name: size for name, _digest, size in MODELS}
            managed = installation_root() / MODEL_REVISION
            return all(
                path.stat().st_size == expected[path.name]
                for path in paths[1:]
                if path.parent.resolve() == managed.resolve() and path.name in expected
            )
        from vntts.speech.runtime.paths import resolve_speech_runtime_paths

        if backend not in {"moss-tts", "chatterbox-nano"}:
            return False
        resolve_speech_runtime_paths(backend)
        if backend == "chatterbox-nano":
            return cached_chatterbox_model() is not None
        path = _model_directory(model_name or DEFAULT_MOSS)
        if (
            path is None
            or not (path / "config.json").is_file()
            or not _valid_weights(path)
        ):
            return False
        codec = _model_directory(_moss_codec(path))
        return (
            codec is not None
            and (codec / "config.json").is_file()
            and _valid_weights(codec)
        )
    except OSError, ValueError, AssetError, TTSConfigurationError:
        return False


def _prepare_remote(
    source: str,
    cancelled: Event,
    progress: Callable[[AssetProgress], None],
    *,
    whole_model: bool = False,
) -> Path:
    from huggingface_hub import HfApi

    from vntts.huggingface_auth import hub_download_token
    from vntts.model_download_worker import download_model_snapshot

    token = hub_download_token()
    revision = _revision(source) or HfApi(token=token).model_info(source).sha
    if not revision:
        raise TTSConfigurationError("The model revision could not be resolved.")
    if source == CHATTERBOX_REPO:
        patterns = list(_chatterbox_files())
    else:
        patterns = MODEL_PATTERNS
    snapshot = inspect_snapshot(
        source,
        revision=revision,
        cache_dir=hub_cache(),
        allow_patterns=patterns,
        token=token,
    )

    def report(event: AssetProgress) -> None:
        if (
            whole_model
            and snapshot.total_bytes is not None
            and snapshot.cached_bytes is not None
        ):
            event = with_model_download_progress(
                event,
                complete_bytes=snapshot.cached_bytes,
                model_total_bytes=snapshot.total_bytes,
            )
        progress(event)

    download_model_snapshot(
        source,
        revision=revision,
        cache_dir=hub_cache(),
        cancelled=cancelled,
        progress=report if whole_model else progress,
        allow_patterns=patterns,
        asset=source,
    )
    _record_path(source).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(_record_path(source), {"source": source, "revision": revision})
    path = (
        cached_chatterbox_model()
        if source == CHATTERBOX_REPO
        else cached_remote_model(source)
    )
    if path is None:
        raise TTSConfigurationError(f"Downloaded model files are incomplete: {source}")
    return path


def prepare_configured_speech(
    backend: str,
    model_name: str | None,
    cancelled: Event,
    progress: Callable[[AssetProgress], None],
) -> None:
    if backend == "fish-s2-pro":
        model_name = fish_runtime_source(model_name)
        if is_fish_drama(model_name) and not packaged_speech_backend_available(
            FISH_DRAMA_CHOICE
        ):
            raise TTSConfigurationError(
                "Fish Drama 3 requires the Apple Silicon MLX runtime."
            )
    if backend == "zonos3-mini":
        from vntts.speech.backends.zonos.model import MODEL_REPO, zonos_model_files
        from vntts.speech.runtime.installation import ensure_speech_runtime

        ensure_speech_runtime(
            backend,
            cancellation=cancelled,
            progress=lambda text: progress(AssetProgress("runtime", text)),
        )
        verified: dict[str, object] = {}
        zonos_model_files(
            allow_download=True,
            cancellation=cancelled,
            progress=progress,
            verified=verified,
        )
        record = _record_path(MODEL_REPO)
        record.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(record, verified)
    elif backend == "coqui-xtts":
        ModelAssetManager().download(
            model_name or DEFAULT_XTTS,
            cancel_event=cancelled,
            progress=lambda percent, text: progress(
                AssetProgress("downloading", text, percent=percent)
            ),
        )
    elif backend == "fish-s2-pro" and fish_gguf_requested(model_name):
        from vntts.speech.backends.fish.gguf_installation import ensure_fish_gguf

        ensure_fish_gguf(
            model_name,
            cancellation=cancelled,
            asset_progress=progress,
            allow_download=True,
        )
    elif backend == "moss-tts" and moss_cpp_requested(model_name):
        from vntts.speech.backends.moss.cpp_installation import ensure_moss_cpp

        ensure_moss_cpp(
            model_name,
            cancellation=cancelled,
            progress=lambda text: progress(AssetProgress("runtime", text)),
            allow_download=True,
            asset_progress=progress,
        )
        moss_cpp_paths(model_name)
    else:
        from vntts.speech.runtime.installation import ensure_speech_runtime
        from vntts.speech.runtime.paths import resolve_speech_runtime_paths

        if backend == "chatterbox-nano":
            if uses_chatterbox_mlx():
                ensure_speech_runtime(
                    backend,
                    cancellation=cancelled,
                    progress=lambda text: progress(AssetProgress("runtime", text)),
                )
            else:
                resolve_speech_runtime_paths(backend)
            if cached_chatterbox_model() is None:
                _prepare_remote(CHATTERBOX_REPO, cancelled, progress, whole_model=True)
        elif backend == "fish-s2-pro":
            ensure_speech_runtime(
                backend,
                cancellation=cancelled,
                progress=lambda text: progress(AssetProgress("runtime", text)),
            )
            if model_name in (DEFAULT_FISH, MODEL_4BIT_REPO, DRAMA_REPO):
                prepare_fish_model(model_name, hub_cache(), cancelled, progress)
            fish_model_directory(model_name)
        elif backend == "moss-tts":
            ensure_speech_runtime(
                backend,
                cancellation=cancelled,
                progress=lambda text: progress(AssetProgress("runtime", text)),
            )
            source = model_name or DEFAULT_MOSS
            path = Path(source).expanduser()
            if not path.is_dir():
                path = _prepare_remote(source, cancelled, progress)
            codec = _moss_codec(path)
            if not Path(codec).expanduser().is_dir():
                _prepare_remote(codec, cancelled, progress)
        else:
            raise TTSConfigurationError("This speech backend cannot be downloaded.")
    if not configured_speech_ready(backend, model_name):
        raise TTSConfigurationError(
            "Speech model verification failed. Check the model and runtime files."
        )


def _coqui_asset_names(model_name: str) -> tuple[str, ...]:
    files = tuple(Path(name).name for name in COQUI_MODEL_SOURCES[model_name].files)
    return (*files, *(f"{name}.part" for name in files), asset_manifest_name)


def _owned_coqui_path(model_name: str | None) -> Path | None:
    try:
        assets = ModelAssetManager()
        model = model_name or DEFAULT_XTTS
        load_coqui_model_asset(model)
        path = assets.model_path(model)
        assets._check_model_path(path)
        root = get_local_data_directory() / "models"
        if (
            assets.storage_root != root.resolve()
            or root.is_symlink()
            or root.is_junction()
        ):
            return None
        names = _coqui_asset_names(model)
        if path.is_dir() and any((path / name).is_file() for name in names):
            if any(
                (path / name).is_symlink() or (path / name).is_junction()
                for name in names
            ):
                return None
            return path
    except OSError, AssetError:
        pass
    return None


def _owned_native_weights(model_name: str | None) -> tuple[Path, ...]:
    from vntts.speech.backends.moss.cpp_installation import (
        MODEL_REVISION,
        MODELS,
        installation_root,
    )

    if os.environ.get("VNTTS_MOSS_GGUF") or str(model_name or "").lower().endswith(
        ".gguf"
    ):
        return ()
    root = installation_root()
    directory = root / MODEL_REVISION
    if any(
        path.is_symlink() or path.is_junction()
        for path in (root.parent.parent, root.parent, root, directory)
    ):
        return ()
    files = tuple(directory / name for name, _checksum, _size in MODELS)
    if any(path.is_symlink() or path.is_junction() for path in files):
        return ()
    return tuple(path for path in files if path.is_file())


def configured_speech_removable(backend: str, model_name: str | None = None) -> bool:
    if backend == "fish-s2-pro" and fish_gguf_requested(model_name):
        from vntts.speech.backends.fish.gguf_installation import fish_gguf_removable

        return fish_gguf_removable(fish_model_source(model_name))
    if backend == "coqui-xtts":
        return _owned_coqui_path(model_name) is not None
    if backend == "moss-tts" and moss_cpp_requested(model_name):
        return bool(_owned_native_weights(model_name))
    from vntts.model_catalog_assets import managed_model_removable

    snapshots = _remote_snapshots(backend, model_name)
    return bool(snapshots) and managed_model_removable(
        backend, hub_cache(), snapshots=snapshots
    )


def _remote_snapshots(backend: str, model_name: str | None) -> set[tuple[str, str]]:
    if backend == "fish-s2-pro":
        return fish_model_snapshots(model_name)
    if backend == "zonos3-mini":
        from vntts.speech.backends.zonos.model import MODEL_REPO, MODEL_REVISION

        return {(MODEL_REPO, MODEL_REVISION)}
    if backend == "chatterbox-nano":
        source = CHATTERBOX_REPO
    elif backend == "moss-tts" and not moss_cpp_requested(model_name):
        source = model_name or DEFAULT_MOSS
    else:
        return set()
    revision = _revision(source)
    if revision is None:
        return set()
    return {(source, revision)}


def _remote_removal(
    backend: str, model_name: str | None
) -> "DeleteCacheStrategy | None":
    from vntts.model_catalog_assets import managed_snapshot_removal

    snapshots = _remote_snapshots(backend, model_name)
    if not snapshots:
        return None
    return managed_snapshot_removal(backend, hub_cache(), snapshots=snapshots)


def remove_configured_speech(backend: str, model_name: str | None = None) -> None:
    if backend == "fish-s2-pro" and fish_gguf_requested(model_name):
        from vntts.speech.backends.fish.gguf_installation import remove_fish_gguf

        remove_fish_gguf(fish_model_source(model_name))
        return
    if backend == "moss-tts" and moss_cpp_requested(model_name):
        from vntts.advisory_lock import exclusive_advisory_lock
        from vntts.speech.backends.moss.cpp_installation import installation_root

        files = _owned_native_weights(model_name)
        if files:
            with exclusive_advisory_lock(installation_root() / "setup.lock"):
                if _owned_native_weights(model_name) != files:
                    raise TTSConfigurationError("Model storage changed; retry removal.")
                for model_file in files:
                    model_file.unlink()
                return
    if backend == "coqui-xtts":
        from vntts.advisory_lock import exclusive_advisory_lock

        path = _owned_coqui_path(model_name)
        if path is not None:
            with exclusive_advisory_lock(path.with_name(f".{path.name}.download.lock")):
                if _owned_coqui_path(model_name) != path:
                    raise TTSConfigurationError("Model storage changed; retry removal.")
                for name in _coqui_asset_names(model_name or DEFAULT_XTTS):
                    (path / name).unlink(missing_ok=True)
                if not any(path.iterdir()):
                    path.rmdir()
            return
    else:
        strategy = _remote_removal(backend, model_name)
        if strategy is not None:
            strategy.execute()
            return
    raise TTSConfigurationError(
        "Only models in the application's own cache can be removed."
    )
