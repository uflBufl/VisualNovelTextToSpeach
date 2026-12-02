"""Pinned Pocket model setup; reading trusts the admitted local cache."""

from __future__ import annotations

import json
import os
import queue
import stat
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from subprocess import Popen as launch_process

from vntts.huggingface_assets import (
    AssetProgress,
    SnapshotSize,
    with_model_download_progress,
)
from vntts.release_backends import POCKET_18M_MODEL, POCKET_DEFAULT_MODEL
from vntts.runtime_preparation import check_runtime_cancelled
from vntts.subprocess_utils import terminate_running_process

MODEL_REPO = "kyutai/pocket-tts"
RUNTIME_VERSION = "4.0.1"
MODEL_REVISION = "db04f0e653473e5c7333c69686ac92b7460b0c1d"
PUBLIC_REPO = "kyutai/pocket-tts-without-voice-cloning"
PUBLIC_REVISION = "a7056f505a4a8ca72d8b5fb1440071d6f1a35739"
TOKENIZER_REVISION = "00eac05ed3d16bdc3f6b5d598874019c34a89214"
TOKENIZER_18M_REVISION = "08ffc58775e62aad9409511b9591c9af626270f3"
MODEL_URL = "https://huggingface.co/kyutai/pocket-tts"


# Published byte sizes at the fixed model, tokenizer, and preset revisions.
PINNED_ASSET_SIZES = {
    (MODEL_REPO, MODEL_REVISION, "languages/english/model.safetensors"): 219029196,
    (PUBLIC_REPO, PUBLIC_REVISION, "languages/english/model.safetensors"): 219029196,
    (PUBLIC_REPO, TOKENIZER_REVISION, "languages/english/tokenizer.json"): 245020,
    **{
        (
            PUBLIC_REPO,
            PUBLIC_REVISION,
            f"languages/english/embeddings/{voice}.safetensors",
        ): size
        for voice, size in {
            "alba": 6244152,
            "anna": 7620408,
            "azelma": 7178040,
            "bill_boerst": 6539064,
            "caro_davy": 5064504,
            "charles": 6195000,
            "cosette": 6244152,
            "eponine": 6932280,
            "estelle": 7571256,
            "eve": 6145848,
            "fantine": 6440760,
            "george": 5900088,
            "giovanni": 4130608,
            "jane": 7325496,
            "javert": 6145848,
            "jean": 6096696,
            "juergen": 6096696,
            "lola": 5457720,
            "marius": 6244152,
            "mary": 5949240,
            "michael": 7128888,
            "paul": 6833976,
            "peter_yearsley": 3639088,
            "rafael": 6244152,
            "stuart_bell": 5064504,
            "vera": 6686520,
        }.items()
    },
}


PINNED_ASSET_SIZES.update(
    {
        (repo, revision, f"languages/{POCKET_18M_MODEL}/model.safetensors"): 111728528
        for repo, revision in (
            (MODEL_REPO, MODEL_REVISION),
            (PUBLIC_REPO, PUBLIC_REVISION),
        )
    }
)
PINNED_ASSET_SIZES.update(
    {
        (
            PUBLIC_REPO,
            TOKENIZER_18M_REVISION,
            f"languages/{POCKET_18M_MODEL}/tokenizer.model",
        ): 59339,
        **{
            (
                PUBLIC_REPO,
                PUBLIC_REVISION,
                f"languages/{POCKET_18M_MODEL}/embeddings/{voice}.safetensors",
            ): size
            for voice, size in {
                "alba": 4163992,
                "anna": 5081496,
                "azelma": 4786584,
                "bill_boerst": 4360600,
                "caro_davy": 3377560,
                "charles": 4131224,
                "cosette": 4163992,
                "eponine": 4622744,
                "estelle": 5048728,
                "eve": 4098456,
                "fantine": 4295064,
                "george": 3934616,
                "giovanni": 2754960,
                "jane": 4884888,
                "javert": 4098456,
                "jean": 4065688,
                "juergen": 4065688,
                "lola": 3639704,
                "marius": 4163992,
                "mary": 3967384,
                "michael": 4753816,
                "paul": 4557208,
                "peter_yearsley": 2427280,
                "rafael": 4163992,
                "stuart_bell": 3377560,
                "vera": 4458904,
            }.items()
        },
    }
)


def normalize_pocket_model_name(model_name: object = None) -> str:
    if model_name is None or model_name in ("", "pocket-tts"):
        return POCKET_DEFAULT_MODEL
    if model_name in (POCKET_DEFAULT_MODEL, POCKET_18M_MODEL):
        return str(model_name)
    raise ValueError(f"Unsupported Pocket TTS model: {model_name}")


def _model_directory(model_name: str | None) -> str:
    model_name = normalize_pocket_model_name(model_name)
    return "english" if model_name == POCKET_DEFAULT_MODEL else model_name


def verify_pocket_runtime_version() -> str:
    from vntts.services.tts_engine import TTSConfigurationError

    try:
        installed = version("pocket-tts")
    except PackageNotFoundError:
        installed = "unknown"
    if installed != RUNTIME_VERSION:
        raise TTSConfigurationError(
            f"Pocket TTS {RUNTIME_VERSION} is required (found {installed}). "
            "Repair Pocket TTS in Models or update the configured runtime."
        )
    return installed


def public_model_assets(
    model_name: str | None = None,
) -> tuple[tuple[str, str, str], ...]:
    directory = _model_directory(model_name)
    return (
        (PUBLIC_REPO, PUBLIC_REVISION, f"languages/{directory}/model.safetensors"),
        *model_assets(model_name)[1:],
    )


def pocket_public_model_cache(model_name: str | None = None) -> Path | None:
    """Inspect the pinned public files locally, including after cache removal."""
    assets = public_model_assets(model_name)
    return next((root for root in cache_roots() if _asset_bytes(root, assets)), None)


def _asset_bytes(root: Path, assets: tuple[tuple[str, str, str], ...]) -> int:
    total = 0
    try:
        for asset in assets:
            info = asset_path(root, asset).stat()
            if not stat.S_ISREG(info.st_mode) or info.st_size != PINNED_ASSET_SIZES.get(
                asset
            ):
                return 0
            total += info.st_size
    except OSError:
        return 0
    return total


def _existing_cloning_cache(model_name: str | None = None) -> Path | None:
    cache = pocket_model_cache(model_name)
    if (
        cache is not None
        and cache in cache_roots()
        and _asset_bytes(cache, model_assets(model_name))
    ):
        return cache
    pocket_model_cache.cache_clear()
    return pocket_model_cache(model_name)


@dataclass(frozen=True)
class PocketPublicAssetsStatus:
    ready: bool
    reason: str
    snapshot: SnapshotSize | None = None


def pocket_public_assets_status(
    model_name: str | None = None,
) -> PocketPublicAssetsStatus:
    from vntts.services.tts_engine import TTSConfigurationError
    from vntts.speech_worker import resolve_speech_runtime_paths

    model_name = normalize_pocket_model_name(model_name)
    try:
        resolve_speech_runtime_paths("pocket-tts", None)
    except OSError, TTSConfigurationError:
        return PocketPublicAssetsStatus(False, "Pocket TTS runtime is not prepared")
    cloning = _existing_cloning_cache(model_name)
    cache = cloning or pocket_public_model_cache(model_name)
    if cache is None:
        return PocketPublicAssetsStatus(
            False, "Pocket TTS public model files are not prepared"
        )
    assets = (
        model_assets(model_name)
        if cloning is not None
        else public_model_assets(model_name)
    )
    cached_bytes = _asset_bytes(cache, assets)
    if not cached_bytes:
        return PocketPublicAssetsStatus(False, "Pocket TTS model files are missing")
    return PocketPublicAssetsStatus(
        True,
        "Pocket TTS public voices are ready",
        SnapshotSize(
            PUBLIC_REVISION, cached_bytes, cached_bytes, 0, len(assets), len(assets)
        ),
    )


def _public_asset_groups(
    model_name: str | None = None,
) -> tuple[tuple[str, str, list[str]], ...]:
    groups: dict[tuple[str, str], list[str]] = {}
    for repo, revision, filename in public_model_assets(model_name):
        groups.setdefault((repo, revision), []).append(filename)
    return tuple((repo, revision, files) for (repo, revision), files in groups.items())


def estimate_pocket_public_assets_download_size(
    model_name: str | None = None, *, timeout: float = 5.0
) -> SnapshotSize:
    from vntts.huggingface_assets import inspect_snapshot

    snapshots = [
        inspect_snapshot(
            repo,
            revision=revision,
            allow_patterns=files,
            cache_dir=cache_roots()[0],
            timeout=timeout,
            token=False,
        )
        for repo, revision, files in _public_asset_groups(model_name)
    ]

    def total(values: list[int | None]) -> int | None:
        return (
            None
            if None in values
            else sum(value for value in values if value is not None)
        )

    return SnapshotSize(
        PUBLIC_REVISION,
        total([snapshot.total_bytes for snapshot in snapshots]),
        total([snapshot.cached_bytes for snapshot in snapshots]),
        total([snapshot.remaining_bytes for snapshot in snapshots]),
        sum(s.total_files for s in snapshots),
        sum(s.cached_files for s in snapshots),
    )


def repair_pocket_runtime(
    *, cancelled: threading.Event, progress: Callable[[AssetProgress], None]
) -> None:
    """Verify runtime explicitly; only application-owned runtimes may be rebuilt."""
    from vntts.runtime_installation import (
        ensure_speech_runtime,
        runtime_installation_available,
    )
    from vntts.runtime_ownership import owned_generation
    from vntts.services.tts_engine import TTSConfigurationError
    from vntts.speech_worker import probe_speech_runtime

    check_runtime_cancelled(cancelled)
    try:
        paths = ensure_speech_runtime(
            "pocket-tts",
            cancellation=cancelled,
            progress=lambda message: progress(AssetProgress("runtime", message)),
        )
        if owned_generation("pocket-tts", paths[0]) is None:
            progress(
                AssetProgress(
                    "runtime", "Verifying the configured Pocket TTS runtime..."
                )
            )
            probe_speech_runtime("pocket-tts", paths, cancellation=cancelled)
    except (OSError, TTSConfigurationError, EOFError) as error:
        if runtime_installation_available("pocket-tts"):
            raise
        raise TTSConfigurationError(
            f"{error} The application cannot replace this Pocket TTS runtime. "
            "Repair the runtime selected by VNTTS_POCKET_TTS_RUNTIME or the source "
            "runtime environment; for a bundled runtime, reinstall the application. "
            "Then retry Repair Pocket TTS in Models."
        ) from error
    check_runtime_cancelled(cancelled)
    progress(AssetProgress("ready", "Pocket TTS runtime verified"))


def prepare_pocket_public_assets(
    *,
    cancelled: threading.Event,
    progress: Callable[[AssetProgress], None],
    model_name: str | None = None,
) -> None:
    """Prepare public preset speech without credentials or the cloning repository."""
    from vntts.model_download_worker import download_model_snapshot
    from vntts.runtime_installation import ensure_speech_runtime
    from vntts.services.tts_engine import TTSConfigurationError

    model_name = normalize_pocket_model_name(model_name)
    check_runtime_cancelled(cancelled)
    ensure_speech_runtime(
        "pocket-tts",
        cancellation=cancelled,
        progress=lambda message: progress(AssetProgress("runtime", message)),
    )
    if (
        _existing_cloning_cache(model_name) is not None
        or pocket_public_model_cache(model_name) is not None
    ):
        progress(AssetProgress("ready", "Pocket TTS public voices"))
        return
    target = cache_roots()[0]
    groups = _public_asset_groups(model_name)
    group_totals = [
        sum(PINNED_ASSET_SIZES[(repo, revision, file)] for file in files)
        for repo, revision, files in groups
    ]
    group_cached = [
        sum(_asset_bytes(target, ((repo, revision, file),)) for file in files)
        for repo, revision, files in groups
    ]
    model_total = sum(group_totals)
    complete_bytes = sum(group_cached)

    def report(event: AssetProgress) -> None:
        progress(
            with_model_download_progress(
                event, complete_bytes=complete_bytes, model_total_bytes=model_total
            )
        )

    for (repo, revision, files), total, cached in zip(
        groups, group_totals, group_cached, strict=True
    ):
        check_runtime_cancelled(cancelled)
        download_model_snapshot(
            repo,
            revision=revision,
            cache_dir=target,
            cancelled=cancelled,
            progress=report,
            allow_patterns=files,
            asset="Pocket TTS public voices",
        )
        complete_bytes += total - cached
    check_runtime_cancelled(cancelled)
    if pocket_public_model_cache(model_name) is None:
        raise TTSConfigurationError(
            "Pocket public model files are unavailable. Retry preparation in Models."
        )
    progress(AssetProgress("ready", "Pocket TTS public voices"))


def load_prepared_pocket_model[Model](
    factory: Callable[..., Model],
    *,
    explicit_runtime: bool = False,
    model_name: str | None = None,
) -> tuple[Model, dict[str, Path]]:
    """Give the SDK local weights and tokenizer, avoiding its gated-first fallback."""
    from tempfile import TemporaryDirectory

    import yaml
    from pocket_tts.utils.config import CONFIGS_DIR

    from vntts.services.tts_engine import TTSConfigurationError

    model_name = normalize_pocket_model_name(model_name)
    cloning = _existing_cloning_cache(model_name)
    cache = cloning or pocket_public_model_cache(model_name)
    if cache is None:
        # Explicit source runtimes retain the SDK's CLI download behavior.
        if (
            explicit_runtime or os.environ.get("VNTTS_POCKET_TTS_RUNTIME")
        ) and os.environ.get("VNTTS_POCKET_TTS_LOCAL_ASSETS_ONLY") != "1":
            return (
                factory()
                if model_name == POCKET_DEFAULT_MODEL
                else factory(language=model_name)
            ), {}
        raise TTSConfigurationError(
            "Download Pocket TTS in Settings > Models to use it for speech."
        )
    assets = (
        model_assets(model_name)
        if cloning is not None
        else public_model_assets(model_name)
    )
    config_name = "english" if model_name == POCKET_DEFAULT_MODEL else model_name
    with (CONFIGS_DIR / f"{config_name}.yaml").open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    config["weights_path"] = str(asset_path(cache, assets[0]))
    config["weights_path_without_voice_cloning"] = None
    config["flow_lm"]["lookup_table"]["tokenizer_path"] = str(
        asset_path(cache, assets[1])
    )
    with TemporaryDirectory(prefix="vntts-pocket-config-") as directory:
        config_path = Path(directory) / "english.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        model = factory(config=config_path)
    setattr(model, "has_voice_cloning", cloning is not None)
    presets = {Path(asset[2]).stem: asset_path(cache, asset) for asset in assets[2:]}
    return model, presets


def model_assets(
    model_name: str | None = None,
) -> tuple[tuple[str, str, str], ...]:
    from vntts.voices import pocket_tts_preset_voices

    model_name = normalize_pocket_model_name(model_name)
    directory = _model_directory(model_name)
    tokenizer_revision, tokenizer_name = (
        (TOKENIZER_18M_REVISION, "tokenizer.model")
        if model_name == POCKET_18M_MODEL
        else (TOKENIZER_REVISION, "tokenizer.json")
    )
    return (
        (MODEL_REPO, MODEL_REVISION, f"languages/{directory}/model.safetensors"),
        (PUBLIC_REPO, tokenizer_revision, f"languages/{directory}/{tokenizer_name}"),
        *(
            (
                PUBLIC_REPO,
                PUBLIC_REVISION,
                f"languages/{directory}/embeddings/{voice}.safetensors",
            )
            for voice in pocket_tts_preset_voices
        ),
    )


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


@lru_cache(maxsize=2)
def pocket_model_cache(model_name: str | None = None) -> Path | None:
    return next(
        (
            root
            for root in cache_roots()
            if _asset_bytes(root, model_assets(model_name))
        ),
        None,
    )


def pocket_model_ready(model_name: str | None = None) -> bool:
    return _existing_cloning_cache(model_name) is not None


def _setup_environment() -> dict[str, str]:
    from vntts.model_assets import ModelAssetManager
    from vntts.path_safety import read_regular_text

    environment = ModelAssetManager().huggingface_environment()
    standard_home = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"
    )
    if (
        not environment.get("HF_TOKEN_PATH")
        and not environment.get("HF_TOKEN")
        and not environment.get("HUGGING_FACE_HUB_TOKEN")
        and not (Path(environment["HF_HOME"]) / "token").is_file()
        and (standard_home / "token").is_file()
    ):
        # Reuse the old login without replacing its token during app authorization.
        environment["HF_TOKEN"] = read_regular_text(standard_home / "token").strip()
    environment.pop("HF_HUB_OFFLINE", None)
    environment.pop("HF_HUB_DISABLE_IMPLICIT_TOKEN", None)
    environment["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    environment["HF_ENDPOINT"] = "https://huggingface.co"
    return environment


def _consume_setup_events(
    process: subprocess.Popen[str],
    events: queue.Queue[str | None],
    cancel_event: threading.Event,
    continue_event: threading.Event,
    progress: Callable[[AssetProgress], None],
    authorize: Callable[[str, str, int], None],
) -> bool:
    from vntts.services.tts_engine import TTSConfigurationError

    completed = False
    while True:
        check_runtime_cancelled(cancel_event)
        try:
            line = events.get(timeout=0.1)
        except queue.Empty:
            continue
        if line is None:
            break
        event = json.loads(line)
        kind = event["kind"]
        if kind == "progress":
            progress(AssetProgress("resolving", event["message"]))
        elif kind == "authorization_pending":
            progress(AssetProgress("authorization", event["message"]))
        elif kind == "download":
            downloaded, total = event["downloaded"], event["total"]
            if (
                type(downloaded) is not int
                or type(total) is not int
                or not (0 <= downloaded <= total and total > 0)
            ):
                raise TTSConfigurationError("Invalid Pocket download progress")
            progress(
                AssetProgress(
                    "downloading",
                    "Pocket TTS voice cloning",
                    model_bytes=(downloaded, total),
                )
            )
        elif kind == "authorize":
            authorize(event["url"], event["code"], event["expires_in"])
        elif kind == "terms":
            continue_event.clear()
            authorize(MODEL_URL, "", 0)
            while not continue_event.wait(0.1):
                check_runtime_cancelled(cancel_event)
            check_runtime_cancelled(cancel_event)
            assert process.stdin is not None
            process.stdin.write("continue\n")
            process.stdin.flush()
        elif kind == "error":
            raise TTSConfigurationError(event["message"])
        elif kind == "ready":
            completed = True
    return completed


def _setup_event_reader(
    process: subprocess.Popen[str],
) -> tuple[queue.Queue[str | None], threading.Thread]:
    events: queue.Queue[str | None] = queue.Queue()

    def read_events() -> None:
        try:
            assert process.stdout is not None
            for line in process.stdout:
                events.put(line)
        except OSError, ValueError:
            pass
        finally:
            events.put(None)

    reader = threading.Thread(
        target=read_events, daemon=True, name="pocket-model-setup"
    )
    reader.start()
    return events, reader


def prepare_pocket_model(
    *,
    cancel_event: threading.Event,
    continue_event: threading.Event,
    progress: Callable[[AssetProgress], None],
    authorize: Callable[[str, str, int], None],
    model_name: str | None = None,
) -> None:
    """Run the pinned runtime's HF client without changing the application's environment."""
    from vntts.runtime_installation import ensure_speech_runtime
    from vntts.runtime_ownership import claim_runtime
    from vntts.runtime_paths import get_bundle_root
    from vntts.services.tts_engine import TTSConfigurationError

    model_name = normalize_pocket_model_name(model_name)
    check_runtime_cancelled(cancel_event)
    pocket_model_cache.cache_clear()
    if pocket_model_ready(model_name):
        progress(AssetProgress("ready", "Pocket TTS is ready"))
        return
    _root, interpreter, _site = ensure_speech_runtime(
        "pocket-tts",
        cancellation=cancel_event,
        progress=lambda message: progress(AssetProgress("runtime", message)),
    )
    environment = _setup_environment()
    bundle = get_bundle_root()
    source = bundle or Path(__file__).resolve().parents[1]
    bootstrap = "import sys;sys.path.insert(0,sys.argv.pop(1));from vntts.pocket_model_worker import main;main()"
    runtime_use = claim_runtime("pocket-tts", _root)
    if runtime_use is not None:
        runtime_use.begin_launch()
    try:
        process = launch_process(
            [str(interpreter), "-I", "-B", "-u", "-c", bootstrap, str(source)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=environment,
            text=True,
            encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if sys.platform == "win32"
            else 0,
        )
    except BaseException:
        if runtime_use is not None:
            runtime_use.launched(None)
            runtime_use.close()
        raise
    events, reader = _setup_event_reader(process)
    completed = False
    try:
        if runtime_use is not None:
            runtime_use.launched(process)
        assert process.stdin is not None
        process.stdin.write(
            json.dumps(
                {
                    "roots": [str(path) for path in cache_roots()],
                    "assets": [
                        (*asset, PINNED_ASSET_SIZES[asset])
                        for asset in model_assets(model_name)
                    ],
                    "model_url": MODEL_URL,
                }
            )
            + "\n"
        )
        process.stdin.flush()
        completed = _consume_setup_events(
            process, events, cancel_event, continue_event, progress, authorize
        )
        process.wait(timeout=5)
        if process.returncode or not completed:
            raise TTSConfigurationError(
                "Pocket setup did not finish. Retry model setup."
            )
        check_runtime_cancelled(cancel_event)
        pocket_model_cache.cache_clear()
        if not pocket_model_ready(model_name):
            raise TTSConfigurationError(
                "Pocket model files are unavailable. Retry model setup."
            )
    finally:
        terminate_running_process(process)
        if process.stdin is not None:
            process.stdin.close()
        if process.stdout is not None:
            process.stdout.close()
        reader.join(timeout=1)
        if runtime_use is not None:
            runtime_use.close()


def configure_pocket_playback_environment(
    environment: dict[str, str],
    *,
    packaged: bool,
    model_name: str | None = None,
) -> None:
    cache = pocket_model_cache(model_name) or pocket_public_model_cache(model_name)
    if cache is not None:
        environment["HF_HUB_CACHE"] = str(cache)
        environment["HF_HUB_OFFLINE"] = "1"
    elif packaged:
        for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
            environment.pop(name, None)
    environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    environment.pop("HF_TOKEN", None)
    environment.pop("HUGGING_FACE_HUB_TOKEN", None)
