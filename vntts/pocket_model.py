"""One-time original Pocket model setup; reading trusts the admitted local cache."""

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
from pathlib import Path
from subprocess import Popen as launch_process

from vntts.huggingface_assets import (
    AssetProgress,
    SnapshotSize,
    with_model_download_progress,
)
from vntts.runtime_preparation import check_runtime_cancelled
from vntts.subprocess_utils import terminate_running_process

MODEL_REPO = "kyutai/pocket-tts"
MODEL_REVISION = "39592ff23c9ef80098bb74895d104c26275fe2c9"
PUBLIC_REPO = "kyutai/pocket-tts-without-voice-cloning"
PUBLIC_REVISION = "d29db7978e464fb90cb3359ee0c69a273b9142cc"
VOICE_REVISION = "e81d79e8194ad4c7ce879c87a4258ef20cbf2487"
MODEL_URL = "https://huggingface.co/kyutai/pocket-tts"


# Published byte sizes at the fixed model, tokenizer, and preset revisions.
PINNED_ASSET_SIZES = {
    (MODEL_REPO, MODEL_REVISION, "languages/english/model.safetensors"): 219029196,
    (PUBLIC_REPO, PUBLIC_REVISION, "languages/english/model.safetensors"): 219029196,
    (PUBLIC_REPO, PUBLIC_REVISION, "languages/english/tokenizer.model"): 59339,
    **{
        (
            PUBLIC_REPO,
            VOICE_REVISION,
            f"languages/english/embeddings/{voice}.safetensors",
        ): size
        for voice, size in {
            "alba": 6194424,
            "anna": 7816440,
            "azelma": 7963896,
            "bill_boerst": 6735096,
            "caro_davy": 5260536,
            "charles": 6194424,
            "cosette": 6194424,
            "eponine": 6931704,
            "estelle": 8258808,
            "eve": 6538488,
            "fantine": 6538488,
            "george": 6243576,
            "giovanni": 4621552,
            "jane": 7374072,
            "javert": 6194424,
            "jean": 6194424,
            "juergen": 6243576,
            "lola": 5948664,
            "marius": 6194424,
            "mary": 6194424,
            "michael": 7275768,
            "paul": 6980856,
            "peter_yearsley": 3736816,
            "rafael": 6194424,
            "stuart_bell": 5260536,
            "vera": 6735096,
        }.items()
    },
}


def public_model_assets() -> tuple[tuple[str, str, str], ...]:
    return (
        (PUBLIC_REPO, PUBLIC_REVISION, "languages/english/model.safetensors"),
        *model_assets()[1:],
    )


def pocket_public_model_cache() -> Path | None:
    """Inspect the pinned public files locally, including after cache removal."""
    assets = public_model_assets()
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


def _existing_cloning_cache() -> Path | None:
    cache = pocket_model_cache()
    if (
        cache is not None
        and cache in cache_roots()
        and _asset_bytes(cache, model_assets())
    ):
        return cache
    pocket_model_cache.cache_clear()
    return pocket_model_cache()


@dataclass(frozen=True)
class PocketPublicAssetsStatus:
    ready: bool
    reason: str
    snapshot: SnapshotSize | None = None


def pocket_public_assets_status() -> PocketPublicAssetsStatus:
    from vntts.services.tts_engine import TTSConfigurationError
    from vntts.speech_worker import resolve_speech_runtime_paths

    try:
        resolve_speech_runtime_paths("pocket-tts", None)
    except OSError, TTSConfigurationError:
        return PocketPublicAssetsStatus(False, "Pocket TTS runtime is not prepared")
    cloning = _existing_cloning_cache()
    cache = cloning or pocket_public_model_cache()
    if cache is None:
        return PocketPublicAssetsStatus(
            False, "Pocket TTS public model files are not prepared"
        )
    assets = model_assets() if cloning is not None else public_model_assets()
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


def _public_asset_groups() -> tuple[tuple[str, str, list[str]], ...]:
    groups: dict[tuple[str, str], list[str]] = {}
    for repo, revision, filename in public_model_assets():
        groups.setdefault((repo, revision), []).append(filename)
    return tuple((repo, revision, files) for (repo, revision), files in groups.items())


def estimate_pocket_public_assets_download_size(
    *, timeout: float = 5.0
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
        for repo, revision, files in _public_asset_groups()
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
    *, cancelled: threading.Event, progress: Callable[[AssetProgress], None]
) -> None:
    """Prepare public preset speech without credentials or the cloning repository."""
    from vntts.model_download_worker import download_model_snapshot
    from vntts.runtime_installation import ensure_speech_runtime
    from vntts.services.tts_engine import TTSConfigurationError

    check_runtime_cancelled(cancelled)
    ensure_speech_runtime(
        "pocket-tts",
        cancellation=cancelled,
        progress=lambda message: progress(AssetProgress("runtime", message)),
    )
    if _existing_cloning_cache() is not None or pocket_public_model_cache() is not None:
        progress(AssetProgress("ready", "Pocket TTS public voices"))
        return
    target = cache_roots()[0]
    groups = _public_asset_groups()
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
    if pocket_public_model_cache() is None:
        raise TTSConfigurationError(
            "Pocket public model files are unavailable. Retry preparation in Models."
        )
    progress(AssetProgress("ready", "Pocket TTS public voices"))


def load_prepared_pocket_model[Model](
    factory: Callable[..., Model], *, explicit_runtime: bool = False
) -> tuple[Model, dict[str, Path]]:
    """Give the SDK local weights and tokenizer, avoiding its gated-first fallback."""
    from tempfile import TemporaryDirectory

    import yaml
    from pocket_tts.utils.config import CONFIGS_DIR

    from vntts.services.tts_engine import TTSConfigurationError

    cloning = _existing_cloning_cache()
    cache = cloning or pocket_public_model_cache()
    if cache is None:
        # Explicit source runtimes retain the SDK's CLI download behavior.
        if (
            explicit_runtime or os.environ.get("VNTTS_POCKET_TTS_RUNTIME")
        ) and os.environ.get("VNTTS_POCKET_TTS_LOCAL_ASSETS_ONLY") != "1":
            return factory(), {}
        raise TTSConfigurationError(
            "Download Pocket TTS in Settings > Models to use it for speech."
        )
    assets = model_assets() if cloning is not None else public_model_assets()
    with (CONFIGS_DIR / "english.yaml").open(encoding="utf-8") as source:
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


def model_assets() -> tuple[tuple[str, str, str], ...]:
    from vntts.voices import pocket_tts_preset_voices

    return (
        (MODEL_REPO, MODEL_REVISION, "languages/english/model.safetensors"),
        (PUBLIC_REPO, PUBLIC_REVISION, "languages/english/tokenizer.model"),
        *(
            (
                PUBLIC_REPO,
                VOICE_REVISION,
                f"languages/english/embeddings/{voice}.safetensors",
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


@lru_cache(maxsize=1)
def pocket_model_cache() -> Path | None:
    return next(
        (root for root in cache_roots() if _asset_bytes(root, model_assets())),
        None,
    )


def pocket_model_ready() -> bool:
    return _existing_cloning_cache() is not None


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
    progress: Callable[[str, int | None], None],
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
            progress(event["message"], event.get("percent"))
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
    progress: Callable[[str, int | None], None],
    authorize: Callable[[str, str, int], None],
) -> None:
    """Run the pinned runtime's HF client without changing the application's environment."""
    from vntts.runtime_installation import ensure_speech_runtime
    from vntts.runtime_ownership import claim_runtime
    from vntts.runtime_paths import get_bundle_root
    from vntts.services.tts_engine import TTSConfigurationError

    check_runtime_cancelled(cancel_event)
    pocket_model_cache.cache_clear()
    if pocket_model_ready():
        progress("Pocket TTS is ready", None)
        return
    _root, interpreter, _site = ensure_speech_runtime(
        "pocket-tts",
        cancellation=cancel_event,
        progress=lambda message: progress(message, None),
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
                    "assets": model_assets(),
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
        if not pocket_model_ready():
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
    environment: dict[str, str], *, packaged: bool
) -> None:
    cache = pocket_model_cache() or pocket_public_model_cache()
    if cache is not None:
        environment["HF_HUB_CACHE"] = str(cache)
        environment["HF_HUB_OFFLINE"] = "1"
    elif packaged:
        for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
            environment.pop(name, None)
    environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    environment.pop("HF_TOKEN", None)
    environment.pop("HUGGING_FACE_HUB_TOKEN", None)
