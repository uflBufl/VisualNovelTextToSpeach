import argparse
import hashlib
import json
import os
import platform
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from math import isfinite
from pathlib import Path
from time import perf_counter, process_time
from typing import NotRequired, Protocol, TypeAlias, TypedDict, TypeGuard, overload

import numpy as np
from durable_file import atomic_write_json
from vntts_artifacts.audio import write_pcm16_wav

from vntts.application_directories import get_local_data_directory
from vntts.cleanup import attempt_cleanup, temporary_directory
from vntts.cli import cli_error, cli_messages, cli_success
from vntts.directory_publication import staged_directory
from vntts.document_identity import sha256_file
from vntts.json_types import is_utf8_text
from vntts.path_safety import ensure_separate_output, no_replace_destination
from vntts.speech.backends.coqui.backend import XTTSVoiceRouterBackend
from vntts.speech.backends.coqui.engine import TTSEngine
from vntts.speech.contracts import RenderableBackend, is_renderable_backend
from vntts.speech.lifecycle import shutdown_speech_backend
from vntts.speech.profiles import default_tts_profile, get_tts_profile
from vntts.speech.synthesis import (
    SynthesisCachePolicy,
    SynthesisCompletion,
    SynthesisRequest,
    SynthesisResult,
)
from vntts.speech.worker.factories import (
    create_chatterbox_worker_backend,
    create_fish_worker_backend,
    create_moss_delay_worker_backend,
    create_moss_worker_backend,
    create_pocket_worker_backend,
    create_qwen_worker_backend,
    create_zonos_worker_backend,
)
from vntts.versioned_json import read_versioned_json
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
    CharacterVoiceRouter,
    built_in_speakers,
    find_default_voice_manifest,
    is_narrator,
)

default_output = get_local_data_directory() / "benchmarks" / "tts"
default_text = "The tide is turning. We should return before the storm arrives."
comparison_dialogue = (
    "Did you hear the bell? The ferry is already leaving.",
    "Wait here. I'll ask the woman at the ticket window what happened.",
    "We have time. The gate stays open until the last passenger is aboard.",
    "Look, someone left a blue scarf by the stairs. Is it yours?",
    "No, but I think I saw its owner walking towards the cafe.",
    "Then let's bring it along. We can hand it to her on the way back.",
)
TTS_BENCHMARK_CORPUS_VERSION = 1
TTS_BENCHMARK_CORPUS_SCHEMA = "vntts.tts-benchmark-corpus"
TTS_BENCHMARK_REPORT_SCHEMA = "vntts.tts-benchmark-report"
TTS_BENCHMARK_REPORT_VERSION = 1
PathInput: TypeAlias = str | os.PathLike[str]
Clock: TypeAlias = Callable[[], float]
BackendFactory: TypeAlias = Callable[[str, CharacterVoiceRegistry, PathInput], object]


class BenchmarkCorpusSample(TypedDict):
    id: str
    line_id: str
    character: str
    text: str
    text_sha256: str


class BenchmarkCorpus(TypedDict):
    name: str
    samples: list[BenchmarkCorpusSample]


class BenchmarkSampleInput(TypedDict):
    character: str
    text: str
    id: NotRequired[str]
    line_id: NotRequired[str]
    text_sha256: NotRequired[str]


class CacheStageReport(TypedDict):
    cache_source: str | None
    first_pcm_ms: float | None
    wall_ms: float | None
    underrun: None
    generation_limited: bool | None
    realtime_factor: NotRequired[float]


class BenchmarkSampleReport(TypedDict):
    id: str
    line_id: str
    character: str
    text: str
    text_sha256: str
    audio: str
    audio_sha256: str
    duration_seconds: float
    conditioning_ms: float
    first_audio_ms: float | None
    generation_wall_ms: float
    generation_cpu_ms: float
    realtime_factor: float
    cached_replay_ms: float
    fresh: CacheStageReport
    memory_cache: CacheStageReport
    persistent_cache: CacheStageReport
    dialogue_to_first_pcm_ms: float | None
    speaker_similarity_rating: None
    artifact_rating: None


class BenchmarkReport(TypedDict):
    schema: str
    schema_version: int
    version: int
    model_id: str
    seed: int | None
    backend: str
    platform: str
    python: str
    startup_wall_ms: float
    startup_cpu_ms: float
    peak_rss_mb: float | None
    corpus: str | None
    samples: list[BenchmarkSampleReport]


class BenchmarkBackend(RenderableBackend, Protocol):
    registry: CharacterVoiceRegistry


class _ClearableCache(Protocol):
    def clear(self) -> None: ...


class _PersistentCacheBackend(RenderableBackend, Protocol):
    persistent_audio_cache: object
    audio_cache: _ClearableCache


def _require_renderable_backend(value: object, name: str) -> RenderableBackend:
    if not is_renderable_backend(value):
        raise RuntimeError(f"Benchmark backend {name!r} has no typed renderer")
    return value


def _is_benchmark_backend(value: object) -> TypeGuard[BenchmarkBackend]:
    return isinstance(
        getattr(value, "registry", None), CharacterVoiceRegistry
    ) and is_renderable_backend(value)


def _require_benchmark_backend(value: object, name: str) -> BenchmarkBackend:
    if not _is_benchmark_backend(value):
        raise RuntimeError(f"Benchmark backend {name!r} is missing its typed contract")
    return value


def _is_persistent_cache_backend(
    value: object,
) -> TypeGuard[_PersistentCacheBackend]:
    return hasattr(value, "persistent_audio_cache") and callable(
        getattr(getattr(value, "audio_cache", None), "clear", None)
    )


def _rss_mb() -> float | None:
    try:
        import resource
    except ImportError:  # pragma: no cover - unavailable on Windows
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        value *= 1024
    return value / (1024 * 1024)


def write_wav(path: PathInput, audio: object, sample_rate: int) -> Path:
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim == 2 and samples.shape[1] in {1, 2}:
        samples = (
            samples[:, 0]
            if samples.shape[1] == 1
            else samples.mean(axis=1, dtype=np.float32)
        )
    if samples.ndim != 1:
        raise ValueError("Benchmark renderer PCM must be mono or frames-by-channel")
    return Path(write_pcm16_wav(path, samples, sample_rate))


@overload
def create_backend(
    name: str,
    registry: CharacterVoiceRegistry,
    cache_root: PathInput,
    *,
    model_name: object | None = None,
    language: str | None = None,
    model_revision: object | None = None,
    narrator_reference: PathInput | None = None,
    narrator_preset: str | None = None,
    warm_reference_voice: bool = False,
    moss_streaming_first_chunk_frames: int | None = None,
    moss_streaming_interval: float | None = None,
    startup_cancellation: object | None = None,
    startup_progress: object | None = None,
    terms_accepted: bool = False,
    require_cuda: bool = False,
    persistent_audio_cache_max_entries: int | None = None,
) -> BenchmarkBackend: ...


@overload
def create_backend(
    name: str,
    registry: CharacterVoiceRegistry,
    cache_root: PathInput,
    **options: object,
) -> BenchmarkBackend: ...


def create_backend(
    name: str,
    registry: CharacterVoiceRegistry,
    cache_root: PathInput,
    **options: object,
) -> BenchmarkBackend:
    allowed_options = {
        "model_name",
        "language",
        "model_revision",
        "narrator_reference",
        "narrator_preset",
        "warm_reference_voice",
        "moss_streaming_first_chunk_frames",
        "moss_streaming_interval",
        "startup_cancellation",
        "startup_progress",
        "terms_accepted",
        "require_cuda",
        "persistent_audio_cache_max_entries",
        "allow_download",
    }
    unexpected = sorted(set(options) - allowed_options)
    if unexpected:
        raise TypeError(f"Unexpected benchmark backend option: {unexpected[0]}")
    cache_root = Path(cache_root)
    allow_download = options.get("allow_download")
    if (
        allow_download is None
        and os.environ.get("VNTTS_SPEECH_LOCAL_ASSETS_ONLY") == "1"
    ):
        allow_download = False
    model_name = options.get("model_name")
    model_revision = options.get("model_revision")
    narrator_reference = options.get("narrator_reference")
    narrator_preset = options.get("narrator_preset")
    warm_reference_voice = options.get("warm_reference_voice") is True
    moss_streaming_first_chunk_frames = options.get("moss_streaming_first_chunk_frames")
    moss_streaming_interval = options.get("moss_streaming_interval")
    startup_cancellation = options.get("startup_cancellation")
    startup_progress = options.get("startup_progress")
    persistent_audio_cache_max_entries = options.get(
        "persistent_audio_cache_max_entries"
    )
    common: dict[str, object] = {
        "persistent_audio_cache_directory": cache_root / "audio",
        **({"allow_download": allow_download} if allow_download is not None else {}),
        **(
            {"persistent_audio_cache_max_entries": (persistent_audio_cache_max_entries)}
            if persistent_audio_cache_max_entries is not None
            else {}
        ),
        **(
            {"startup_cancellation": startup_cancellation}
            if startup_cancellation is not None
            else {}
        ),
        **(
            {"startup_progress": startup_progress}
            if startup_progress is not None
            else {}
        ),
        **(
            {"narrator_reference": narrator_reference}
            if narrator_reference is not None
            else {}
        ),
    }
    if name == "pocket-tts":
        if narrator_preset is not None:
            common["narrator_reference"] = narrator_preset
        return _require_benchmark_backend(
            create_pocket_worker_backend(
                registry,
                voice_state_cache_directory=cache_root / "voices",
                **({"model_name": str(model_name)} if model_name is not None else {}),
                **common,
            ),
            name,
        )
    if name == "chatterbox-nano":
        return _require_benchmark_backend(
            create_chatterbox_worker_backend(
                registry,
                conditioning_cache_directory=cache_root / "conditionals",
                **common,
            ),
            name,
        )
    if name == "moss-tts":
        streaming_options = {
            key: value
            for key, value in {
                "streaming_first_chunk_frames": moss_streaming_first_chunk_frames,
                "streaming_interval": moss_streaming_interval,
            }.items()
            if value is not None
        }
        return _require_benchmark_backend(
            create_moss_worker_backend(
                registry,
                **({"model_name": str(model_name)} if model_name is not None else {}),
                **streaming_options,
                prompt_cache_directory=cache_root / "prompt-codes",
                **common,
            ),
            name,
        )
    if name == "qwen-tts":
        from vntts.speech.backends.qwen.model import QWEN_CUDA_MODEL, QWEN_MODEL

        pinned_model = QWEN_CUDA_MODEL if sys.platform == "win32" else QWEN_MODEL
        if model_name not in {None, pinned_model}:
            raise ValueError(f"Qwen backend uses {pinned_model}")
        return _require_benchmark_backend(
            create_qwen_worker_backend(
                registry,
                prompt_cache_directory=cache_root / "prompt-codes",
                **common,
            ),
            name,
        )
    if name == "fish-s2-pro":
        return _require_benchmark_backend(
            create_fish_worker_backend(
                registry,
                **({"model_name": str(model_name)} if model_name is not None else {}),
                **common,
            ),
            name,
        )
    if name == "zonos3-mini":
        from vntts.speech.backends.zonos.model import ZONOS_MODEL, ZONOS_MODEL_IDENTITY

        if model_name not in {None, ZONOS_MODEL, ZONOS_MODEL_IDENTITY}:
            raise ValueError(f"ZONOS3-Mini backend uses {ZONOS_MODEL}")
        return _require_benchmark_backend(
            create_zonos_worker_backend(registry, **common), name
        )
    if name == "moss-tts-delay":
        return _require_benchmark_backend(
            create_moss_delay_worker_backend(
                registry,
                **({"model_name": str(model_name)} if model_name is not None else {}),
                **(
                    {"model_revision": str(model_revision)}
                    if model_revision is not None
                    else {}
                ),
                generation_profile="expressive",
                require_cuda=options.get("require_cuda", False),
                **(
                    {"startup_cancellation": startup_cancellation}
                    if startup_cancellation is not None
                    else {}
                ),
                **(
                    {"narrator_reference": narrator_reference}
                    if narrator_reference is not None
                    else {}
                ),
            ),
            name,
        )
    if name == "coqui-xtts":
        if options.get("terms_accepted", False) is not True:
            raise ValueError(
                "XTTS v2 requires explicit acceptance of the Coqui Public Model "
                "License in the model-variant document"
            )
        os.environ["COQUI_TOS_AGREED"] = "1"
        synthesis_options = None
        if warm_reference_voice:
            synthesis_options = {
                **get_tts_profile(default_tts_profile),
                "voice_dir": str(cache_root / "voices"),
            }
        from vntts.speech.backends.coqui.models import DEFAULT_XTTS

        xtts_model = str(model_name or DEFAULT_XTTS)
        if isinstance(
            narrator_reference, str
        ) and narrator_reference in built_in_speakers(name, xtts_model):
            narrator_preset, narrator_reference = narrator_reference, None
        engine = TTSEngine(
            model_name=xtts_model,
            language=str(options.get("language") or "en"),
            persisted_voice_cache=False,
            synthesis_options=synthesis_options,
            allow_download=True if allow_download is None else bool(allow_download),
        )
        voice_router_factory: Callable[..., object] = CharacterVoiceRouter
        xtts_backend_factory: Callable[..., BenchmarkBackend] = XTTSVoiceRouterBackend
        return xtts_backend_factory(
            voice_router_factory(
                engine,
                registry,
                force_reference_audio=not warm_reference_voice,
                **(
                    {"narrator_speaker": narrator_preset}
                    if narrator_preset is not None
                    else {}
                ),
                **(
                    {
                        "narrator_voice": CharacterVoice(
                            "Narrator",
                            f"benchmark-{cache_root.name}"
                            if warm_reference_voice
                            else "Narrator",
                            reference=Path(narrator_reference),
                        )
                    }
                    if isinstance(narrator_reference, (str, os.PathLike))
                    else {}
                ),
            ),
            model_name=xtts_model,
        )
    raise ValueError(f"Unsupported benchmark backend: {name}")


def load_tts_benchmark_corpus(path: PathInput) -> BenchmarkCorpus:
    document = read_versioned_json(
        Path(path),
        schema_version=TTS_BENCHMARK_CORPUS_VERSION,
        document_name="TTS benchmark corpus",
    )
    declared_schema = document.get("schema")
    if declared_schema is not None and declared_schema != TTS_BENCHMARK_CORPUS_SCHEMA:
        raise ValueError(
            f"Unsupported TTS benchmark corpus schema: {declared_schema!r}"
        )
    strict = declared_schema == TTS_BENCHMARK_CORPUS_SCHEMA
    raw_samples = document.get("samples", ())
    if not isinstance(raw_samples, list):
        raise ValueError("TTS benchmark corpus samples must be an array")
    samples: list[BenchmarkCorpusSample] = []
    seen_ids: set[str] = set()
    for index, sample in enumerate(raw_samples, start=1):
        if not isinstance(sample, dict):
            raise ValueError(f"TTS benchmark sample {index} must be an object")
        if not strict and any(key in sample for key in ("line_id", "text_sha256")):
            raise ValueError(
                "Strict benchmark identity fields require the "
                f"{TTS_BENCHMARK_CORPUS_SCHEMA!r} schema"
            )
        if strict:
            for field in ("id", "line_id", "character", "text"):
                value = sample.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"Strict TTS benchmark sample {index} {field} must be "
                        "non-empty text"
                    )
            character = str(sample["character"])
        else:
            character = str(sample.get("character") or "Narrator").strip() or "Narrator"
        raw_text = sample.get("text")
        text = (
            raw_text
            if strict and isinstance(raw_text, str)
            else " ".join(str(raw_text or "").split())
        )
        if not text:
            raise ValueError(f"TTS benchmark sample {index} has no text")
        sample_id = (
            str(sample["id"]) if strict else str(sample.get("id") or f"sample-{index}")
        )
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate TTS benchmark sample ID: {sample_id!r}")
        seen_ids.add(sample_id)
        line_id = str(sample["line_id"]) if strict else sample_id
        _validate_benchmark_text_fields(
            {"id": sample_id, "line_id": line_id, "character": character, "text": text}
        )
        text_digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if strict and sample.get("text_sha256") != text_digest:
            raise ValueError(
                f"TTS benchmark sample {index} text_sha256 does not match exact text"
            )
        samples.append(
            {
                "id": sample_id,
                "line_id": line_id,
                "character": character,
                "text": text,
                "text_sha256": text_digest,
            }
        )
    if not samples:
        raise ValueError("TTS benchmark corpus has no samples")
    name = str(document.get("name") or Path(path).stem)
    _validate_benchmark_text_fields({"corpus name": name})
    return {"name": name, "samples": samples}


def _validate_benchmark_text_fields(fields: Mapping[str, str]) -> None:
    for field, value in fields.items():
        if not is_utf8_text(value):
            raise ValueError(f"Benchmark {field} must be UTF-8 text")


def _safe_component(value: object, label: str) -> str:
    raw = str(value).strip()
    if not raw or raw in {".", ".."}:
        raise ValueError(f"{label} is not a safe output name: {value!r}")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-.")
    if not safe or safe in {".", ".."}:
        raise ValueError(f"{label} is not a safe output name: {value!r}")
    return safe


def _contained_child(root: PathInput, name: str, label: str) -> Path:
    root = Path(root).expanduser().resolve()
    candidate = (root / name).resolve()
    if candidate.parent != root:
        raise ValueError(f"{label} escapes benchmark output: {name!r}")
    return candidate


def _validate_render_result(
    result: SynthesisResult,
    request: SynthesisRequest,
    stage: str,
    *,
    expected_cache_source: str,
) -> SynthesisResult:
    if result.completion is not SynthesisCompletion.COMPLETE:
        raise RuntimeError(
            f"{stage} render did not complete: {result.completion.value}"
        )
    if type(result.sample_rate) is not int or result.sample_rate <= 0:
        raise RuntimeError(f"{stage} render returned an invalid sample rate")
    if not result.pcm.size:
        raise RuntimeError(f"{stage} render returned no audio")
    if (
        result.diagnostics.seed != request.seed
        or result.diagnostics.generation_profile != request.generation_profile
    ):
        raise RuntimeError(f"{stage} render diagnostics do not match the request")
    if result.diagnostics.cache_source != expected_cache_source:
        raise RuntimeError(
            f"{stage} render used {result.diagnostics.cache_source!r}; "
            f"expected {expected_cache_source!r}"
        )
    return result


def _benchmark_render(
    backend: RenderableBackend,
    request: SynthesisRequest,
    stage: str,
    cache_source: str,
    clock: Clock,
) -> tuple[SynthesisResult, float, CacheStageReport]:
    started = clock()
    result = _validate_render_result(
        backend.render(request).collect(),
        request,
        stage,
        expected_cache_source=cache_source,
    )
    wall_ms = (clock() - started) * 1000
    return (
        result,
        wall_ms,
        {
            "cache_source": result.diagnostics.cache_source,
            "first_pcm_ms": result.timing.first_chunk_ms,
            "wall_ms": wall_ms,
            "underrun": None,
            "generation_limited": False,
        },
    )


def benchmark_seconds_per_audio_minute(
    backend: RenderableBackend,
    dialogue: Sequence[str],
) -> float:
    """Time warm, uncached synthesis against the actual duration of its PCM."""
    if not dialogue:
        raise ValueError("The comparison dialogue is empty")
    profile = getattr(backend, "generation_profile", "stable")
    request = SynthesisRequest(
        voice="Narrator",
        text=dialogue[0],
        generation_profile=profile,
        cache_policy=SynthesisCachePolicy.BYPASS,
    )
    _validate_render_result(
        backend.render(request).collect(),
        request,
        "Warm-up",
        expected_cache_source="fresh-generation",
    )
    wall_ms = 0.0
    audio_seconds = 0.0
    for text in dialogue:
        sample_request = replace(request, text=text)
        result = _validate_render_result(
            backend.render(sample_request).collect(),
            sample_request,
            "Comparison",
            expected_cache_source="fresh-generation",
        )
        elapsed_ms = result.timing.total_ms
        if not isfinite(elapsed_ms) or elapsed_ms <= 0:
            raise RuntimeError("The renderer returned an invalid synthesis time")
        wall_ms += elapsed_ms
        audio_seconds += len(result.pcm) / result.sample_rate
    return (wall_ms / 1000) * (60 / audio_seconds)


def _compare_installed_backend(arguments: argparse.Namespace) -> int:
    reference = arguments.narrator_reference
    preset = arguments.narrator_preset
    if preset is not None and arguments.backend not in {"coqui-xtts", "pocket-tts"}:
        raise ValueError("This model has no built-in voice")
    if reference is not None:
        reference = reference.expanduser().resolve()
        if not reference.is_file():
            raise ValueError(f"Narrator reference does not exist: {reference}")
    elif preset is None and arguments.backend != "pocket-tts":
        raise ValueError("Pass --narrator-reference for this model")

    dialogue = (
        tuple(
            sample["text"]
            for sample in load_tts_benchmark_corpus(arguments.corpus)["samples"]
        )
        if arguments.corpus is not None
        else comparison_dialogue
    )
    with temporary_directory(
        description="Model throughput benchmark cache cleanup"
    ) as cache:
        backend = create_backend(
            arguments.backend,
            CharacterVoiceRegistry(),
            cache,
            narrator_reference=reference,
            narrator_preset=preset,
            warm_reference_voice=(
                arguments.backend == "coqui-xtts" and reference is not None
            ),
            terms_accepted=arguments.accept_xtts_terms,
            allow_download=False,
        )
        primary_error: BaseException | None = None
        try:
            seconds = benchmark_seconds_per_audio_minute(backend, dialogue)
        except BaseException as error:
            primary_error = error
            raise
        finally:
            shutdown_speech_backend(backend, primary_error=primary_error)

    mac_version = platform.mac_ver()[0]
    os_release = (
        f"macOS {mac_version}"
        if mac_version
        else f"{platform.system()} {platform.release()}"
    )
    return cli_success(
        json.dumps(
            {
                "backend": arguments.backend,
                "seconds_per_audio_minute": round(seconds, 2),
                "platform": f"{os_release} ({platform.machine()})",
                "hardware": arguments.hardware.strip(),
                "voice": "Reference recording"
                if reference is not None
                else (f"Built-in voice ({preset})" if preset else "Built-in voice"),
            }
        )
    )


def benchmark_backend(
    backend_name: str,
    registry: CharacterVoiceRegistry,
    characters: Sequence[str],
    text: str,
    output_directory: PathInput,
    *,
    benchmark_samples: Sequence[BenchmarkCorpusSample | BenchmarkSampleInput]
    | None = None,
    corpus_name: str | None = None,
    model_id: object | None = None,
    seed: int | None = None,
    backend_factory: BackendFactory = create_backend,
    clock: Clock = perf_counter,
    cpu_clock: Clock = process_time,
) -> BenchmarkReport:
    """Finish every sample in staging before publishing this run's WAVs."""
    output_directory = Path(output_directory).expanduser().resolve()
    output_directory.parent.mkdir(parents=True, exist_ok=True)
    created_backend: object | None = None

    def tracked_backend_factory(
        name: str, registry: CharacterVoiceRegistry, cache: PathInput
    ) -> object:
        nonlocal created_backend
        created_backend = backend_factory(name, registry, cache)
        return created_backend

    with staged_directory(
        output_directory.parent, prefix=".tts-benchmark-"
    ) as staging_directory:
        with temporary_directory(
            description="TTS benchmark cache cleanup"
        ) as cache_directory:
            primary_error: BaseException | None = None
            try:
                report = _benchmark_backend_staged(
                    backend_name,
                    registry,
                    characters,
                    text,
                    staging_directory,
                    benchmark_samples=benchmark_samples,
                    corpus_name=corpus_name,
                    model_id=model_id,
                    seed=seed,
                    cache_directory=cache_directory,
                    backend_factory=tracked_backend_factory,
                    clock=clock,
                    cpu_clock=cpu_clock,
                )
            except BaseException as error:
                primary_error = error
                raise
            finally:
                shutdown_speech_backend(created_backend, primary_error=primary_error)

        staging_root = Path(staging_directory).resolve()
        publications: list[tuple[BenchmarkSampleReport, Path, Path]] = []
        for sample in report["samples"]:
            staged = Path(sample["audio"]).resolve()
            if staged.parent != staging_root or not staged.is_file():
                raise RuntimeError("Benchmark staging produced an unsafe WAV path")
            destination = no_replace_destination(output_directory / staged.name)
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(
                    f"Benchmark WAV already exists; refusing to overwrite: {destination}"
                )
            publications.append((sample, staged, destination))

        output_directory.mkdir(parents=True, exist_ok=True)
        published = []
        try:
            for sample, staged, destination in publications:
                try:
                    os.link(staged, destination)
                except FileExistsError as error:
                    raise FileExistsError(
                        f"Benchmark WAV already exists; refusing to overwrite: {destination}"
                    ) from error
                published.append(destination)
                staged.unlink()
                sample["audio"] = str(destination)
        except BaseException as error:
            for destination in published:
                attempt_cleanup(
                    partial(destination.unlink, missing_ok=True),
                    description="benchmark WAV rollback",
                    primary_error=error,
                )
            raise
    return report


def _prepare_benchmark_samples(
    backend_name: str,
    characters: Sequence[str],
    text: str,
    benchmark_samples: Sequence[BenchmarkCorpusSample | BenchmarkSampleInput] | None,
) -> list[tuple[BenchmarkCorpusSample, str]]:
    backend_component = _safe_component(backend_name, "Backend")
    requested_samples: tuple[BenchmarkCorpusSample | BenchmarkSampleInput, ...] = tuple(
        benchmark_samples
        or (
            {"id": character, "character": character, "text": text}
            for character in characters
        )
    )
    work_items: list[tuple[BenchmarkCorpusSample, str]] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(requested_samples, start=1):
        sample_id = str(item.get("id") or item.get("character") or f"sample-{index}")
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate benchmark sample ID: {sample_id!r}")
        seen_ids.add(sample_id)
        sample_text = item["text"]
        line_id = str(item.get("line_id") or sample_id)
        _validate_benchmark_text_fields(
            {
                "id": sample_id,
                "line_id": line_id,
                "character": item["character"],
                "text": sample_text,
            }
        )
        if not sample_text.strip():
            raise ValueError(f"Benchmark sample {sample_id!r} has no text")
        text_digest = hashlib.sha256(sample_text.encode("utf-8")).hexdigest()
        declared_digest = item.get("text_sha256")
        if declared_digest is not None and declared_digest != text_digest:
            raise ValueError(
                f"Benchmark sample {sample_id!r} text_sha256 does not match exact text"
            )
        sample: BenchmarkCorpusSample = {
            "id": sample_id,
            "line_id": line_id,
            "character": item["character"],
            "text": sample_text,
            "text_sha256": text_digest,
        }
        character_component = _safe_component(item.get("character"), "Character")
        sample_component = _safe_component(sample_id, "Sample ID")
        output_name = (
            f"{backend_component}-{character_component}-{sample_component}.wav"
        )
        work_items.append((sample, output_name))
    if len(work_items) != len({name.casefold() for _, name in work_items}):
        raise ValueError("Benchmark samples collide as output WAV names")
    return work_items


def _benchmark_backend_staged(
    backend_name: str,
    registry: CharacterVoiceRegistry,
    characters: Sequence[str],
    text: str,
    output_directory: PathInput,
    *,
    cache_directory: PathInput,
    benchmark_samples: Sequence[BenchmarkCorpusSample | BenchmarkSampleInput]
    | None = None,
    corpus_name: str | None = None,
    model_id: object | None = None,
    seed: int | None = None,
    backend_factory: BackendFactory = create_backend,
    clock: Clock = perf_counter,
    cpu_clock: Clock = process_time,
) -> BenchmarkReport:
    output_directory = Path(output_directory).expanduser().resolve()
    work_items = _prepare_benchmark_samples(
        backend_name, characters, text, benchmark_samples
    )
    reported_model_id = str(model_id or backend_name)
    _validate_benchmark_text_fields(
        {
            "backend": backend_name,
            "model_id": reported_model_id,
            "corpus": corpus_name or "",
        }
    )
    wall_started = clock()
    cpu_started = cpu_clock()
    raw_backend = backend_factory(backend_name, registry, cache_directory)
    backend = _require_renderable_backend(raw_backend, backend_name)
    generation_profile = getattr(backend, "generation_profile", "stable")
    if not isinstance(generation_profile, str):
        generation_profile = "stable"
    startup_wall_ms = (clock() - wall_started) * 1000
    startup_cpu_ms = (cpu_clock() - cpu_started) * 1000
    samples: list[BenchmarkSampleReport] = []
    for item, output_name in work_items:
        sample_id = item["id"]
        character = item["character"]
        sample_text = item["text"]
        conditioning_started = clock()
        prime = getattr(backend, "prime", None)
        if callable(prime):
            prime(character)
        conditioning_ms = (clock() - conditioning_started) * 1000
        fresh_request = SynthesisRequest(
            voice=character,
            text=sample_text,
            seed=seed,
            generation_profile=generation_profile,
            cache_policy=SynthesisCachePolicy.REFRESH,
        )
        cpu_started = cpu_clock()
        rendered, generation_wall_ms, fresh = _benchmark_render(
            backend,
            fresh_request,
            "Fresh",
            "fresh-generation",
            clock,
        )
        generation_cpu_ms = (cpu_clock() - cpu_started) * 1000
        audio = rendered.pcm
        audio_sample_rate = rendered.sample_rate
        first_audio_ms = rendered.timing.first_chunk_ms
        duration_seconds = len(audio) / audio_sample_rate
        realtime_factor = generation_wall_ms / (duration_seconds * 1000)
        fresh["realtime_factor"] = realtime_factor

        cache_request = replace(fresh_request, cache_policy=SynthesisCachePolicy.USE)
        _memory_rendered, cached_replay_ms, memory_cache = _benchmark_render(
            backend,
            cache_request,
            "Memory-cache",
            "memory-cache",
            clock,
        )

        persistent_cache: CacheStageReport = {
            "cache_source": None,
            "first_pcm_ms": None,
            "wall_ms": None,
            "underrun": None,
            "generation_limited": None,
        }
        if hasattr(backend, "persistent_audio_cache"):
            if not _is_persistent_cache_backend(backend):
                raise RuntimeError("Persistent backend has no memory cache")
            backend.audio_cache.clear()
            _persistent_rendered, _persistent_ms, persistent_cache = _benchmark_render(
                backend,
                cache_request,
                "Persistent-cache",
                "persistent-cache",
                clock,
            )
        audio_path = write_wav(
            _contained_child(output_directory, output_name, "Benchmark WAV"),
            audio,
            audio_sample_rate,
        )
        samples.append(
            {
                "id": sample_id,
                "line_id": item["line_id"],
                "character": character,
                "text": sample_text,
                "text_sha256": item["text_sha256"],
                "audio": str(audio_path),
                "audio_sha256": sha256_file(audio_path),
                "duration_seconds": duration_seconds,
                "conditioning_ms": conditioning_ms,
                "first_audio_ms": first_audio_ms,
                "generation_wall_ms": generation_wall_ms,
                "generation_cpu_ms": generation_cpu_ms,
                "realtime_factor": realtime_factor,
                "cached_replay_ms": cached_replay_ms,
                "fresh": fresh,
                "memory_cache": memory_cache,
                "persistent_cache": persistent_cache,
                "dialogue_to_first_pcm_ms": (
                    conditioning_ms + first_audio_ms
                    if first_audio_ms is not None
                    else None
                ),
                "speaker_similarity_rating": None,
                "artifact_rating": None,
            }
        )
    return {
        "schema": TTS_BENCHMARK_REPORT_SCHEMA,
        "schema_version": TTS_BENCHMARK_REPORT_VERSION,
        "version": 1,
        "model_id": reported_model_id,
        "seed": seed,
        "backend": backend_name,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "startup_wall_ms": startup_wall_ms,
        "startup_cpu_ms": startup_cpu_ms,
        "peak_rss_mb": _rss_mb(),
        "corpus": corpus_name,
        "samples": samples,
    }


def _report_path(backend: object, output_directory: PathInput) -> Path:
    backend_component = _safe_component(backend, "Backend")
    return _contained_child(
        output_directory, f"{backend_component}.json", "Benchmark report"
    )


def write_report(report: Mapping[str, object], output_directory: PathInput) -> Path:
    path = _report_path(report["backend"], output_directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, report)
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark a live TTS backend")
    parser.add_argument(
        "--backend",
        required=True,
        choices=(
            "pocket-tts",
            "chatterbox-nano",
            "moss-tts",
            "qwen-tts",
            "fish-s2-pro",
            "zonos3-mini",
            "coqui-xtts",
        ),
    )
    parser.add_argument("--character", action="append", dest="characters")
    parser.add_argument("--text", default=default_text)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--manifest", type=Path)
    voice = parser.add_mutually_exclusive_group()
    voice.add_argument("--narrator-reference", type=Path)
    voice.add_argument("--narrator-preset", help="Built-in voice for --throughput-only")
    parser.add_argument(
        "--model",
        help="Local model path or backend model identifier (recommended offline)",
    )
    parser.add_argument(
        "--accept-xtts-terms",
        action="store_true",
        help="Accept the Coqui Public Model License required by XTTS v2",
    )
    parser.add_argument("--moss-first-chunk-frames", type=int)
    parser.add_argument("--moss-streaming-interval", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument(
        "--throughput-only",
        action="store_true",
        help="Compare warm synthesis on idle hardware without using cached audio",
    )
    parser.add_argument(
        "--hardware", help="Test computer chip and memory for --throughput-only"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        if arguments.throughput_only:
            if not (arguments.hardware or "").strip():
                raise ValueError(
                    "Pass --hardware with the test computer's chip and memory"
                )
            if arguments.model is not None:
                raise ValueError(
                    "The throughput comparison uses the default model variant"
                )
            return _compare_installed_backend(arguments)
        if arguments.narrator_preset is not None:
            raise ValueError("--narrator-preset requires --throughput-only")
        manifest = arguments.manifest or find_default_voice_manifest()
        narrator_reference = (
            arguments.narrator_reference.expanduser().resolve()
            if arguments.narrator_reference is not None
            else None
        )
        if narrator_reference is not None and not narrator_reference.is_file():
            cli_error(f"Narrator reference does not exist: {narrator_reference}")
            return 1
        if manifest is None and narrator_reference is None:
            cli_error("No complete voice manifest is available")
            return 1
        registry = (
            CharacterVoiceRegistry.from_file(manifest)
            if manifest is not None
            else CharacterVoiceRegistry()
        )
        corpus = (
            load_tts_benchmark_corpus(arguments.corpus)
            if arguments.corpus is not None
            else None
        )
        input_paths = [
            path
            for path in (
                Path(manifest).expanduser() if manifest is not None else None,
                arguments.corpus,
                narrator_reference,
            )
            if path is not None
        ]
        input_paths.extend(
            reference
            for voice in registry.unique_voices()
            for reference in voice.references
        )
        ensure_separate_output(
            _report_path(arguments.backend, arguments.output), input_paths
        )
        characters = (
            sorted({sample["character"] for sample in corpus["samples"]})
            if corpus is not None
            else arguments.characters or ["Kamuta", "Fatutu"]
        )
        missing = [
            character
            for character in characters
            if not is_narrator(character) and registry.resolve(character) is None
        ]
        if missing:
            cli_error(f"Voice is not available: {missing[0]}")
            return 1
        backend_factory: BackendFactory = create_backend
        if any(
            value is not None
            for value in (
                arguments.model,
                arguments.moss_first_chunk_frames,
                arguments.moss_streaming_interval,
                arguments.accept_xtts_terms or None,
                narrator_reference,
            )
        ):

            def configured_backend_factory(
                name: str, registry: CharacterVoiceRegistry, cache: PathInput
            ) -> object:
                return create_backend(
                    name,
                    registry,
                    cache,
                    model_name=arguments.model,
                    moss_streaming_first_chunk_frames=(
                        arguments.moss_first_chunk_frames
                    ),
                    moss_streaming_interval=arguments.moss_streaming_interval,
                    terms_accepted=arguments.accept_xtts_terms,
                    **(
                        {"narrator_reference": narrator_reference}
                        if narrator_reference is not None
                        else {}
                    ),
                )

            backend_factory = configured_backend_factory

        report = benchmark_backend(
            arguments.backend,
            registry,
            characters,
            arguments.text,
            arguments.output,
            benchmark_samples=corpus["samples"] if corpus is not None else None,
            corpus_name=corpus["name"] if corpus is not None else None,
            model_id=f"{arguments.backend}/{arguments.model or 'default'}",
            seed=arguments.seed,
            backend_factory=backend_factory,
        )
        ensure_separate_output(
            _report_path(report["backend"], arguments.output), input_paths
        )
        report_path = write_report(report, arguments.output)
        messages: list[str | Path] = [report_path]
        for sample in report["samples"]:
            first_audio_ms = sample["first_audio_ms"]
            first_audio = (
                f"{first_audio_ms:.0f} ms"
                if first_audio_ms is not None
                else "not measured"
            )
            messages.append(
                f"{sample['character']}: first audio {first_audio}, "
                f"RTF {sample['realtime_factor']:.2f}, cache "
                f"{sample['cached_replay_ms']:.1f} ms"
            )
        return cli_messages(messages)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        return cli_error(error)


if __name__ == "__main__":
    raise SystemExit(main())
