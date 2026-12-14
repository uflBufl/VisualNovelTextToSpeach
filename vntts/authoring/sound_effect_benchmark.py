"""Checksum-bound CUDA benchmark for MOSS-SoundEffect v2."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import wave
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from typing import Protocol, TypedDict, cast

import numpy as np
from numpy.typing import NDArray

from vntts.authoring.publication import (
    AtomicPublicationError,
    no_replace_destination,
    rename_directory_no_replace,
    staged_directory,
)
from vntts.cuda_probe import CudaProbeError, inspect_cuda
from vntts.json_types import decode_json, has_schema_version, is_utf8_text
from vntts.path_safety import read_regular_bytes

CORPUS_SCHEMA = "vntts.sound-effect-benchmark-corpus"
REPORT_SCHEMA = "vntts.sound-effect-benchmark"
SCHEMA_VERSION = 1
DEFAULT_MODEL = "OpenMOSS-Team/MOSS-SoundEffect-v2.0"
DEFAULT_MODEL_REVISION = "e35df4d82fbe87fcd5d14e5d100e349c0c3c076d"
UPSTREAM_CODE_REVISION = "c0880299e8b8d0f7119efab17e4e776fffe7b8fa"


class SoundEffectBenchmarkError(RuntimeError):
    """The bounded sound-effect experiment cannot be published safely."""


class SoundEffectSample(TypedDict):
    id: str
    kind: str
    prompt: str
    seconds: float


class SoundEffectCorpus(TypedDict):
    path: Path
    sha256: str
    name: str
    samples: list[SoundEffectSample]


class SoundEffectPipeline(Protocol):
    sample_rate: int

    def __call__(
        self,
        *,
        prompt: str,
        seconds: float,
        num_inference_steps: int,
        cfg_scale: float,
        sigma_shift: float,
        seed: int,
    ) -> object: ...


def load_sound_effect_corpus(path: str | Path) -> SoundEffectCorpus:
    path = Path(path).expanduser()
    try:
        path = path.resolve()
        _validate_utf8_text(str(path), "Sound-effect corpus path")
        payload = read_regular_bytes(path)
        document = decode_json(payload)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SoundEffectBenchmarkError(f"Unable to read corpus: {error}") from error
    if (
        not isinstance(document, dict)
        or document.get("schema") != CORPUS_SCHEMA
        or not has_schema_version(document, SCHEMA_VERSION)
        or not isinstance(document.get("samples"), list)
        or not document["samples"]
    ):
        raise SoundEffectBenchmarkError("Sound-effect corpus is invalid")
    samples: list[SoundEffectSample] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(document["samples"]):
        sample = _validate_sample(item, index)
        if sample["id"] in seen_ids:
            raise SoundEffectBenchmarkError("Sound-effect sample IDs must be unique")
        seen_ids.add(sample["id"])
        samples.append(sample)
    return {
        "path": path,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "name": _validate_utf8_text(
            str(document.get("name") or path.stem), "Sound-effect corpus name"
        ),
        "samples": samples,
    }


def _validate_utf8_text(value: str, label: str) -> str:
    if not is_utf8_text(value):
        raise SoundEffectBenchmarkError(f"{label} is invalid UTF-8 text")
    return value


def _validate_sample(item: object, index: int) -> SoundEffectSample:
    if not isinstance(item, dict):
        raise SoundEffectBenchmarkError(f"Sound-effect sample {index} is invalid")
    sample_id = item.get("id")
    prompt = item.get("prompt")
    kind = item.get("kind")
    seconds = item.get("seconds")
    if not isinstance(sample_id, str) or not re.fullmatch(
        r"[a-z0-9][a-z0-9._-]*", sample_id
    ):
        raise SoundEffectBenchmarkError(f"Sound-effect sample {index} ID is invalid")
    if not isinstance(kind, str) or not kind.strip():
        raise SoundEffectBenchmarkError(
            f"Sound-effect sample {sample_id} kind is invalid"
        )
    if not isinstance(prompt, str) or not prompt.strip():
        raise SoundEffectBenchmarkError(
            f"Sound-effect sample {sample_id} prompt is invalid"
        )
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not 0 < seconds <= 30
    ):
        raise SoundEffectBenchmarkError(
            f"Sound-effect sample {sample_id} duration is invalid"
        )
    seconds = round(float(seconds), 1)
    if seconds <= 0:
        raise SoundEffectBenchmarkError(
            f"Sound-effect sample {sample_id} duration is invalid"
        )
    return {
        "id": sample_id,
        "kind": _validate_utf8_text(
            kind.strip(), f"Sound-effect sample {sample_id} kind"
        ),
        "prompt": _validate_utf8_text(
            prompt.strip(), f"Sound-effect sample {sample_id} prompt"
        ),
        "seconds": seconds,
    }


def benchmark_sound_effects(
    corpus_path: str | Path,
    output_directory: str | Path,
    *,
    model: str = DEFAULT_MODEL,
    model_revision: str = DEFAULT_MODEL_REVISION,
    seeds: Sequence[int] = (0, 1, 2),
    num_inference_steps: int = 100,
    cfg_scale: float = 4.0,
    sigma_shift: float = 5.0,
    torch_module: object | None = None,
    pipeline_factory: Callable[..., SoundEffectPipeline] | None = None,
    clock: Callable[[], float] = monotonic,
) -> dict[str, object]:
    corpus = load_sound_effect_corpus(corpus_path)
    _validate_utf8_text(model, "Model identifier")
    seeds = _validate_controls(seeds, num_inference_steps, cfg_scale, sigma_shift)
    if (
        not isinstance(model_revision, str)
        or re.fullmatch(r"[0-9a-f]{40,64}", model_revision) is None
    ):
        raise SoundEffectBenchmarkError("Model revision must be an exact commit")
    cuda = inspect_cuda(torch_module)
    if cuda["bf16_supported"] is not True:
        raise SoundEffectBenchmarkError(
            "MOSS-SoundEffect v2 requires CUDA BF16 support; model weights were not loaded"
        )
    if torch_module is None:
        import torch

        torch_module = torch
    if pipeline_factory is None:
        pipeline_factory = _load_sound_effect_pipeline
    output_directory = no_replace_destination(output_directory)
    if output_directory.exists() or output_directory.is_symlink():
        raise SoundEffectBenchmarkError(
            f"Benchmark output already exists; refusing to overwrite: {output_directory}"
        )
    output_directory.parent.mkdir(parents=True, exist_ok=True)
    try:
        pipeline = pipeline_factory(
            model,
            revision=model_revision,
            torch_dtype=getattr(torch_module, "bfloat16"),
            device="cuda",
        )
    except Exception as error:
        raise SoundEffectBenchmarkError(
            f"Unable to load MOSS-SoundEffect v2: {error}"
        ) from error
    sample_rate = getattr(pipeline, "sample_rate", None)
    # Mono PCM16 byte rate must also fit the unsigned 32-bit WAV header.
    if type(sample_rate) is not int or not 0 < sample_rate <= 0xFFFFFFFF // 2:
        raise SoundEffectBenchmarkError(
            "MOSS-SoundEffect returned an invalid sample rate"
        )
    with staged_directory(
        output_directory.parent, prefix=f".{output_directory.name}-"
    ) as root:
        audio_directory = root / "audio"
        audio_directory.mkdir(parents=True)
        results: list[dict[str, object]] = []
        for sample in corpus["samples"]:
            for seed in seeds:
                results.append(
                    _render_sample(
                        pipeline,
                        sample,
                        seed,
                        audio_directory,
                        sample_rate,
                        num_inference_steps,
                        cfg_scale,
                        sigma_shift,
                        torch_module,
                        clock,
                    )
                )
        report = {
            "schema": REPORT_SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "model_revision": model_revision,
            "configured_upstream_code_revision": UPSTREAM_CODE_REVISION,
            "corpus": str(corpus["path"]),
            "corpus_sha256": corpus["sha256"],
            "corpus_name": corpus["name"],
            "cuda": cuda,
            "controls": {
                "seeds": list(seeds),
                "num_inference_steps": num_inference_steps,
                "cfg_scale": cfg_scale,
                "sigma_shift": sigma_shift,
            },
            "manual_review_required": True,
            "speaker_identity_claim": False,
            "samples": results,
        }
        (root / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        try:
            rename_directory_no_replace(root, output_directory)
        except AtomicPublicationError as error:
            raise SoundEffectBenchmarkError(
                f"Unable to publish sound-effect benchmark: {error}"
            ) from error
    return report


def _load_sound_effect_pipeline(
    model: str, *, revision: str, torch_dtype: object, device: str
) -> SoundEffectPipeline:
    try:
        from moss_soundeffect_v2 import MossSoundEffectPipeline
    except ImportError as error:
        raise SoundEffectBenchmarkError(
            "MOSS-SoundEffect v2 is not installed in this runtime"
        ) from error
    model_path = Path(model).expanduser()
    if not model_path.is_dir():
        from huggingface_hub import snapshot_download

        model_path = Path(
            snapshot_download(
                repo_id=model,
                revision=revision,
                ignore_patterns=["text_encoder/custom_generate/**"],
            )
        )
    model_path = model_path.resolve(strict=True)
    # The pinned upstream always loads AutoModelForCausalLM from text_encoder;
    # Transformers copies its custom generation code before checking consent.
    custom_generate = model_path / "text_encoder" / "custom_generate"
    try:
        custom_generate.lstat()
    except FileNotFoundError:
        pass
    else:
        raise SoundEffectBenchmarkError(
            "MOSS-SoundEffect custom generation code is not supported"
        )
    return cast(
        SoundEffectPipeline,
        MossSoundEffectPipeline.from_pretrained(
            str(model_path),
            torch_dtype=torch_dtype,
            device=device,
            local_files_only=True,
        ),
    )


def _validate_controls(
    seeds: Sequence[int], steps: int, cfg_scale: float, sigma_shift: float
) -> tuple[int, ...]:
    try:
        seeds = tuple(seeds)
    except TypeError as error:
        raise SoundEffectBenchmarkError(
            "At least one integer seed is required"
        ) from error
    if not seeds or any(
        isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds
    ):
        raise SoundEffectBenchmarkError("At least one integer seed is required")
    if len(seeds) != len(set(seeds)):
        raise SoundEffectBenchmarkError("Sound-effect seeds must be unique")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 10 <= steps <= 150:
        raise SoundEffectBenchmarkError("Inference steps must be between 10 and 150")
    if (
        isinstance(cfg_scale, bool)
        or not isinstance(cfg_scale, (int, float))
        or not 1 <= cfg_scale <= 8
    ):
        raise SoundEffectBenchmarkError("CFG scale must be between 1 and 8")
    if (
        isinstance(sigma_shift, bool)
        or not isinstance(sigma_shift, (int, float))
        or not 0 <= sigma_shift <= 10
    ):
        raise SoundEffectBenchmarkError("Sigma shift must be between 0 and 10")
    return seeds


def _render_sample(
    pipeline: SoundEffectPipeline,
    sample: SoundEffectSample,
    seed: int,
    audio_directory: Path,
    sample_rate: int,
    steps: int,
    cfg_scale: float,
    sigma_shift: float,
    torch_module: object,
    clock: Callable[[], float],
) -> dict[str, object]:
    try:
        cuda = getattr(torch_module, "cuda")
        if callable(getattr(cuda, "reset_peak_memory_stats", None)):
            cuda.reset_peak_memory_stats()
        started = clock()
        audio = pipeline(
            prompt=sample["prompt"],
            seconds=sample["seconds"],
            num_inference_steps=steps,
            cfg_scale=cfg_scale,
            sigma_shift=sigma_shift,
            seed=seed,
        )
        if callable(getattr(cuda, "synchronize", None)):
            cuda.synchronize()
        elapsed = clock() - started
        pcm = _mono_pcm(audio)
        filename = f"{sample['id']}-seed-{seed}.wav"
        path = audio_directory / filename
        _write_pcm16_mono(path, pcm, sample_rate)
        payload = read_regular_bytes(path)
        peak_memory = (
            int(cuda.max_memory_allocated())
            if callable(getattr(cuda, "max_memory_allocated", None))
            else None
        )
    except Exception as error:
        raise SoundEffectBenchmarkError(
            f"Sound-effect render failed for {sample['id']} seed {seed}: {error}"
        ) from error
    absolute = np.abs(pcm)
    return {
        **sample,
        "seed": seed,
        "audio": f"audio/{filename}",
        "wav_sha256": hashlib.sha256(payload).hexdigest(),
        "wav_size": len(payload),
        "sample_rate": sample_rate,
        "sample_count": int(pcm.size),
        "actual_seconds": pcm.size / sample_rate,
        "render_seconds": elapsed,
        "realtime_factor": elapsed / (pcm.size / sample_rate),
        "peak": float(np.max(absolute)),
        "near_silence_ratio": float(np.mean(absolute < 1e-4)),
        "peak_cuda_memory_bytes": peak_memory,
        "human_review": {
            "adherence": "pending",
            "unwanted_speech": "pending",
            "artifacts": "pending",
        },
    }


def _mono_pcm(value: object) -> NDArray[np.float32]:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    pcm = np.asarray(value, dtype=np.float32)
    if pcm.ndim == 3 and pcm.shape[0] == 1:
        pcm = pcm[0]
    if pcm.ndim == 2:
        pcm = np.mean(pcm, axis=0, dtype=np.float32)
    if pcm.ndim != 1 or not pcm.size or not np.isfinite(pcm).all():
        raise SoundEffectBenchmarkError("MOSS-SoundEffect returned invalid PCM")
    return np.ascontiguousarray(pcm, dtype=np.float32)


def _write_pcm16_mono(path: Path, pcm: NDArray[np.float32], sample_rate: int) -> None:
    encoded = np.rint(np.clip(pcm, -1, 1) * 32767).astype(np.int16).tobytes()
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(encoded)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark MOSS-SoundEffect v2 on an exact CUDA corpus"
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--seed", type=int, action="append", dest="seeds")
    parser.add_argument("--num-inference-steps", type=int, default=100)
    parser.add_argument("--cfg-scale", type=float, default=4.0)
    parser.add_argument("--sigma-shift", type=float, default=5.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = create_parser().parse_args(argv)
    try:
        benchmark_sound_effects(
            arguments.corpus,
            arguments.output,
            model=arguments.model,
            model_revision=arguments.model_revision,
            seeds=arguments.seeds or (0, 1, 2),
            num_inference_steps=arguments.num_inference_steps,
            cfg_scale=arguments.cfg_scale,
            sigma_shift=arguments.sigma_shift,
        )
    except (CudaProbeError, SoundEffectBenchmarkError, OSError, ValueError) as error:
        print(f"Sound-effect benchmark failed: {error}", file=sys.stderr)
        return 2
    print(arguments.output.expanduser().resolve() / "report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
