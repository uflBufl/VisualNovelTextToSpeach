"""Check an installed backend environment offline, without pretrained weights."""

import argparse
import json
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, Never, TypedDict

from vntts.cleanup import temporary_directory
from vntts.runtime_platform import (
    RUNTIME_ENVIRONMENT_VARIABLES,
    is_windows_x64,
    runtime_project_name,
    uses_chatterbox_mlx,
)

ROOT = Path(__file__).resolve().parents[1]
CUDA_BACKENDS = {"moss-tts-delay", "moss-soundeffect-v2", "qwen-tts"}


class _RuntimeReport(TypedDict, total=False):
    runtime: str
    python: str
    package_version: str
    worker_dependencies: dict[str, object]
    unavailable_metal: str
    unavailable_cuda: str
    torch: str
    cuda_runtime: str
    no_cuda: str
    text_encoder_transformers: str
    schema: str
    backend: str
    model_rendered: bool
    status: Literal["passed", "failed", "hardware-unavailable"]
    error_type: str
    error: str


def _forbid_model_loading(*_args: object, **_kwargs: object) -> Never:
    raise RuntimeError("A dependency smoke test must never load model weights")


def _check_sound_effect_text_encoder(directory: Path) -> None:
    import torch
    from moss_soundeffect_v2.diffsynth.models.qwen3_text_encoder import Qwen3TextEncoder
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
    )
    Qwen3ForCausalLM(config).save_pretrained(directory)
    encoder = Qwen3TextEncoder(str(directory), torch_dtype=torch.float32)
    tokens = torch.tensor([[1, 2]])
    with torch.inference_mode():
        hidden = encoder(tokens, torch.ones_like(tokens))
    if hidden.shape != (1, 2, config.hidden_size) or not torch.isfinite(hidden).all():
        raise RuntimeError(
            "MOSS SoundEffect text encoder returned invalid hidden states"
        )


def _qwen_without_cuda() -> str:
    from vntts.qwen_backend import _cuda_inference_dtype
    from vntts.services.tts_engine import TTSConfigurationError

    try:
        _cuda_inference_dtype()
    except TTSConfigurationError as error:
        if "requires an NVIDIA CUDA GPU" not in str(error):
            raise
        return str(error)
    raise RuntimeError("CUDA backend failed to refuse model startup")


def check_runtime(
    backend: str,
    *,
    allow_unavailable_metal: bool = False,
    allow_unavailable_cuda: bool = False,
) -> _RuntimeReport:
    runtime = (
        ROOT
        / "backends"
        / runtime_project_name(backend)
        / os.environ.get("UV_PROJECT_ENVIRONMENT", ".venv")
    )
    if Path(sys.prefix).resolve() != runtime.resolve():
        raise RuntimeError(f"Run this check with the isolated {backend} environment")
    report: _RuntimeReport = {
        "runtime": str(runtime),
        "python": platform.python_version(),
    }
    if backend == "fish-s2-pro" and is_windows_x64():
        from vntts.fish_cuda import fish_module_origins, prepare_fish_cuda

        report["package_version"] = version("mlx-cuda-12")
        if not prepare_fish_cuda():
            if not allow_unavailable_cuda:
                raise RuntimeError("Fish S2 Pro requires an NVIDIA CUDA driver")
            report["worker_dependencies"] = {
                name: {"origin": path} for name, path in fish_module_origins().items()
            }
            report["unavailable_cuda"] = "The NVIDIA CUDA driver is unavailable"
            return report
    if backend == "moss-soundeffect-v2":
        report["package_version"] = version("moss-soundeffect-v2")
    elif backend == "chatterbox-nano" and uses_chatterbox_mlx():
        from vntts.chatterbox_mlx_worker import runtime_health

        try:
            report["worker_dependencies"] = runtime_health(
                runtime / "lib/python3.12/site-packages"
            )
        except (ImportError, RuntimeError) as error:
            if not (
                allow_unavailable_metal
                and (
                    "[metal::load_device] No Metal device available." in str(error)
                    or str(error) == "Chatterbox Nano MLX requires Apple Metal GPU"
                )
            ):
                raise
            report["unavailable_metal"] = str(error)
    else:
        from vntts.services.tts_engine import TTSConfigurationError
        from vntts.speech_worker import (
            probe_speech_runtime,
            resolve_speech_runtime_paths,
        )

        paths = resolve_speech_runtime_paths(backend, runtime)
        try:
            report["worker_dependencies"] = probe_speech_runtime(backend, paths)
        except TTSConfigurationError as error:
            if not (
                backend in {"moss-tts", "fish-s2-pro", "zonos3-mini"}
                and allow_unavailable_metal
                and "[metal::load_device] No Metal device available." in str(error)
            ):
                raise
            report["unavailable_metal"] = str(error)

    if backend in CUDA_BACKENDS:
        import torch

        if not torch.version.cuda:
            raise RuntimeError("Expected the locked CUDA Torch build, not CPU Torch")
        if torch.cuda.is_available():
            raise RuntimeError("This negative smoke test requires no visible CUDA GPU")
        report["torch"] = torch.__version__
        report["cuda_runtime"] = torch.version.cuda
        if backend == "moss-tts-delay":
            from vntts.moss_delay_backend import MossTTSDelayVoiceRouterBackend
            from vntts.services.tts_engine import TTSConfigurationError
            from vntts.voices import CharacterVoiceRegistry

            loader = SimpleNamespace(from_pretrained=_forbid_model_loading)
            try:
                MossTTSDelayVoiceRouterBackend(
                    CharacterVoiceRegistry(),
                    require_cuda=True,
                    auto_model=loader,
                    auto_processor=loader,
                )
            except TTSConfigurationError as error:
                if (
                    str(error)
                    != "MOSS Delay comparison requires CUDA; refusing CPU model loading"
                ):
                    raise
                report["no_cuda"] = str(error)
        elif backend == "qwen-tts":
            report["no_cuda"] = _qwen_without_cuda()
        else:
            from vntts.authoring.sound_effect_benchmark import benchmark_sound_effects
            from vntts.cuda_probe import CudaProbeError

            with temporary_directory(prefix="vntts-runtime-smoke-") as directory:
                try:
                    benchmark_sound_effects(
                        ROOT / "samples/moss-soundeffect-v2-corpus.json",
                        Path(directory) / "output",
                        torch_module=torch,
                        pipeline_factory=_forbid_model_loading,
                    )
                except CudaProbeError as error:
                    if "no CUDA device is available" not in str(error):
                        raise
                    report["no_cuda"] = str(error)
                    _check_sound_effect_text_encoder(Path(directory) / "text_encoder")
                    report["text_encoder_transformers"] = version("transformers")
        if "no_cuda" not in report:
            raise RuntimeError("CUDA backend failed to refuse model startup")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "backend", choices=[*RUNTIME_ENVIRONMENT_VARIABLES, "moss-soundeffect-v2"]
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--allow-unavailable-metal",
        action="store_true",
        help="report a hosted Mac without Metal as hardware-unavailable, not a passed import check",
    )
    parser.add_argument(
        "--allow-unavailable-cuda",
        action="store_true",
        help="report a Windows host without an NVIDIA driver as hardware-unavailable",
    )
    arguments = parser.parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    report: _RuntimeReport = {
        "schema": "vntts.runtime-smoke-v1",
        "backend": arguments.backend,
        "model_rendered": False,
    }
    try:
        report.update(
            check_runtime(
                arguments.backend,
                allow_unavailable_metal=arguments.allow_unavailable_metal,
                allow_unavailable_cuda=arguments.allow_unavailable_cuda,
            )
        )
        report["status"] = (
            "hardware-unavailable"
            if "unavailable_metal" in report or "unavailable_cuda" in report
            else "passed"
        )
    except Exception as error:
        report.update(
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            }
        )
    payload = json.dumps(report, indent=2, sort_keys=True)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if report["status"] == "hardware-unavailable" and os.environ.get("GITHUB_ACTIONS"):
        device = "CUDA" if "unavailable_cuda" in report else "Metal"
        print(
            f"::warning title={arguments.backend} import gate incomplete::{device} is unavailable. "
            f"Validate {arguments.backend} imports and rendering on a real {device} host."
        )
    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
