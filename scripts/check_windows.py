"""Run VNTTS Windows recorder tests and CUDA speech checks from one command."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

_CUDA_INDEX = "https://download.pytorch.org/whl/cu130"
_XTTS_LICENSE = "https://tts-hub.github.io/cpml/"
_MANUAL_CHECKS = """Windows checks that need a live session

Select a visible game window in Reading and run Check readiness.
In Support and logs use Start session. Only enable Record game video and audio
when you are willing to share game video, audio, source WAVs and dialogue.

1. Switch away as a short line ends, return, stop and restart Reading.
   Check for stale or overlapping playback. Pause and resume during a line
   voiced by the game. Restart on a completed line and check the wait state.
2. In Reading > History play A with current settings, select or filter to B,
   then stop A. Check that the status names A until it stops and B plays next.
3. With Fish GGUF on NVIDIA, stop a cloned Voices preview during playback.
   Keep the same settings for a Stories preview and uncached generation.
   Cancel while synthesizing, resume and wait for completion.
4. For a media session, play a distinct sound in a separate app. Check that
   only game and speech audio are captured. In separate short runs let the
   timer expire or change the output device if another one is available.

Use Stop in Support and logs, wait for the session to finish, then use
Export selected. This includes the support report. To share technical logs
without recorded content use Export report instead. Review before sharing.
For CUDA, listen to the WAV files in this folder. The second XTTS phrase should
use the same voice after a fresh process starts without the reference WAV.
"""


def _run(
    output: Path,
    name: str,
    *args: str | Path,
    env: dict[str, str] | None = None,
) -> None:
    log = output / f"{name}.log"
    print(f"Running {name}", flush=True)
    with log.open("wb") as stream:
        result = subprocess.run(  # noqa: S603 -- commands are fixed; paths are argv items.
            args, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False
        )
    if result.returncode:
        raise RuntimeError(
            f"{name} exited with code {result.returncode}; see {log.name}"
        )


def _moss_delay(output: Path, reference: Path) -> None:
    project = Path("backends/moss-tts-delay").resolve()
    runtime = project / ".venv"
    python = runtime / "Scripts/python.exe"
    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(runtime)}
    env.pop("VIRTUAL_ENV", None)
    _run(
        output,
        "moss-install",
        "uv",
        "sync",
        "--project",
        project,
        "--locked",
        "--python",
        "3.14",
        env=env,
    )
    _run(
        output,
        "moss-cpu-refusal",
        python,
        "-m",
        "scripts.smoke_speech_runtime",
        "moss-tts-delay",
        "--output",
        output / "moss-cpu-refusal.json",
        env={**env, "CUDA_VISIBLE_DEVICES": "-1"},
    )
    _cuda_preflight(output, "moss", python, reference)
    report = json.loads((output / "moss-cuda.json").read_text(encoding="utf-8"))
    if report.get("bf16_supported") is not True:
        raise RuntimeError(
            "MOSS Delay requires CUDA BF16 support; weights were not loaded"
        )
    _run(
        output,
        "moss-render",
        sys.executable,
        Path(__file__).resolve(),
        "_render",
        "moss",
        reference,
        output,
        str(runtime),
    )


def _xtts(output: Path, reference: Path) -> None:
    lock = Path(__file__).resolve().parents[1] / "uv.lock"
    with lock.open("rb") as stream:
        locked_packages = tomllib.load(stream)["package"]
    packages = []
    for name in ("torch", "torchaudio", "torchcodec"):
        versions = [
            package["version"]
            for package in locked_packages
            if package["name"] == name
            and package["source"].get("registry") == _CUDA_INDEX
        ]
        if len(versions) != 1:
            raise RuntimeError(f"Expected one locked CUDA 13.0 version of {name}")
        packages.append(f"{name}=={versions[0]}")
    with tempfile.TemporaryDirectory(prefix="vntts-xtts-cuda-") as directory:
        runtime = Path(directory) / "runtime"
        python = runtime / "Scripts/python.exe"
        env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(runtime)}
        env.pop("VIRTUAL_ENV", None)
        _run(
            output,
            "xtts-install",
            "uv",
            "sync",
            "--locked",
            "--python",
            "3.14",
            env=env,
        )
        _run(
            output,
            "xtts-cuda-install",
            "uv",
            "pip",
            "install",
            "--python",
            python,
            "--index",
            _CUDA_INDEX,
            *packages,
        )
        _cuda_preflight(output, "xtts", python, reference)
        env = {**os.environ, "COQUI_TOS_AGREED": "1"}
        for mode in ("xtts-new", "xtts-reuse"):
            _run(
                output,
                mode,
                python,
                Path(__file__).resolve(),
                "_render",
                mode,
                reference,
                output,
                env=env,
            )


def _cuda_preflight(output: Path, name: str, python: Path, reference: Path) -> None:
    _run(
        output,
        f"{name}-cuda",
        python,
        "-m",
        "vntts.cuda_probe",
        "--output",
        output / f"{name}-cuda.json",
    )
    _run(
        output,
        f"{name}-wav-decode",
        python,
        "-c",
        "import sys, torch, torchaudio; from torchcodec.decoders import AudioDecoder; "
        "print(AudioDecoder(sys.argv[1]).get_all_samples().data.shape)",
        reference,
    )


def _render(
    mode: str, reference: Path, output: Path, runtime: str | None = None
) -> None:
    import numpy as np
    import soundfile as sf

    pcm: object
    if mode == "moss":
        from vntts.speech.synthesis import SynthesisCachePolicy, SynthesisRequest
        from vntts.speech.worker.factories import create_moss_delay_worker_backend
        from vntts.voices import CharacterVoiceRegistry

        variant = json.loads(
            Path("samples/offline-model-variant.cuda-delay.json").read_text(
                encoding="utf-8"
            )
        )[0]
        backend = create_moss_delay_worker_backend(
            CharacterVoiceRegistry(),
            narrator_reference=reference,
            runtime_directory=runtime,
            require_cuda=True,
            model_name=variant["model"],
            model_revision=variant["model_revision"],
        )
        try:
            result = backend.render(
                SynthesisRequest(
                    "Narrator",
                    "This is a Windows CUDA test.",
                    seed=0,
                    generation_profile=variant["generation_profile"],
                    cache_policy=SynthesisCachePolicy.BYPASS,
                )
            ).collect()
            health = backend.health or {}
            print(health.get("device"), health.get("accelerator"))
            if health.get("device") != "cuda" or result.completion.value != "complete":
                raise RuntimeError("MOSS Delay did not complete a CUDA render")
            pcm, rate = result.pcm, result.sample_rate
        finally:
            backend.shutdown()
    else:
        import torch

        from vntts.speech.backends.coqui.engine import TTSEngine

        if not torch.cuda.is_available():
            raise RuntimeError("XTTS CUDA is unavailable")
        engine = TTSEngine(
            model_name="tts_models/multilingual/multi-dataset/xtts_v2", language="en"
        )
        if mode == "xtts-reuse":
            if not engine.has_speaker(output.name):
                raise RuntimeError("Named XTTS voice did not survive restart")
            pcm = engine.synthesize(
                "The saved voice is speaking again.", speaker=output.name
            )
        else:
            pcm = engine.synthesize(
                "This is the first XTTS phrase.",
                speaker=output.name,
                speaker_wav=str(reference),
            )
        rate = engine.sample_rate

    pcm = np.asarray(pcm)
    if not (pcm.size and np.isfinite(pcm).all() and np.any(pcm)):
        raise RuntimeError(f"{mode} returned empty, invalid or silent audio")
    sf.write(output / f"{mode}.wav", pcm, rate)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=("all", "windows", "cuda", "moss", "xtts"), default="all"
    )
    parser.add_argument(
        "--reference", type=Path, help="Speech reference WAV for CUDA tests"
    )
    parser.add_argument(
        "--accept-xtts-terms",
        action="store_true",
        help=f"Accept XTTS v2 terms for this test ({_XTTS_LICENSE})",
    )
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("Run this check on Windows")
    if not Path("backends/moss-tts-delay/uv.lock").is_file():
        parser.error("Run this command from the VNTTS repository root")
    cuda = args.suite != "windows"
    xtts = args.suite in {"all", "cuda", "xtts"}
    reference = args.reference.resolve() if args.reference else None
    if cuda and (reference is None or not reference.is_file()):
        parser.error("Supply a speech WAV with --reference")
    if xtts and not args.accept_xtts_terms:
        parser.error(
            f"Review {_XTTS_LICENSE} and pass --accept-xtts-terms for the XTTS test"
        )

    output = Path(tempfile.mkdtemp(prefix="vntts-windows-check-"))
    print(f"Results folder: {output}", flush=True)
    (output / "manual-checks.txt").write_text(_MANUAL_CHECKS, encoding="utf-8")
    checks = []
    if args.suite in {"all", "windows"}:
        checks.extend(
            (
                (
                    "recorder-native-tests",
                    _run,
                    (
                        output,
                        "recorder-native-tests",
                        "cargo",
                        "test",
                        "--locked",
                        "--manifest-path",
                        "native/capture-worker/windows/Cargo.toml",
                    ),
                ),
                (
                    "windows-python-tests",
                    _run,
                    (
                        output,
                        "windows-python-tests",
                        sys.executable,
                        "-m",
                        "unittest",
                        "tests.test_windows_diagnostic_recording",
                        "tests.test_diagnostic_recording",
                        "tests.test_recorder_worker_retirement",
                        "tests.test_recording_index",
                        "tests.test_path_safety",
                        "tests.test_document_identity",
                        "tests.test_windows_storage",
                        "tests.speech.backends.test_native_process",
                        "tests.test_support_fish_lifecycle",
                    ),
                ),
            )
        )
    if cuda:
        checks.append(("nvidia-driver", _run, (output, "nvidia-driver", "nvidia-smi")))
    if args.suite in {"all", "cuda", "moss"}:
        checks.append(("moss-delay", _moss_delay, (output, reference)))
    if xtts:
        checks.append(("xtts", _xtts, (output, reference)))

    results = {}
    for name, run, parameters in checks:
        try:
            run(*parameters)
        except (OSError, RuntimeError, ValueError) as error:
            results[name] = str(error)
            print(f"{name}: {error}", file=sys.stderr)
        else:
            results[name] = "passed"
    hashes = {path.name: _sha256(path) for path in output.glob("*.wav")}
    summary = {"checks": results, "output_wav_sha256": hashes}
    if cuda and reference is not None:
        summary["reference_sha256"] = _sha256(reference)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Summary: {output / 'summary.json'}")
    return int(any(result != "passed" for result in results.values()))


if __name__ == "__main__":
    if sys.argv[1:2] == ["_render"]:
        mode, reference_path, output_path, *runtime_args = sys.argv[2:]
        _render(mode, Path(reference_path), Path(output_path), *runtime_args)
    else:
        raise SystemExit(main())
