import importlib
import json
import os
import subprocess
import sys
import traceback
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from types import ModuleType
from typing import TypeAlias

from durable_file import atomic_write_json

from vntts.application_bundle import (
    configure_bundled_dependencies,
    find_bundled_espeak,
    get_bundle_root,
)
from vntts.capture.native import worker_command
from vntts.cleanup import cleanup_on_exit, temporary_directory
from vntts.cli import CLIReportResult
from vntts.document_identity import sha256_file
from vntts.game_audio_decoder import (
    DecoderSetupError,
    find_game_decoder,
    probe_game_decoder,
)
from vntts.json_types import is_json_object
from vntts.onboarding import probe_tesseract
from vntts.package_ocr_probe import probe_caption_ocr, probe_dialogue_ocr
from vntts.release_runtime import runtime_probe_script, validate_runtime_provenance
from vntts.settings import get_local_data_directory
from vntts.speech.runtime.paths import resolve_speech_runtime_paths
from vntts.speech.synthesis import (
    SynthesisCachePolicy,
    SynthesisCompletion,
    SynthesisRequest,
)
from vntts.speech.worker.client import IsolatedSpeechBackend
from vntts.voices import CharacterVoiceRegistry

required_modules: tuple[str, ...] = (
    "PySide6",
    "PIL",
    "TTS.api",
    "TTS.tts.configs.xtts_config",
    "pynput",
    "pytesseract",
    "onnx_asr",
    "vntts.games.reverse1999.source_transcription",
    "sounddevice",
    "soxr",
    "torch",
    "torchaudio",
    "speechbrain.inference.speaker",
    "parselmouth",
)
if sys.platform == "win32":
    required_modules += ("vntts._windows_crash",)

ReportDocument: TypeAlias = dict[str, object]
ReportChecks: TypeAlias = list[ReportDocument]

_PUBLIC_POCKET_ARTIFACTS = {
    (
        "kyutai/pocket-tts-without-voice-cloning",
        "a7056f505a4a8ca72d8b5fb1440071d6f1a35739",
        "languages/english/model.safetensors",
    ): "model",
    (
        "kyutai/pocket-tts-without-voice-cloning",
        "00eac05ed3d16bdc3f6b5d598874019c34a89214",
        "languages/english/tokenizer.json",
    ): "tokenizer",
    (
        "kyutai/pocket-tts-without-voice-cloning",
        "a7056f505a4a8ca72d8b5fb1440071d6f1a35739",
        "languages/english/embeddings/alba.safetensors",
    ): "voice",
}


def _json_object(payload: str, description: str) -> ReportDocument:
    value: object = json.loads(payload)
    if not is_json_object(value):
        raise RuntimeError(f"{description} must be a JSON object")
    return {key: item for key, item in value.items() if isinstance(key, str)}


def _optional_text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def probe_bundled_audio_worker() -> str:
    """Exercise the actual playback handshake without requiring an output device."""
    from vntts.audio.runtime import portaudio_library, worker_executable
    from vntts.audio.rust.worker import RustAudioWorker

    root = get_bundle_root()
    executable = worker_executable().resolve()
    library = Path(portaudio_library()).resolve()
    if root is None or not all(p.is_relative_to(root) for p in (executable, library)):
        raise RuntimeError("Audio worker or PortAudio is outside the frozen bundle")
    worker = RustAudioWorker([str(executable), "--portaudio", str(library)])
    worker.close()
    return f"{executable.name} with {library.name}"


def probe_bundled_capture_worker(
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> str:
    bundle_root = get_bundle_root()
    if bundle_root is None:
        raise RuntimeError("Capture worker provenance requires a frozen bundle")
    command = worker_command()
    executable = Path(command[0]).resolve()
    if sys.platform == "linux":
        if command != [sys.executable, "--x11-capture-worker"]:
            raise RuntimeError("X11 capture worker must use the frozen executable")
    elif not executable.is_relative_to((bundle_root / "native-capture").resolve()):
        raise RuntimeError("Capture worker is outside the frozen bundle")
    # Rejecting an incompatible request exercises IPC without opening a capture source.
    request = {
        "version": 0,
        "id": 1,
        "op": "close",
        "session_id": "00000000-0000-0000-0000-000000000001",
    }
    completed = runner(
        command,
        input=json.dumps(request) + "\n",
        capture_output=True,
        check=True,
        text=True,
        timeout=15,
    )
    response = _json_object(completed.stdout, "Capture worker protocol response")
    error = response.get("error")
    if (
        response.get("version") != 2
        or response.get("ok") is not False
        or response.get("frame_bytes") != 0
        or not isinstance(error, dict)
        or error.get("code") not in {"protocol_version", "unsupported_version"}
    ):
        raise RuntimeError("Capture worker did not reject the incompatible protocol")
    return str(executable)


def probe_espeak(executable: str | Path) -> str:
    completed = subprocess.run(
        [str(executable), "--version"],
        capture_output=True,
        check=True,
        text=True,
        timeout=15,
    )
    output = (completed.stdout or completed.stderr).strip()
    return output.splitlines()[0] if output else "available"


def probe_bundled_pocket_runtime(
    bundle_root: str | Path | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> ReportDocument:
    bundle_root = get_bundle_root() if bundle_root is None else Path(bundle_root)
    if bundle_root is None:
        raise RuntimeError("Pocket runtime provenance requires a frozen bundle")
    allowed_root = (bundle_root / "speech-runtimes").resolve()
    runtime_root, interpreter, runtime_site = resolve_speech_runtime_paths("pocket-tts")
    if runtime_root != allowed_root / "pocket-tts":
        raise RuntimeError(
            f"Pocket runtime is outside the frozen bundle: {runtime_root}"
        )
    completed = runner(
        [str(interpreter), "-I", "-B", "-c", runtime_probe_script()],
        capture_output=True,
        check=True,
        text=True,
        timeout=120,
    )
    report = _json_object(completed.stdout, "Bundled Pocket runtime report")
    validate_runtime_provenance(
        report, allowed_root, description="Bundled Pocket runtime"
    )
    if not Path(runtime_site).resolve().is_relative_to(runtime_root):
        raise RuntimeError("Pocket runtime site-packages path is inconsistent")
    return report


def _huggingface_snapshot_inventory(
    cache_root: str | Path,
) -> list[dict[str, str | int]]:
    hub = Path(cache_root) / "hub"
    artifacts: list[dict[str, str | int]] = []
    if not hub.is_dir():
        return artifacts
    for snapshot in sorted(hub.glob("models--*/snapshots/*")):
        encoded_repository = snapshot.parents[1].name.removeprefix("models--")
        owner, separator, repository_name = encoded_repository.partition("--")
        repository = f"{owner}/{repository_name}" if separator else encoded_repository
        revision = snapshot.name
        for path in sorted(snapshot.rglob("*")):
            if not path.is_file():
                continue
            relative_path = path.relative_to(snapshot).as_posix()
            identity = (repository, revision, relative_path)
            artifacts.append(
                {
                    "role": _PUBLIC_POCKET_ARTIFACTS.get(identity, "unexpected"),
                    "repository": repository,
                    "revision": revision,
                    "path": relative_path,
                    "size": path.stat().st_size,
                    "sha256": sha256_file(path.resolve()),
                }
            )
    return artifacts


@contextmanager
def _clean_pocket_environment(cache_root: str | Path) -> Iterator[None]:
    names = (
        "XDG_CACHE_HOME",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "HF_TOKEN",
        "HF_TOKEN_PATH",
        "HUGGING_FACE_HUB_TOKEN",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
    )
    previous = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ.pop(name, None)
        os.environ["XDG_CACHE_HOME"] = str(Path(cache_root).parent)
        os.environ["HF_HOME"] = str(cache_root)
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def probe_bundled_pocket_render(
    bundle_root: str | Path | None = None,
    *,
    backend_factory: Callable[..., IsolatedSpeechBackend] = IsolatedSpeechBackend,
    temporary_directory_factory: Callable[
        ..., AbstractContextManager[str]
    ] = temporary_directory,
) -> ReportDocument:
    bundle_root = get_bundle_root() if bundle_root is None else Path(bundle_root)
    if bundle_root is None:
        raise RuntimeError("Pocket render provenance requires a frozen bundle")
    cache_parent = get_local_data_directory()
    cache_parent.mkdir(parents=True, exist_ok=True)
    with temporary_directory_factory(
        prefix="package-self-test-", dir=cache_parent
    ) as directory:
        root = Path(directory).resolve()
        hf_cache = root / "huggingface"
        with _clean_pocket_environment(hf_cache):
            backend = backend_factory(
                "pocket-tts",
                CharacterVoiceRegistry(),
                narrator_reference="alba",
                voice_state_cache_directory=root / "voices",
                persistent_audio_cache_directory=root / "audio",
            )
            with cleanup_on_exit(
                backend.shutdown, description="Package render backend cleanup"
            ):
                result = backend.render(
                    SynthesisRequest(
                        voice="Narrator",
                        text="The packaged speech runtime is ready.",
                        generation_profile="default",
                        cache_policy=SynthesisCachePolicy.BYPASS,
                    )
                ).collect()
                health = dict(backend.health or {})
        samples = int(result.pcm.size)
        if (
            samples <= 0
            or result.sample_rate <= 0
            or result.completion is not SynthesisCompletion.COMPLETE
        ):
            raise RuntimeError(
                "Bundled Pocket render did not produce complete non-empty PCM"
            )
        artifacts = _huggingface_snapshot_inventory(hf_cache)
        identities = {
            (str(item["repository"]), str(item["revision"]), str(item["path"]))
            for item in artifacts
        }
        expected = set(_PUBLIC_POCKET_ARTIFACTS)
        if identities != expected:
            raise RuntimeError(
                "Bundled Pocket render used unexpected model assets: "
                + json.dumps(
                    {
                        "missing": sorted(expected - identities),
                        "unexpected": sorted(identities - expected),
                    },
                    sort_keys=True,
                )
            )
        return {
            "sample_rate": result.sample_rate,
            "samples": samples,
            "completion": result.completion.value,
            "health": health,
            "artifacts": artifacts,
        }


def _append_probe_check[Result](
    checks: ReportChecks,
    name: str,
    probe: Callable[[], Result],
    message: Callable[[Result], str] = str,
    *,
    include_details: bool = False,
    include_traceback: bool = False,
) -> None:
    check: ReportDocument = {"name": name}
    try:
        result = probe()
        check.update(status="ok", message=message(result))
        if include_details:
            check["details"] = result
    except Exception as error:
        check.update(status="error", message=str(error))
        if include_traceback:
            check["traceback"] = traceback.format_exc()
    checks.append(check)


def _append_import_checks(
    checks: ReportChecks, import_module: Callable[[str], ModuleType]
) -> None:
    for module_name in required_modules:
        _append_probe_check(
            checks,
            f"Import {module_name}",
            lambda: import_module(module_name),
            lambda _module: "available",
            include_traceback=True,
        )


def _runtime_report_message(report: ReportDocument) -> str:
    executable = _optional_text(report.get("executable"))
    modules = report.get("modules")
    if executable is None or not isinstance(modules, Mapping):
        raise RuntimeError("Bundled Pocket runtime report is missing runtime origins")
    return f"{executable}; {len(modules)} modules contained"


def _append_bundled_dependency_checks(
    checks: ReportChecks,
    bundled_tesseract: Path | None,
    bundled_espeak: tuple[Path, Path] | None,
    espeak_probe: Callable[[str | Path], str],
) -> None:
    if bundled_tesseract is None:
        checks.append(
            {
                "name": "Bundled Tesseract",
                "status": "error",
                "message": "Bundled Tesseract executable or English language data is missing",
            }
        )
    else:
        checks.append(
            {
                "name": "Bundled Tesseract",
                "status": "ok",
                "message": str(bundled_tesseract),
            }
        )
    if bundled_espeak is None:
        checks.append(
            {
                "name": "Bundled eSpeak-NG",
                "status": "error",
                "message": "Bundled eSpeak-NG executable or voice data is missing",
            }
        )
    else:
        _append_probe_check(
            checks, "Bundled eSpeak-NG", lambda: espeak_probe(bundled_espeak[0])
        )


def _probe_game_decoder() -> object:
    path = find_game_decoder()
    if path is None:
        raise DecoderSetupError("Bundled game-audio decoder is unavailable")
    return probe_game_decoder(path)


def run_package_ocr_self_test(report_path: str | Path | None = None) -> CLIReportResult:
    checks: ReportChecks = []
    if get_bundle_root() is None or configure_bundled_dependencies() is None:
        checks.append(
            {
                "name": "Bundled Tesseract",
                "status": "error",
                "message": "A frozen application with Tesseract and English data is required",
            }
        )
    else:
        for name, probe in (
            ("Dialogue OCR", probe_dialogue_ocr),
            ("Caption OCR", probe_caption_ocr),
        ):
            _append_probe_check(
                checks,
                name,
                probe,
                lambda result: str(result["text"]),
                include_details=True,
            )
    return _write_package_report(checks, report_path)


def run_package_self_test(
    report_path: str | Path | None = None,
    *,
    import_module: Callable[[str], ModuleType] | None = None,
    tesseract_probe: Callable[[], object] | None = None,
    espeak_probe: Callable[[str | Path], str] | None = None,
    speech_runtime_probe: Callable[[], ReportDocument] | None = None,
    speech_render_probe: Callable[[], ReportDocument] | None = None,
    game_decoder_probe: Callable[[], object] | None = None,
    capture_worker_probe: Callable[[], object] | None = None,
    audio_worker_probe: Callable[[], object] | None = None,
) -> CLIReportResult:
    import_module = import_module or importlib.import_module
    tesseract_probe = tesseract_probe or probe_tesseract
    espeak_probe = espeak_probe or probe_espeak
    speech_runtime_probe = speech_runtime_probe or probe_bundled_pocket_runtime
    speech_render_probe = speech_render_probe or probe_bundled_pocket_render
    game_decoder_probe = game_decoder_probe or _probe_game_decoder
    capture_worker_probe = capture_worker_probe or probe_bundled_capture_worker
    bundled_tesseract = configure_bundled_dependencies()
    bundled_espeak = find_bundled_espeak()
    checks: ReportChecks = []
    _append_import_checks(checks, import_module)
    _append_probe_check(checks, "Tesseract OCR", tesseract_probe)
    frozen = bool(getattr(sys, "frozen", False))
    if frozen:
        if sys.platform == "win32":
            _append_probe_check(
                checks,
                "Bundled Rust audio worker",
                audio_worker_probe or probe_bundled_audio_worker,
            )
        _append_probe_check(
            checks, "Bundled native capture worker", capture_worker_probe
        )
        _append_bundled_dependency_checks(
            checks,
            bundled_tesseract,
            bundled_espeak,
            espeak_probe,
        )
        _append_probe_check(checks, "Bundled game-audio decoder", game_decoder_probe)
        _append_probe_check(
            checks,
            "Bundled Pocket TTS runtime",
            speech_runtime_probe,
            _runtime_report_message,
            include_details=True,
        )
        _append_probe_check(
            checks,
            "Bundled Pocket TTS clean-cache render",
            speech_render_probe,
            lambda report: f"{report['samples']} samples at {report['sample_rate']} Hz",
            include_details=True,
        )

    return _write_package_report(checks, report_path)


def _write_package_report(
    checks: ReportChecks, report_path: str | Path | None
) -> CLIReportResult:
    successful = all(check["status"] == "ok" for check in checks)
    report = {
        "success": successful,
        "frozen": bool(getattr(sys, "frozen", False)),
        "python_executable": str(Path(sys.executable).resolve()),
        "bundle_root": str(get_bundle_root() or ""),
        "checks": checks,
    }
    report_path = (
        get_local_data_directory() / "package-self-test.json"
        if report_path is None
        else Path(report_path).expanduser()
    )
    atomic_write_json(report_path, report)
    return CLIReportResult(successful, report_path)
