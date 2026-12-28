import os
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

from PyInstaller.building.datastruct import Tree
from PyInstaller.utils.hooks import collect_submodules


project_root = Path(SPEC).resolve().parents[2]
sys.path.insert(0, str(project_root / "packaging" / "pyinstaller"))
from dependency_collection import collect_packaged_dependencies
from vntts.ocr.assets import stage_recognition_assets

tesseract_directory = Path(os.environ["VNTTS_TESSERACT_DIR"]).resolve()
espeak_directory = Path(os.environ["VNTTS_ESPEAK_DIR"]).resolve()
speech_runtimes_directory = Path(os.environ["VNTTS_SPEECH_RUNTIMES_DIR"]).resolve()
decoder_directory = Path(os.environ["VNTTS_VGMSTREAM_DIR"]).resolve()
capture_worker = (
    project_root / "native/capture-worker/windows/target/release/vntts-capture-worker.exe"
)
audio_worker = (
    project_root / "native/audio-worker/target/x86_64-pc-windows-msvc/release/vntts-audio-worker.exe"
)
tesseract_executable = tesseract_directory / "tesseract.exe"
english_language_data = tesseract_directory / "tessdata" / "eng.traineddata"

if not tesseract_executable.is_file():
    raise SystemExit(f"Tesseract executable is missing: {tesseract_executable}")
if not english_language_data.is_file():
    raise SystemExit(f"English language data is missing: {english_language_data}")
espeak_executables = list(espeak_directory.rglob("espeak-ng.exe"))
espeak_data_directories = list(espeak_directory.rglob("espeak-ng-data"))
if not espeak_executables:
    raise SystemExit(f"eSpeak-NG executable is missing under: {espeak_directory}")
if not espeak_data_directories:
    raise SystemExit(f"eSpeak-NG voice data is missing under: {espeak_directory}")
for required_path in (
    speech_runtimes_directory / "pocket-tts" / "python.exe",
    speech_runtimes_directory / "runtime-manifest.json",
    speech_runtimes_directory / "qwen-tts" / "python.exe",
    speech_runtimes_directory / "qwen-tts-runtime-manifest.json",
    decoder_directory / "vgmstream-cli.exe",
    decoder_directory / "licenses" / "COPYING",
    capture_worker,
    audio_worker,
):
    if not required_path.is_file():
        raise SystemExit(f"Required speech runtime file is missing: {required_path}")

datas = [(str(english_language_data), "tesseract/tessdata")]
datas.extend(stage_recognition_assets(project_root / "build" / "ocr-assets"))
datas.append((str(decoder_directory / "licenses"), "vgmstream/licenses"))
datas.extend(
    (str(project_root / "backends/fish-s2-pro" / name), "third-party-licenses/fish-audio")
    for name in ("LICENSE.md", "Notice")
)
datas.extend(
    (str(source), str(Path("espeak-ng") / source.relative_to(espeak_directory).parent))
    for source in espeak_directory.rglob("*")
    if source.is_file()
)
binaries = [
    (str(capture_worker), "native-capture"),
    (str(audio_worker), "native-audio"),
    (str(tesseract_executable), "tesseract"),
]
binaries.extend(
    (str(source), "vgmstream") for source in decoder_directory.iterdir()
    if source.suffix.casefold() in {".exe", ".dll"}
)
binaries.extend(
    (str(library), "tesseract") for library in tesseract_directory.glob("*.dll")
)
hidden_imports = collect_submodules("transformers.models.gpt2")
hidden_imports.append("vntts._windows_crash")
hidden_imports.append("sounddevice")

collect_packaged_dependencies(datas, binaries, hidden_imports)

analysis = Analysis(
    [str(project_root / "vntts" / "app.py")],
    pathex=[str(project_root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hidden_imports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[
        str(
            project_root
            / "packaging"
            / "pyinstaller"
            / "runtime_hooks"
            / "numba_cache.py"
        ),
        str(
            project_root
            / "packaging"
            / "pyinstaller"
            / "runtime_hooks"
            / "ko_speech_tools_data.py"
        ),
    ],
    excludes=[
        "IPython", "jupyter", "matplotlib.tests", "pytest",
        "transformers.models.whisper", "r1999extractor.whisper_beam_cache",
    ],
    noarchive=False,
    optimize=0,
    module_collection_mode={
        "inflect": "py",
        "librosa": "py",
        "torch._dynamo.config": "py",
        "torch._functorch.config": "py",
        "torch._inductor.config": "py",
        "torch.compiler.config": "py",
        "torch.fx.experimental._config": "py",
    },
)
windows_crash_destinations = {
    str(Path("vntts") / f"_windows_crash{suffix}") for suffix in EXTENSION_SUFFIXES
}
if not any(
    kind == "EXTENSION" and destination in windows_crash_destinations
    for destination, _, kind in analysis.binaries
):
    raise SystemExit(
        "The vntts._windows_crash extension is missing. "
        "Run uv sync --reinstall-package visual-novel-text-to-speech."
    )

python_archive = PYZ(analysis.pure)

executable = EXE(
    python_archive,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="VisualNovelTextToSpeech",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

bundle = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    # Keep the isolated interpreters and CUDA DLLs out of host DLL analysis.
    Tree(str(speech_runtimes_directory), prefix="speech-runtimes"),
    strip=False,
    upx=False,
    upx_exclude=[],
    name="VisualNovelTextToSpeech",
)
