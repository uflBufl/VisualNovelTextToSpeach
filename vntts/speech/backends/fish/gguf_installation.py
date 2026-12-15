"""Install the shared Windows audio.cpp CUDA runtime and pinned Fish GGUF models."""

import hashlib
import json
import os
import shutil
import stat
import struct
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO, cast
from zipfile import BadZipFile, ZipFile

from durable_file import atomic_write_bytes

from vntts.application_bundle import source_root
from vntts.application_directories import get_local_data_directory
from vntts.authoring.advisory_lock import AdvisoryLockBusyError, exclusive_advisory_lock
from vntts.huggingface_assets import AssetProgress, SnapshotSize
from vntts.path_safety import open_regular_binary, read_regular_bytes
from vntts.speech.backends.fish.model import (
    GGUF_REVISION,
    GGUF_VERSION,
    MODEL_GGUF,
    MODEL_GGUF_Q8,
    fish_model_source,
)
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.runtime.platform import is_windows_x64
from vntts.speech.runtime.preparation import (
    Cancellation,
    ProgressCallback,
    check_runtime_cancelled,
    run_runtime_command,
)

RELEASE = f"https://github.com/0xShug0/audio.cpp/releases/download/v{GGUF_VERSION}/"
ARCHIVES = {
    f"audio-v{GGUF_VERSION}-bin-windows-x64-cuda12.4.zip": (
        "5236e4919ea3f1f567a85ae1732ce0ec591edc8805c014bec6ee413131cf2801",
        475886833,
    ),
    f"audio-v{GGUF_VERSION}-cudart-windows-x64-cuda12.4.zip": (
        "b40bf8279d8bcbe2547eafa8eb0c8acbb9b4d281c002e0a6abbf3daadeeaf08e",
        607273675,
    ),
}
Q8_URL = (
    "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/"
    f"{GGUF_REVISION}/"
    "Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf"
)
Q8_NAME = "fish-q8.gguf"
Q8_SHA = "4f051347079cfb61f9ef2996f67057229e486fefce31374721b5690940dfc34a"
Q8_BYTES = 6317915552
Q4_BYTES = range(4_300_000_001, 4_750_000_000)
SERVER = "audiocpp_server.exe"
CONVERTER = "audiocpp_gguf.exe"
SIDECARS = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)
KEEP_ORIGINAL = (
    "model_weights/fast_*",
    "model_weights/codebook_embeddings*",
    "model_weights/embeddings*",
    "model_weights/norm*",
    "codec_weights*",
)
_INSTALL = "Install Fish S2 Pro GGUF in Models to prepare or repair its files."


@dataclass(frozen=True)
class FishGgufPaths:
    server: Path
    model: Path


def _alias(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _root() -> Path:
    models = get_local_data_directory().absolute() / "models"
    root = models / "fish-gguf"
    if _alias(models) or _alias(root):
        raise TTSConfigurationError("Managed Fish GGUF directory must not be an alias.")
    return root


def _is_q8(model_name: str | None) -> bool:
    source = fish_model_source(model_name)
    if source not in (MODEL_GGUF, MODEL_GGUF_Q8):
        raise TTSConfigurationError("Unknown Fish GGUF model.")
    return source == MODEL_GGUF_Q8


def fish_gguf_download_bytes(model_name: str | None = MODEL_GGUF) -> int:
    """Both variants use the original Q8 file and the same runtime archives."""
    return Q8_BYTES + sum(size for _, size in ARCHIVES.values())


def fish_gguf_required_bytes(model_name: str | None = MODEL_GGUF) -> int:
    """Fresh setup includes the unpacked runtime and, for Q4, conversion space."""
    return 12_000_000_000 if _is_q8(model_name) else 16_000_000_000


def _paths(root: Path, model_name: str | None = MODEL_GGUF) -> FishGgufPaths:
    variant, filename = (
        ("q8_0", Q8_NAME) if _is_q8(model_name) else ("q4_k", "fish-q4.gguf")
    )
    return FishGgufPaths(
        root / f"audio-v{GGUF_VERSION}" / SERVER,
        root / f"s2-pro-{GGUF_REVISION[:8]}-{variant}-{GGUF_VERSION}" / filename,
    )


def _probe_cache() -> Path | None:
    if getattr(sys, "frozen", False):
        return None
    cache = source_root() / "logs/fish-gguf/cache"
    if any(_alias(path) for path in (cache, cache.parent, cache.parent.parent)):
        return None
    return cache


def _size(path: Path) -> int:
    return path.stat().st_size if not _alias(path) and path.is_file() else 0


def _model_present(model: Path) -> bool:
    if _alias(model.parent):
        return False
    if model.name == Q8_NAME:
        return _size(model) == Q8_BYTES
    return _size(model) in Q4_BYTES and _size(model.with_suffix(".sha256")) == 64


def fish_gguf_ready(model_name: str | None = MODEL_GGUF) -> bool:
    """Cheap catalog check only. Native startup verifies the bytes before use."""
    try:
        root = _root()
        paths = _paths(root, model_name)
        return (
            is_windows_x64()
            and not _alias(paths.server.parent)
            and _size(paths.server) > 0
            and _model_present(paths.model)
            and all(_size(root / name) == size for name, (_, size) in ARCHIVES.items())
        )
    except OSError, TTSConfigurationError:
        return False


def fish_gguf_assets_size(model_name: str | None = MODEL_GGUF) -> SnapshotSize:
    root = _root()
    probe = _probe_cache()
    sizes = {name: size for name, (_, size) in ARCHIVES.items()} | {Q8_NAME: Q8_BYTES}
    have_weights = _model_present(_paths(root, MODEL_GGUF_Q8).model) or (
        not _is_q8(model_name) and _model_present(_paths(root).model)
    )
    cached = files = 0
    for name, size in sizes.items():
        if (
            (name == Q8_NAME and have_weights)
            or _size(root / name) == size
            or (probe and _size(probe / name) == size)
        ):
            cached += size
            files += 1
        else:
            partial = _size(root / (name + ".part"))
            if partial <= size:
                cached += partial
    total = sum(sizes.values())
    return SnapshotSize(GGUF_REVISION, total, cached, total - cached, len(sizes), files)


def _removal_paths(root: Path, model_name: str | None) -> tuple[Path, ...]:
    """Keep downloads owned by another installed or interrupted variant."""
    q8 = _is_q8(model_name)
    selected = _paths(root, model_name).model.parent
    sibling = _paths(root, MODEL_GGUF if q8 else MODEL_GGUF_Q8).model
    if _alias(selected):
        raise TTSConfigurationError("Unsafe Fish GGUF model directory.")
    if not sibling.parent.exists():
        # Older interrupted Q4 installs may only have shared downloads.
        if selected.is_dir() or (not q8 and root.is_dir() and any(root.iterdir())):
            return (root,)
        return ()
    if not selected.is_dir():
        return ()
    if _model_present(sibling):
        return selected, root / Q8_NAME, root / (Q8_NAME + ".part")
    return (selected,)


def fish_gguf_removable(model_name: str | None = MODEL_GGUF) -> bool:
    try:
        return bool(_removal_paths(_root(), model_name))
    except OSError, TTSConfigurationError:
        return False


@contextmanager
def _locked() -> Iterator[Path]:
    if not is_windows_x64():
        raise TTSConfigurationError("Fish S2 Pro GGUF requires Windows x64.")
    root = _root()
    try:
        with exclusive_advisory_lock(root.parent / ".fish-gguf.lock"):
            yield root
    except AdvisoryLockBusyError as error:
        raise TTSConfigurationError("Fish GGUF setup is already running.") from error
    except (OSError, BadZipFile) as error:
        raise TTSConfigurationError(f"Fish GGUF setup failed. {error}") from error


def remove_fish_gguf(model_name: str | None = MODEL_GGUF) -> None:
    with _locked() as root:
        if paths := _removal_paths(root, model_name):
            directory, *downloads = paths
            for path in downloads:
                path.unlink(missing_ok=True)
            shutil.rmtree(directory)


def _transfer(
    stream: IO[bytes], cancellation: Cancellation, target: IO[bytes] | None = None
) -> str:
    digest = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        check_runtime_cancelled(cancellation)
        if target is not None:
            target.write(chunk)
        digest.update(chunk)
    return digest.hexdigest()


def _digest(path: Path, cancellation: Cancellation) -> str:
    with open_regular_binary(path) as stream:
        return _transfer(stream, cancellation)


def _require_space(root: Path, amount: int) -> None:
    if shutil.disk_usage(root).free < amount:
        raise TTSConfigurationError(
            f"Fish GGUF setup requires another {amount / 1e9:.1f} GB of free space."
        )


@dataclass(frozen=True)
class _Setup:
    cancellation: Cancellation
    progress: ProgressCallback | None
    asset_progress: Callable[[AssetProgress], None] | None
    allow_download: bool

    def report(
        self, message: str, done: int | None = None, total: int | None = None
    ) -> None:
        if self.asset_progress:
            phase = "downloading" if done is not None else "runtime"
            self.asset_progress(AssetProgress(phase, message, done, total))
        elif self.progress:
            self.progress(message)
        check_runtime_cancelled(self.cancellation)

    def download(
        self, path: Path, url: str, digest: str, size: int, working: int
    ) -> None:
        partial = path.with_suffix(path.suffix + ".part")
        if _alias(partial) or (
            partial.exists() and (not partial.is_file() or partial.stat().st_nlink != 1)
        ):
            raise TTSConfigurationError("Unsafe Fish GGUF partial download.")
        if _size(partial) == size and _digest(partial, self.cancellation) == digest:
            partial.replace(path)
            return
        if not self.allow_download:
            raise TTSConfigurationError(_INSTALL)
        if _size(partial) >= size:
            partial.unlink()
        _require_space(path.parent, size - _size(partial) + working)

        def report(_line: str) -> None:
            self.report(f"Downloading {path.name}...", _size(partial), size)

        report("")
        curl = Path(os.environ["SystemRoot"]) / "System32" / "curl.exe"
        run_runtime_command(
            [
                str(curl),
                "--disable",
                "--fail",
                "--location",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--retry",
                "3",
                "--continue-at",
                "-",
                "--max-filesize",
                str(size),
                "--output",
                str(partial),
                url,
            ],
            cancellation=self.cancellation,
            stderr_progress=report,
            timeout=24 * 3600,
        )
        self.report(f"Verifying {path.name}...")
        if _size(partial) != size or _digest(partial, self.cancellation) != digest:
            partial.unlink(missing_ok=True)
            raise TTSConfigurationError(f"Fish GGUF SHA-256 mismatch for {path.name}.")
        partial.replace(path)

    def source(
        self, path: Path, url: str, digest: str, size: int, *, conversion: bool = False
    ) -> Path:
        self.report(f"Verifying {path.name}...")
        if _size(path) == size and _digest(path, self.cancellation) == digest:
            return path
        probe = _probe_cache()
        if probe and _size(probe / path.name) == size:
            candidate = probe / path.name
            if conversion:
                if _digest(candidate, self.cancellation) == digest:
                    return candidate
            else:
                # Never run from logs or link installed files back into the probe.
                _require_space(path.parent, size)
                with TemporaryDirectory(dir=path.parent) as tmp:
                    copy = Path(tmp) / path.name
                    with open_regular_binary(candidate) as src, copy.open("xb") as dst:
                        valid = _transfer(src, self.cancellation, dst) == digest
                    if valid:
                        copy.replace(path)
                        return path
        working = Q4_BYTES.stop + 128 * 1024**2 if conversion else 0
        self.download(path, url, digest, size, working)
        return path


# These digests come only from the pinned ZIP contents. Never trust a disk
# manifest for native executables or their DLLs.
_runtime_hashes: dict[str, dict[str, str]] = {}


def _archive_files(
    path: Path, destination: Path | None, cancellation: Cancellation
) -> dict[str, str]:
    """Admit only the runtime files from the pinned release, excluding tools."""
    hashes = {}
    with open_regular_binary(path) as raw:
        # Use the very same file handle for admission and decompression.
        if _transfer(raw, cancellation) != ARCHIVES[path.name][0]:
            raise TTSConfigurationError(f"Fish GGUF SHA-256 mismatch for {path.name}.")
        raw.seek(0)
        with ZipFile(raw) as archive:
            for member in archive.infolist():
                name = member.filename
                spec = name == "model_specs/fish_audio.json"
                if not (
                    spec
                    or name in {SERVER, CONVERTER, "LICENSE"}
                    or name.lower().endswith(".dll")
                ):
                    continue
                if (
                    (not spec and "/" in name)
                    or "\\" in name
                    or ":" in name
                    or stat.S_ISLNK(member.external_attr >> 16)
                ):
                    raise TTSConfigurationError("Unsafe audio.cpp archive entry.")
                with archive.open(member) as source:
                    if destination is None:
                        hashes[name] = _transfer(source, cancellation)
                    else:
                        target = destination / name
                        target.parent.mkdir(exist_ok=True)
                        with target.open("xb") as output:
                            hashes[name] = _transfer(source, cancellation, output)
    return hashes


def _runtime_matches(root: Path, engine: Path, cancellation: Cancellation) -> bool:
    if not engine.is_dir():
        return False
    expected: dict[str, str] = {}
    for name, (digest, _) in ARCHIVES.items():
        if digest not in _runtime_hashes:
            _runtime_hashes[digest] = _archive_files(root / name, None, cancellation)
        expected.update(_runtime_hashes[digest])
    entries = set()
    for item in engine.rglob("*"):
        if _alias(item):
            raise TTSConfigurationError("Unsafe audio.cpp runtime file.")
        if item.is_file():
            entries.add(item.relative_to(engine).as_posix())
    return (
        SERVER in expected
        and CONVERTER in expected
        and entries == expected.keys()
        and all(
            _digest(engine / name, cancellation) == checksum
            for name, checksum in expected.items()
        )
    )


def _runtime(root: Path, engine: Path, setup: _Setup, *, install: bool) -> None:
    if _alias(engine):
        raise TTSConfigurationError("Unsafe Fish GGUF runtime directory.")
    for name, (digest, size) in ARCHIVES.items():
        path = root / name
        if install:
            setup.source(path, RELEASE + name, digest, size)
        elif _size(path) != size or (
            digest in _runtime_hashes and _digest(path, setup.cancellation) != digest
        ):
            raise TTSConfigurationError(_INSTALL)
    setup.report("Checking audio.cpp runtime...")
    if _runtime_matches(root, engine, setup.cancellation):
        return
    if not install:
        raise TTSConfigurationError(_INSTALL)
    setup.report("Installing audio.cpp and CUDA libraries...")
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "runtime"
        stage.mkdir()
        for name, (digest, _) in ARCHIVES.items():
            _runtime_hashes[digest] = _archive_files(
                root / name, stage, setup.cancellation
            )
        if not (stage / SERVER).is_file() or not (stage / CONVERTER).is_file():
            raise TTSConfigurationError("Incomplete audio.cpp archives.")
        if engine.exists():
            shutil.rmtree(engine)
        stage.replace(engine)


def _extract_sidecars(source: Path) -> None:
    """Read only the GGUFv3 metadata of the checksum-pinned Q8 file."""
    with open_regular_binary(source) as stream:

        def uint(size: int) -> int:
            return int.from_bytes(stream.read(size), "little")

        def string() -> str:
            return stream.read(uint(8)).decode("utf-8")

        def value(kind: int) -> object:
            if kind == 8:  # GGUF_TYPE_STRING
                return string()
            if kind == 9:  # GGUF_TYPE_ARRAY
                element, count = uint(4), uint(8)
                if element == 0:  # GGUF_TYPE_UINT8
                    return stream.read(count)
                return [value(element) for _ in range(count)]
            fmt = "<" + "BbHhIif?..Qqd"[kind]
            return struct.unpack(fmt, stream.read(struct.calcsize(fmt)))[0]

        if stream.read(4) != b"GGUF" or uint(4) != 3:
            raise ValueError("Expected GGUFv3")
        _tensors, fields = uint(8), uint(8)
        metadata = {string(): value(uint(4)) for _ in range(fields)}

    prefix = "audiocpp.embedded_files."
    names = cast(list[str], metadata[prefix + "names"])
    offsets = cast(list[int], metadata[prefix + "offsets"])
    data = cast(bytes, metadata[prefix + "data"])
    offsets.append(len(data))
    for name in SIDECARS:
        index = names.index(name)
        content = data[offsets[index] : offsets[index + 1]]
        json.loads(content)
        (source.parent / name).write_bytes(content)


def _valid_model(model: Path, cancellation: Cancellation) -> bool:
    if not _model_present(model):
        return False
    if model.name == Q8_NAME:
        return _digest(model, cancellation) == Q8_SHA
    return _digest(model, cancellation).encode("ascii") == read_regular_bytes(
        model.with_suffix(".sha256")
    )


@contextmanager
def _conversion_input(raw: Path, staging: Path, setup: _Setup) -> Iterator[Path]:
    source = staging / Q8_NAME
    try:
        source.hardlink_to(raw)
    except OSError:
        if raw.parent == staging.parent:
            raw.replace(source)
            try:
                yield source
            finally:
                source.replace(raw)
            return
        _require_space(staging, Q8_BYTES + Q4_BYTES.stop)
        with open_regular_binary(raw) as src, source.open("xb") as dst:
            if _transfer(src, setup.cancellation, dst) != Q8_SHA:
                raise TTSConfigurationError(
                    "Fish Q8 source checksum changed."
                ) from None
    yield source


def _convert(paths: FishGgufPaths, setup: _Setup) -> None:
    model = paths.model
    root = model.parent.parent
    _require_space(root, Q4_BYTES.stop + 128 * 1024**2)
    raw = _paths(root, MODEL_GGUF_Q8).model
    if not _valid_model(raw, setup.cancellation):
        raw = setup.source(root / Q8_NAME, Q8_URL, Q8_SHA, Q8_BYTES, conversion=True)
    setup.report("Converting Fish Q8_0 to Q4_K. This can take several minutes...")
    with TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp)
        with _conversion_input(raw, staging, setup) as source:
            _extract_sidecars(source)
            result = staging / "result.gguf"
            args = [
                str(paths.server.with_name(CONVERTER)),
                "--root",
                str(staging),
                "--input",
                str(source),
                "--output",
                str(result),
                "--type",
                "q4_k",
                "--family",
                "fish_audio",
            ]
            for pattern in KEEP_ORIGINAL:
                args.extend(["--keep-type", f"{pattern}=orig"])
            for name in SIDECARS:
                args.extend(["--sidecar", f"{name}={name}"])
            args.extend(["--allow-missing-model-spec", "--overwrite"])
            run_runtime_command(args, cwd=staging, cancellation=setup.cancellation)
        setup.report("Verifying converted Fish Q4_K...")
        if _size(result) not in Q4_BYTES:
            raise TTSConfigurationError("Unexpected Fish Q4_K output size.")
        with open_regular_binary(result) as stream:
            if stream.read(8) != b"GGUF\x03\x00\x00\x00":
                raise TTSConfigurationError("Expected a GGUFv3 Fish Q4_K model.")
        signature = _digest(result, setup.cancellation)
        check_runtime_cancelled(setup.cancellation)
        result.replace(model)
        atomic_write_bytes(model.with_suffix(".sha256"), signature.encode("ascii"))
    if raw.parent == root:
        raw.unlink()


def fish_gguf_paths(
    model_name: str | None = MODEL_GGUF, *, cancellation: Cancellation = None
) -> FishGgufPaths:
    """Verify an installed runtime and model without installing or downloading."""
    check_runtime_cancelled(cancellation)
    with _locked() as root:
        paths = _paths(root, model_name)
        if not _valid_model(paths.model, cancellation):
            raise TTSConfigurationError(_INSTALL)
        _runtime(
            root,
            paths.server.parent,
            _Setup(cancellation, None, None, False),
            install=False,
        )
        return paths


def ensure_fish_gguf(
    model_name: str | None = MODEL_GGUF,
    *,
    cancellation: Cancellation = None,
    progress: ProgressCallback | None = None,
    asset_progress: Callable[[AssetProgress], None] | None = None,
    allow_download: bool = False,
) -> FishGgufPaths:
    setup = _Setup(cancellation, progress, asset_progress, allow_download)
    setup.report("Checking Fish S2 Pro GGUF...")
    with _locked() as root:
        paths = _paths(root, model_name)
        q8 = _is_q8(model_name)
        if _alias(paths.model.parent):
            raise TTSConfigurationError("Unsafe Fish GGUF model directory.")
        if not root.exists() and allow_download:
            required = fish_gguf_required_bytes(model_name)
            probe = _probe_cache()
            if not q8 and probe and _size(probe / Q8_NAME) == Q8_BYTES:
                # Conversion can read the probe in place. Installed files need copies.
                required -= Q8_BYTES
            _require_space(root.parent, required)
        paths.model.parent.mkdir(parents=True, exist_ok=True)
        _runtime(root, paths.server.parent, setup, install=True)
        setup.report(f"Checking Fish {'Q8_0' if q8 else 'Q4_K'} weights...")
        if not _valid_model(paths.model, cancellation):
            if q8:
                # The original GGUF already embeds its own config and tokenizer.
                raw = setup.source(root / Q8_NAME, Q8_URL, Q8_SHA, Q8_BYTES)
                check_runtime_cancelled(cancellation)
                raw.replace(paths.model)
            else:
                _convert(paths, setup)
        setup.report("Fish S2 Pro GGUF is ready.")
        return paths
