import os
import struct
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Any
from unittest.mock import patch
from zipfile import ZipFile

from vntts import fish_gguf_installation as fish
from vntts.document_identity import sha256_file
from vntts.huggingface_assets import AssetProgress
from vntts.runtime_preparation import RuntimePreparationCancelled, run_runtime_command
from vntts.services.tts_engine import TTSConfigurationError

FILES = {
    "tokenizer.json": b'{"tokenizer":true}',
    "config.json": b'{"config":true}',
    "special_tokens_map.json": b"{}",
    "tokenizer_config.json": b'{"version":1}',
}


def _gguf() -> bytes:
    def string(value: str) -> bytes:
        return struct.pack("<Q", len(value)) + value.encode()

    def array(key: str, kind: int, count: int, data: bytes) -> bytes:
        name = string("audiocpp.embedded_files." + key)
        return name + struct.pack("<IIQ", 9, kind, count) + data

    embedded = {"unused.txt": b"ignored", **FILES}
    offsets = bytearray()
    data = b""
    for content in embedded.values():
        offsets.extend(struct.pack("<Q", len(data)))
        data += content
    return (
        struct.pack("<4sIQQ", b"GGUF", 3, 0, 4)
        + string("general.alignment")
        + struct.pack("<II", 4, 32)
        + array("names", 8, len(embedded), b"".join(map(string, embedded)))
        + array("offsets", 10, len(embedded), bytes(offsets))
        + array("data", 0, len(data), data)
    )


Q4 = b"GGUF\x03\x00\x00\x00mixed"


class FishGgufInstallationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.home = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.cache = self.home / "logs/fish-gguf/cache"
        self.cache.mkdir(parents=True)
        self.enterContext(patch.object(fish, "is_windows_x64", return_value=True))
        self.enterContext(
            patch.object(fish, "get_local_data_directory", return_value=self.home)
        )
        self.enterContext(patch.object(fish, "_probe_cache", return_value=self.cache))
        self.enterContext(
            patch.dict(
                os.environ, SystemRoot=os.environ.get("SystemRoot", str(self.home))
            )
        )
        self.disk_usage = self.enterContext(patch.object(fish.shutil, "disk_usage"))
        self.disk_usage.return_value.free = fish.REQUIRED_BYTES
        self.command = self.enterContext(
            patch.object(fish, "run_runtime_command", side_effect=self.convert)
        )
        self.engine = self.cache / "runtime.zip"
        cuda = self.cache / "cuda.zip"
        with ZipFile(self.engine, "w") as archive:
            archive.writestr(fish.SERVER, b"server")
            archive.writestr(fish.CONVERTER, b"converter")
            archive.writestr("model_specs/fish_audio.json", b"{}")
            archive.writestr("tools/unrelated.py", b"")
        with ZipFile(cuda, "w") as archive:
            archive.writestr("cuda.dll", b"verified")
        self.raw = self.cache / fish.Q8_NAME
        self.raw.write_bytes(_gguf())
        (self.cache / "tokenizer.json").write_bytes(b"unrelated tokenizer")
        (self.cache / "cuda.dll").write_bytes(b"untrusted")
        model = self.cache / "fish-q4.gguf"
        model.write_bytes(Q4[:-1] + b"X")
        model.with_suffix(".sha256").write_text(sha256_file(model), encoding="ascii")
        self.archives = {
            p.name: (sha256_file(p), p.stat().st_size) for p in (self.engine, cuda)
        }
        self.enterContext(patch.object(fish, "ARCHIVES", self.archives))
        self.enterContext(patch.object(fish, "Q8_SHA", sha256_file(self.raw)))
        self.enterContext(patch.object(fish, "Q8_BYTES", self.raw.stat().st_size))
        self.enterContext(patch.object(fish, "Q4_BYTES", range(len(Q4), len(Q4) + 1)))
        self.root = fish._root()

    def convert(self, args: list[str], *, cwd: Path, **options: Any) -> bytes:
        def values(flag: str) -> list[str]:
            return [args[i + 1] for i, arg in enumerate(args) if arg == flag]

        self.assertEqual(Path(args[0]).read_bytes(), b"converter")
        self.assertEqual(Path(args[0]).with_name("cuda.dll").read_bytes(), b"verified")
        self.assertTrue(Path(args[0]).is_relative_to(self.root))
        self.assertEqual(cwd.parent, self.root)
        self.assertEqual(values("--root"), [str(cwd)])
        self.assertEqual(values("--input"), [str(cwd / fish.Q8_NAME)])
        self.assertEqual((cwd / fish.Q8_NAME).read_bytes(), _gguf())
        self.assertEqual({p.name for p in cwd.iterdir()}, {fish.Q8_NAME, *FILES})
        for name, content in FILES.items():
            self.assertEqual((cwd / name).read_bytes(), content)
        self.assertCountEqual(values("--sidecar"), [f"{n}={n}" for n in FILES])
        self.assertEqual(values("--type"), ["q4_k"])
        self.assertEqual(values("--family"), ["fish_audio"])
        self.assertCountEqual(
            values("--keep-type"),
            [
                "model_weights/fast_*=orig",
                "model_weights/codebook_embeddings*=orig",
                "model_weights/embeddings*=orig",
                "model_weights/norm*=orig",
                "codec_weights*=orig",
            ],
        )
        Path(values("--output")[0]).write_bytes(Q4)
        return b""

    def test_isolated_conversion_from_probe_and_independent_removal(self) -> None:
        self.assertFalse(fish.fish_gguf_ready())
        self.assertEqual(fish.fish_gguf_assets_size().remaining_bytes, 0)
        updates: list[AssetProgress] = []
        paths = fish.ensure_fish_gguf(asset_progress=updates.append)
        self.assertTrue(any("Converting" in event.asset for event in updates))
        self.assertFalse(self.command.call_args.kwargs["cwd"].exists())
        self.assertEqual(paths.server.read_bytes(), b"server")
        self.assertFalse((paths.server.parent / "tools").exists())
        self.assertEqual(paths.model.read_bytes(), Q4)
        self.assertTrue(fish.fish_gguf_ready())
        with (
            patch.object(fish, "_probe_cache", return_value=None),
            patch.object(fish, "_runtime_hashes", {}),
        ):
            self.assertEqual(fish.fish_gguf_paths(), paths)
            self.assertEqual(fish.ensure_fish_gguf(), paths)
            self.assertEqual(fish.fish_gguf_assets_size().remaining_bytes, 0)
        self.command.assert_called_once()
        mlx = self.root.parent / "huggingface/hub/model.safetensors"
        mlx.parent.mkdir(parents=True)
        mlx.write_bytes(b"mlx")
        self.assertTrue(fish.fish_gguf_removable())
        fish.remove_fish_gguf()
        self.assertFalse(fish.fish_gguf_removable())
        self.assertFalse(self.root.exists())
        self.assertEqual(mlx.read_bytes(), b"mlx")
        self.assertEqual(self.raw.read_bytes(), _gguf())
        self.assertTrue(self.engine.exists())

    def test_corrupt_probe_never_executes_or_downloads_implicitly(self) -> None:
        self.engine.write_bytes(bytes(self.engine.stat().st_size))
        with self.assertRaises(TTSConfigurationError):
            fish.ensure_fish_gguf()
        self.command.assert_not_called()
        self.assertFalse(fish.fish_gguf_ready())

    def test_check_free_space_before_starting_a_fresh_download(self) -> None:
        self.disk_usage.return_value.free = fish.REQUIRED_BYTES - 1
        with (
            patch.object(fish, "_probe_cache", return_value=None),
            self.assertRaisesRegex(TTSConfigurationError, "free space"),
        ):
            fish.ensure_fish_gguf(allow_download=True)
        self.command.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_archive_replaced_after_copy_is_rejected_before_extraction(self) -> None:
        def tamper(message: str) -> None:
            if message.startswith("Installing audio.cpp"):
                with ZipFile(self.root / self.engine.name, "w") as archive:
                    archive.writestr(fish.CONVERTER, b"tampered")
                    archive.writestr(fish.SERVER, b"tampered")

        with self.assertRaisesRegex(TTSConfigurationError, "SHA-256"):
            fish.ensure_fish_gguf(progress=tamper)
        self.command.assert_not_called()
        self.assertFalse(fish._paths(self.root).server.exists())

    def test_repair_tampered_runtime_and_model(self) -> None:
        paths = fish.ensure_fish_gguf()
        dll = paths.server.with_name("cuda.dll")
        dll.write_bytes(b"tampered")
        with self.assertRaises(TTSConfigurationError):
            fish.fish_gguf_paths()
        fish.ensure_fish_gguf()
        self.assertEqual(dll.read_bytes(), b"verified")
        extra = paths.server.with_name("extra.dll")
        extra.write_bytes(b"untrusted")
        with self.assertRaises(TTSConfigurationError):
            fish.fish_gguf_paths()
        fish.ensure_fish_gguf()
        self.assertFalse(extra.exists())
        self.command.assert_called_once()
        paths.model.write_bytes(bytes(len(Q4)))
        with self.assertRaises(TTSConfigurationError):
            fish.fish_gguf_paths()
        with patch.object(Path, "hardlink_to", side_effect=OSError):
            fish.ensure_fish_gguf()
        self.assertEqual(paths.model.read_bytes(), Q4)
        self.assertEqual(self.command.call_count, 2)

    def test_converter_failure_and_cancellation_do_not_publish(self) -> None:
        cancel = Event()

        def stop(args: list[str], **kwargs: Any) -> None:
            self.convert(args, **kwargs)
            self.assertIs(kwargs["cancellation"], cancel)
            cancel.set()

        self.command.side_effect = stop
        with self.assertRaises(RuntimePreparationCancelled):
            fish.ensure_fish_gguf(cancellation=cancel)
        self.assertFalse(self.command.call_args.kwargs["cwd"].exists())
        self.assertFalse(fish.fish_gguf_ready())
        self.command.side_effect = self.convert
        with (
            patch.object(fish, "Q4_BYTES", range(1, 2)),
            self.assertRaisesRegex(TTSConfigurationError, "size"),
        ):
            fish.ensure_fish_gguf()
        self.assertFalse(fish._paths(self.root).model.exists())

    def test_download_resumes_verifies_and_discards_managed_q8(self) -> None:
        self.raw.unlink()
        partial = self.root / (fish.Q8_NAME + ".part")
        updates: list[AssetProgress] = []

        def resume(args: list[str], **kwargs: Any) -> bytes:
            if not args[0].endswith("curl.exe"):
                return self.convert(args, **kwargs)
            self.assertEqual(args[args.index("--output") + 1], str(partial))
            self.assertEqual(args[args.index("--continue-at") + 1], "-")
            if not partial.exists():
                partial.write_bytes(_gguf()[:8])
                kwargs["stderr_progress"]("progress")
                raise RuntimePreparationCancelled()
            self.assertEqual(partial.read_bytes(), _gguf()[:8])
            with partial.open("ab") as output:
                output.write(_gguf()[8:])
            return b""

        self.command.side_effect = resume
        with self.assertRaises(RuntimePreparationCancelled):
            fish.ensure_fish_gguf(allow_download=True, asset_progress=updates.append)
        self.assertEqual(updates[-1].completed_bytes, 8)
        self.assertEqual(fish.fish_gguf_assets_size().remaining_bytes, len(_gguf()) - 8)
        with patch.object(Path, "hardlink_to", side_effect=OSError):
            paths = fish.ensure_fish_gguf(allow_download=True)
        self.assertEqual(paths.model.read_bytes(), Q4)
        self.assertFalse(partial.exists())
        self.assertFalse((self.root / fish.Q8_NAME).exists())

    def test_bad_download_never_reaches_converter(self) -> None:
        self.raw.write_bytes(bytes(len(_gguf())))

        def corrupt(args: list[str], **kwargs: Any) -> None:
            Path(args[args.index("--output") + 1]).write_bytes(self.raw.read_bytes())

        self.command.side_effect = corrupt
        with self.assertRaisesRegex(TTSConfigurationError, "SHA-256"):
            fish.ensure_fish_gguf(allow_download=True)
        self.command.assert_called_once()
        self.assertFalse((self.root / fish.Q8_NAME).exists())

    def test_alias_does_not_redirect_install_or_removal(self) -> None:
        self.root.parent.mkdir()
        try:
            self.root.symlink_to(self.cache, target_is_directory=True)
        except OSError as error:
            self.skipTest(str(error))
        self.assertFalse(fish.fish_gguf_removable())
        with self.assertRaises(TTSConfigurationError):
            fish.remove_fish_gguf()
        with self.assertRaises(TTSConfigurationError):
            fish.ensure_fish_gguf()
        self.assertTrue(self.engine.exists())
        self.command.assert_not_called()

    def test_conversion_process_has_a_private_working_directory_and_stops(self) -> None:
        marker = self.home / "started"
        with self.assertRaises(RuntimePreparationCancelled):
            run_runtime_command(
                [
                    sys.executable,
                    "-c",
                    "import pathlib,time; pathlib.Path('started').touch(); time.sleep(20)",
                ],
                cwd=self.home,
                cancellation=marker.exists,
                timeout=5,
            )
        self.assertTrue(marker.exists())
