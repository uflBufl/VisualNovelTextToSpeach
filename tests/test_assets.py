import hashlib
import io
import json
import os
import shutil
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler

import vntts.asset_integrity as asset_integrity
import vntts.assets as assets
import vntts.authoring.advisory_lock as advisory_lock
import vntts.model_assets as model_assets
import vntts.voice_packs as voice_packs
from tests.regular_file_fixtures import swap_at_acquisition
from tests.symlink_support import symlink_or_skip
from vntts.assets import (
    ModelAsset,
    ModelAssetManager,
    ModelDownloadCancelled,
    ModelIntegrityError,
    VoicePackManager,
)
from vntts.document_identity import file_sha256
from vntts.speech.backends.coqui.models import COQUI_MODEL_SOURCES
from vntts.voice_packs import VoiceReplacementRequired
from vntts.voices import CharacterVoiceRegistry, VoiceManifestError


class MemoryResponse:
    def __init__(self, data, *, status=200, headers=None):
        self.data = data
        self.position = 0
        self.status = status
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def getcode(self):
        return self.status

    def read(self, size):
        chunk = self.data[self.position : self.position + size]
        self.position += len(chunk)
        return chunk


class MemoryOpener:
    def __init__(self, files):
        self.files = files
        self.requests = []

    def __call__(self, request, timeout):
        self.requests.append(request)
        data = self.files[request.full_url]
        if request.get_method() == "HEAD":
            return MemoryResponse(b"", headers={"Content-Length": str(len(data))})
        range_header = request.get_header("Range")
        if range_header:
            start = int(range_header.removeprefix("bytes=").removesuffix("-"))
            return MemoryResponse(
                data[start:],
                status=206,
                headers={
                    "Content-Length": str(len(data) - start),
                    "Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}",
                },
            )
        return MemoryResponse(
            data,
            headers={"Content-Length": str(len(data))},
        )


class CoquiCatalogTest(unittest.TestCase):
    def test_all_supported_models_have_pinned_offline_downloads(self):
        for name, source in COQUI_MODEL_SOURCES.items():
            with self.subTest(model=name), TemporaryDirectory() as directory:
                asset = model_assets.load_coqui_model_asset(name)
                self.assertRegex(source.revision, r"^[a-f0-9]{40}$")
                self.assertEqual(len(asset.urls), len(source.files))
                self.assertIsNone(asset.expected_hash)
                for url, filename in zip(asset.urls, source.files, strict=True):
                    self.assertEqual(
                        url,
                        f"https://huggingface.co/{source.repo_id}/resolve/"
                        f"{source.revision}/{filename}",
                    )
                opener = MemoryOpener({url: url.encode() for url in asset.urls})
                manager = ModelAssetManager(directory, opener=opener)
                legacy = manager.coqui_cache_root / name.replace("/", "--")
                legacy.mkdir(parents=True)
                (legacy / "model.pth").write_bytes(b"old verified checkpoint")
                (legacy / asset_integrity.asset_manifest_name).write_bytes(b"old proof")
                voice = legacy / "voices" / "cloned.pth"
                voice.parent.mkdir()
                voice.write_bytes(b"old cloned voice")
                path = manager.download(name)
                self.assertNotEqual(path, legacy)
                self.assertIn(source.revision, path.name)
                self.assertIn(source.repo_id.split("/")[-1], path.name)
                requests = len(opener.requests)
                self.assertEqual(manager.validate(name), path)
                self.assertEqual(manager.download(name), path)
                self.assertEqual(len(opener.requests), requests)
                self.assertEqual(
                    (legacy / "model.pth").read_bytes(), b"old verified checkpoint"
                )
                self.assertEqual(
                    (legacy / asset_integrity.asset_manifest_name).read_bytes(),
                    b"old proof",
                )
                self.assertEqual(voice.read_bytes(), b"old cloned voice")


class ModelAssetManagerTest(unittest.TestCase):
    def test_huggingface_file_requests_use_optional_auth_for_head_and_get(self):
        url = "https://huggingface.co/example/model/resolve/main/model.pth"
        for token in (False, "test-credential"):
            with (
                self.subTest(authenticated=bool(token)),
                TemporaryDirectory() as directory,
                patch("vntts.huggingface_auth.hub_download_token", return_value=token),
            ):
                opener = MemoryOpener({url: b"model"})
                manager = ModelAssetManager(directory, opener=opener)
                asset = ModelAsset("example/model", (url,))
                path = manager.download(asset.name, asset=asset)
                self.assertEqual((path / "model.pth").read_bytes(), b"model")
                self.assertEqual(
                    [request.get_method() for request in opener.requests],
                    ["HEAD", "GET"],
                )
                for request in opener.requests:
                    self.assertEqual(
                        request.get_header("Authorization"),
                        f"Bearer {token}" if token else None,
                    )

    def test_other_download_urls_never_consult_huggingface_credentials(self):
        for url in (
            "https://example.test/example/model/resolve/main/model.pth",
            "https://huggingface.co.example.test/example/model/resolve/main/model.pth",
            "https://huggingface.co@elsewhere.test/example/model/resolve/main/model.pth",
            "https://user@huggingface.co/example/model/resolve/main/model.pth",
            "https://huggingface.co:444/example/model/resolve/main/model.pth",
            "http://huggingface.co/example/model/resolve/main/model.pth",
            "https://huggingface.co/api/models/example/model",
        ):
            with (
                self.subTest(url=url),
                patch("vntts.huggingface_auth.hub_download_token") as token,
            ):
                request = model_assets.model_download_request(url, headers={})
                self.assertFalse(request.has_header("Authorization"))
                token.assert_not_called()

    def test_huggingface_credentials_are_not_forwarded_on_redirect(self):
        with patch(
            "vntts.huggingface_auth.hub_download_token",
            return_value="test-credential",
        ):
            request = model_assets.model_download_request(
                "https://huggingface.co/example/model/resolve/main/model.pth",
                headers={"Range": "bytes=12-"},
            )
        self.assertEqual(request.get_header("Authorization"), "Bearer test-credential")
        for target in (
            "https://cdn.example.test/model.pth?signature=example",
            "http://huggingface.co/example/model/resolve/main/model.pth",
            "https://huggingface.co/api/resolve-cache/example/model.pth",
        ):
            with self.subTest(target=target):
                redirected = HTTPRedirectHandler().redirect_request(
                    request, None, 302, "Found", {}, target
                )
                self.assertFalse(redirected.has_header("Authorization"))
                self.assertEqual(redirected.get_header("Range"), "bytes=12-")

    def test_publisher_sha256_rejects_bad_download_and_retry_replaces_it(self):
        url = "https://models.invalid/model.onnx"
        good = b"good model"
        checksum = hashlib.sha256(good).hexdigest()
        asset = ModelAsset("pinned", (url,), sha256={"model.onnx": checksum})
        opener = MemoryOpener({url: b"evil model"})
        with TemporaryDirectory() as directory:
            manager = ModelAssetManager(directory, opener=opener)
            with self.assertRaisesRegex(ModelIntegrityError, "publisher catalog"):
                manager.download(asset.name, asset=asset)
            path = manager.model_path(asset.name)
            self.assertFalse((path / asset_integrity.asset_manifest_name).exists())
            opener.files[url] = good
            self.assertEqual(manager.download(asset.name, asset=asset), path)
            self.assertEqual((path / "model.onnx").read_bytes(), good)
            get_requests = [r for r in opener.requests if r.get_method() == "GET"]
            self.assertEqual(len(get_requests), 2)

    def test_cache_lookup_is_read_only_and_verifies_actual_bytes(self):
        url = "https://models.invalid/model.onnx"
        good = b"good model"
        checksum = hashlib.sha256(good).hexdigest()
        asset = ModelAsset("pinned", (url,), sha256={"model.onnx": checksum})
        opener = MemoryOpener({url: good})
        with TemporaryDirectory() as directory:
            manager = ModelAssetManager(directory, opener=opener)
            with self.assertRaises(ModelIntegrityError):
                manager.cached_path(asset.name, asset=asset)
            self.assertFalse(
                manager.storage_root.exists() and any(manager.storage_root.iterdir())
            )
            unverified = manager.model_path(asset.name)
            unverified.mkdir(parents=True)
            (unverified / "model.onnx").write_bytes(good)
            with self.assertRaises(ModelIntegrityError):
                manager.cached_path(asset.name, asset=asset)
            self.assertFalse(
                (unverified / asset_integrity.asset_manifest_name).exists()
            )
            self.assertFalse(opener.requests)
            path = manager.download(asset.name, asset=asset)
            self.assertFalse(opener.requests)
            self.assertTrue((path / asset_integrity.asset_manifest_name).is_file())
            self.assertEqual(manager.cached_path(asset.name, asset=asset), path)
            (path / "model.onnx").write_bytes(b"evil model")
            with self.assertRaisesRegex(ModelIntegrityError, "checksum failed"):
                manager.cached_path(asset.name, asset=asset)
            self.assertFalse(opener.requests)

    def test_publisher_sha256_rejects_old_self_verified_cache(self):
        url = "https://models.invalid/model.onnx"
        good = b"good model"
        unpinned = ModelAsset("pinned", (url,))
        pinned = ModelAsset(
            unpinned.name,
            (url,),
            sha256={"model.onnx": hashlib.sha256(good).hexdigest()},
        )
        opener = MemoryOpener({url: b"evil model"})
        with TemporaryDirectory() as directory:
            manager = ModelAssetManager(directory, opener=opener)
            manager.download(unpinned.name, asset=unpinned)
            with self.assertRaisesRegex(ModelIntegrityError, "publisher catalog"):
                manager.cached_path(pinned.name, asset=pinned)
            opener.files[url] = good
            path = manager.download(pinned.name, asset=pinned)
            self.assertEqual((path / "model.onnx").read_bytes(), good)

    def test_pinned_asset_accepts_valid_legacy_manifest_without_network_or_rewrite(
        self,
    ):
        url = "https://models.invalid/model.onnx"
        good = b"good model"
        asset = ModelAsset("pinned", (url,))
        pinned = ModelAsset(
            asset.name, (url,), sha256={"model.onnx": hashlib.sha256(good).hexdigest()}
        )
        opener = MemoryOpener({url: good})
        with TemporaryDirectory() as directory:
            manager = ModelAssetManager(directory, opener=opener)
            path = manager.download(asset.name, asset=asset)
            manifest = path / asset_integrity.asset_manifest_name
            original = manifest.read_bytes()
            opener.requests.clear()
            self.assertEqual(manager.cached_path(pinned.name, asset=pinned), path)
            self.assertEqual(manager.download(pinned.name, asset=pinned), path)
            self.assertFalse(opener.requests)
            self.assertEqual(manifest.read_bytes(), original)

    def test_zero_offset_partial_response_requires_complete_range_and_body(self):
        url = "https://models.invalid/model.bin"
        asset = ModelAsset("zero-offset", (url,))
        for advertised, (content_range, message), prior_partial in product(
            (None, 6),
            (
                (None, "invalid resume range"),
                ("bytes 2-5/6", "invalid resume range"),
                ("bytes 0-3/6", "invalid resume range"),
                ("bytes 0-5/6", "wrong size"),
            ),
            (None, b""),
        ):
            with (
                self.subTest(
                    advertised=advertised,
                    content_range=content_range,
                    prior_partial=prior_partial,
                ),
                TemporaryDirectory() as directory,
            ):
                requests = []

                def opener(request, timeout):
                    requests.append(request)
                    if request.get_method() == "HEAD":
                        if advertised is None:
                            raise OSError("HEAD unavailable")
                        return MemoryResponse(
                            b"", headers={"Content-Length": str(advertised)}
                        )
                    headers = {"Content-Length": "4"}
                    if content_range is not None:
                        headers["Content-Range"] = content_range
                    return MemoryResponse(b"cdef", status=206, headers=headers)

                manager = ModelAssetManager(directory, opener=opener)
                model = manager.model_path(asset.name)
                model.mkdir(parents=True)
                output = model / "model.bin"
                checksum = model / assets.asset_manifest_name
                output.write_bytes(b"previous model")
                checksum.write_bytes(b"invalid prior checksum")
                partial = model / "model.bin.part"
                if prior_partial is not None:
                    partial.write_bytes(prior_partial)
                with self.assertRaisesRegex(ModelIntegrityError, message):
                    manager.download(asset.name, asset=asset)
                self.assertIsNone(requests[-1].get_header("Range"))
                self.assertEqual(output.read_bytes(), b"previous model")
                self.assertEqual(checksum.read_bytes(), b"invalid prior checksum")
                if message == "wrong size":
                    self.assertEqual(partial.read_bytes(), b"cdef")
                elif prior_partial is None:
                    self.assertFalse(partial.exists())
                else:
                    self.assertEqual(partial.read_bytes(), prior_partial)
                self.assertFalse(manager.is_ready(asset.name, asset=asset))

    def test_complete_zero_offset_partial_response_restarts_without_appending(self):
        url = "https://models.invalid/model.bin"
        asset = ModelAsset("zero-offset", (url,))
        for advertised, prior_partial in (
            (None, None),
            (None, b""),
            (6, None),
            (6, b""),
            (6, b"oversized prior partial"),
        ):
            with (
                self.subTest(advertised=advertised, prior_partial=prior_partial),
                TemporaryDirectory() as directory,
            ):
                requests = []

                def opener(request, timeout):
                    requests.append(request)
                    if request.get_method() == "HEAD":
                        if advertised is None:
                            raise OSError("HEAD unavailable")
                        return MemoryResponse(
                            b"", headers={"Content-Length": str(advertised)}
                        )
                    return MemoryResponse(
                        b"abcdef",
                        status=206,
                        headers={"Content-Length": "6", "Content-Range": "bytes 0-5/6"},
                    )

                manager = ModelAssetManager(directory, opener=opener)
                model = manager.model_path(asset.name)
                model.mkdir(parents=True)
                partial = model / "model.bin.part"
                if prior_partial is not None:
                    partial.write_bytes(prior_partial)
                manager.download(asset.name, asset=asset)
                self.assertIsNone(requests[-1].get_header("Range"))
                self.assertEqual((model / "model.bin").read_bytes(), b"abcdef")
                self.assertFalse(partial.exists())
                self.assertTrue(manager.is_ready(asset.name, asset=asset))

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_publisher_checksum_rejects_fifo_swap_and_recovers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "hash.md5"
            payload = b"publisher\r\n"
            path.write_bytes(payload)
            asset = ModelAsset("test", (), expected_hash="publisher")
            with (
                swap_at_acquisition(self, {"path": path, "armed": True}),
                self.assertRaisesRegex(OSError, "regular file"),
            ):
                ModelAssetManager._validate_upstream_hash(root, asset)
            self.assertIsNone(ModelAssetManager._validate_upstream_hash(root, asset))
            self.assertEqual(path.read_bytes(), payload)

    def test_deep_optional_json_returns_default_without_rewriting(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "cache.json"
            payload = b"[0]"
            path.write_bytes(payload)
            default = object()
            with patch(
                "vntts.json_types.json.loads",
                side_effect=RecursionError("native parser limit"),
            ) as decode:
                self.assertIs(assets.read_json(path, default), default)
            decode.assert_called_once_with(payload)
            self.assertEqual(path.read_bytes(), payload)

    def test_checksum_manifest_rejects_model_url_without_filename(self):
        asset = ModelAsset("empty", ("https://example.invalid/",))
        with self.assertRaisesRegex(ModelIntegrityError, "no filename"):
            ModelAssetManager._validate_checksum_manifest(
                {"version": 1, "model": "empty", "files": {"": {}}},
                "empty",
                asset,
            )

        with TemporaryDirectory() as temporary_directory:
            manager = ModelAssetManager(temporary_directory)
            with patch.object(manager, "_content_length", side_effect=AssertionError):
                with self.assertRaisesRegex(ModelIntegrityError, "no filename"):
                    manager.download("empty", asset=asset)

    def test_rejects_model_urls_with_same_filename_before_download(self):
        asset = ModelAsset(
            "duplicate",
            (
                "https://models.invalid/first/model.pth",
                "https://models.invalid/second/model.pth",
            ),
        )
        opener = MemoryOpener({url: b"weights" for url in asset.urls})
        with TemporaryDirectory() as temporary_directory:
            manager = ModelAssetManager(temporary_directory, opener=opener)
            with self.assertRaisesRegex(ModelIntegrityError, "same filename"):
                manager.download(asset.name, asset=asset)
            self.assertEqual(opener.requests, [])
            with self.assertRaisesRegex(ModelIntegrityError, "same filename"):
                manager._validate_checksum_manifest(
                    {"version": 1, "model": asset.name, "files": {"model.pth": {}}},
                    asset.name,
                    asset,
                )

    def test_rejects_colliding_model_storage_names_before_io(self):
        for names in (
            ("vntts-asset.json",),
            ("VNTTS-ASSET.JSON",),
            ("weights.bin", "Weights.bin"),
            ("weights.bin.part", "weights.bin"),
            ("weights.bin", "WEIGHTS.BIN.PART"),
        ):
            with self.subTest(names=names), TemporaryDirectory() as directory:
                asset = ModelAsset(
                    "collision",
                    tuple("https://models.invalid/" + name for name in names),
                )
                opener = MemoryOpener({url: b"data" for url in asset.urls})
                manager = ModelAssetManager(directory, opener=opener)
                with self.assertRaises(ModelIntegrityError):
                    manager.download(asset.name, asset=asset)
                self.assertEqual(opener.requests, [])
                self.assertFalse(manager.model_path(asset.name).exists())

    def test_colliding_inventory_validation_preserves_existing_files(self):
        asset = ModelAsset(
            "collision",
            (
                "https://models.invalid/weights.bin",
                "https://models.invalid/weights.bin.part",
            ),
        )
        for managed in (False, True):
            with self.subTest(managed=managed), TemporaryDirectory() as directory:
                opener = MemoryOpener({url: b"replacement" for url in asset.urls})
                manager = ModelAssetManager(directory, opener=opener)
                model = manager.model_path(asset.name)
                model.mkdir(parents=True)
                for name in ("weights.bin", "weights.bin.part"):
                    (model / name).write_bytes(b"original")
                manifest_path = model / assets.asset_manifest_name
                if managed:
                    manifest_path.write_text(
                        json.dumps(
                            {
                                "version": 1,
                                "model": asset.name,
                                "files": {
                                    name: {
                                        "size": 8,
                                        "sha256": hashlib.sha256(
                                            (model / name).read_bytes()
                                        ).hexdigest(),
                                    }
                                    for name in ("weights.bin", "weights.bin.part")
                                },
                            }
                        )
                    )
                before = manifest_path.read_bytes() if managed else None
                with self.assertRaises(ModelIntegrityError):
                    manager.download(asset.name, asset=asset)
                with self.assertRaises(ModelIntegrityError):
                    manager.validate(asset.name, asset=asset)
                self.assertEqual(opener.requests, [])
                after = manifest_path.read_bytes() if manifest_path.exists() else None
                self.assertEqual(after, before)
                for name in ("weights.bin", "weights.bin.part"):
                    self.assertEqual((model / name).read_bytes(), b"original")

    def test_standalone_part_filename_is_valid_and_keeps_source_case(self):
        asset = ModelAsset("standalone", ("https://models.invalid/Weights.bin.part",))
        opener = MemoryOpener({asset.urls[0]: b"weights"})
        with TemporaryDirectory() as directory:
            manager = ModelAssetManager(directory, opener=opener)
            model = manager.download(asset.name, asset=asset)
            self.assertEqual((model / "Weights.bin.part").read_bytes(), b"weights")
            self.assertFalse((model / "Weights.bin.part.part").exists())
            self.assertEqual(manager.validate(asset.name, asset=asset), model)

    def test_model_directory_names_cannot_escape_flat_cache(self):
        for name in (
            "",
            ".",
            "..",
            "nested\\model",
            "C:\\model",
            "C:model",
            ".. ",
            "model.",
            " model",
            "NUL",
        ):
            with self.subTest(name=name), TemporaryDirectory() as directory:
                asset = ModelAsset(name, ("https://models.invalid/weights.bin",))
                opener = MemoryOpener({asset.urls[0]: b"weights"})
                manager = ModelAssetManager(Path(directory) / "models", opener=opener)
                with self.assertRaises(ModelIntegrityError):
                    manager.download(name, asset=asset)
                with self.assertRaises(ModelIntegrityError):
                    manager.model_path(name)
                with self.assertRaises(ModelIntegrityError):
                    _ = asset.directory_name
                self.assertEqual(opener.requests, [])
                self.assertFalse(manager.storage_root.exists())

    def test_model_url_names_are_flat_on_all_supported_hosts(self):
        for filename in (
            "..",
            "nested\\weights.bin",
            "C:weights.bin",
            "weights.bin:stream",
            "weights.bin.",
            " weights.bin",
            "NUL.bin",
        ):
            with self.subTest(filename=filename), TemporaryDirectory() as directory:
                asset = ModelAsset("model", ("https://models.invalid/" + filename,))
                opener = MemoryOpener({asset.urls[0]: b"weights"})
                manager = ModelAssetManager(directory, opener=opener)
                with self.assertRaises(ModelIntegrityError):
                    manager.download(asset.name, asset=asset)
                self.assertEqual(opener.requests, [])
                self.assertFalse(manager.model_path(asset.name).exists())

    def test_ordinary_model_directory_and_nested_url_keep_layout(self):
        asset = ModelAsset(
            "tts_models/test/data/model",
            ("https://models.invalid/nested/.Weights.bin",),
        )
        with TemporaryDirectory() as directory:
            manager = ModelAssetManager(
                directory, opener=MemoryOpener({asset.urls[0]: b"weights"})
            )
            model = manager.download(asset.name, asset=asset)
            self.assertEqual(asset.directory_name, "tts_models--test--data--model")
            self.assertEqual(model, manager.coqui_cache_root / asset.directory_name)
            self.assertEqual((model / ".Weights.bin").read_bytes(), b"weights")

    def test_configures_private_huggingface_model_cache(self):
        with TemporaryDirectory() as temporary_directory:
            manager = ModelAssetManager(storage_root=temporary_directory)
            with patch.dict(os.environ, {}, clear=True):
                cache_root = manager.configure_huggingface_environment()

                self.assertEqual(
                    cache_root,
                    Path(temporary_directory).resolve() / "huggingface",
                )
                self.assertEqual(os.environ["HF_HOME"], str(cache_root))

    def test_worker_cache_environment_is_private_without_mutating_the_parent(self):
        with TemporaryDirectory() as directory:
            manager = ModelAssetManager(storage_root=directory)
            parent = {"PATH": "original"}
            environment = manager.huggingface_environment(parent)
            self.assertEqual(
                environment["HF_HOME"], str(manager.storage_root / "huggingface")
            )
            self.assertEqual(parent, {"PATH": "original"})

    def test_cache_overrides_survive_live_and_worker_configuration(self):
        with TemporaryDirectory() as directory:
            manager = ModelAssetManager(storage_root=directory)
            overrides = {"HF_HOME": "/explicit/home", "HF_HUB_CACHE": "/explicit/hub"}
            with patch.dict(os.environ, overrides, clear=True):
                before = manager.huggingface_environment()
                self.assertEqual(
                    manager.configure_huggingface_environment(), Path("/explicit/home")
                )
                self.assertEqual(manager.huggingface_environment(), before)
                self.assertEqual(before["HF_HUB_CACHE"], "/explicit/hub")

    def create_asset(self):
        return ModelAsset(
            name="tts_models/test/dataset/model",
            urls=(
                "https://models.invalid/model.pth",
                "https://models.invalid/hash.md5",
            ),
            expected_hash="publisher-hash",
        )

    def test_download_reports_progress_and_verifies_checksums(self):
        asset = self.create_asset()
        opener = MemoryOpener(
            {
                asset.urls[0]: b"model-weights",
                asset.urls[1]: b"publisher-hash\n",
            }
        )
        progress = []
        byte_progress = []
        with TemporaryDirectory() as temporary_directory:
            manager = ModelAssetManager(temporary_directory, opener=opener)

            model_path = manager.download(
                asset.name,
                asset=asset,
                progress=lambda percent, message: progress.append((percent, message)),
                byte_progress=lambda completed, total: byte_progress.append(
                    (completed, total)
                ),
            )

            self.assertEqual(manager.validate(asset.name, asset=asset), model_path)
            manifest = json.loads(
                (model_path / "vntts-asset.json").read_text(encoding="utf-8")
            )

        self.assertIn("model.pth", manifest["files"])
        self.assertEqual(progress[-1][0], 100)
        self.assertIn("checksums passed", progress[-1][1])
        total = sum(len(data) for data in opener.files.values())
        self.assertEqual(byte_progress[0], (0, total))
        self.assertIn((len(opener.files[asset.urls[0]]), total), byte_progress)
        self.assertEqual(byte_progress[-1], (total, total))

    def test_byte_progress_waits_for_whole_model_size(self):
        asset = self.create_asset()
        files = {asset.urls[0]: b"weights", asset.urls[1]: b"publisher-hash\n"}
        total = sum(map(len, files.values()))
        for response_lengths in (True, False):
            with (
                self.subTest(response_lengths=response_lengths),
                TemporaryDirectory() as directory,
            ):
                original = MemoryOpener(files)

                def opener(request, timeout):
                    if request.get_method() == "HEAD":
                        raise OSError("HEAD unavailable")
                    response = original(request, timeout)
                    if not response_lengths:
                        response.headers.clear()
                    return response

                manager = ModelAssetManager(directory, opener=opener)
                byte_progress = []
                manager.download(
                    asset.name,
                    asset=asset,
                    byte_progress=lambda completed, size: byte_progress.append(
                        (completed, size)
                    ),
                )

                self.assertEqual(byte_progress[0], (0, 0))
                self.assertIn((len(files[asset.urls[0]]), 0), byte_progress)
                if response_lengths:
                    self.assertIn((len(files[asset.urls[0]]), total), byte_progress)
                else:
                    self.assertIn((total, 0), byte_progress)
                self.assertEqual(byte_progress[-1], (total, total))

    def test_verified_cache_reports_complete_byte_progress_without_network(self):
        asset = self.create_asset()
        opener = MemoryOpener(
            {asset.urls[0]: b"weights", asset.urls[1]: b"publisher-hash\n"}
        )
        with TemporaryDirectory() as directory:
            manager = ModelAssetManager(directory, opener=opener)
            manager.download(asset.name, asset=asset)
            opener.requests.clear()
            byte_progress = []
            manager.download(
                asset.name,
                asset=asset,
                byte_progress=lambda completed, total: byte_progress.append(
                    (completed, total)
                ),
            )
            total = sum(len(data) for data in opener.files.values())
            self.assertEqual(byte_progress, [(total, total)])
            self.assertFalse(opener.requests)

    def test_byte_progress_includes_reused_files(self):
        asset = self.create_asset()
        opener = MemoryOpener(
            {asset.urls[0]: b"weights", asset.urls[1]: b"publisher-hash\n"}
        )
        with TemporaryDirectory() as directory:
            manager = ModelAssetManager(directory, opener=opener)
            model = manager.model_path(asset.name)
            model.mkdir(parents=True)
            (model / "model.pth").write_bytes(opener.files[asset.urls[0]])
            byte_progress = []
            manager.download(
                asset.name,
                asset=asset,
                byte_progress=lambda completed, total: byte_progress.append(
                    (completed, total)
                ),
            )
            total = sum(len(data) for data in opener.files.values())
            self.assertEqual(
                byte_progress[0], (len(opener.files[asset.urls[0]]), total)
            )
            self.assertEqual(byte_progress[-1], (total, total))

    def test_truncated_download_is_not_marked_ready(self):
        asset = self.create_asset()
        files = {
            asset.urls[0]: b"complete-model-weights",
            asset.urls[1]: b"publisher-hash\n",
        }
        complete_opener = MemoryOpener(files)

        def opener(request, timeout):
            if request.get_method() == "GET" and request.full_url == asset.urls[0]:
                complete_opener.requests.append(request)
                return MemoryResponse(files[asset.urls[0]][:9])
            return complete_opener(request, timeout)

        with TemporaryDirectory() as temporary_directory:
            manager = ModelAssetManager(temporary_directory, opener=opener)
            model_path = manager.model_path(asset.name)
            model_path.mkdir(parents=True)
            (model_path / "hash.md5").write_bytes(files[asset.urls[1]])

            with self.assertRaisesRegex(ModelIntegrityError, "size"):
                manager.download(asset.name, asset=asset)

            self.assertFalse(manager.is_ready_with_asset(asset.name, asset))
            self.assertFalse((model_path / "model.pth").exists())
            self.assertFalse((model_path / "vntts-asset.json").exists())
            self.assertEqual(
                (model_path / "model.pth.part").read_bytes(), files[asset.urls[0]][:9]
            )

            manager.opener = complete_opener
            manager.download(asset.name, asset=asset)
            self.assertEqual(
                (model_path / "model.pth").read_bytes(), files[asset.urls[0]]
            )
            self.assertTrue(manager.is_ready_with_asset(asset.name, asset))

    def test_get_length_protects_download_when_head_is_unavailable(self):
        asset = ModelAsset("get-length", ("https://models.invalid/model.pth",))
        for length in ("100", "-1", "invalid"):
            with self.subTest(length=length), TemporaryDirectory() as directory:

                def opener(request, timeout):
                    if request.get_method() == "HEAD":
                        raise OSError("HEAD not supported")
                    return MemoryResponse(b"short", headers={"Content-Length": length})

                manager = ModelAssetManager(directory, opener=opener)
                with self.assertRaisesRegex(ModelIntegrityError, "size"):
                    manager.download(asset.name, asset=asset)
                self.assertFalse(manager.is_ready_with_asset(asset.name, asset))

    def test_cancelled_download_stops_before_catalog_or_followup_requests(self):
        asset = self.create_asset()
        for cancel_before_start in (True, False):
            with (
                self.subTest(before_start=cancel_before_start),
                TemporaryDirectory() as directory,
            ):
                cancel = Event()
                if cancel_before_start:
                    cancel.set()
                requests = []

                def opener(request, timeout):
                    requests.append(request)
                    cancel.set()
                    return MemoryResponse(b"", headers={"Content-Length": "100"})

                with patch(
                    "vntts.model_assets.load_coqui_model_asset", return_value=asset
                ) as catalog:
                    manager = ModelAssetManager(directory, opener=opener)
                    with self.assertRaises(ModelDownloadCancelled):
                        manager.download(asset.name, cancel_event=cancel)
                    self.assertEqual(
                        catalog.call_count, 0 if cancel_before_start else 1
                    )
                self.assertEqual(len(requests), 0 if cancel_before_start else 1)
                self.assertFalse(
                    (manager.model_path(asset.name) / "model.pth").exists()
                )

    def test_download_cancellation_interrupts_wait_for_model_guard(self):
        asset = ModelAsset("guard-wait", ("https://models.invalid/model.pth",))
        cancel = Event()
        attempted = Event()
        errors = []
        opener = MemoryOpener({asset.urls[0]: b"model"})
        original_acquire = advisory_lock._acquire

        def observed_acquire(descriptor, blocking, path):
            attempted.set()
            original_acquire(descriptor, blocking, path)

        with TemporaryDirectory() as directory:
            manager = ModelAssetManager(directory, opener=opener)
            model_path = manager.model_path(asset.name)
            guard = model_path.with_name(f".{model_path.name}.download.lock")

            def download():
                try:
                    manager.download(asset.name, asset=asset, cancel_event=cancel)
                except BaseException as error:
                    errors.append(error)

            with advisory_lock.exclusive_advisory_lock(guard):
                with patch.object(
                    advisory_lock, "_acquire", side_effect=observed_acquire
                ):
                    worker = Thread(target=download)
                    worker.start()
                    try:
                        self.assertTrue(attempted.wait(2))
                        cancel.set()
                        worker.join(2)
                        canceled_before_release = not worker.is_alive()
                    finally:
                        cancel.set()
            worker.join(2)
            self.assertFalse(worker.is_alive())
            self.assertTrue(canceled_before_release)
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], ModelDownloadCancelled)
            self.assertEqual(opener.requests, [])
            self.assertTrue(guard.is_file())
            manager.download(asset.name, asset=asset)
            self.assertTrue(manager.is_ready_with_asset(asset.name, asset))

    def test_cancelled_download_keeps_partial_file_and_retry_resumes(self):
        asset = self.create_asset()
        model_data = b"x" * (2 * 1024 * 1024 + 17)
        opener = MemoryOpener(
            {
                asset.urls[0]: model_data,
                asset.urls[1]: b"publisher-hash\n",
            }
        )
        cancel_event = Event()
        with TemporaryDirectory() as temporary_directory:
            manager = ModelAssetManager(temporary_directory, opener=opener)

            with self.assertRaises(ModelDownloadCancelled):
                manager.download(
                    asset.name,
                    asset=asset,
                    cancel_event=cancel_event,
                    progress=lambda _percent, _message: cancel_event.set(),
                )

            partial = manager.model_path(asset.name) / "model.pth.part"
            self.assertTrue(partial.is_file())
            partial_size = partial.stat().st_size
            self.assertGreater(partial_size, 0)

            byte_progress = []
            manager.download(
                asset.name,
                asset=asset,
                byte_progress=lambda completed, total: byte_progress.append(
                    (completed, total)
                ),
            )
            total = sum(len(data) for data in opener.files.values())
            self.assertEqual(byte_progress[0], (partial_size, total))
            self.assertEqual(byte_progress[-1], (total, total))

            self.assertTrue(manager.is_ready_with_asset(asset.name, asset))
            get_requests = [
                request for request in opener.requests if request.get_method() == "GET"
            ]

        self.assertTrue(
            any(request.get_header("Range") for request in get_requests),
            "Retry should continue from the partial file",
        )

    def test_complete_partial_retry_needs_no_transfer(self):
        asset = ModelAsset("complete-partial", ("https://models.invalid/model.pth",))
        data = b"complete model"
        for head_available in (True, False):
            with (
                self.subTest(head_available=head_available),
                TemporaryDirectory() as directory,
            ):
                cancel = Event()
                original = MemoryOpener({asset.urls[0]: data})

                def opener(request, timeout):
                    if request.get_method() == "HEAD" and not head_available:
                        raise OSError("HEAD unsupported")
                    if request.get_header("Range") == f"bytes={len(data)}-":
                        raise HTTPError(
                            request.full_url,
                            416,
                            "Range complete",
                            {"Content-Range": f"bytes */{len(data)}"},
                            None,
                        )
                    return original(request, timeout)

                manager = ModelAssetManager(directory, opener=opener)
                with self.assertRaises(ModelDownloadCancelled):
                    manager.download(
                        asset.name,
                        asset=asset,
                        cancel_event=cancel,
                        progress=lambda _percent, _message: cancel.set(),
                    )
                requests_before = len(original.requests)
                byte_progress = []
                manager.download(
                    asset.name,
                    asset=asset,
                    byte_progress=lambda completed, total: byte_progress.append(
                        (completed, total)
                    ),
                )
                self.assertEqual(byte_progress[0], (len(data), len(data)))
                self.assertEqual(byte_progress[-1], (len(data), len(data)))
                self.assertEqual(
                    (manager.model_path(asset.name) / "model.pth").read_bytes(), data
                )
                self.assertEqual(
                    len(
                        [
                            r
                            for r in original.requests[requests_before:]
                            if r.get_method() == "GET"
                        ]
                    ),
                    0,
                )

    def test_completed_range_requires_matching_size_and_closes_response(self):
        asset = ModelAsset("bad-complete-range", ("https://models.invalid/model.pth",))
        response_body = io.BytesIO(b"range error")

        def opener(request, timeout):
            if request.get_method() == "HEAD":
                raise OSError("HEAD unsupported")
            raise HTTPError(
                request.full_url,
                416,
                "Not complete",
                {"Content-Range": "bytes */4"},
                response_body,
            )

        with TemporaryDirectory() as directory:
            manager = ModelAssetManager(directory, opener=opener)
            partial = manager.model_path(asset.name) / "model.pth.part"
            partial.parent.mkdir(parents=True)
            partial.write_bytes(b"old")
            with self.assertRaisesRegex(ModelIntegrityError, "invalid resume range"):
                manager.download(asset.name, asset=asset)
            self.assertTrue(response_body.closed)
            self.assertEqual(partial.read_bytes(), b"old")
            self.assertFalse((partial.parent / "model.pth").exists())
            self.assertFalse((partial.parent / "vntts-asset.json").exists())

    def test_oversized_partial_retry_starts_from_the_beginning(self):
        asset = ModelAsset("oversized-partial", ("https://models.invalid/model.pth",))
        opener = MemoryOpener({asset.urls[0]: b"model"})
        with TemporaryDirectory() as directory:
            manager = ModelAssetManager(directory, opener=opener)
            partial = manager.model_path(asset.name) / "model.pth.part"
            partial.parent.mkdir(parents=True)
            partial.write_bytes(b"oversized partial")
            manager.download(asset.name, asset=asset)
            self.assertEqual((partial.parent / "model.pth").read_bytes(), b"model")
            self.assertFalse(
                next(r for r in opener.requests if r.get_method() == "GET").get_header(
                    "Range"
                )
            )

    def test_resume_rejects_a_response_for_the_wrong_range(self):
        asset = self.create_asset()
        files = {
            asset.urls[0]: b"complete-model-weights",
            asset.urls[1]: b"publisher-hash\n",
        }
        correct = MemoryOpener(files)

        def opener(request, timeout):
            if request.get_header("Range"):
                return MemoryResponse(
                    files[request.full_url],
                    status=206,
                    headers={"Content-Range": "bytes 0-21/22"},
                )
            return correct(request, timeout)

        with TemporaryDirectory() as directory:
            manager = ModelAssetManager(directory, opener=opener)
            partial = manager.model_path(asset.name) / "model.pth.part"
            partial.parent.mkdir(parents=True)
            partial.write_bytes(b"old")

            with self.assertRaisesRegex(ModelIntegrityError, "invalid resume range"):
                manager.download(asset.name, asset=asset)

            self.assertEqual(partial.read_bytes(), b"old")
            self.assertFalse((partial.parent / "vntts-asset.json").exists())

    def test_validation_detects_modified_model_file(self):
        asset = self.create_asset()
        opener = MemoryOpener(
            {
                asset.urls[0]: b"model-weights",
                asset.urls[1]: b"publisher-hash\n",
            }
        )
        with TemporaryDirectory() as temporary_directory:
            manager = ModelAssetManager(temporary_directory, opener=opener)
            model_path = manager.download(asset.name, asset=asset)
            (model_path / "model.pth").write_bytes(b"tampered")

            with self.assertRaisesRegex(ModelIntegrityError, "size changed"):
                manager.validate(asset.name, asset=asset)

    def test_repair_download_replaces_same_size_corrupted_model(self):
        asset = self.create_asset()
        for head_available in (True, False):
            with (
                self.subTest(head_available=head_available),
                TemporaryDirectory() as directory,
            ):
                original = MemoryOpener(
                    {
                        asset.urls[0]: b"model-weights",
                        asset.urls[1]: b"publisher-hash\n",
                    }
                )

                def opener(request, timeout):
                    if request.get_method() == "HEAD" and not head_available:
                        raise OSError("HEAD unsupported")
                    return original(request, timeout)

                manager = ModelAssetManager(directory, opener=opener)
                path = manager.download(asset.name, asset=asset)
                model = path / "model.pth"
                model.write_bytes(b"x" * len(b"model-weights"))
                with self.assertRaisesRegex(ModelIntegrityError, "checksum failed"):
                    manager.validate(asset.name, asset=asset)
                manager.download(asset.name, asset=asset)
                self.assertEqual(model.read_bytes(), b"model-weights")
                self.assertTrue(manager.is_ready_with_asset(asset.name, asset))

    def test_malformed_checksum_metadata_is_repaired(self):
        asset = self.create_asset()
        opener = MemoryOpener(
            {
                asset.urls[0]: b"model-weights",
                asset.urls[1]: b"publisher-hash\n",
            }
        )
        with TemporaryDirectory() as temporary_directory:
            manager = ModelAssetManager(temporary_directory, opener=opener)
            model_path = manager.download(asset.name, asset=asset)
            manifest_path = model_path / "vntts-asset.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["files"]["model.pth"] = []
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            repaired = manager.download(asset.name, asset=asset)

            self.assertEqual(repaired, model_path)
            self.assertTrue(manager.is_ready_with_asset(asset.name, asset))

    def test_model_validation_rejects_malformed_and_future_checksum_documents(self):
        asset = self.create_asset()
        opener = MemoryOpener(
            {
                asset.urls[0]: b"model-weights",
                asset.urls[1]: b"publisher-hash\n",
            }
        )
        with TemporaryDirectory() as temporary_directory:
            manager = ModelAssetManager(temporary_directory, opener=opener)
            model_path = manager.download(asset.name, asset=asset)
            manifest_path = model_path / "vntts-asset.json"
            valid = json.loads(manifest_path.read_text(encoding="utf-8"))

            for payload in (
                [],
                *({**valid, "version": version} for version in (2, True, 1.0, "1")),
            ):
                with self.subTest(payload=payload):
                    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaisesRegex(
                        ModelIntegrityError, "malformed|version"
                    ):
                        manager.validate(asset.name, asset=asset)

    def test_model_checksum_size_is_an_integer_byte_count(self):
        asset = ModelAsset("one-byte", ("https://models.invalid/model.pth",))
        with TemporaryDirectory() as directory:
            manager = ModelAssetManager(
                directory, opener=MemoryOpener({asset.urls[0]: b"m"})
            )
            path = manager.download(asset.name, asset=asset)
            checksum = path / "vntts-asset.json"
            document = json.loads(checksum.read_text())
            for size in (True, 1.0, -1, "1"):
                with self.subTest(size=size):
                    document["files"]["model.pth"]["size"] = size
                    checksum.write_text(json.dumps(document))
                    with self.assertRaisesRegex(ModelIntegrityError, "size"):
                        manager.validate(asset.name, asset=asset)

    def test_model_validation_rejects_aliased_checksum_manifest(self):
        asset = self.create_asset()
        opener = MemoryOpener(
            {
                asset.urls[0]: b"model-weights",
                asset.urls[1]: b"publisher-hash\n",
            }
        )
        with TemporaryDirectory() as temporary_directory:
            manager = ModelAssetManager(temporary_directory, opener=opener)
            model_path = manager.download(asset.name, asset=asset)
            manifest_path = model_path / "vntts-asset.json"
            outside = Path(temporary_directory) / "outside-manifest.json"
            outside.write_bytes(manifest_path.read_bytes())
            manifest_path.unlink()
            symlink_or_skip(manifest_path, outside)

            with self.assertRaisesRegex(ModelIntegrityError, "manifest"):
                manager.validate(asset.name, asset=asset)

    def test_model_validation_rejects_oversized_checksum_manifest(self):
        asset = self.create_asset()
        opener = MemoryOpener(
            {
                asset.urls[0]: b"model-weights",
                asset.urls[1]: b"publisher-hash\n",
            }
        )
        with TemporaryDirectory() as temporary_directory:
            manager = ModelAssetManager(temporary_directory, opener=opener)
            model_path = manager.download(asset.name, asset=asset)
            manifest_path = model_path / "vntts-asset.json"
            manifest_path.write_text(
                " " * (64 * 1024) + manifest_path.read_text(encoding="utf-8"),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ModelIntegrityError, "manifest"):
                manager.validate(asset.name, asset=asset)

    def test_model_download_rejects_aliased_managed_directory(self):
        asset = self.create_asset()
        opener = MemoryOpener(
            {
                asset.urls[0]: b"model-weights",
                asset.urls[1]: b"publisher-hash\n",
            }
        )
        with TemporaryDirectory() as temporary_directory:
            manager = ModelAssetManager(temporary_directory, opener=opener)
            model_path = manager.download(asset.name, asset=asset)
            outside = Path(temporary_directory) / "outside-model"
            model_path.rename(outside)
            symlink_or_skip(model_path, outside, target_is_directory=True)

            with self.assertRaisesRegex(ModelIntegrityError, "directory"):
                manager.download(asset.name, asset=asset)

    def test_model_download_rejects_aliased_model_file(self):
        asset = self.create_asset()
        with TemporaryDirectory() as temporary_directory:
            manager = ModelAssetManager(temporary_directory)
            model_path = manager.model_path(asset.name)
            model_path.mkdir(parents=True)
            outside = Path(temporary_directory) / "outside-model.pth"
            outside.write_bytes(b"model-weights")
            symlink_or_skip(model_path / "model.pth", outside)
            (model_path / "hash.md5").write_text(
                "publisher-hash\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ModelIntegrityError, "file must not be an alias"
            ):
                manager.download(asset.name, asset=asset)

    def test_model_download_rejects_aliased_partial_file(self):
        asset = self.create_asset()
        opener = MemoryOpener(
            {
                asset.urls[0]: b"model-weights",
                asset.urls[1]: b"publisher-hash\n",
            }
        )
        with TemporaryDirectory() as temporary_directory:
            manager = ModelAssetManager(temporary_directory, opener=opener)
            model_path = manager.model_path(asset.name)
            model_path.mkdir(parents=True)
            outside = Path(temporary_directory) / "outside-partial"
            outside.write_bytes(b"external")
            symlink_or_skip(model_path / "model.pth.part", outside)

            with self.assertRaisesRegex(
                ModelIntegrityError, "file must not be an alias"
            ):
                manager.download(asset.name, asset=asset)

            self.assertEqual(outside.read_bytes(), b"external")

    def test_content_length_only_hides_expected_probe_failures(self):
        manager = ModelAssetManager(
            opener=lambda _request, timeout: MemoryResponse(
                b"", headers={"Content-Length": "invalid"}
            )
        )
        self.assertIsNone(manager._content_length("https://models.invalid/model"))

        def fail(_request, timeout):
            raise RuntimeError("programming error")

        manager = ModelAssetManager(opener=fail)
        with self.assertRaisesRegex(RuntimeError, "programming error"):
            manager._content_length("https://models.invalid/model")

    def test_concurrent_downloads_serialize_one_model_without_blocking_another(self):
        first_asset = ModelAsset(
            name="tts_models/test/dataset/first",
            urls=("https://models.invalid/first.pth",),
        )
        second_asset = ModelAsset(
            name="tts_models/test/dataset/second",
            urls=("https://models.invalid/second.pth",),
        )
        first_download_started = Event()
        release_first_download = Event()
        same_model_started = Event()
        same_model_downloaded = Event()
        different_model_done = Event()
        requests = []
        errors = []
        opener = MemoryOpener(
            {
                first_asset.urls[0]: b"first-model",
                second_asset.urls[0]: b"second-model",
            }
        )

        def blocking_opener(request, timeout):
            response = opener(request, timeout)
            if (
                request.get_method() == "GET"
                and request.full_url == first_asset.urls[0]
            ):
                requests.append(request)
                if len(requests) == 1:
                    first_download_started.set()
                    self.assertTrue(release_first_download.wait(2))
                else:
                    same_model_downloaded.set()
            return response

        with TemporaryDirectory() as temporary_directory:
            manager = ModelAssetManager(temporary_directory, opener=blocking_opener)

            def download(asset, done=None):
                try:
                    manager.download(asset.name, asset=asset)
                    if done:
                        done.set()
                except BaseException as error:
                    errors.append(error)

            first = Thread(target=download, args=(first_asset,))
            first.start()
            self.assertTrue(first_download_started.wait(2))

            def download_same_model():
                same_model_started.set()
                download(first_asset)

            same_model = Thread(target=download_same_model)
            same_model.start()
            self.assertTrue(same_model_started.wait(2))
            self.assertFalse(same_model_downloaded.wait(0.2))

            different_model = Thread(
                target=lambda: download(second_asset, different_model_done)
            )
            different_model.start()
            self.assertTrue(different_model_done.wait(2))

            release_first_download.set()
            for thread in (first, same_model, different_model):
                thread.join(2)
                self.assertFalse(thread.is_alive())

        self.assertEqual(errors, [])
        self.assertEqual(len(requests), 1)


class VoicePackManagerTest(unittest.TestCase):
    def assert_threads_finished(self, *threads):
        for thread in threads:
            thread.join(2)
            self.assertFalse(thread.is_alive())

    def test_implicit_pack_import_preserves_collisions_and_reserves_custom(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manager = VoicePackManager(root / "managed")
            source_pack = root / "custom"
            source_pack.mkdir()
            reference = source_pack / "voice.wav"
            reference.write_bytes(b"imported")
            source_manifest = source_pack / "manifest.json"
            source_manifest.write_text(
                json.dumps(
                    {
                        "voices": [
                            {
                                "character": "Imported",
                                "speaker": "imported",
                                "reference": "voice.wav",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            first = manager.import_pack(source_manifest)
            self.assertEqual(first.parent.name, "custom-imported")
            self.assertFalse((manager.storage_root / "custom").exists())
            local = manager.import_voice("Local", [reference])
            local_payload = local.read_bytes()
            original = first.read_bytes()
            original_reference = (
                CharacterVoiceRegistry.from_file(first).resolve("Imported").reference
            )
            second = manager.import_pack(source_manifest, pack_name="")

            self.assertNotEqual(first, second)
            self.assertEqual(first.read_bytes(), original)
            self.assertEqual(original_reference.read_bytes(), b"imported")
            self.assertEqual(local.read_bytes(), local_payload)
            manager.validate(first)
            manager.validate(second)
            manager.validate(local)

    def test_new_m4a_imports_fail_without_mutating_an_existing_library(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manager = VoicePackManager(root / "managed")
            original = root / "voice.wav"
            original.write_bytes(b"old")
            local = manager.import_voice("Local", [original])
            before = local.read_bytes()
            reference = root / "voice.m4a"
            reference.write_bytes(b"m4a")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "voices": [
                            {
                                "character": "Imported",
                                "speaker": "imported",
                                "reference": reference.name,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            for import_audio in (
                lambda: manager.import_voice("Imported", [reference]),
                lambda: manager.import_pack(manifest, pack_name="custom"),
            ):
                with self.assertRaisesRegex(
                    VoiceManifestError, "convert this audio to WAV"
                ):
                    import_audio()
                self.assertEqual(local.read_bytes(), before)
                manager.validate(local)

    def test_concurrent_implicit_pack_imports_keep_separate_destinations(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            (source / "voice.wav").write_bytes(b"voice")
            manifest = source / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "voices": [
                            {
                                "character": "Imported",
                                "speaker": "imported",
                                "reference": "voice.wav",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            manager = VoicePackManager(root / "managed")
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=2) as executor:
                imported = tuple(
                    executor.map(manager.import_pack, (manifest, manifest))
                )

            self.assertNotEqual(*imported)
            for output in imported:
                self.assertEqual(manager.validate(output), output)

    def test_imported_playable_formats_can_be_assigned_with_original_checksums(self):
        import numpy as np
        import soundfile as sf

        from vntts.voice_library import VoiceLibrary, VoiceLibraryError
        from vntts.voices import (
            registry_with_voice_library,
            remember_voice_binding,
            voice_binding_matches_references,
        )

        for extension, audio_format, subtype in (
            ("flac", "FLAC", "PCM_16"),
            ("ogg", "OGG", "VORBIS"),
            ("mp3", "MP3", "MPEG_LAYER_III"),
        ):
            with self.subTest(extension=extension), TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "source"
                source.mkdir()
                reference = source / f"voice.{extension}"
                sf.write(
                    reference,
                    np.sin(np.arange(2400) * 0.1) * 0.25,
                    24_000,
                    format=audio_format,
                    subtype=subtype,
                )
                original = reference.read_bytes()
                manifest = source / "manifest.json"
                manifest.write_text(
                    json.dumps(
                        {
                            "voices": [
                                {
                                    "character": "Imported",
                                    "speaker": "imported",
                                    "reference": reference.name,
                                }
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
                manager = VoicePackManager(root / "managed")
                manifests = (
                    manager.import_voice("Imported", [reference]),
                    manager.import_pack(manifest),
                    manifest,  # References from existing imports use the same admission path.
                )
                library = VoiceLibrary(root / "library")
                for index, imported in enumerate(manifests):
                    registry = CharacterVoiceRegistry.from_file(imported)
                    selected = registry.resolve("Imported")
                    expected = file_sha256(selected.reference)
                    binding = remember_voice_binding(
                        library,
                        registry,
                        "Role",
                        "character:imported",
                        expected_reference_sha256s=(expected,) if index else None,
                    )
                    projected = registry_with_voice_library(registry, library)
                    owned_reference = projected.resolve("Role").reference
                    self.assertEqual(owned_reference.suffix, ".wav")
                    samples, sample_rate = sf.read(owned_reference)
                    self.assertGreater(samples.size, 0)
                    self.assertEqual(sample_rate, 24_000)
                    self.assertEqual(
                        binding.source_sha256, file_sha256(owned_reference)
                    )
                    self.assertTrue(
                        voice_binding_matches_references(binding, (expected,))
                    )
                    self.assertTrue(
                        voice_binding_matches_references(
                            binding, binding.source_sha256s
                        )
                    )
                    self.assertFalse(
                        voice_binding_matches_references(binding, ("0" * 64,))
                    )
                    self.assertEqual(
                        binding.provenance["evidence"]["source_reference_sha256s"],
                        [expected],
                    )
                    with self.assertRaisesRegex(VoiceLibraryError, "reference changed"):
                        remember_voice_binding(
                            library,
                            registry,
                            "Other role",
                            "character:imported",
                            expected_reference_sha256s=("0" * 64,),
                        )
                    self.assertIsNone(library.binding("Other role"))
                self.assertEqual(reference.read_bytes(), original)

    def test_import_voice_preserves_invalid_existing_manifest(self):
        for payload in (b"{", b'{"version":3,"voices":[]}'):
            with self.subTest(payload=payload), TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "marcus.wav"
                source.write_bytes(b"local voice data")
                pack = root / "managed" / "custom"
                pack.mkdir(parents=True)
                manifest = pack / "manifest.json"
                manifest.write_bytes(payload)
                manager = VoicePackManager(root / "managed")

                with self.assertRaisesRegex(VoiceManifestError, "Existing"):
                    manager.import_voice("Marcus", [source])

                self.assertEqual(manifest.read_bytes(), payload)

    def test_import_voice_validates_stored_names_before_sorting(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "voice.wav"
            source.write_bytes(b"voice")
            manager = VoicePackManager(root / "managed")
            manifest = manager.import_voice("Ada", [source])
            document = json.loads(manifest.read_bytes())
            checksum = manifest.parent / "vntts-asset.json"
            original_checksum = checksum.read_bytes()
            references = set((manifest.parent / "references").iterdir())

            for name in (1, None, ""):
                with self.subTest(name=name):
                    document["voices"][0]["character"] = name
                    malformed = json.dumps(document).encode()
                    manifest.write_bytes(malformed)

                    with self.assertRaisesRegex(VoiceManifestError, "character"):
                        manager.import_voice("Other", [source])

                    self.assertEqual(manifest.read_bytes(), malformed)
                    self.assertEqual(checksum.read_bytes(), original_checksum)
                    self.assertEqual(
                        set((manifest.parent / "references").iterdir()), references
                    )

    def test_import_voice_alias_conflict_preserves_existing_pack(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "voice.wav"
            source.write_bytes(b"voice")
            manager = VoicePackManager(root / "managed")
            manifest = manager.import_voice("Ada", [source])
            original_manifest = manifest.read_bytes()
            checksum = manifest.parent / "vntts-asset.json"
            original_checksum = checksum.read_bytes()
            original_references = set((manifest.parent / "references").iterdir())

            with self.assertRaisesRegex(VoiceManifestError, "Duplicate voice"):
                manager.import_voice("Rhiannon", [source], aliases=("Ada",))

            self.assertEqual(manifest.read_bytes(), original_manifest)
            self.assertEqual(checksum.read_bytes(), original_checksum)
            self.assertEqual(
                set((manifest.parent / "references").iterdir()), original_references
            )
            self.assertEqual(manager.validate(manifest), manifest)

    def test_import_voice_removes_partially_copied_reference_on_failure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "voice.wav"
            source.write_bytes(b"voice")
            manager = VoicePackManager(root / "managed")

            def fail_after_partial_copy(_source, destination):
                Path(destination).write_bytes(b"partial")
                raise OSError("copy failed")

            with (
                patch(
                    "vntts.voice_packs.VoicePackManager._copy_reference",
                    side_effect=fail_after_partial_copy,
                ),
                self.assertRaisesRegex(OSError, "copy failed"),
            ):
                manager.import_voice("Ada", [source])

            self.assertEqual(
                list((root / "managed" / "custom" / "references").iterdir()), []
            )
            self.assertFalse((root / "managed" / "custom" / "manifest.json").exists())

    def test_import_voice_rejects_aliased_managed_pack(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "marcus.wav"
            source.write_bytes(b"local voice data")
            managed = root / "managed"
            managed.mkdir()
            outside = root / "outside-pack"
            outside.mkdir()
            symlink_or_skip(
                managed / "custom",
                outside,
                target_is_directory=True,
            )
            manager = VoicePackManager(managed)

            with self.assertRaisesRegex(VoiceManifestError, "alias"):
                manager.import_voice("Marcus", [source])

            self.assertEqual(list(outside.iterdir()), [])

    def test_import_voice_copies_local_references_and_builds_manifest(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "marcus.wav"
            source.write_bytes(b"local voice data")
            manager = VoicePackManager(root / "managed")

            manifest = manager.import_voice(
                "Marcus",
                [source],
                aliases=["Ms. Hoffman"],
            )
            registry = CharacterVoiceRegistry.from_file(manifest)
            voice = registry.resolve("Ms. Hoffman")

            self.assertEqual(voice.character, "Marcus")
            self.assertTrue(voice.references[0].is_file())
            self.assertNotEqual(voice.references[0], source)
            self.assertEqual(manager.validate(manifest), manifest)

    def test_import_voice_requires_confirmation_before_replacing_existing_voice(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.wav"
            second = root / "second.wav"
            first.write_bytes(b"first voice")
            second.write_bytes(b"second voice")
            manager = VoicePackManager(root / "managed")
            manifest = manager.import_voice("Ada", [first], aliases=("Original",))
            pack = manifest.parent
            original_files = {
                path.relative_to(pack): path.read_bytes()
                for path in pack.rglob("*")
                if path.is_file()
            }

            with self.assertRaises(VoiceReplacementRequired) as raised:
                manager.import_voice("ada", [second], aliases=("Replacement",))

            self.assertEqual(raised.exception.character, "Ada")
            self.assertEqual(raised.exception.manifest_sha256, file_sha256(manifest))
            self.assertEqual(
                {
                    path.relative_to(pack): path.read_bytes()
                    for path in pack.rglob("*")
                    if path.is_file()
                },
                original_files,
            )
            self.assertEqual(manager.validate(manifest), manifest)

    def test_import_voice_rejects_stale_or_missing_confirmed_manifest(self):
        for removed in (False, True):
            with self.subTest(removed=removed), TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "voice.wav"
                source.write_bytes(b"voice")
                manager = VoicePackManager(root / "managed")
                manifest = manager.import_voice("Ada", [source])
                expected_sha256 = file_sha256(manifest)
                if removed:
                    manifest.unlink()
                else:
                    manager.import_voice("Grace", [source])
                pack = manifest.parent
                original_files = {
                    path.relative_to(pack): path.read_bytes()
                    for path in pack.rglob("*")
                    if path.is_file()
                }

                with self.assertRaisesRegex(
                    VoiceManifestError, "library changed.*retry"
                ):
                    manager.import_voice(
                        "Ada", [source], expected_manifest_sha256=expected_sha256
                    )

                self.assertEqual(
                    {
                        path.relative_to(pack): path.read_bytes()
                        for path in pack.rglob("*")
                        if path.is_file()
                    },
                    original_files,
                )

    def test_import_voice_rejects_names_without_letters_or_numbers(self):
        for character, aliases in (("???", ()), ("Ada", ("!!!",))):
            with (
                self.subTest(character=character, aliases=aliases),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                source = root / "voice.wav"
                source.write_bytes(b"voice")
                manager = VoicePackManager(root / "managed")

                with self.assertRaisesRegex(VoiceManifestError, "letter or number"):
                    manager.import_voice(character, [source], aliases=aliases)

                self.assertFalse(manager.storage_root.exists())

    def test_import_voice_removes_replaced_managed_references(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            first = root / "first.wav"
            second = root / "second.wav"
            first.write_bytes(b"first voice")
            second.write_bytes(b"second voice")
            manager = VoicePackManager(root / "managed")

            manifest = manager.import_voice("Ada", [first])
            manifest = manager.import_voice(
                "Ada", [second], expected_manifest_sha256=file_sha256(manifest)
            )
            registry = CharacterVoiceRegistry.from_file(manifest)

            self.assertEqual(
                set((manifest.parent / "references").iterdir()),
                set(registry.resolve("Ada").references),
            )
            self.assertEqual(manager.validate(manifest), manifest)

    def test_import_manifest_copies_pack_without_modifying_source(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_pack = root / "source"
            source_pack.mkdir()
            reference = source_pack / "x.ogg"
            reference.write_bytes(b"voice")
            source_manifest = source_pack / "manifest.json"
            source_manifest.write_text(
                json.dumps(
                    {
                        "voices": [
                            {
                                "character": "X",
                                "speaker": "x-v2",
                                "vntts.source_character": "Original X",
                                "vntts.reference_transcript": "The exact reference line.",
                                "reference": reference.name,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            manager = VoicePackManager(root / "managed")

            imported = manager.import_pack(source_manifest)
            imported_voice = CharacterVoiceRegistry.from_file(imported).resolve("X")

            self.assertTrue(reference.is_file())
            self.assertTrue(imported_voice.reference.is_file())
            self.assertNotEqual(imported_voice.reference, reference)
            self.assertEqual(imported_voice.source_character, "Original X")
            self.assertEqual(
                imported_voice.reference_transcript, "The exact reference line."
            )
            self.assertEqual(manager.validate(imported), imported)

    def test_import_manifest_rejects_unsupported_reference_format(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_pack = root / "source"
            source_pack.mkdir()
            reference = source_pack / "voice.txt"
            reference.write_bytes(b"not audio")
            source_manifest = source_pack / "manifest.json"
            source_manifest.write_text(
                json.dumps(
                    {
                        "voices": [
                            {
                                "character": "X",
                                "speaker": "x-v2",
                                "reference": reference.name,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            manager = VoicePackManager(root / "managed")

            with self.assertRaisesRegex(
                VoiceManifestError, "Unsupported voice reference format"
            ):
                manager.import_pack(source_manifest)
            self.assertFalse((root / "managed" / "source" / "manifest.json").exists())

    def test_import_pack_removes_partial_copies_and_preserves_prior_pack(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old_reference = root / "old.wav"
            old_reference.write_bytes(b"old")
            manager = VoicePackManager(root / "managed")
            manifest = manager.import_voice("Ada", [old_reference])
            checksum = manifest.parent / "vntts-asset.json"
            original_manifest = manifest.read_bytes()
            original_checksum = checksum.read_bytes()
            original_references = set((manifest.parent / "references").iterdir())

            source_root = root / "source"
            source_root.mkdir()
            for name in ("first.wav", "second.wav"):
                (source_root / name).write_bytes(name.encode())
            source_manifest = source_root / "manifest.json"
            source_manifest.write_text(
                json.dumps(
                    {
                        "voices": [
                            {
                                "character": "Rhiannon",
                                "speaker": "rhiannon",
                                "references": ["first.wav", "second.wav"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            real_copy = VoicePackManager._copy_reference
            copies = 0

            def fail_on_second_copy(source, destination):
                nonlocal copies
                copies += 1
                if copies == 2:
                    Path(destination).write_bytes(b"partial")
                    raise OSError("copy failed")
                return real_copy(source, destination)

            with (
                patch(
                    "vntts.voice_packs.VoicePackManager._copy_reference",
                    side_effect=fail_on_second_copy,
                ),
                self.assertRaisesRegex(OSError, "copy failed"),
            ):
                manager.import_pack(source_manifest, pack_name="custom")

            self.assertEqual(manifest.read_bytes(), original_manifest)
            self.assertEqual(checksum.read_bytes(), original_checksum)
            self.assertEqual(
                set((manifest.parent / "references").iterdir()), original_references
            )
            self.assertEqual(manager.validate(manifest), manifest)

    def test_checksum_publication_failure_restores_prior_pack(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old_reference = root / "old.wav"
            new_reference = root / "new.wav"
            old_reference.write_bytes(b"old")
            new_reference.write_bytes(b"new")
            manager = VoicePackManager(root / "managed")
            manifest = manager.import_voice("Ada", [old_reference])
            checksum = manifest.parent / "vntts-asset.json"
            original_manifest = manifest.read_bytes()
            original_checksum = checksum.read_bytes()
            original_references = set((manifest.parent / "references").iterdir())

            source_root = root / "source"
            source_root.mkdir()
            (source_root / "voice.wav").write_bytes(b"source")
            source_manifest = source_root / "manifest.json"
            source_manifest.write_text(
                json.dumps(
                    {
                        "voices": [
                            {
                                "character": "Rhiannon",
                                "speaker": "rhiannon",
                                "reference": "voice.wav",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            for import_again in (
                lambda: manager.import_voice(
                    "Ada",
                    [new_reference],
                    expected_manifest_sha256=file_sha256(manifest),
                ),
                lambda: manager.import_pack(source_manifest, pack_name="custom"),
            ):
                with self.subTest(import_again=import_again):
                    with (
                        patch.object(
                            manager,
                            "_write_voice_checksums",
                            side_effect=OSError("checksum failed"),
                        ),
                        self.assertRaisesRegex(OSError, "checksum failed"),
                    ):
                        import_again()
                    self.assertEqual(manifest.read_bytes(), original_manifest)
                    self.assertEqual(checksum.read_bytes(), original_checksum)
                    self.assertEqual(
                        set((manifest.parent / "references").iterdir()),
                        original_references,
                    )
                    self.assertEqual(manager.validate(manifest), manifest)

    def test_partial_voice_pack_rollback_retains_backups_and_referenced_audio(self):
        for failed_name in ("manifest.json", "vntts-asset.json"):
            with (
                self.subTest(failed_name=failed_name),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                old = root / "old.wav"
                new = root / "new.wav"
                old.write_bytes(b"old voice")
                new.write_bytes(b"new voice")
                manager = VoicePackManager(root / "managed")
                manifest = manager.import_voice("Ada", [old])
                original_manifest = manifest.read_bytes()
                primary = OSError("checksum failed")
                original_replace = os.replace
                restores = []

                def fail_one_restore(source, destination):
                    source = Path(source)
                    if source.parent.name.startswith(".voice-pack-backup-"):
                        restores.append(Path(destination).name)
                        if Path(destination).name == failed_name:
                            raise PermissionError("restore denied")
                    return original_replace(source, destination)

                with (
                    patch.object(
                        manager, "_write_voice_checksums", side_effect=primary
                    ),
                    patch("vntts.voice_packs.os.replace", side_effect=fail_one_restore),
                    self.assertRaises(OSError) as raised,
                ):
                    manager.import_voice(
                        "Ada", [new], expected_manifest_sha256=file_sha256(manifest)
                    )
                self.assertIs(raised.exception, primary)
                self.assertEqual(restores, ["manifest.json", "vntts-asset.json"])
                backups = tuple(manifest.parent.glob(".voice-pack-backup-*"))
                self.assertEqual(len(backups), 1)
                self.assertTrue((backups[0] / failed_name).is_file())
                if failed_name == "manifest.json":
                    self.assertEqual(
                        (backups[0] / failed_name).read_bytes(), original_manifest
                    )
                self.assertIn(str(backups[0]), "\n".join(primary.__notes__))
                references = (
                    CharacterVoiceRegistry.from_file(manifest).resolve("Ada").references
                )
                self.assertTrue(all(reference.is_file() for reference in references))
                self.assertEqual(
                    len(tuple((manifest.parent / "references").iterdir())), 2
                )

    def test_failed_copy_cleanup_keeps_copy_error_and_attempts_all_references(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sources = [root / "one.wav", root / "two.wav"]
            for source in sources:
                source.write_bytes(b"voice")
            manager = VoicePackManager(root / "managed")
            primary = OSError("copy failed")
            original_unlink = type(root).unlink
            cleanup_attempts = []

            def fail_reference_unlink(path, *args, **kwargs):
                if path.parent.name == "references":
                    cleanup_attempts.append(path)
                    raise PermissionError("reference cleanup denied")
                return original_unlink(path, *args, **kwargs)

            with (
                patch(
                    "vntts.voice_packs.VoicePackManager._copy_reference",
                    side_effect=primary,
                ),
                patch.object(
                    type(root),
                    "unlink",
                    autospec=True,
                    side_effect=fail_reference_unlink,
                ),
                self.assertRaises(OSError) as raised,
            ):
                manager.import_voice("Ada", sources)
            self.assertIs(raised.exception, primary)
            self.assertEqual(len(cleanup_attempts), 2)
            self.assertEqual(len(primary.__notes__), 2)

    def test_postpublication_cleanup_failures_preserve_committed_voice_pack(self):
        for import_mode in ("voice", "pack"):
            for failed_phase in ("backup", "reference"):
                with (
                    self.subTest(import_mode=import_mode, failed_phase=failed_phase),
                    TemporaryDirectory() as directory,
                ):
                    root = Path(directory)
                    old = root / "old.wav"
                    new = root / "new.wav"
                    old.write_bytes(b"old voice")
                    new.write_bytes(b"new voice")
                    manager = VoicePackManager(root / "managed")
                    manifest = manager.import_voice("Ada", [old])
                    old_reference = (
                        CharacterVoiceRegistry.from_file(manifest)
                        .resolve("Ada")
                        .references[0]
                    )
                    source_manifest = VoicePackManager(root / "source").import_voice(
                        "Ada", [new]
                    )
                    original_rmtree = shutil.rmtree
                    original_unlink = type(root).unlink
                    cleanup_attempts = []

                    def remove_backup(path, *args, **kwargs):
                        cleanup_attempts.append("backup")
                        if failed_phase == "backup":
                            raise PermissionError("backup cleanup denied")
                        return original_rmtree(path, *args, **kwargs)

                    def remove_reference(path, *args, **kwargs):
                        if path == old_reference:
                            cleanup_attempts.append("reference")
                            if failed_phase == "reference":
                                raise PermissionError("reference cleanup denied")
                        return original_unlink(path, *args, **kwargs)

                    with (
                        patch(
                            "vntts.voice_packs.shutil.rmtree", side_effect=remove_backup
                        ),
                        patch.object(
                            type(root),
                            "unlink",
                            autospec=True,
                            side_effect=remove_reference,
                        ),
                        self.assertLogs("vntts.assets", level="WARNING") as warnings,
                    ):
                        imported = (
                            manager.import_voice(
                                "Ada",
                                [new],
                                expected_manifest_sha256=file_sha256(manifest),
                            )
                            if import_mode == "voice"
                            else manager.import_pack(
                                source_manifest, pack_name="custom"
                            )
                        )
                    self.assertEqual(imported, manifest)
                    self.assertEqual(manager.validate(imported), manifest)
                    references = (
                        CharacterVoiceRegistry.from_file(imported)
                        .resolve("Ada")
                        .references
                    )
                    self.assertEqual(
                        [path.read_bytes() for path in references], [b"new voice"]
                    )
                    self.assertEqual(cleanup_attempts, ["backup", "reference"])
                    self.assertEqual(
                        old_reference.exists(), failed_phase == "reference"
                    )
                    backups = tuple(manifest.parent.glob(".voice-pack-backup-*"))
                    self.assertEqual(len(backups), int(failed_phase == "backup"))
                    self.assertEqual(len(warnings.output), 1)
                    self.assertIn(f"{failed_phase} cleanup", warnings.output[0])
                    self.assertIn("cleanup denied", warnings.output[0])
                    self.assertIn(
                        str(backups[0] if backups else manifest.parent / "references"),
                        warnings.output[0],
                    )

    def test_postpublication_cleanup_preserves_process_exit_exceptions(self):
        for import_mode in ("voice", "pack"):
            for failed_phase in ("backup", "reference"):
                for error_type in (KeyboardInterrupt, SystemExit):
                    with (
                        self.subTest(
                            import_mode=import_mode,
                            failed_phase=failed_phase,
                            error_type=error_type,
                        ),
                        TemporaryDirectory() as directory,
                    ):
                        root = Path(directory)
                        source = root / "voice.wav"
                        source.write_bytes(b"voice")
                        manager = VoicePackManager(root / "managed")
                        source_manifest = VoicePackManager(
                            root / "source"
                        ).import_voice("Ada", [source])
                        failure = error_type("cleanup interrupted")
                        target = (
                            "vntts.voice_packs.shutil.rmtree"
                            if failed_phase == "backup"
                            else "vntts.voice_packs.VoicePackManager._remove_unreferenced_files"
                        )
                        with (
                            patch(target, side_effect=failure),
                            self.assertNoLogs("vntts.assets", level="WARNING"),
                            self.assertRaises(error_type) as raised,
                        ):
                            if import_mode == "voice":
                                manager.import_voice("Ada", [source])
                            else:
                                manager.import_pack(source_manifest, pack_name="custom")
                        self.assertIs(raised.exception, failure)
                        manifest = manager.storage_root / "custom" / "manifest.json"
                        self.assertEqual(manager.validate(manifest), manifest)

    def test_import_manifest_removes_replaced_managed_references(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manager = VoicePackManager(root / "managed")

            def source_pack(name, payload):
                directory = root / name
                directory.mkdir()
                reference = directory / "voice.wav"
                reference.write_bytes(payload)
                manifest = directory / "manifest.json"
                manifest.write_text(
                    json.dumps(
                        {
                            "voices": [
                                {
                                    "character": "Ada",
                                    "speaker": "ada-v2",
                                    "reference": reference.name,
                                }
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
                return manifest

            manager.import_pack(source_pack("first", b"first"), pack_name="custom")
            manifest = manager.import_pack(
                source_pack("second", b"second"), pack_name="custom"
            )
            registry = CharacterVoiceRegistry.from_file(manifest)

            self.assertEqual(
                set((manifest.parent / "references").iterdir()),
                set(registry.resolve("Ada").references),
            )
            self.assertEqual(manager.validate(manifest), manifest)

    def test_import_voice_waits_for_import_pack_and_keeps_both_voices(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_pack = root / "source"
            source_pack.mkdir()
            source_reference = source_pack / "source.wav"
            source_reference.write_bytes(b"source voice")
            source_manifest = source_pack / "manifest.json"
            source_manifest.write_text(
                json.dumps(
                    {
                        "voices": [
                            {
                                "character": "Source",
                                "speaker": "source-v2",
                                "reference": source_reference.name,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            local_reference = root / "marcus.wav"
            local_reference.write_bytes(b"local voice")
            manager = VoicePackManager(root / "managed")
            target_manifest = (root / "managed" / "custom" / "manifest.json").resolve()
            target_manifest.parent.mkdir(parents=True)
            target_manifest.write_text(
                json.dumps({"version": 2, "voices": []}), encoding="utf-8"
            )
            pack_copy_started = Event()
            release_pack_copy = Event()
            voice_import_started = Event()
            voice_manifest_read = Event()
            errors = []
            original_copy_reference = VoicePackManager._copy_reference
            original_read_json = voice_packs.read_json

            def blocking_copy_reference(source, destination, *args, **kwargs):
                if Path(source).resolve() == source_reference.resolve():
                    pack_copy_started.set()
                    self.assertTrue(release_pack_copy.wait(2))
                return original_copy_reference(source, destination, *args, **kwargs)

            def observing_read_json(path, default):
                if Path(path).resolve() == target_manifest:
                    voice_manifest_read.set()
                return original_read_json(path, default)

            def run(operation):
                try:
                    operation()
                except BaseException as error:
                    errors.append(error)

            with (
                patch(
                    "vntts.voice_packs.VoicePackManager._copy_reference",
                    side_effect=blocking_copy_reference,
                ),
                patch("vntts.voice_packs.read_json", side_effect=observing_read_json),
            ):
                pack_import = Thread(
                    target=lambda: run(
                        lambda: manager.import_pack(source_manifest, pack_name="custom")
                    )
                )
                pack_import.start()
                self.assertTrue(pack_copy_started.wait(2))

                def import_voice():
                    voice_import_started.set()
                    manager.import_voice("Marcus", [local_reference])

                voice_import = Thread(target=lambda: run(import_voice))
                voice_import.start()
                self.assertTrue(voice_import_started.wait(2))
                self.assertFalse(voice_manifest_read.wait(0.2))

                release_pack_copy.set()
                self.assert_threads_finished(pack_import, voice_import)

            self.assertEqual(errors, [])
            registry = CharacterVoiceRegistry.from_file(target_manifest)
            self.assertEqual(
                {voice.character for voice in registry.voices.values()},
                {"Marcus", "Source"},
            )
            self.assertEqual(manager.validate(target_manifest), target_manifest)

    def test_validation_detects_modified_voice_manifest(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "marcus.wav"
            source.write_bytes(b"local voice data")
            manager = VoicePackManager(root / "managed")
            manifest_path = manager.import_voice("Marcus", [source])
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["voices"][0]["character"] = "Tampered"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaisesRegex(
                ModelIntegrityError,
                "Voice manifest checksum failed",
            ):
                manager.validate(manifest_path)

    def test_validation_rejects_malformed_voice_checksum_inventory(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "marcus.wav"
            source.write_bytes(b"local voice data")
            manager = VoicePackManager(root / "managed")
            manifest_path = manager.import_voice("Marcus", [source])
            checksum_path = manifest_path.parent / "vntts-asset.json"
            checksum = json.loads(checksum_path.read_text(encoding="utf-8"))
            checksum["files"] = []
            checksum_path.write_text(json.dumps(checksum), encoding="utf-8")

            with self.assertRaisesRegex(ModelIntegrityError, "inventory"):
                manager.validate(manifest_path)

    def test_validation_binds_checksum_inventory_to_manifest_references(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "marcus.wav"
            source.write_bytes(b"local voice data")
            outside = root / "outside.wav"
            outside.write_bytes(b"unrelated data")
            manager = VoicePackManager(root / "managed")
            manifest_path = manager.import_voice("Marcus", [source])
            checksum_path = manifest_path.parent / "vntts-asset.json"
            checksum = json.loads(checksum_path.read_text(encoding="utf-8"))

            for files in ({}, {"../../outside.wav": "0" * 64}):
                with self.subTest(files=files):
                    checksum["files"] = files
                    checksum_path.write_text(json.dumps(checksum), encoding="utf-8")
                    with self.assertRaisesRegex(ModelIntegrityError, "wrong files"):
                        manager.validate(manifest_path)

    def test_validation_rejects_missing_or_future_voice_checksum_document(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "marcus.wav"
            source.write_bytes(b"local voice data")
            manager = VoicePackManager(root / "managed")
            manifest_path = manager.import_voice("Marcus", [source])
            checksum_path = manifest_path.parent / "vntts-asset.json"
            checksum = json.loads(checksum_path.read_text(encoding="utf-8"))

            checksum_path.unlink()
            with self.assertRaisesRegex(ModelIntegrityError, "missing"):
                manager.validate(manifest_path)
            self.assertFalse(checksum_path.exists())

            for version in (2, True, 1.0, "1"):
                with self.subTest(version=version):
                    checksum["version"] = version
                    checksum_path.write_text(json.dumps(checksum), encoding="utf-8")
                    with self.assertRaisesRegex(ModelIntegrityError, "version"):
                        manager.validate(manifest_path)


if __name__ == "__main__":
    unittest.main()
