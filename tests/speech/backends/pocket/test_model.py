import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx2
from huggingface_hub.errors import GatedRepoError

from vntts.huggingface_assets import AssetProgress
from vntts.speech.backends.model_cache import asset_path
from vntts.speech.backends.pocket.model import (
    PINNED_ASSET_SIZES,
    POCKET_18M_MODEL,
    POCKET_DEFAULT_MODEL,
    load_prepared_pocket_model,
    model_assets,
    normalize_pocket_model_name,
    pocket_model_cache,
    pocket_model_ready,
    pocket_public_assets_status,
    pocket_public_model_cache,
    prepare_pocket_model,
    prepare_pocket_public_assets,
    public_model_assets,
    repair_pocket_runtime,
    verify_pocket_runtime_version,
)
from vntts.speech.backends.pocket.model_worker import (
    _authorize,
    _download_originals,
    _progress_bar,
    main,
)
from vntts.speech.errors import TTSConfigurationError


class PocketModelTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        pocket_model_cache.cache_clear()
        self.addCleanup(pocket_model_cache.cache_clear)
        self.fixture_asset_sizes = {}
        self.enterContext(
            patch(
                "vntts.speech.backends.pocket.model.PINNED_ASSET_SIZES",
                self.fixture_asset_sizes,
            )
        )

    def test_source_repair_shows_the_update_command_only_for_local_environments(self):
        (self.root / ".venv").mkdir()
        with (
            patch.dict(os.environ, {"VNTTS_POCKET_TTS_RUNTIME": ""}),
            patch(
                "vntts.speech.runtime.installation.ensure_speech_runtime",
                side_effect=TTSConfigurationError("old package"),
            ),
            patch(
                "vntts.speech.runtime.installation.runtime_installation_available",
                return_value=False,
            ),
            patch(
                "vntts.speech.runtime.paths.source_runtime_project",
                return_value=self.root,
            ),
        ):
            for linked in (False, True):
                with (
                    self.subTest(linked=linked),
                    patch(
                        "vntts.speech.runtime.paths.source_runtime_is_linked",
                        return_value=linked,
                    ),
                    self.assertRaises(TTSConfigurationError) as raised,
                ):
                    repair_pocket_runtime(cancelled=Event(), progress=Mock())
                self.assertEqual(
                    "uv run --no-project python scripts/build.py --run"
                    in str(raised.exception),
                    not linked,
                )

    def config(self):
        return {
            "roots": [str(self.root / "managed"), str(self.root / "old")],
            "assets": [
                [
                    "kyutai/pocket-tts",
                    "pinned",
                    "languages/english/model.safetensors",
                    8,
                ]
            ],
            "model_url": "https://huggingface.co/kyutai/pocket-tts",
        }

    def access_error(self, status):
        response = httpx2.Response(
            status,
            request=httpx2.Request("GET", "https://huggingface.co/kyutai/pocket-tts"),
        )
        return GatedRepoError("private detail", response=response)

    def write_assets(self, root, assets, payload=b"asset"):
        for asset in assets:
            path = asset_path(root, asset)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            self.fixture_asset_sizes[asset] = len(payload)

    def test_model_selection_preserves_the_full_english_default(self):
        for value in (None, "", "pocket-tts", POCKET_DEFAULT_MODEL):
            with self.subTest(value=value):
                self.assertEqual(
                    normalize_pocket_model_name(value), POCKET_DEFAULT_MODEL
                )
        self.assertEqual(
            normalize_pocket_model_name(POCKET_18M_MODEL), POCKET_18M_MODEL
        )
        with self.assertRaises(ValueError):
            model_assets("unsupported")
        self.assertEqual(model_assets(), model_assets(POCKET_DEFAULT_MODEL))

    def test_18m_assets_pin_own_weights_tokenizer_and_all_supported_presets(self):
        from vntts.voices import pocket_tts_preset_voices

        assets = model_assets(POCKET_18M_MODEL)
        public = public_model_assets(POCKET_18M_MODEL)
        self.assertNotEqual(assets[0][0], public[0][0])
        self.assertEqual(assets[1:], public[1:])
        self.assertTrue(all(repo == public[0][0] for repo, _, _ in public))
        self.assertEqual(assets[1][1], "08ffc58775e62aad9409511b9591c9af626270f3")
        self.assertTrue(assets[1][2].endswith("/tokenizer.model"))
        self.assertEqual(PINNED_ASSET_SIZES[assets[0]], 111728528)
        self.assertEqual(PINNED_ASSET_SIZES[public[0]], 111728528)
        self.assertEqual(PINNED_ASSET_SIZES[assets[1]], 59339)
        self.assertEqual(
            {Path(asset[2]).stem for asset in assets[2:]},
            set(pocket_tts_preset_voices),
        )
        self.assertTrue(
            all(asset in PINNED_ASSET_SIZES for asset in (*assets, *public))
        )
        self.assertTrue(set(assets).isdisjoint(model_assets()))

    def test_variant_readiness_does_not_admit_other_model_or_missing_presets(self):
        full = model_assets()
        small = model_assets(POCKET_18M_MODEL)
        public_small = public_model_assets(POCKET_18M_MODEL)
        self.write_assets(self.root, full)
        with (
            patch(
                "vntts.speech.backends.pocket.model.cache_roots",
                return_value=(self.root,),
            ),
            patch("vntts.speech.runtime.paths.resolve_speech_runtime_paths"),
        ):
            self.assertTrue(pocket_model_ready())
            self.assertFalse(pocket_model_ready(POCKET_18M_MODEL))
            self.assertFalse(pocket_public_assets_status(POCKET_18M_MODEL).ready)
            self.write_assets(self.root, public_small)
            self.assertTrue(pocket_public_assets_status(POCKET_18M_MODEL).ready)
            self.assertFalse(pocket_model_ready(POCKET_18M_MODEL))
            self.write_assets(self.root, small[:1])
            self.assertTrue(pocket_model_ready(POCKET_18M_MODEL))
            asset_path(self.root, small[-1]).unlink()
            self.assertFalse(pocket_model_ready(POCKET_18M_MODEL))
            self.assertFalse(pocket_public_assets_status(POCKET_18M_MODEL).ready)
            self.assertTrue(pocket_model_ready())

    def test_18m_preparation_downloads_only_selected_public_assets(self):
        self.fixture_asset_sizes.update(PINNED_ASSET_SIZES)
        assets = public_model_assets(POCKET_18M_MODEL)
        with (
            patch("vntts.speech.runtime.installation.ensure_speech_runtime"),
            patch(
                "vntts.speech.backends.pocket.model.cache_roots",
                return_value=(self.root,),
            ),
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_model_cache",
                side_effect=[None, self.root],
            ),
            patch("vntts.model_download_worker.download_model_snapshot") as download,
        ):
            prepare_pocket_public_assets(
                cancelled=Event(), progress=Mock(), model_name=POCKET_18M_MODEL
            )
        requested = {
            (call.args[0], call.kwargs["revision"], filename)
            for call in download.call_args_list
            for filename in call.kwargs["allow_patterns"]
        }
        self.assertEqual(requested, set(assets))

    def test_18m_sdk_load_uses_selected_config_and_local_public_assets(self):
        import yaml

        config_root = self.root / "config"
        config_root.mkdir()
        (config_root / f"{POCKET_18M_MODEL}.yaml").write_text(
            yaml.safe_dump(
                {
                    "variant": "18m",
                    "weights_path": "remote",
                    "flow_lm": {"lookup_table": {"tokenizer_path": "remote"}},
                }
            )
        )
        assets = public_model_assets(POCKET_18M_MODEL)
        self.write_assets(self.root, assets)
        loaded = []

        def load(*, config):
            loaded.append(yaml.safe_load(config.read_text()))
            return SimpleNamespace(has_voice_cloning=True)

        with (
            patch.dict(
                "sys.modules",
                {
                    "pocket_tts": SimpleNamespace(),
                    "pocket_tts.utils": SimpleNamespace(),
                    "pocket_tts.utils.config": SimpleNamespace(CONFIGS_DIR=config_root),
                },
            ),
            patch(
                "vntts.speech.backends.pocket.model.cache_roots",
                return_value=(self.root,),
            ),
        ):
            model, presets = load_prepared_pocket_model(
                load, model_name=POCKET_18M_MODEL
            )
        self.assertEqual(loaded[0]["variant"], "18m")
        self.assertFalse(model.has_voice_cloning)
        self.assertEqual(
            loaded[0]["weights_path"], str(asset_path(self.root, assets[0]))
        )
        self.assertEqual(
            loaded[0]["flow_lm"]["lookup_table"]["tokenizer_path"],
            str(asset_path(self.root, assets[1])),
        )
        self.assertEqual(presets["alba"], asset_path(self.root, assets[2]))

    def test_public_download_can_use_the_current_login_but_never_prompts(self):
        config = self.config()
        config["assets"][0][0] = "kyutai/pocket-tts-without-voice-cloning"
        with (
            patch(
                "huggingface_hub.hf_hub_download", side_effect=self.access_error(401)
            ) as download,
            patch("vntts.speech.backends.pocket.model_worker._authorize") as authorize,
            patch("vntts.speech.backends.pocket.model_worker._event"),
            self.assertRaises(GatedRepoError),
        ):
            _download_originals(config)
        self.assertIsNone(download.call_args.kwargs["token"])
        authorize.assert_not_called()

    def test_invalid_selection_fails_before_preparing_a_runtime(self):
        with patch(
            "vntts.speech.runtime.installation.ensure_speech_runtime"
        ) as prepare:
            with self.assertRaises(ValueError):
                prepare_pocket_public_assets(
                    cancelled=Event(), progress=Mock(), model_name="unsupported"
                )
            with self.assertRaises(ValueError):
                prepare_pocket_model(
                    cancel_event=Event(),
                    continue_event=Event(),
                    progress=Mock(),
                    authorize=Mock(),
                    model_name="unsupported",
                )
        prepare.assert_not_called()

    def test_18m_size_preflight_uses_only_selected_public_pinned_files(self):
        from vntts.huggingface_assets import SnapshotSize
        from vntts.speech.backends.pocket.model import (
            estimate_pocket_public_assets_download_size,
        )

        def inspect(repo, *, revision, allow_patterns, **kwargs):
            self.assertEqual(kwargs["token"], "shared-grant")
            self.assertEqual(repo, "kyutai/pocket-tts-without-voice-cloning")
            total = sum(PINNED_ASSET_SIZES[(repo, revision, f)] for f in allow_patterns)
            return SnapshotSize(revision, total, 0, total, len(allow_patterns), 0)

        with (
            patch(
                "vntts.speech.backends.pocket.model.cache_roots",
                return_value=(self.root,),
            ),
            patch(
                "vntts.huggingface_auth.hub_download_token", return_value="shared-grant"
            ),
            patch("vntts.huggingface_assets.inspect_snapshot", side_effect=inspect),
        ):
            snapshot = estimate_pocket_public_assets_download_size(POCKET_18M_MODEL)
        assets = public_model_assets(POCKET_18M_MODEL)
        self.assertEqual(
            snapshot.total_bytes, sum(PINNED_ASSET_SIZES[a] for a in assets)
        )
        self.assertEqual(snapshot.remaining_bytes, snapshot.total_bytes)
        self.assertEqual(snapshot.total_files, len(assets))

    def test_pocket_runtime_rejects_the_previous_sdk(self):
        from vntts.speech.errors import TTSConfigurationError

        with patch("vntts.speech.backends.pocket.model.version", return_value="3.0.2"):
            with self.assertRaisesRegex(TTSConfigurationError, r"4\.0\.1 is required"):
                verify_pocket_runtime_version()

    def test_previous_checkpoint_does_not_make_new_pocket_ready(self):
        repo, _revision, filename = model_assets()[0]
        previous = (repo, "39592ff23c9ef80098bb74895d104c26275fe2c9", filename)
        self.write_assets(self.root, (previous, *model_assets()[1:]))
        with patch(
            "vntts.speech.backends.pocket.model.cache_roots", return_value=(self.root,)
        ):
            self.assertFalse(pocket_model_ready())
            self.write_assets(self.root, model_assets()[:1])
            self.assertTrue(pocket_model_ready())
        self.assertTrue(asset_path(self.root, previous).is_file())

    def test_cloning_readiness_rechecks_cached_original_assets_without_network(self):
        self.write_assets(self.root, model_assets(), b"admitted asset")
        with (
            patch(
                "vntts.speech.backends.pocket.model.cache_roots",
                return_value=(self.root,),
            ),
            patch(
                "huggingface_hub.HfApi.repo_info", side_effect=AssertionError("network")
            ),
            patch.object(
                Path, "open", side_effect=AssertionError("readiness must only stat")
            ),
        ):
            self.assertTrue(pocket_model_ready())
            self.assertTrue(pocket_model_ready())
            original = asset_path(self.root, model_assets()[0])
            original.unlink()
            self.assertFalse(pocket_model_ready())
        self.assertTrue(
            all(
                repo in {"kyutai/pocket-tts", "kyutai/pocket-tts-without-voice-cloning"}
                for repo, _rev, _file in model_assets()
            )
        )

    def test_cloning_readiness_rejects_truncated_gated_assets_and_recovers(self):
        self.write_assets(self.root, model_assets())
        with patch(
            "vntts.speech.backends.pocket.model.cache_roots", return_value=(self.root,)
        ):
            self.assertTrue(pocket_model_ready())
            original = asset_path(self.root, model_assets()[0])
            original.write_bytes(b"bad")
            self.assertFalse(pocket_model_ready())
            original.write_bytes(b"asset")
            self.assertTrue(pocket_model_ready())

    def test_cloning_readiness_rediscovers_moved_cache(self):
        old, new = self.root / "old", self.root / "new"
        self.write_assets(old, model_assets())
        with patch(
            "vntts.speech.backends.pocket.model.cache_roots", return_value=(old, new)
        ):
            self.assertTrue(pocket_model_ready())
            old.rename(new)
            self.assertTrue(pocket_model_ready())
            self.assertEqual(pocket_model_cache(), new)

    def test_public_readiness_checks_published_sizes_using_sparse_assets(self):
        with patch(
            "vntts.speech.backends.pocket.model.PINNED_ASSET_SIZES", PINNED_ASSET_SIZES
        ):
            for asset in public_model_assets():
                path = asset_path(self.root, asset)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("wb") as output:
                    output.truncate(PINNED_ASSET_SIZES[asset])
            with (
                patch(
                    "vntts.speech.backends.pocket.model.cache_roots",
                    return_value=(self.root,),
                ),
                patch("vntts.speech.runtime.paths.resolve_speech_runtime_paths"),
                patch(
                    "huggingface_hub.HfApi.repo_info",
                    side_effect=AssertionError("network"),
                ),
            ):
                self.assertTrue(pocket_public_assets_status().ready)
                asset = public_model_assets()[0]
                with asset_path(self.root, asset).open("r+b") as output:
                    output.truncate(PINNED_ASSET_SIZES[asset] - 1)
                self.assertFalse(pocket_public_assets_status().ready)

    def test_download_reports_progress_without_terminal_bars(self):
        report = Mock()
        with _progress_bar(report)(total=100, initial=40, disable=True) as progress:
            progress.update(25)
            progress.update(35)
        self.assertEqual(
            report.call_args_list, [unittest.mock.call(65), unittest.mock.call(100)]
        )

    def test_sdk_xet_reporter_forwards_real_progress_with_terminal_bars_disabled(self):
        from huggingface_hub.utils._xet_progress_reporting import (
            XetDownloadProgressReporter,
        )

        report = Mock()
        with (
            patch("huggingface_hub.utils.tqdm.HF_HUB_DISABLE_PROGRESS_BARS", True),
            XetDownloadProgressReporter(
                reconstruction_desc="model: reconstructing file",
                transfer_desc="model: downloading bytes",
                total=100,
                log_level=0,
                name="huggingface_hub.xet_get",
                tqdm_class=_progress_bar(report),
            ) as progress,
        ):
            self.assertTrue(progress.reconstruction_bar.disable)
            self.assertTrue(progress.transfer_bar.disable)
            progress.update_progress(
                SimpleNamespace(
                    total_bytes_completed=20,
                    total_transfer_bytes_completed=30,
                    total_bytes_completion_rate=10,
                    total_transfer_bytes_completion_rate=15,
                    total_bytes=100,
                )
            )
            report.assert_called_once_with(20)
            progress.update_progress(
                SimpleNamespace(
                    total_bytes_completed=100,
                    total_transfer_bytes_completed=40,
                    total_bytes_completion_rate=10,
                    total_transfer_bytes_completion_rate=15,
                    total_bytes=100,
                )
            )
            self.assertEqual(
                report.call_args_list, [unittest.mock.call(20), unittest.mock.call(100)]
            )

    def test_sdk_http_download_forwards_real_bytes_with_terminal_bars_disabled(self):
        from contextlib import nullcontext

        from huggingface_hub import file_download

        for total in (100, None):
            with self.subTest(total=total):
                response = SimpleNamespace(
                    status_code=200,
                    headers={"Content-Length": str(total)} if total is not None else {},
                    iter_bytes=lambda **_: iter([b"a" * 25, b"b" * 75]),
                )
                output = io.BytesIO()
                report = Mock()
                with (
                    patch(
                        "huggingface_hub.utils.tqdm.HF_HUB_DISABLE_PROGRESS_BARS", True
                    ),
                    patch.object(
                        file_download,
                        "http_stream_backoff",
                        return_value=nullcontext(response),
                    ),
                    patch.object(file_download, "hf_raise_for_status"),
                    patch(
                        "vntts.speech.backends.pocket.model_worker.monotonic",
                        side_effect=[1, 2],
                    ),
                ):
                    file_download.http_get(
                        "https://huggingface.co/model",
                        output,
                        expected_size=total,
                        displayed_filename="model",
                        tqdm_class=_progress_bar(report),
                    )
                self.assertEqual(output.getvalue(), b"a" * 25 + b"b" * 75)
                self.assertEqual(
                    report.call_args_list,
                    [unittest.mock.call(25), unittest.mock.call(100)],
                )

    def test_public_readiness_requires_all_presets_and_detects_removed_assets_offline(
        self,
    ):
        assets = public_model_assets()
        self.assertTrue(all(repo != "kyutai/pocket-tts" for repo, _, _ in assets))
        self.write_assets(self.root, assets)
        with (
            patch(
                "vntts.speech.backends.pocket.model.cache_roots",
                return_value=(self.root,),
            ),
            patch("vntts.speech.runtime.paths.resolve_speech_runtime_paths"),
            patch(
                "huggingface_hub.HfApi.repo_info", side_effect=AssertionError("network")
            ),
        ):
            status = pocket_public_assets_status()
            self.assertTrue(status.ready)
            self.assertEqual(status.snapshot.remaining_bytes, 0)
            self.assertEqual(status.snapshot.cached_files, len(assets))
            asset_path(self.root, assets[-1]).unlink()
            self.assertIsNone(pocket_public_model_cache())
            self.assertFalse(pocket_public_assets_status().ready)

    def test_public_preparation_pins_only_public_assets_and_forwards_transfer_events(
        self,
    ):
        from vntts.huggingface_assets import AssetProgress

        event = AssetProgress("downloading", "Pocket", 123, 456)
        self.fixture_asset_sizes.update(PINNED_ASSET_SIZES)
        progress = Mock()
        cancelled = Event()
        with (
            patch("vntts.speech.runtime.installation.ensure_speech_runtime") as runtime,
            patch(
                "vntts.model_download_worker.download_model_snapshot",
                side_effect=lambda *args, **kwargs: kwargs["progress"](event),
            ) as download,
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_model_cache",
                side_effect=[None, self.root],
            ),
            patch(
                "vntts.speech.backends.pocket.model.cache_roots",
                return_value=(self.root,),
            ),
        ):
            prepare_pocket_public_assets(cancelled=cancelled, progress=progress)
        runtime.assert_called_once()
        for call in download.call_args_list:
            self.assertEqual(call.args, ("kyutai/pocket-tts-without-voice-cloning",))
            self.assertEqual(len(call.kwargs["revision"]), 40)
            self.assertIs(call.kwargs["cancelled"], cancelled)
            self.assertTrue(call.kwargs["allow_patterns"])
        progress.assert_any_call(event)

    def test_public_progress_counts_cached_and_resumed_bytes_across_revisions(self):
        from vntts.huggingface_assets import AssetProgress

        assets = (
            ("public/pocket", "model", "model.safetensors"),
            ("public/pocket", "model", "tokenizer.model"),
            ("public/pocket", "voices", "alba.safetensors"),
            ("public/pocket", "voices", "anna.safetensors"),
        )
        self.fixture_asset_sizes.update(zip(assets, (100, 20, 30, 50), strict=True))
        for asset, size in zip(assets, (40, 20, 30, 10), strict=True):
            path = asset_path(self.root, asset)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x" * size)
        events = []
        snapshots = []

        def download(_repo, *, revision, progress, **_kwargs):
            # The SDK includes the resumed incomplete file in reconstruction,
            # but skips already complete cached files in every revision.
            reconstructed = (0, 40, 60, 100) if revision == "model" else (0, 25, 50)
            for completed in reconstructed:
                event = AssetProgress(
                    "downloading",
                    "Pocket TTS public voices",
                    completed_bytes=200 + completed,
                    completed_files=1,
                    total_files=2,
                    reconstructed_bytes=completed,
                )
                events.append(event)
                with patch(
                    "vntts.speech.backends.pocket.model._asset_bytes",
                    side_effect=AssertionError("progress must not rescan the cache"),
                ):
                    progress(event)

        with (
            patch("vntts.speech.runtime.installation.ensure_speech_runtime"),
            patch(
                "vntts.speech.backends.pocket.model._existing_cloning_cache",
                return_value=None,
            ),
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_model_cache",
                side_effect=[None, self.root],
            ),
            patch(
                "vntts.speech.backends.pocket.model.public_model_assets",
                return_value=assets,
            ),
            patch(
                "vntts.speech.backends.pocket.model.cache_roots",
                return_value=(self.root,),
            ),
            patch(
                "vntts.model_download_worker.download_model_snapshot",
                side_effect=download,
            ),
            patch(
                "huggingface_hub.HfApi.repo_info", side_effect=AssertionError("network")
            ),
        ):
            prepare_pocket_public_assets(cancelled=Event(), progress=snapshots.append)

        self.assertEqual(
            [snapshot.model_bytes for snapshot in snapshots[:-1]],
            [(value, 200) for value in (50, 90, 110, 150, 150, 175, 200)],
        )
        for event, snapshot in zip(events, snapshots, strict=False):
            self.assertEqual(snapshot.completed_bytes, event.completed_bytes)
            self.assertEqual(snapshot.total_bytes, event.total_bytes)
            self.assertEqual(snapshot.completed_files, event.completed_files)
            self.assertEqual(snapshot.total_files, event.total_files)
            self.assertEqual(snapshot.reconstructed_bytes, event.reconstructed_bytes)

    def test_prepared_sdk_load_uses_local_model_tokenizer_and_preset_without_gate(self):
        import yaml

        config_root = self.root / "sdk-config"
        config_root.mkdir()
        (config_root / "english.yaml").write_text(
            yaml.safe_dump(
                {
                    "weights_path": "gated",
                    "weights_path_without_voice_cloning": "fallback",
                    "flow_lm": {"lookup_table": {"tokenizer_path": "remote"}},
                }
            )
        )
        self.write_assets(self.root, public_model_assets(), b"public")
        loaded = []

        def load(*, config):
            loaded.append(yaml.safe_load(config.read_text()))
            return SimpleNamespace(has_voice_cloning=True)

        with (
            patch.dict(
                "sys.modules",
                {
                    "pocket_tts": SimpleNamespace(),
                    "pocket_tts.utils": SimpleNamespace(),
                    "pocket_tts.utils.config": SimpleNamespace(CONFIGS_DIR=config_root),
                },
            ),
            patch(
                "vntts.speech.backends.pocket.model.cache_roots",
                return_value=(self.root,),
            ),
            patch(
                "vntts.speech.backends.pocket.model.pocket_model_cache",
                return_value=None,
            ),
        ):
            model, presets = load_prepared_pocket_model(load)
        self.assertFalse(model.has_voice_cloning)
        self.assertIsNone(loaded[0]["weights_path_without_voice_cloning"])
        self.assertEqual(Path(loaded[0]["weights_path"]).read_bytes(), b"public")
        self.assertEqual(
            Path(loaded[0]["flow_lm"]["lookup_table"]["tokenizer_path"]).read_bytes(),
            b"public",
        )
        self.assertEqual(presets["alba"].read_bytes(), b"public")

    def test_offline_sdk_load_cannot_fall_back_to_download_after_assets_disappear(self):
        from vntts.speech.errors import TTSConfigurationError

        load = Mock(return_value=object())
        with (
            patch.dict(
                "sys.modules",
                {
                    "pocket_tts": SimpleNamespace(),
                    "pocket_tts.utils": SimpleNamespace(),
                    "pocket_tts.utils.config": SimpleNamespace(CONFIGS_DIR=self.root),
                },
            ),
            patch(
                "vntts.speech.backends.pocket.model._existing_cloning_cache",
                return_value=None,
            ),
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_model_cache",
                return_value=None,
            ),
            patch.dict(
                os.environ,
                {
                    "VNTTS_POCKET_TTS_RUNTIME": str(self.root),
                    "HF_HUB_OFFLINE": "1",
                    "VNTTS_POCKET_TTS_LOCAL_ASSETS_ONLY": "1",
                },
            ),
        ):
            with self.assertRaisesRegex(TTSConfigurationError, "Settings > Models"):
                load_prepared_pocket_model(load, explicit_runtime=True)
            load.assert_not_called()
            with patch.dict(os.environ, {"VNTTS_POCKET_TTS_LOCAL_ASSETS_ONLY": "0"}):
                model, presets = load_prepared_pocket_model(load, explicit_runtime=True)
                self.assertIs(model, load.return_value)
                self.assertEqual(presets, {})
                load.assert_called_once_with()
                load.reset_mock()
                load_prepared_pocket_model(
                    load, explicit_runtime=True, model_name=POCKET_18M_MODEL
                )
                load.assert_called_once_with(language=POCKET_18M_MODEL)

    def test_legacy_cached_asset_is_reused_without_authorization(self):
        config = self.config()
        asset = tuple(config["assets"][0][:3])
        previous = asset_path(Path(config["roots"][1]), asset)
        previous.parent.mkdir(parents=True)
        previous.write_bytes(b"original")
        with (
            patch(
                "huggingface_hub.hf_hub_download",
                side_effect=AssertionError("downloaded"),
            ),
            patch("vntts.speech.backends.pocket.model_worker._event"),
        ):
            _download_originals(config)
        self.assertEqual(
            asset_path(Path(config["roots"][0]), asset).read_bytes(),
            b"original",
        )

    def test_cloning_progress_counts_cached_and_resumed_bytes_across_files(self):
        config = self.config()
        target, legacy = map(Path, config["roots"])
        first = tuple(config["assets"][0][:3])
        tokenizer = ("kyutai/public", "public", "tokenizer.model")
        preset = ("kyutai/public", "voices", "alba.safetensors")
        extra = ("kyutai/public", "voices", "vera.safetensors")
        config["assets"].extend([(*tokenizer, 4), (*preset, 6), (*extra, 5)])
        for root, asset, data in (
            (target, first, b"bad"),
            (target, tokenizer, b"text"),
            (legacy, tokenizer, b"text"),
            (legacy, preset, b"preset"),
        ):
            path = asset_path(root, asset)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

        def download(*, repo_id, revision, filename, tqdm_class, **_):
            size = 8 if filename == first[2] else 5
            with tqdm_class(total=size, initial=1, disable=True) as bar:
                bar.update(2)
            path = asset_path(target, (repo_id, revision, filename))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"a" * size)
            return str(path)

        with (
            patch("huggingface_hub.hf_hub_download", side_effect=download) as fetch,
            patch("vntts.speech.backends.pocket.model_worker._event") as event,
        ):
            _download_originals(config)

        self.assertEqual(
            [
                (call.kwargs["downloaded"], call.kwargs["total"])
                for call in event.call_args_list
            ],
            [(10, 23), (13, 23), (18, 23), (21, 23), (23, 23)],
        )
        self.assertTrue(fetch.call_args_list[0].kwargs["force_download"])
        self.assertFalse(fetch.call_args_list[1].kwargs["force_download"])
        self.assertEqual(asset_path(target, preset).read_bytes(), b"preset")

    def test_login_then_genuine_terms_then_original_download(self):
        config = self.config()
        destination = asset_path(
            Path(config["roots"][0]), tuple(config["assets"][0][:3])
        )
        failures = iter((self.access_error(401), self.access_error(403)))

        def download_original(**_):
            failure = next(failures, None)
            if failure is not None:
                raise failure
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"original")
            return str(destination)

        with (
            patch(
                "huggingface_hub.hf_hub_download",
                side_effect=download_original,
            ) as download,
            patch("huggingface_hub.get_token", return_value="credential"),
            patch("vntts.speech.backends.pocket.model_worker._authorize") as authorize,
            patch("vntts.speech.backends.pocket.model_worker._event") as event,
            patch("sys.stdin", io.StringIO("continue\n")),
        ):
            _download_originals(config)
        authorize.assert_called_once_with()
        self.assertIn(
            unittest.mock.call("terms", url=self.config()["model_url"]),
            event.call_args_list,
        )
        self.assertEqual(download.call_count, 3)
        self.assertEqual(download.call_args.kwargs["repo_id"], "kyutai/pocket-tts")

    def test_rejected_terms_do_not_loop_or_claim_readiness(self):
        with (
            patch(
                "huggingface_hub.hf_hub_download", side_effect=self.access_error(403)
            ) as download,
            patch("huggingface_hub.get_token", return_value="credential"),
            patch("vntts.speech.backends.pocket.model_worker._event"),
            patch("sys.stdin", io.StringIO("continue\n")),
            self.assertRaises(GatedRepoError),
        ):
            _download_originals(self.config())
        self.assertEqual(download.call_count, 2)

    def test_authorization_persists_sdk_token_without_exporting_it(self):
        with (
            patch(
                "huggingface_hub.utils._oauth_device.request_device_code",
                return_value={
                    "verification_uri_complete": "https://huggingface.co/oauth/device?user_code=code",
                    "user_code": "code",
                    "expires_in": 600,
                },
            ),
            patch(
                "huggingface_hub.utils._oauth_device.poll_device_token",
                return_value={"access_token": "private-token"},
            ),
            patch("huggingface_hub._login._save_oauth_token") as save,
            patch("vntts.speech.backends.pocket.model_worker._event") as event,
            patch.dict(
                os.environ, {"HF_TOKEN": "expired", "HUGGING_FACE_HUB_TOKEN": "old"}
            ),
        ):
            _authorize()
            self.assertNotIn("HF_TOKEN", os.environ)
            self.assertNotIn("HUGGING_FACE_HUB_TOKEN", os.environ)
        save.assert_called_once_with({"access_token": "private-token"})
        self.assertEqual(
            event.call_args_list[0],
            unittest.mock.call(
                "authorize",
                url="https://huggingface.co/oauth/device?user_code=code",
                code="code",
                expires_in=600,
            ),
        )
        self.assertEqual(
            event.call_args_list[-1],
            unittest.mock.call("progress", message="Preparing Pocket model files..."),
        )
        self.assertNotIn("private-token", repr(event.call_args_list))

    def test_sdk_token_polling_handles_pending_slowdown_and_transient_responses(self):
        from huggingface_hub.utils import _oauth_device

        session = Mock()
        session.post.side_effect = [
            SimpleNamespace(
                status_code=200, json=lambda: {"error": "authorization_pending"}
            ),
            SimpleNamespace(status_code=400, json=lambda: {"error": "slow_down"}),
            SimpleNamespace(status_code=503),
            SimpleNamespace(
                status_code=200, json=Mock(side_effect=ValueError("gateway"))
            ),
            SimpleNamespace(
                status_code=200, json=lambda: {"access_token": "private-token"}
            ),
        ]
        clock = SimpleNamespace(monotonic=Mock(return_value=0), sleep=Mock())
        info = {
            "interval": 5,
            "expires_in": 60,
            "device_code": "private-device",
            "user_code": "code",
            "verification_uri_complete": "https://huggingface.co/oauth/device",
        }
        with (
            patch.object(_oauth_device, "request_device_code", return_value=info),
            patch.object(_oauth_device, "get_session", return_value=session),
            patch.object(_oauth_device, "time", clock),
            patch("huggingface_hub._login._save_oauth_token") as save,
            patch("vntts.speech.backends.pocket.model_worker._event") as event,
        ):
            _authorize()
        save.assert_called_once_with({"access_token": "private-token"})
        self.assertEqual(
            [call.args[0] for call in event.call_args_list],
            ["authorize", "authorization_pending", "progress"],
        )
        self.assertIn("already being used", event.call_args_list[1].kwargs["message"])
        self.assertNotIn("private-device", repr(event.call_args_list))
        self.assertNotIn("private-token", repr(event.call_args_list))
        self.assertTrue(
            all(
                call.args[0].endswith("/oauth/token")
                for call in session.post.call_args_list
            )
        )
        self.assertEqual(
            session.post.call_args.kwargs["data"]["device_code"], "private-device"
        )

    def test_sdk_denial_expiry_and_deadline_are_terminal_without_saving_a_token(self):
        from huggingface_hub.errors import DeviceCodeError
        from huggingface_hub.utils import _oauth_device

        for reason in ("access_denied", "expired_token", "invalid_grant", "deadline"):
            with self.subTest(reason=reason):
                info = {
                    "interval": 5,
                    "expires_in": 60,
                    "device_code": "private-device",
                    "user_code": "code",
                    "verification_uri_complete": "https://huggingface.co/oauth/device",
                }
                session = Mock()
                session.post.return_value = SimpleNamespace(
                    status_code=400, json=lambda: {"error": reason}
                )
                clock = SimpleNamespace(
                    monotonic=Mock(
                        side_effect=[0, 61] if reason == "deadline" else [0, 0]
                    ),
                    sleep=Mock(),
                )
                with (
                    patch.object(
                        _oauth_device, "request_device_code", return_value=info
                    ),
                    patch.object(_oauth_device, "get_session", return_value=session),
                    patch.object(_oauth_device, "time", clock),
                    patch("huggingface_hub._login._save_oauth_token") as save,
                    patch("vntts.speech.backends.pocket.model_worker._event") as event,
                    self.assertRaises(DeviceCodeError) as raised,
                ):
                    _authorize()
                self.assertEqual(
                    raised.exception.error_code,
                    "expired_token" if reason == "deadline" else reason,
                )
                save.assert_not_called()
                if reason == "deadline":
                    session.post.assert_not_called()
                else:
                    session.post.assert_called_once()
                clock.sleep.assert_not_called()
                self.assertEqual(
                    [call.args[0] for call in event.call_args_list],
                    ["authorize", "authorization_pending"],
                )

    def test_declined_and_expired_authorization_have_distinct_retry_guidance(self):
        from huggingface_hub.errors import DeviceCodeError

        for code, message in (
            ("access_denied", "declined"),
            ("expired_token", "expired"),
        ):
            with self.subTest(code=code):
                output = io.StringIO()
                with (
                    patch("sys.stdin", io.StringIO(json.dumps(self.config()) + "\n")),
                    patch("sys.stdout", output),
                    patch(
                        "vntts.speech.backends.pocket.model_worker._download_originals",
                        side_effect=DeviceCodeError(
                            "private response", error_code=code
                        ),
                    ),
                    self.assertRaises(SystemExit),
                ):
                    main()
                result = json.loads(output.getvalue())
                self.assertEqual(result["kind"], "error")
                self.assertIn(message, result["message"])
                self.assertNotIn("private response", result["message"])

    def test_protocol_failure_hides_credentials_and_reports_no_ready(self):
        output = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO(json.dumps(self.config()) + "\n")),
            patch("sys.stdout", output),
            patch(
                "vntts.speech.backends.pocket.model_worker._download_originals",
                side_effect=ValueError("private-token"),
            ),
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertNotIn("private-token", output.getvalue())
        self.assertEqual(json.loads(output.getvalue())["kind"], "error")


class PocketSetupProcessTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.enterContext(
            patch.dict(
                os.environ, {"XDG_CACHE_HOME": str(self.root / "cache")}, clear=True
            )
        )
        self.cancel = Event()
        self.continue_event = Event()
        self.enterContext(
            patch(
                "vntts.speech.runtime.installation.ensure_speech_runtime",
                return_value=(self.root, self.root / "python", self.root / "site"),
            )
        )
        self.enterContext(
            patch("vntts.speech.runtime.ownership.claim_runtime", return_value=None)
        )
        self.enterContext(
            patch("vntts.huggingface_auth._app_home", return_value=self.root)
        )
        manager = self.enterContext(patch("vntts.model_assets.ModelAssetManager"))
        manager.return_value.huggingface_environment.return_value = {
            "HF_HOME": str(self.root)
        }
        self.enterContext(
            patch(
                "vntts.speech.backends.pocket.model.cache_roots",
                return_value=(self.root,),
            )
        )
        self.terminate = self.enterContext(
            patch("vntts.huggingface_auth.terminate_running_process")
        )

    def process(self, events):
        return SimpleNamespace(
            stdin=Mock(),
            stdout=io.StringIO("".join(json.dumps(event) + "\n" for event in events)),
            wait=Mock(),
            returncode=0,
        )

    def test_18m_cloning_setup_sends_only_selected_assets_to_worker(self):
        process = self.process([{"kind": "ready"}])
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_model_ready",
                side_effect=[False, True],
            ) as ready,
            patch("vntts.huggingface_auth.launch_process", return_value=process),
        ):
            prepare_pocket_model(
                cancel_event=self.cancel,
                continue_event=self.continue_event,
                progress=Mock(),
                authorize=Mock(),
                model_name=POCKET_18M_MODEL,
            )
        payload = json.loads(process.stdin.write.call_args.args[0])
        self.assertEqual(
            payload["assets"],
            [
                [*asset, PINNED_ASSET_SIZES[asset]]
                for asset in model_assets(POCKET_18M_MODEL)
            ],
        )
        self.assertTrue(
            all(call.args == (POCKET_18M_MODEL,) for call in ready.call_args_list)
        )

    def test_parent_delivers_auth_and_terms_then_publishes_local_ready(self):
        process = self.process(
            [
                {
                    "kind": "authorize",
                    "url": "https://huggingface.co/oauth/device",
                    "code": "code",
                    "expires_in": 600,
                },
                {"kind": "authorization_pending", "message": "Waiting for sign-in"},
                {"kind": "terms"},
                {"kind": "download", "downloaded": 45, "total": 100},
                {"kind": "ready"},
            ]
        )
        observed = []

        def authorize(url, code, expires_in):
            observed.append((url, code, expires_in))
            if not code:
                self.continue_event.set()

        progress = Mock()
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_model_ready",
                side_effect=[False, True],
            ),
            patch(
                "vntts.huggingface_auth.launch_process", return_value=process
            ) as launched,
        ):
            prepare_pocket_model(
                cancel_event=self.cancel,
                continue_event=self.continue_event,
                progress=progress,
                authorize=authorize,
            )
        self.assertEqual(
            observed[0], ("https://huggingface.co/oauth/device", "code", 600)
        )
        self.assertEqual(
            observed[-1], ("https://huggingface.co/kyutai/pocket-tts", "", 0)
        )
        self.assertEqual(
            [call.args[0] for call in progress.call_args_list],
            [
                AssetProgress("authorization", "Waiting for sign-in"),
                AssetProgress(
                    "downloading", "Pocket TTS voice cloning", model_bytes=(45, 100)
                ),
            ],
        )
        self.assertEqual(process.stdin.write.call_args.args, ("continue\n",))
        self.assertEqual(
            launched.call_args.kwargs["env"]["HF_ENDPOINT"], "https://huggingface.co"
        )
        self.terminate.assert_called_once_with(process)

    def test_cancel_while_waiting_for_model_terms_stops_child(self):
        from vntts.speech.runtime.preparation import RuntimePreparationCancelled

        process = self.process([{"kind": "terms"}])
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_model_ready",
                return_value=False,
            ),
            patch("vntts.huggingface_auth.launch_process", return_value=process),
            self.assertRaises(RuntimePreparationCancelled),
        ):
            prepare_pocket_model(
                cancel_event=self.cancel,
                continue_event=self.continue_event,
                progress=Mock(),
                authorize=lambda *_: self.cancel.set(),
            )
        self.terminate.assert_called_once_with(process)
        process.stdin.close.assert_called_once_with()

    def test_cancel_takes_precedence_over_terms_continuation(self):
        from vntts.speech.runtime.preparation import RuntimePreparationCancelled

        process = self.process([{"kind": "terms"}])

        def cancel_and_continue(*_):
            self.cancel.set()
            self.continue_event.set()

        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_model_ready",
                return_value=False,
            ),
            patch("vntts.huggingface_auth.launch_process", return_value=process),
            self.assertRaises(RuntimePreparationCancelled),
        ):
            prepare_pocket_model(
                cancel_event=self.cancel,
                continue_event=self.continue_event,
                progress=Mock(),
                authorize=cancel_and_continue,
            )
        self.assertFalse(
            any(
                call.args == ("continue\n",)
                for call in process.stdin.write.call_args_list
            )
        )
        self.terminate.assert_called_once_with(process)

    def test_cancel_while_polling_sign_in_stops_child_without_delivering_queued_events(
        self,
    ):
        from vntts.speech.runtime.preparation import RuntimePreparationCancelled

        process = self.process(
            [
                {
                    "kind": "authorize",
                    "url": "https://huggingface.co/oauth/device",
                    "code": "old",
                    "expires_in": 600,
                },
                {"kind": "download", "downloaded": 25, "total": 100},
                {"kind": "ready"},
            ]
        )
        progress = Mock()
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_model_ready",
                return_value=False,
            ),
            patch("vntts.huggingface_auth.launch_process", return_value=process),
            self.assertRaises(RuntimePreparationCancelled),
        ):
            prepare_pocket_model(
                cancel_event=self.cancel,
                continue_event=self.continue_event,
                progress=progress,
                authorize=lambda *_: self.cancel.set(),
            )
        progress.assert_not_called()
        self.terminate.assert_called_once_with(process)

    def test_existing_local_model_does_not_start_setup_process(self):
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_model_ready",
                return_value=True,
            ),
            patch("vntts.huggingface_auth.launch_process") as launched,
        ):
            prepare_pocket_model(
                cancel_event=self.cancel,
                continue_event=self.continue_event,
                progress=Mock(),
                authorize=Mock(),
            )
        launched.assert_not_called()

    def test_old_login_is_reused_without_overwriting_shared_token_path(self):
        token = self.root / "cache" / "huggingface" / "token"
        token.parent.mkdir(parents=True)
        token.write_text("previous-login")
        process = self.process([{"kind": "ready"}])
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_model_ready",
                side_effect=[False, True],
            ),
            patch(
                "vntts.huggingface_auth.launch_process", return_value=process
            ) as launched,
        ):
            prepare_pocket_model(
                cancel_event=self.cancel,
                continue_event=self.continue_event,
                progress=Mock(),
                authorize=Mock(),
            )
        self.assertEqual(launched.call_args.kwargs["env"]["HF_TOKEN"], "previous-login")
        self.assertNotIn("HF_TOKEN_PATH", launched.call_args.kwargs["env"])
        self.assertEqual(token.read_text(), "previous-login")
