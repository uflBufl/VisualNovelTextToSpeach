import json
import sys
import unittest
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts.settings import (
    AppSettings,
    audio_source_policies,
    audio_source_policy_labels,
    content_path_import_error,
    content_path_setting_names,
    get_config_directory,
    get_local_data_directory,
    load_app_settings,
    preference_values,
    preserve_loaded_runtime_settings,
    restart_required_setting_changes,
    settings_schema_version,
)


class SettingsTest(unittest.TestCase):
    def test_map_content_is_independent_of_anecdotes(self):
        settings = AppSettings(detect_anecdotes=False)
        self.assertTrue(settings.read_map_content)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            settings.updated(read_map_content=False).save(path)
            self.assertFalse(load_app_settings(path, environment={}).read_map_content)

    def test_scrolling_page_mode_is_opt_in_and_persists(self):
        settings = AppSettings.from_mapping({})
        self.assertFalse(settings.read_screen_pages)
        warnings = []
        invalid = AppSettings.from_mapping(
            {"read_screen_pages": "true"}, warn=warnings.append
        )
        self.assertFalse(invalid.read_screen_pages)
        self.assertIn("read_screen_pages", warnings[0])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            settings.updated(read_screen_pages=True).save(path)
            self.assertTrue(load_app_settings(path, environment={}).read_screen_pages)

    def test_theme_follows_system_by_default_and_persists_without_runtime_restart(self):
        default = AppSettings.from_mapping({})
        self.assertEqual(default.theme_mode, "system")
        for value in (None, "invalid", [], True):
            with self.subTest(value=value):
                self.assertEqual(
                    AppSettings.from_mapping({"theme_mode": value}).theme_mode, "system"
                )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            for mode in ("dark", "light", "system"):
                changed = default.updated(theme_mode=mode)
                changed.save(path)
                self.assertEqual(
                    load_app_settings(path, environment={}).theme_mode, mode
                )
                self.assertEqual(restart_required_setting_changes(default, changed), ())

    def test_legacy_pocket_ignores_model_retained_from_another_engine(self):
        for model in ("xtts_v2", "tts_models/en/vctk/vits", "custom-moss.gguf"):
            with self.subTest(model=model):
                settings = AppSettings.from_mapping(
                    {"speech_backend": "pocket-tts", "tts_model": model}
                )
                self.assertEqual(settings.tts_model, model)
                self.assertIsNone(settings.effective_tts_model)
                self.assertEqual(settings.live_model_choice, "pocket-tts")
        split = AppSettings.from_mapping(
            {
                "speech_backend": "pocket-tts",
                "tts_model": "inactive-xtts",
                "offline_speech_backend": "moss-tts",
                "offline_tts_model": "custom-moss.gguf",
            }
        )
        self.assertIsNone(split.effective_tts_model)
        self.assertEqual(split.offline_tts_model, "custom-moss.gguf")
        reverse = AppSettings.from_mapping(
            {
                "speech_backend": "coqui-xtts",
                "tts_model": "custom-xtts",
                "offline_speech_backend": "pocket-tts",
                "offline_tts_model": "inactive-moss",
            }
        )
        self.assertEqual(reverse.tts_model, "custom-xtts")
        self.assertEqual(reverse.offline_model_choice, "pocket-tts")

    def test_pocket_model_variants_roundtrip_and_switch_without_changing_offline(self):
        original = AppSettings(
            offline_speech_backend="moss-tts", offline_tts_model="custom.gguf"
        )
        for choice in ("english_18m_2026-10", "pocket-tts"):
            original = original.with_live_model(choice)
            restored = AppSettings.from_mapping(asdict(original))
            self.assertEqual(restored.live_model_choice, choice)
            self.assertEqual(restored.offline_speech_backend, "moss-tts")
            self.assertEqual(restored.offline_tts_model, "custom.gguf")

    @patch("sys.platform", "darwin")
    def test_fish_quantization_roundtrips_and_switches_independent_preferences(self):
        from vntts.release_backends import FISH_4BIT_CHOICE
        from vntts.speech.backends.fish.model import MODEL_4BIT_REPO

        original = AppSettings(
            speech_backend="fish-s2-pro",
            offline_speech_backend="fish-s2-pro",
        )
        selected = original.with_live_model(FISH_4BIT_CHOICE)
        self.assertEqual(selected.speech_backend, "fish-s2-pro")
        self.assertEqual(selected.effective_tts_model, MODEL_4BIT_REPO)
        self.assertEqual(selected.offline_model_choice, "fish-s2-pro")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            selected = selected.updated(offline_tts_model=MODEL_4BIT_REPO)
            selected.save(path)
            restored = load_app_settings(path, environment={})
        self.assertEqual(restored.live_model_choice, FISH_4BIT_CHOICE)
        self.assertEqual(restored.offline_model_choice, FISH_4BIT_CHOICE)
        default = restored.with_live_model("fish-s2-pro")
        self.assertIsNone(default.effective_tts_model)
        self.assertEqual(default.offline_model_choice, FISH_4BIT_CHOICE)

    @patch("sys.platform", "win32")
    @patch("platform.machine", lambda: "AMD64")
    def test_windows_fish_migrates_both_preferences_and_roundtrips_q8(self):
        from vntts.speech.backends.fish.model import (
            MODEL_4BIT_REPO,
            MODEL_GGUF,
            MODEL_GGUF_Q8,
            MODEL_GGUF_Q8_IDENTITY,
            MODEL_IDENTITY,
        )
        from vntts.speech.offline_settings import resolve_pregeneration_settings

        old = AppSettings.from_mapping(
            {
                "speech_backend": "fish-s2-pro",
                "tts_model": MODEL_IDENTITY,
                "offline_speech_backend": "fish-s2-pro",
                "offline_tts_model": MODEL_4BIT_REPO,
            }
        )
        self.assertEqual(old.live_model_choice, MODEL_GGUF)
        self.assertEqual(old.offline_model_choice, MODEL_GGUF)
        saved = old.with_live_model(MODEL_GGUF_Q8)
        restored = AppSettings.from_mapping(asdict(saved))
        self.assertEqual(restored.effective_tts_model, MODEL_GGUF_Q8)
        self.assertEqual(
            resolve_pregeneration_settings(restored).effective_tts_model, MODEL_GGUF
        )
        offline = old.updated(offline_tts_model=MODEL_GGUF_Q8_IDENTITY)
        self.assertEqual(offline.live_model_choice, MODEL_GGUF)
        self.assertEqual(
            resolve_pregeneration_settings(offline).effective_tts_model, MODEL_GGUF_Q8
        )

    def test_fish_drama_preferences_roundtrip_without_switching_to_windows_gguf(self):
        from vntts.release_backends import FISH_DRAMA_CHOICE
        from vntts.speech.backends.fish.model import DRAMA_REPO, MODEL_4BIT_REPO
        from vntts.speech.offline_settings import resolve_pregeneration_settings

        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            with patch("sys.platform", "darwin"):
                settings = AppSettings(
                    speech_backend="fish-s2-pro",
                    offline_speech_backend="fish-s2-pro",
                    offline_tts_model=MODEL_4BIT_REPO,
                ).with_live_model(FISH_DRAMA_CHOICE)
                self.assertEqual(settings.effective_tts_model, DRAMA_REPO)
                self.assertEqual(settings.offline_tts_model, MODEL_4BIT_REPO)
                settings.updated(offline_tts_model=DRAMA_REPO).save(path)
            for platform, machine in (("darwin", "arm64"), ("win32", "AMD64")):
                with (
                    self.subTest(platform=platform),
                    patch("sys.platform", platform),
                    patch("platform.machine", return_value=machine),
                ):
                    restored = load_app_settings(path, environment={})
                    self.assertEqual(restored.live_model_choice, FISH_DRAMA_CHOICE)
                    self.assertEqual(restored.offline_model_choice, FISH_DRAMA_CHOICE)
                    self.assertEqual(restored.effective_tts_model, DRAMA_REPO)
                    self.assertEqual(
                        resolve_pregeneration_settings(restored).effective_tts_model,
                        DRAMA_REPO,
                    )

    def test_retired_reference_preference_is_ignored(self):
        for former_choice in (True, False):
            with self.subTest(former_choice=former_choice):
                settings = AppSettings.from_mapping(
                    {"prefer_steady_references": former_choice, "tts_language": "en"}
                )
                self.assertEqual(
                    settings, AppSettings.from_mapping({"tts_language": "en"})
                )
                self.assertNotIn("prefer_steady_references", asdict(settings))

    def test_legacy_pocket_consent_is_ignored_without_becoming_a_setting(self):
        settings = AppSettings.from_mapping({"pocket_gated_model_accepted": True})
        self.assertEqual(settings, AppSettings.from_mapping({}))
        self.assertNotIn("pocket_gated_model_accepted", asdict(settings))

    def test_manual_content_import_matches_preference_path_ownership(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            managed = str(root / "pregeneration" / "jobs" / "job" / "pack.json")
            external = str(root / "pregeneration-exported" / "pack.json")
            with patch("vntts.settings.get_local_data_directory", return_value=root):
                message = content_path_import_error(managed, None)
                self.assertIn("managed in Stories", message)
                self.assertIn("exported external pack", message)
                self.assertEqual(
                    content_path_import_error(f" {managed} ", None), message
                )
                self.assertIsNone(content_path_import_error(managed, managed))
                self.assertIsNone(content_path_import_error(external, managed))
                self.assertIsNone(content_path_import_error("", managed))
                for path, expected in ((managed, None), (external, external)):
                    values = dict.fromkeys(content_path_setting_names, path)
                    self.assertEqual(
                        preference_values(values),
                        dict.fromkeys(content_path_setting_names, expected),
                    )

    def test_snapshot_reuses_one_admission_for_the_same_resolved_pack(self):
        from tests.story_fixtures import write_synthetic_game_pack
        from vntts.game_pack import import_game_pack

        with TemporaryDirectory() as directory:
            root = Path(directory)
            pack, *_ = write_synthetic_game_pack(root / "pack")
            path = root / "settings.json"
            saved = AppSettings(
                game_pack=str(pack),
                game_window_title="Saved game",
                live_sequence_plan="saved-external-sequence.json",
                live_sequence_mode="shadow",
            )
            saved.save(path)
            raw = path.read_bytes()
            snapshots = []
            with patch(
                "vntts.game_pack.import_game_pack", wraps=import_game_pack
            ) as admit:
                loaded = load_app_settings(
                    path,
                    environment={
                        "VNTTS_GAME_PACK": str(
                            pack.parent / ".." / pack.parent.name / pack.name
                        ),
                        "VNTTS_GAME_WINDOW_TITLE": "Temporary game",
                        "VNTTS_LIVE_SEQUENCE_PLAN": "temporary-external-sequence.json",
                    },
                    on_snapshot=lambda settings, revision: snapshots.append(
                        (settings, revision)
                    ),
                )
                admit.assert_called_once()
            baseline, revision = snapshots[0]
            self.assertEqual(revision, sha256(raw).digest())
            self.assertEqual(baseline.game_window_title, "Saved game")
            self.assertEqual(loaded.game_window_title, "Temporary game")
            self.assertEqual(baseline.live_sequence_plan, saved.live_sequence_plan)
            self.assertEqual(
                loaded.live_sequence_plan, "temporary-external-sequence.json"
            )
            self.assertEqual(baseline.voice_manifest, loaded.voice_manifest)
            self.assertNotEqual(baseline.voice_manifest, saved.voice_manifest)
            self.assertEqual(path.read_bytes(), raw)

            # Admission lives only for this load; later corruption is still rejected.
            pack.write_text("not JSON", encoding="utf-8")
            from vntts.game_pack import GamePackError

            with self.assertRaises(GamePackError):
                load_app_settings(path, environment={})

    def test_snapshot_admits_a_distinct_saved_pack_without_environment_overrides(self):
        from tests.story_fixtures import write_synthetic_game_pack
        from vntts.game_pack import import_game_pack

        with TemporaryDirectory() as directory:
            root = Path(directory)
            saved_pack, *_ = write_synthetic_game_pack(root / "saved")
            effective_pack, *_ = write_synthetic_game_pack(root / "effective")
            path = root / "settings.json"
            AppSettings(game_pack=str(saved_pack)).save(path)
            snapshots = []
            with patch(
                "vntts.game_pack.import_game_pack", wraps=import_game_pack
            ) as admit:
                loaded = load_app_settings(
                    path,
                    environment={"VNTTS_GAME_PACK": str(effective_pack)},
                    on_snapshot=lambda settings, _revision: snapshots.append(settings),
                )
                self.assertEqual(admit.call_count, 2)
            self.assertEqual(loaded.game_pack, str(effective_pack.resolve()))
            self.assertEqual(snapshots[0].game_pack, str(saved_pack.resolve()))
            self.assertNotEqual(loaded.voice_manifest, snapshots[0].voice_manifest)

    def test_snapshot_reports_saved_values_before_environment_overrides(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            saved = AppSettings(game_window_title="Saved game")
            saved.save(path)
            raw = path.read_bytes()
            snapshots = []
            loaded = load_app_settings(
                path,
                environment={"VNTTS_GAME_WINDOW_TITLE": "Temporary game"},
                on_snapshot=lambda settings, revision: snapshots.append(
                    (settings, revision)
                ),
            )
        self.assertEqual(loaded.game_window_title, "Temporary game")
        self.assertEqual(snapshots, [(saved, sha256(raw).digest())])

    def test_fallback_snapshot_has_no_revision(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            for raw in (None, "not JSON"):
                with self.subTest(raw=raw):
                    if raw is not None:
                        path.write_text(raw, encoding="utf-8")
                    snapshots = []
                    fallbacks = []
                    loaded = load_app_settings(
                        path,
                        environment={},
                        warn=lambda _message: None,
                        on_fallback=lambda: fallbacks.append(True),
                        on_snapshot=lambda settings, revision: snapshots.append(
                            (settings, revision)
                        ),
                    )
                    defaults = AppSettings(
                        offline_speech_backend="moss-tts", live_model_selected=False
                    )
                    self.assertEqual(loaded, defaults)
                    self.assertEqual(snapshots, [(defaults, None)])
                    self.assertEqual(fallbacks, [True])

    def test_live_model_choice_survives_unrelated_saves_and_keeps_story_engine(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            fresh = load_app_settings(path, environment={})
            fresh.updated(game_window_title="Game").save(path)
            saved = load_app_settings(path, environment={})
            self.assertFalse(saved.live_model_selected)
            chosen = saved.with_live_model("qwen-tts")
            chosen.save(path)
            reopened = load_app_settings(path, environment={})
            self.assertTrue(reopened.live_model_selected)
            self.assertEqual(reopened.speech_backend, "qwen-tts")
            self.assertEqual(
                reopened.offline_speech_backend, fresh.offline_speech_backend
            )
            path.write_text('{"speech_backend": "pocket-tts"}', encoding="utf-8")
            self.assertTrue(load_app_settings(path, environment={}).live_model_selected)

    def test_explicit_home_path_round_trips_between_save_and_load(self):
        with TemporaryDirectory() as directory:
            with patch.dict(
                "os.environ", {"HOME": directory, "USERPROFILE": directory}
            ):
                saved_path = AppSettings(onboarding_completed=True).save(
                    "~/settings.json"
                )
                loaded = load_app_settings(
                    "~/settings.json", environment={}, warn=lambda _message: None
                )

            self.assertEqual(saved_path, Path(directory) / "settings.json")
            self.assertTrue(loaded.onboarding_completed)

    def test_old_navigation_preference_preserves_game_window(self):
        for section in ("stories", "voices", "reading"):
            settings = AppSettings.from_mapping(
                {"last_main_section": section, "game_window_title": "Saved game"}
            )
            self.assertEqual(settings.game_window_title, "Saved game")

    def test_invalid_saved_pack_is_strict_unless_recovery_is_requested(self):
        from vntts.game_pack import GamePackError

        with TemporaryDirectory() as directory:
            root = Path(directory)
            pack = root / "game-pack.json"
            path = root / "settings.json"
            saved = AppSettings(game_pack=str(pack), onboarding_completed=True)
            saved.save(path)
            for damaged in (False, True):
                with self.subTest(corrupt=damaged):
                    if damaged:
                        pack.write_text("not JSON", encoding="utf-8")
                    before = path.read_bytes()
                    with self.assertRaises(GamePackError):
                        load_app_settings(path, environment={})
                    errors = []
                    loaded = load_app_settings(
                        path, environment={}, on_game_pack_error=errors.append
                    )
                    self.assertEqual(loaded.game_pack, saved.game_pack)
                    self.assertTrue(loaded.onboarding_completed)
                    self.assertEqual(len(errors), 1)
                    self.assertEqual(path.read_bytes(), before)

    def test_loaded_runtime_identity_is_preserved_until_restart(self):
        current = AppSettings(
            speech_backend="pocket-tts",
            tts_model="pocket-tts",
            output_volume_percent=100,
        )
        requested = current.updated(
            speech_backend="moss-tts",
            tts_model="local-moss",
            tts_language="English",
            output_volume_percent=35,
        )

        changes = restart_required_setting_changes(current, requested)
        effective = preserve_loaded_runtime_settings(current, requested)

        self.assertEqual(
            changes,
            ("speech_backend", "tts_model", "tts_language"),
        )
        self.assertEqual(effective.speech_backend, "pocket-tts")
        self.assertEqual(effective.tts_model, "pocket-tts")
        self.assertIsNone(effective.tts_language)
        self.assertEqual(effective.output_volume_percent, 35)

    def test_offline_engine_migrates_once_and_changes_independently(self):
        legacy = AppSettings.from_mapping(
            {"speech_backend": "moss-tts", "tts_model": "model.gguf"}
        )
        self.assertEqual(legacy.offline_speech_backend, "moss-tts")
        self.assertEqual(legacy.offline_tts_model, "model.gguf")
        split = legacy.updated(speech_backend="pocket-tts", tts_model=None)
        self.assertEqual(split.offline_speech_backend, "moss-tts")
        self.assertEqual(split.offline_tts_model, "model.gguf")
        self.assertEqual(
            restart_required_setting_changes(legacy, split),
            ("speech_backend", "tts_model"),
        )
        self.assertEqual(
            restart_required_setting_changes(
                split, split.updated(offline_speech_backend="coqui-xtts")
            ),
            (),
        )
        self.assertEqual(AppSettings.from_mapping(asdict(split)), split)
        invalid = AppSettings.from_mapping({"speech_backend": "missing-engine"})
        self.assertEqual(invalid.offline_speech_backend, invalid.speech_backend)

    def test_schema_11_idle_delay_migrates_to_lower_live_latency(self):
        settings = AppSettings.from_mapping(
            {
                "schema_version": 11,
                "live_idle_flush_ms": 700,
            }
        )

        self.assertEqual(settings.schema_version, settings_schema_version)
        self.assertEqual(settings.live_idle_flush_ms, 400)

    def test_current_schema_preserves_an_explicit_idle_delay(self):
        settings = AppSettings.from_mapping(
            {
                "schema_version": settings_schema_version,
                "live_idle_flush_ms": 700,
            }
        )

        self.assertEqual(settings.live_idle_flush_ms, 700)

    def test_speech_backend_can_be_selected_from_environment(self):
        for backend in ("chatterbox-nano", "qwen-tts"):
            with self.subTest(backend=backend):
                settings = AppSettings().with_environment_overrides(
                    {"VNTTS_SPEECH_BACKEND": backend}
                )

                self.assertEqual(settings.speech_backend, backend)
                self.assertEqual(settings.offline_speech_backend, backend)

    def test_normalized_backend_override_preserves_linked_or_split_engines(self):
        for offline in ("moss-tts", "pocket-tts"):
            saved = AppSettings(
                speech_backend="moss-tts", offline_speech_backend=offline
            )
            for raw in ("coqui-xtts", "  coqui-xtts  ", "\ncoqui-xtts\t"):
                with self.subTest(offline=offline, raw=raw):
                    warnings = []
                    effective = saved.with_environment_overrides(
                        {"VNTTS_SPEECH_BACKEND": raw}, warn=warnings.append
                    )
                    self.assertEqual(effective.speech_backend, "coqui-xtts")
                    self.assertEqual(
                        effective.offline_speech_backend,
                        "coqui-xtts" if offline == "moss-tts" else offline,
                    )
                    self.assertEqual(warnings, [])
                    self.assertEqual(saved.speech_backend, "moss-tts")
                    self.assertEqual(saved.offline_speech_backend, offline)

    def test_saved_offline_backend_uses_live_backend_whitespace_normalization(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            for raw in ("coqui-xtts", "  coqui-xtts  ", "\ncoqui-xtts\t"):
                with self.subTest(raw=raw):
                    before = json.dumps(
                        {
                            "schema_version": settings_schema_version,
                            "speech_backend": "pocket-tts",
                            "offline_speech_backend": raw,
                        }
                    ).encode()
                    path.write_bytes(before)
                    warnings = []
                    loaded = load_app_settings(
                        path, environment={}, warn=warnings.append
                    )
                    self.assertEqual(loaded.speech_backend, "pocket-tts")
                    self.assertEqual(loaded.offline_speech_backend, "coqui-xtts")
                    self.assertEqual(warnings, [])
                    self.assertEqual(path.read_bytes(), before)

    def test_qwen_persists_as_live_or_offline_engine(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            for live, offline in (
                ("qwen-tts", "pocket-tts"),
                ("pocket-tts", "qwen-tts"),
            ):
                with self.subTest(live=live, offline=offline):
                    settings = AppSettings.from_mapping(
                        {"speech_backend": live, "offline_speech_backend": offline}
                    )
                    settings.save(path)
                    loaded = load_app_settings(path, environment={})
                    self.assertEqual(
                        (loaded.speech_backend, loaded.offline_speech_backend),
                        (live, offline),
                    )

    def test_invalid_environment_overrides_preserve_saved_settings(self):
        saved = AppSettings(
            live_interval_ms=350,
            output_volume_percent=65,
            speech_backend="moss-tts",
            capture_mode="window",
            live_sequence_mode="audio-manual",
            read_hotkey="<ctrl>+j",
        )
        warnings = []

        effective = saved.with_environment_overrides(
            {
                "VNTTS_LIVE_INTERVAL_MS": "0",
                "VNTTS_OUTPUT_VOLUME_PERCENT": "150",
                "VNTTS_SPEECH_BACKEND": "unknown",
                "VNTTS_CAPTURE_MODE": "unknown",
                "VNTTS_LIVE_SEQUENCE_MODE": "unknown",
                "VNTTS_HOTKEY": "<bad>",
            },
            warn=warnings.append,
        )

        self.assertEqual(effective, saved)
        for field in (
            "live_interval_ms",
            "output_volume_percent",
            "speech_backend",
            "capture_mode",
            "live_sequence_mode",
            "VNTTS_HOTKEY",
        ):
            with self.subTest(field=field):
                self.assertTrue(any(field in warning for warning in warnings))

    def test_pocket_tts_is_the_default_backend(self):
        self.assertEqual(AppSettings().speech_backend, "pocket-tts")

    def test_prepared_audio_is_the_default_audio_source_policy(self):
        self.assertEqual(AppSettings().audio_source_policy, "prefer-generated")
        self.assertEqual(audio_source_policies, ("prefer-generated", "live-tts-only"))
        self.assertEqual(
            tuple(
                audio_source_policy_labels[policy] for policy in audio_source_policies
            ),
            ("Prepared audio, then live TTS", "Live TTS only"),
        )

    def test_legacy_original_audio_policy_is_normalized_at_all_settings_boundaries(
        self,
    ):
        settings = AppSettings(audio_source_policy="prefer-game-audio")
        self.assertEqual(settings.audio_source_policy, "prefer-generated")
        self.assertEqual(
            AppSettings().updated(audio_source_policy="prefer-game-audio"), settings
        )
        for schema in (32, settings_schema_version):
            with self.subTest(schema=schema), TemporaryDirectory() as directory:
                path = Path(directory) / "settings.json"
                path.write_text(
                    json.dumps(
                        {
                            "schema_version": schema,
                            "audio_source_policy": "prefer-game-audio",
                        }
                    ),
                    encoding="utf-8",
                )
                loaded = load_app_settings(path, environment={})
                self.assertEqual(loaded.audio_source_policy, "prefer-generated")
                loaded.save(path)
                self.assertEqual(
                    json.loads(path.read_text(encoding="utf-8"))["audio_source_policy"],
                    "prefer-generated",
                )

    def test_legacy_live_only_default_migrates_but_current_explicit_choice_survives(
        self,
    ):
        legacy = AppSettings.from_mapping(
            {"schema_version": 32, "audio_source_policy": "live-tts-only"}
        )
        self.assertEqual(legacy.audio_source_policy, "prefer-generated")
        self.assertEqual(
            AppSettings(audio_source_policy="live-tts-only").audio_source_policy,
            "live-tts-only",
        )
        current = AppSettings.from_mapping(
            {
                "schema_version": settings_schema_version,
                "audio_source_policy": "live-tts-only",
            }
        )
        self.assertEqual(current.audio_source_policy, "live-tts-only")
        self.assertEqual(
            legacy.with_environment_overrides(
                {"VNTTS_AUDIO_SOURCE_POLICY": "live-tts-only"}
            ).audio_source_policy,
            "live-tts-only",
        )
        self.assertEqual(
            AppSettings.from_mapping(
                {"schema_version": 32, "audio_source_policy": "prefer-game-audio"}
            ).audio_source_policy,
            "prefer-generated",
        )

    def test_ocr_driven_reading_is_the_new_install_default(self):
        self.assertEqual(AppSettings().live_sequence_mode, "off")
        self.assertTrue(AppSettings().auto_advance_enabled)
        self.assertIsNone(AppSettings().live_sequence_plan)

    def test_legacy_planless_auto_migrates_without_changing_bound_or_explicit_modes(
        self,
    ):
        legacy = {"schema_version": 32, "live_sequence_mode": "audio-auto"}
        self.assertEqual(AppSettings.from_mapping(legacy).live_sequence_mode, "off")
        self.assertEqual(
            AppSettings.from_mapping(
                {**legacy, "live_sequence_plan": "plan.json"}
            ).live_sequence_mode,
            "audio-auto",
        )
        self.assertEqual(
            AppSettings.from_mapping(
                {**legacy, "schema_version": settings_schema_version}
            ).live_sequence_mode,
            "audio-auto",
        )
        self.assertEqual(
            AppSettings.from_mapping(legacy)
            .with_environment_overrides({"VNTTS_LIVE_SEQUENCE_MODE": "audio-auto"})
            .live_sequence_mode,
            "audio-auto",
        )

    def test_pre_cutover_settings_retain_conservative_missing_defaults(self):
        settings = AppSettings.from_mapping({"schema_version": 26})

        self.assertEqual(settings.live_sequence_mode, "off")
        self.assertFalse(settings.auto_advance_enabled)

    def test_explicit_pre_cutover_sequence_choice_survives_migration(self):
        settings = AppSettings.from_mapping(
            {
                "schema_version": 26,
                "live_sequence_mode": "audio-manual",
                "auto_advance_enabled": False,
            }
        )

        self.assertEqual(settings.live_sequence_mode, "audio-manual")
        self.assertFalse(settings.auto_advance_enabled)

    def test_sequence_shadow_can_be_selected_from_environment(self):
        settings = AppSettings().with_environment_overrides(
            {
                "VNTTS_LIVE_SEQUENCE_MODE": "shadow",
                "VNTTS_LIVE_SEQUENCE_PLAN": "story/live-sequence.json",
            }
        )

        self.assertEqual(settings.live_sequence_mode, "shadow")
        self.assertEqual(
            settings.live_sequence_plan,
            "story/live-sequence.json",
        )

    def test_sequence_audio_manual_can_be_selected(self):
        settings = AppSettings.from_mapping({"live_sequence_mode": "audio-manual"})

        self.assertEqual(settings.live_sequence_mode, "audio-manual")

    def test_unknown_sequence_mode_fails_closed(self):
        warnings = []

        settings = AppSettings.from_mapping(
            {"live_sequence_mode": "control-the-game"},
            warn=warnings.append,
        )

        self.assertEqual(settings.live_sequence_mode, "off")
        self.assertTrue(any("live_sequence_mode" in value for value in warnings))

    def test_narrator_fallback_is_generated_first_by_default(self):
        self.assertFalse(AppSettings().force_live_narrator)

    def test_anecdote_detection_defaults_on_and_persists_without_changing_scene_text(
        self,
    ):
        settings = AppSettings.from_mapping({"discover_text_layouts": True})
        self.assertTrue(settings.detect_anecdotes)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            for enabled in (False, True):
                settings.updated(detect_anecdotes=enabled).save(path)
                settings = load_app_settings(path, environment={})
                self.assertEqual(settings.detect_anecdotes, enabled)
                self.assertTrue(settings.discover_text_layouts)
                self.assertFalse(settings.speak_anecdote_hints)

    def test_spoken_anecdote_hints_are_opt_in_and_persist(self):
        settings = AppSettings.from_mapping({})
        self.assertFalse(settings.speak_anecdote_hints)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            for enabled in (True, False):
                settings.updated(speak_anecdote_hints=enabled).save(path)
                settings = load_app_settings(path, environment={})
                self.assertEqual(settings.speak_anecdote_hints, enabled)

    def test_narrator_fallback_roles_are_announced_by_default(self):
        self.assertFalse(AppSettings().announce_speaker_changes)
        self.assertEqual(
            AppSettings().effective_speaker_announcement_mode,
            "narrator-fallback-roles",
        )

        enabled = AppSettings.from_mapping({"announce_speaker_changes": True})

        self.assertTrue(enabled.announce_speaker_changes)
        self.assertEqual(enabled.effective_speaker_announcement_mode, "all-speakers")

    def test_narrator_fallback_announcement_mode_is_distinct(self):
        settings = AppSettings.from_mapping(
            {"speaker_announcement_mode": "narrator-fallback-roles"}
        )

        self.assertFalse(settings.announce_speaker_changes)
        self.assertEqual(
            settings.effective_speaker_announcement_mode,
            "narrator-fallback-roles",
        )

    def test_obsolete_voice_assignments_are_ignored(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "settings.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": settings_schema_version,
                        "voice_assignments": {"Narrator": "preset:alba"},
                        "character_voice_defaults": {"Hotelier": "default"},
                    }
                ),
                encoding="utf-8",
            )

            settings = load_app_settings(path, environment={})

        self.assertFalse(settings.force_live_narrator)

    def test_legacy_narrator_assignment_migrates_to_force_live_routing(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "settings.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 21,
                        "voice_assignments": {"Narrator": "preset:alba"},
                    }
                ),
                encoding="utf-8",
            )

            settings = load_app_settings(path, environment={})

        self.assertTrue(settings.force_live_narrator)

    def test_audio_source_policy_can_be_selected_from_environment(self):
        settings = AppSettings().with_environment_overrides(
            {"VNTTS_AUDIO_SOURCE_POLICY": "prefer-game-audio"}
        )

        self.assertEqual(settings.audio_source_policy, "prefer-generated")

    def test_unknown_audio_source_policy_uses_default(self):
        warnings = []

        settings = AppSettings.from_mapping(
            {"audio_source_policy": "surprise-me"},
            warn=warnings.append,
        )

        self.assertEqual(settings.audio_source_policy, "prefer-generated")
        self.assertTrue(any("audio_source_policy" in value for value in warnings))

    def test_unknown_speech_backend_uses_default(self):
        warnings = []

        settings = AppSettings.from_mapping(
            {"speech_backend": "instant-magic"},
            warn=warnings.append,
        )

        self.assertEqual(settings.speech_backend, "pocket-tts")
        self.assertTrue(any("speech_backend" in warning for warning in warnings))

    def test_paths_use_platformdirs(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        config_path = root / "config" / "vntts"
        data_path = root / "data" / "vntts"
        with (
            patch(
                "vntts.application_directories.user_config_path",
                return_value=config_path,
            ) as config,
            patch(
                "vntts.application_directories.user_data_path",
                return_value=data_path,
            ) as data,
        ):
            self.assertEqual(get_config_directory(), config_path)
            self.assertEqual(get_local_data_directory(), data_path)
        app_name = (
            "VisualNovelTextToSpeech"
            if sys.platform in {"darwin", "win32"}
            else "vntts"
        )
        config.assert_called_once_with(app_name, appauthor=False, roaming=True)
        data.assert_called_once_with(app_name, appauthor=False)

    def test_legacy_transport_hotkeys_are_ignored(self):
        legacy = {
            "read_hotkey": "<ctrl>+r",
            "pause_hotkey": "<ctrl>+p",
            "skip_hotkey": "<ctrl>+s",
            "repeat_hotkey": "<ctrl>+e",
            "clear_queue_hotkey": "<ctrl>+x",
            "emergency_stop_hotkey": "<ctrl>+q",
        }
        settings = AppSettings.from_mapping(legacy)
        self.assertEqual(settings.read_hotkey, "<ctrl>+r")
        self.assertTrue(
            all(not hasattr(settings, key) for key in legacy if key != "read_hotkey")
        )
        environment = {
            f"VNTTS_{key.upper()}": "invalid" for key in legacy if key != "read_hotkey"
        }
        warnings = []
        self.assertEqual(
            settings.with_environment_overrides(environment, warn=warnings.append),
            settings,
        )
        self.assertEqual(warnings, [])

    @patch("vntts.speech.backends.pocket.model.pocket_model_ready", lambda: True)
    def test_settings_round_trip_as_json(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "settings.json"
            settings = AppSettings(
                onboarding_completed=True,
                xtts_terms_accepted=True,
                read_hotkey="<ctrl>+r",
                ocr_minimum_confidence=72,
                retain_uncertain_frames=True,
                ocr_diagnostics_directory="custom/ocr-diagnostics",
                capture_mode="window",
                game_window_title="Reverse: 1999",
                tts_model="tts_models/multilingual/multi-dataset/xtts_v2",
                tts_language="en",
                generated_audio_manifest="audio/generated.json",
                live_speaker_corpus="audio/live-speakers.json",
                live_sequence_plan="story/live-sequence.json",
                live_sequence_mode="shadow",
                audio_source_policy="prefer-generated",
                output_volume_percent=72,
                speech_rate_percent=115,
            )

            self.assertEqual(settings.save(path), path)
            loaded = load_app_settings(path, environment={})

        self.assertEqual(loaded, settings)

    def test_live_speaker_corpus_can_be_selected_from_environment(self):
        settings = AppSettings().with_environment_overrides(
            {"VNTTS_LIVE_SPEAKER_CORPUS": "session-speakers.json"}
        )

        self.assertEqual(settings.live_speaker_corpus, "session-speakers.json")

    def test_malformed_settings_file_uses_defaults(self):
        warnings = []
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "settings.json"
            path.write_text("{not-json", encoding="utf-8")

            settings = load_app_settings(path, environment={}, warn=warnings.append)

        self.assertEqual(settings.read_hotkey, AppSettings().read_hotkey)
        self.assertIn("Unable to load settings", warnings[0])

    def test_future_settings_schema_uses_defaults(self):
        warnings = []
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "settings.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": settings_schema_version + 1,
                        "read_hotkey": "<ctrl>+future",
                    }
                ),
                encoding="utf-8",
            )

            settings = load_app_settings(path, environment={}, warn=warnings.append)

        self.assertEqual(
            settings,
            AppSettings(offline_speech_backend="moss-tts", live_model_selected=False),
        )
        self.assertIn("unsupported settings schema version", warnings[0])

    def test_invalid_fields_and_environment_values_do_not_prevent_startup(self):
        warnings = []
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "settings.json"
            path.write_text(
                json.dumps(
                    {
                        "read_hotkey": "<ctrl>+r",
                        "live_interval_ms": 350,
                        "live_stability_frames": "bad",
                    }
                ),
                encoding="utf-8",
            )

            settings = load_app_settings(
                path,
                environment={"VNTTS_LIVE_INTERVAL_MS": "also-bad"},
                warn=warnings.append,
            )

        self.assertEqual(settings.read_hotkey, "<ctrl>+r")
        self.assertEqual(settings.live_interval_ms, 350)
        self.assertEqual(
            settings.live_stability_frames,
            AppSettings().live_stability_frames,
        )
        self.assertTrue(any("VNTTS_LIVE_INTERVAL_MS" in value for value in warnings))

    def test_invalid_mapping_shapes_preserve_custom_fallbacks(self):
        fallback = AppSettings(
            speech_backend="moss-tts",
            tts_profile="custom",
            auto_advance_key="enter",
            audio_source_policy="prefer-game-audio",
            speaker_announcement_mode="all-speakers",
            live_sequence_mode="shadow",
        )
        fields = (
            "speech_backend",
            "tts_profile",
            "auto_advance_key",
            "audio_source_policy",
            "speaker_announcement_mode",
            "live_sequence_mode",
        )

        for field in fields:
            for invalid in (None, 42, [], {}):
                with self.subTest(field=field, invalid=invalid):
                    warnings = []
                    loaded = AppSettings.from_mapping(
                        {field: invalid},
                        fallback=fallback,
                        warn=warnings.append,
                    )

                    self.assertEqual(getattr(loaded, field), getattr(fallback, field))
                    self.assertTrue(warnings)

    def test_invalid_mapping_shapes_use_defaults_without_enabling_sequence(self):
        defaults = AppSettings()
        for field in (
            "speech_backend",
            "tts_profile",
            "auto_advance_key",
            "audio_source_policy",
            "speaker_announcement_mode",
            "live_sequence_mode",
        ):
            for invalid in (None, 42, [], {}):
                with self.subTest(field=field, invalid=invalid):
                    warnings = []
                    loaded = AppSettings.from_mapping(
                        {"schema_version": settings_schema_version, field: invalid},
                        warn=warnings.append,
                    )
                    self.assertEqual(
                        getattr(loaded, field),
                        "off"
                        if field == "live_sequence_mode"
                        else getattr(defaults, field),
                    )
                    self.assertTrue(warnings)

    def test_invalid_capture_mode_falls_back_to_screen(self):
        for invalid in ("desktop-magic", [], {}):
            warnings = []
            settings = AppSettings.from_mapping(
                {"capture_mode": invalid, "read_hotkey": "<ctrl>+r"},
                warn=warnings.append,
            )
            self.assertEqual(settings.capture_mode, "screen")
            self.assertEqual(settings.read_hotkey, "<ctrl>+r")
            self.assertIn("capture_mode", warnings[0])

    def test_ocr_confidence_must_be_between_zero_and_one_hundred(self):
        warnings = []

        settings = AppSettings.from_mapping(
            {"ocr_minimum_confidence": 101},
            warn=warnings.append,
        )

        self.assertEqual(
            settings.ocr_minimum_confidence,
            AppSettings().ocr_minimum_confidence,
        )
        self.assertTrue(
            any("ocr_minimum_confidence" in warning for warning in warnings)
        )

    def test_speech_controls_are_range_checked(self):
        warnings = []

        settings = AppSettings.from_mapping(
            {
                "output_volume_percent": 101,
                "speech_rate_percent": 49,
            },
            warn=warnings.append,
        )

        self.assertEqual(
            settings.output_volume_percent,
            AppSettings().output_volume_percent,
        )
        self.assertEqual(
            settings.speech_rate_percent,
            AppSettings().speech_rate_percent,
        )
        for field in ("output_volume_percent", "speech_rate_percent"):
            self.assertTrue(any(field in warning for warning in warnings))

    def test_invalid_auto_advance_key_falls_back_safely(self):
        warnings = []

        settings = AppSettings.from_mapping(
            {"auto_advance_enabled": True, "auto_advance_key": "delete"},
            warn=warnings.append,
        )

        self.assertTrue(settings.auto_advance_enabled)
        self.assertEqual(settings.auto_advance_key, "space")
        self.assertTrue(any("auto_advance_key" in warning for warning in warnings))


if __name__ == "__main__":
    unittest.main()
