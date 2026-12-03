import json
import shutil
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from tests.pregeneration_fixtures import fixture
from tests.test_pregeneration_activation import published_pack
from vntts.pregeneration_activation import OfflinePackActivator
from vntts.pregeneration_pack import OfflinePackPublisher
from vntts.prepared_playback import PreparedPlaybackStore
from vntts.prepared_sequence_status import (
    SequenceUnavailableReason,
    load_sequence_unavailable_reason,
)
from vntts.profiles import GameProfile, GameProfileStore
from vntts.settings import AppSettings, load_app_settings
from vntts.versioned_json import write_versioned_json


class PreparedPlaybackTest(unittest.TestCase):
    def test_restart_restores_the_selected_pack_and_preserves_user_preferences(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.enterContext(
                patch(
                    "vntts.settings.get_settings_path",
                    return_value=root / "settings.json",
                )
            )
            self.enterContext(
                patch(
                    "vntts.profiles.get_profiles_path",
                    return_value=root / "profiles.json",
                )
            )
            job, inputs, generated, _items = fixture(root / "generated")
            reason = SequenceUnavailableReason.MANUAL_BOUNDARY
            pack = OfflinePackPublisher().publish(
                job, inputs, generated, sequence_unavailable_reason=reason
            )
            preferences = AppSettings(
                active_profile_id="game-a",
                output_volume_percent=37,
                speech_rate_percent=135,
                force_live_narrator=True,
            )
            settings_path = preferences.save()
            profile = GameProfile.from_settings(
                "Game", preferences, profile_id=preferences.active_profile_id
            )
            profiles_path = GameProfileStore(profiles=(profile,)).save()
            original_settings = settings_path.read_bytes()
            original_profiles = profiles_path.read_bytes()
            store = PreparedPlaybackStore(root / "playback.json")
            activated = OfflinePackActivator(save_state=store.save).activate(
                preferences, pack, Mock(is_ready=False)
            )

            self.assertEqual(activated.state_path, store.path)
            restarted = PreparedPlaybackStore(store.path).restore(
                load_app_settings(environment={})
            )
            self.assertEqual(restarted, activated.settings)
            self.assertEqual(restarted.game_pack, str(pack.manifest))
            self.assertEqual(restarted.audio_source_policy, "prefer-generated")
            self.assertFalse(restarted.force_live_narrator)
            self.assertEqual(restarted.output_volume_percent, 37)
            self.assertEqual(restarted.speech_rate_percent, 135)
            self.assertIsNone(restarted.live_sequence_plan)
            self.assertEqual(restarted.live_sequence_mode, "off")
            self.assertEqual(
                load_sequence_unavailable_reason(restarted.game_pack), reason
            )
            self.assertEqual(settings_path.read_bytes(), original_settings)
            self.assertEqual(profiles_path.read_bytes(), original_profiles)

    def test_missing_generated_audio_or_state_keeps_preferences(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack = published_pack(root / "generated")
            preferences = AppSettings(output_volume_percent=37)
            store = PreparedPlaybackStore(root / "local" / "playback.json")
            store.save(preferences, pack)
            original = store.path.read_bytes()
            shutil.rmtree(pack.directory)
            with self.assertLogs("vntts.prepared_playback", level="ERROR"):
                self.assertEqual(store.restore(preferences), preferences)
            self.assertEqual(store.path.read_bytes(), original)
            store.path.unlink()
            self.assertEqual(store.restore(preferences), preferences)

    def test_profile_and_source_changes_do_not_reuse_another_selection(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack = published_pack(root / "generated")
            preferences = AppSettings(active_profile_id="a")
            store = PreparedPlaybackStore(root / "playback.json")
            store.save(preferences, pack)
            other = preferences.updated(active_profile_id="b")
            self.assertEqual(store.restore(other), other)
            other_source = preferences.updated(story_index="another-story.json")
            self.assertEqual(store.restore(other_source), other_source)
            changed_volume = preferences.updated(output_volume_percent=42)
            restored = store.restore(changed_volume)
            self.assertEqual(restored.output_volume_percent, 42)
            self.assertEqual(restored.game_pack, str(pack.manifest))
            changed_routing = preferences.updated(
                audio_source_policy="live-tts-only",
                force_live_narrator=True,
                live_sequence_mode="audio-manual",
            )
            routed = store.restore(changed_routing)
            self.assertEqual(routed.game_pack, str(pack.manifest))
            self.assertEqual(routed.audio_source_policy, "live-tts-only")
            self.assertTrue(routed.force_live_narrator)
            self.assertEqual(routed.live_sequence_mode, "audio-manual")
            other_pack = published_pack(root / "other-generated")
            store.save(other, other_pack)
            self.assertEqual(store.restore(preferences).game_pack, str(pack.manifest))
            self.assertEqual(store.restore(other).game_pack, str(other_pack.manifest))

    def test_activation_and_restore_preserve_audio_source_preference(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack = published_pack(root / "generated")
            store = PreparedPlaybackStore(root / "playback.json")
            for policy in ("prefer-generated", "live-tts-only"):
                for narrator in (False, True):
                    with self.subTest(policy=policy, narrator=narrator):
                        preferences = AppSettings(
                            audio_source_policy=policy,
                            force_live_narrator=narrator,
                        )
                        activated = (
                            OfflinePackActivator(save_state=store.save)
                            .activate(preferences, pack, Mock(is_ready=False))
                            .settings
                        )
                        self.assertEqual(activated.audio_source_policy, policy)
                        self.assertFalse(activated.force_live_narrator)
                        self.assertEqual(store.restore(preferences), activated)
                        changed = preferences.updated(
                            audio_source_policy=(
                                "live-tts-only"
                                if policy == "prefer-generated"
                                else "prefer-generated"
                            ),
                            force_live_narrator=not narrator,
                        )
                        restored = store.restore(changed)
                        self.assertEqual(
                            restored.audio_source_policy, changed.audio_source_policy
                        )
                        self.assertEqual(
                            restored.force_live_narrator, changed.force_live_narrator
                        )
                        self.assertEqual(restored.game_pack, str(pack.manifest))

    def test_legacy_saved_routing_does_not_override_current_audio_source_preference(
        self,
    ):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack = published_pack(root / "generated")
            store = PreparedPlaybackStore(root / "playback.json")
            preferences = AppSettings(force_live_narrator=True)
            store.save(preferences, pack)
            document = json.loads(store.path.read_bytes())
            document["profiles"][""]["routing"]["audio_source_policy"] = (
                "prefer-game-audio"
            )
            document["profiles"][""]["routing"]["force_live_narrator"] = False
            store.path.write_text(json.dumps(document), encoding="utf-8")
            restored = store.restore(preferences)
            self.assertEqual(restored.audio_source_policy, "prefer-generated")
            self.assertTrue(restored.force_live_narrator)
            self.assertEqual(restored.game_pack, str(pack.manifest))
            live = store.restore(
                preferences.updated(audio_source_policy="live-tts-only")
            )
            self.assertEqual(live.audio_source_policy, "live-tts-only")

    def test_corrupt_or_changed_state_is_logged_without_changing_preferences(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack = published_pack(root / "generated")
            store = PreparedPlaybackStore(root / "playback.json")
            preferences = AppSettings()
            store.save(preferences, pack)
            document = json.loads(store.path.read_bytes())
            document["profiles"][""]["identity"] = "b" * 64
            for raw in (b"{broken", json.dumps(document).encode()):
                store.path.write_bytes(raw)
                with self.assertLogs("vntts.prepared_playback", level="ERROR"):
                    self.assertEqual(store.restore(preferences), preferences)
                self.assertEqual(store.path.read_bytes(), raw)

    def test_unprofiled_windows_restore_only_their_own_prepared_audio(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack = published_pack(root / "generated")
            other_pack = published_pack(root / "other-generated")
            store = PreparedPlaybackStore(root / "playback.json")
            preferences = AppSettings(capture_mode="window", game_window_title="Game")
            other = preferences.updated(game_window_title="Another game")
            store.save(preferences, pack)
            self.assertEqual(store.restore(other), other)
            self.assertEqual(
                store.restore(
                    preferences.updated(game_window_title="  GAME  ")
                ).game_pack,
                str(pack.manifest),
            )
            store.save(other, other_pack)
            restarted = PreparedPlaybackStore(store.path)
            self.assertEqual(
                restarted.restore(preferences).game_pack, str(pack.manifest)
            )
            self.assertEqual(
                restarted.restore(other).game_pack, str(other_pack.manifest)
            )
            profile = other.updated(active_profile_id="game")
            self.assertEqual(restarted.restore(profile), profile)
            store.save(profile, other_pack)
            self.assertEqual(store.restore(preferences).game_pack, str(pack.manifest))

    def test_legacy_unprofiled_selection_is_not_assigned_to_a_window(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            pack = published_pack(root / "generated")
            store = PreparedPlaybackStore(root / "playback.json")
            preferences = AppSettings()
            store.save(preferences, pack)
            document = json.loads(store.path.read_bytes())
            document.pop("windows")
            store.path.write_text(json.dumps(document), encoding="utf-8")
            window = preferences.updated(
                capture_mode="window", game_window_title="Game"
            )
            self.assertEqual(store.restore(window), window)
            self.assertEqual(store.restore(preferences).game_pack, str(pack.manifest))

    def test_internal_stale_paths_are_ignored_without_resetting_user_settings(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            internal = root / "local" / "pregeneration" / "deleted"
            preferences = AppSettings(
                output_volume_percent=37,
                read_hotkey="<ctrl>+<alt>+r",
                game_pack=str(internal / "game-pack.json"),
                story_index=str(internal / "story.json"),
                voice_manifest=str(internal / "voices.json"),
                generated_audio_manifest=str(internal / "audio.json"),
            )
            with patch(
                "vntts.settings.get_local_data_directory", return_value=root / "local"
            ):
                path = root / "settings.json"
                write_versioned_json(
                    path, preferences.schema_version, asdict(preferences)
                )
                before = path.read_bytes()
                with patch(
                    "vntts.game_pack.import_game_pack",
                    side_effect=AssertionError("stale pack read"),
                ):
                    loaded = load_app_settings(path, environment={})
                self.assertEqual(loaded.output_volume_percent, 37)
                self.assertEqual(loaded.read_hotkey, preferences.read_hotkey)
                self.assertIsNone(loaded.game_pack)
                self.assertIsNone(loaded.story_index)
                self.assertIsNone(loaded.generated_audio_manifest)
                self.assertEqual(path.read_bytes(), before)
                loaded.save(path)
                self.assertEqual(
                    json.loads(path.read_bytes())["output_volume_percent"], 37
                )
                profile = GameProfile.from_settings("Game", preferences)
                self.assertIsNone(profile.game_pack)
                profile_values = profile.to_mapping()
                profile_values["game_pack"] = str(internal / "game-pack.json")
                self.assertIsNone(GameProfile.from_mapping(profile_values).game_pack)
