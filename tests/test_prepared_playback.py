import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts.profiles import GameProfile
from vntts.settings import AppSettings, load_app_settings
from vntts.versioned_json import write_versioned_json


class PreparedPreferencesTest(unittest.TestCase):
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
