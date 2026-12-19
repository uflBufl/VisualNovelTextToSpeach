import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from durable_file import atomic_write_bytes  # noqa: E402
from PySide6.QtCore import QEvent, Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton  # noqa: E402

from tests.qt_task_fixtures import destruction_threads  # noqa: E402
from tests.story_fixtures import write_synthetic_game_pack  # noqa: E402
from vntts.ocr.corrections import OCRCorrectionStore  # noqa: E402
from vntts.ocr.regions import (  # noqa: E402
    CAPTURE_COORDINATE_SPACE,
    CaptureRegionNeedsCalibration,
    DialogRegion,
    OCRRegions,
    get_dialog_region,
    save_dialog_region,
    save_story_region,
)
from vntts.profiles import (  # noqa: E402
    GameProfile,
    GameProfileStore,
    profiles_schema_version,
    resolve_story_region,
)
from vntts.profiles_ui import GameProfilesDialog  # noqa: E402
from vntts.settings import AppSettings  # noqa: E402
from vntts.ui_text import plain_label_text  # noqa: E402


class GameProfileStoreTest(unittest.TestCase):
    def test_legacy_coordinates_preserved_and_unknown_coordinates_require_recalibration(
        self,
    ):
        profile = GameProfile.from_settings("Game", AppSettings())
        values = profile.to_mapping()
        values.pop("coordinate_space")
        legacy = GameProfile.from_mapping(values, source_schema=9)
        self.assertEqual(legacy.dialog_region, profile.dialog_region)
        self.assertEqual(legacy.coordinate_space, CAPTURE_COORDINATE_SPACE)
        values["coordinate_space"] = "unrecognized-space"
        unknown = GameProfile.from_mapping(values)
        self.assertTrue(unknown.needs_recalibration)
        self.assertEqual(unknown.dialog_region, profile.dialog_region)
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(CaptureRegionNeedsCalibration):
                get_dialog_region(
                    unknown.dialog_region, coordinate_space=unknown.coordinate_space
                )
        unchanged = unknown.updated_from_settings(AppSettings())
        self.assertTrue(unchanged.needs_recalibration)
        recalibrated = unknown.updated_from_settings(
            AppSettings(), region=unknown.dialog_region
        )
        self.assertFalse(recalibrated.needs_recalibration)
        with patch.dict(os.environ, {"VNTTS_DIALOG_REGION": "0,0,1,1"}):
            self.assertEqual(
                get_dialog_region(
                    unknown.dialog_region, coordinate_space=unknown.coordinate_space
                ),
                DialogRegion(0, 0, 1, 1),
            )

    def test_schema8_profile_migrates_without_ocr_regions(self):
        profile = GameProfile.from_settings("Game", AppSettings())
        values = profile.to_mapping()
        values.pop("ocr_regions", None)
        values["id"] = "legacy"
        values["name"] = "Legacy"

        migrated = GameProfile.from_mapping(values, source_schema=8)

        self.assertIsNone(migrated.ocr_regions)

    def test_resolved_ocr_regions_persist_only_calibration_rectangles(self):
        regions = OCRRegions(
            DialogRegion(0.1, 0.1, 0.3, 0.2),
            DialogRegion(0.1, 0.4, 0.7, 0.5),
            _resolved=True,
        )
        profile = GameProfile.from_settings("Game", AppSettings(), ocr_regions=regions)

        values = profile.to_mapping()
        restored = GameProfile.from_mapping(values)

        self.assertEqual(restored.ocr_regions, regions)
        self.assertFalse(restored.ocr_regions._resolved)

    def test_settings_update_preserves_layout_but_region_recalibration_clears_it(self):
        regions = OCRRegions(
            speaker=DialogRegion(0.1, 0.6, 0.3, 0.08),
            dialogue=DialogRegion(0.1, 0.7, 0.8, 0.2),
        )
        profile = GameProfile.from_settings("Game", AppSettings(), ocr_regions=regions)

        self.assertEqual(
            profile.updated_from_settings(AppSettings(ocr_language="eng")).ocr_regions,
            regions,
        )
        self.assertEqual(
            profile.updated_from_settings(
                AppSettings(), region=profile.dialog_region
            ).ocr_regions,
            regions,
        )
        self.assertIsNone(
            profile.updated_from_settings(
                AppSettings(), region=DialogRegion(0.0, 0.7, 1.0, 0.3)
            ).ocr_regions
        )
        replacement = OCRRegions(
            speaker=DialogRegion(0.05, 0.72, 0.25, 0.06),
            dialogue=DialogRegion(0.05, 0.8, 0.9, 0.15),
        )
        self.assertEqual(
            profile.updated_from_settings(
                AppSettings(),
                region=DialogRegion(0.0, 0.7, 1.0, 0.3),
                ocr_regions=replacement,
            ).ocr_regions,
            replacement,
        )

    def test_legacy_update_region_clears_layout(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            regions = OCRRegions(
                speaker=DialogRegion(0.1, 0.6, 0.3, 0.08),
                dialogue=DialogRegion(0.1, 0.7, 0.8, 0.2),
            )
            store = GameProfileStore(path)
            profile = store.create("Game", AppSettings(), ocr_regions=regions)

            updated = store.update_region(profile.id, profile.dialog_region)

        self.assertIsNone(updated.ocr_regions)

    def test_update_capture_regions_persists_both_regions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            store = GameProfileStore(path)
            profile = store.create("Game", AppSettings())
            region = DialogRegion(0.0, 0.65, 1.0, 0.35)
            regions = OCRRegions(
                speaker=DialogRegion(0.1, 0.66, 0.3, 0.08),
                dialogue=DialogRegion(0.1, 0.75, 0.8, 0.2),
            )

            updated = store.update_capture_regions(profile.id, region, regions)
            loaded = GameProfileStore.load(path).get(profile.id)

        self.assertEqual(updated.dialog_region, region)
        self.assertEqual(updated.ocr_regions, regions)
        self.assertEqual(loaded, updated)

    def test_update_capture_regions_does_not_publish_after_stale_write(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            store = GameProfileStore(path)
            profile = store.create("Game", AppSettings())
            before = store.profiles
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(OSError, "changed on disk"):
                store.update_capture_regions(
                    profile.id,
                    profile.dialog_region,
                    OCRRegions(
                        speaker=DialogRegion(0.1, 0.66, 0.3, 0.08),
                        dialogue=DialogRegion(0.1, 0.75, 0.8, 0.2),
                    ),
                )

        self.assertEqual(store.profiles, before)

    def test_profile_round_trips_all_game_specific_settings(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "profiles.json"
            region = DialogRegion(0.1, 0.6, 0.8, 0.3)
            settings = AppSettings(
                capture_mode="window",
                game_window_title="Reverse: 1999",
                ocr_language="eng+jpn",
                voice_manifest="voices/reverse-1999.json",
                story_index="story/reverse-1999.jsonl",
                live_sequence_plan="story/live-sequence.json",
                live_sequence_mode="audio-manual",
                generated_audio_manifest="audio/generated.json",
                audio_source_policy="prefer-generated",
                force_live_narrator=False,
            )
            store = GameProfileStore(path)

            profile = store.create("Reverse: 1999", settings, region=region)
            loaded = GameProfileStore.load(path)

        self.assertEqual(loaded.get(profile.id), profile)
        applied = profile.apply(AppSettings())
        self.assertEqual(applied.active_profile_id, profile.id)
        self.assertEqual(applied.game_window_title, "Reverse: 1999")
        self.assertEqual(applied.ocr_language, "eng+jpn")
        self.assertEqual(applied.voice_manifest, "voices/reverse-1999.json")
        self.assertEqual(applied.story_index, "story/reverse-1999.jsonl")
        self.assertEqual(applied.live_sequence_plan, "story/live-sequence.json")
        self.assertEqual(applied.live_sequence_mode, "audio-manual")
        self.assertEqual(applied.generated_audio_manifest, "audio/generated.json")
        self.assertEqual(applied.audio_source_policy, "prefer-generated")
        self.assertFalse(applied.force_live_narrator)
        updated = profile.updated_from_settings(
            settings.updated(
                capture_mode="screen",
                game_window_title=None,
                ocr_language="pol",
                voice_manifest="voices/other.json",
                force_live_narrator=True,
            )
        )
        self.assertEqual((updated.id, updated.name), (profile.id, profile.name))
        self.assertEqual(updated.dialog_region, region)
        applied_update = updated.apply(AppSettings())
        self.assertEqual(applied_update.capture_mode, "screen")
        self.assertIsNone(applied_update.game_window_title)
        self.assertEqual(applied_update.ocr_language, "pol")
        self.assertEqual(applied_update.voice_manifest, "voices/other.json")
        self.assertTrue(applied_update.force_live_narrator)
        new_region = DialogRegion(0.2, 0.5, 0.7, 0.4)
        self.assertEqual(
            updated.updated_from_settings(settings, region=new_region).dialog_region,
            new_region,
        )

    def test_renaming_a_duplicate_preserves_the_original_and_its_settings(self):
        with TemporaryDirectory() as directory:
            store = GameProfileStore(Path(directory) / "profiles.json")
            settings = AppSettings(
                game_window_title="Original window", ocr_language="pol"
            )
            original = store.create(
                "Game", settings, region=DialogRegion(0.1, 0.6, 0.8, 0.3)
            )

            duplicate = store.duplicate(original.id, "Game copy")
            self.assertNotEqual(duplicate.id, original.id)
            store.rename(duplicate.id, "Second game")
            reloaded = GameProfileStore.load(store.path)
            self.assertEqual(reloaded.get(original.id), original)
            copy = reloaded.get(duplicate.id)
            self.assertEqual(copy.name, "Second game")
            self.assertEqual(copy.game_window_title, "Original window")
            self.assertEqual(copy.ocr_language, "pol")
            self.assertEqual(copy.dialog_region, original.dialog_region)

            self.assertEqual(reloaded.remove(original.id), original)
            self.assertEqual(GameProfileStore.load(store.path).profiles, [copy])

    def test_failed_profile_writes_preserve_saved_state_and_allow_retry(self):
        with TemporaryDirectory() as directory:
            store = GameProfileStore(Path(directory) / "profiles.json")
            profile = store.create(
                "Game", AppSettings(), region=DialogRegion(0.1, 0.6, 0.8, 0.3)
            )
            saved = store.path.read_bytes()
            for method, arguments in (
                (store.create, ("Other", AppSettings())),
                (store.duplicate, (profile.id, "Copy")),
                (store.rename, (profile.id, "Renamed")),
                (store.remove, (profile.id,)),
                (
                    store.update_from_settings,
                    (profile.id, AppSettings(game_window_title="Changed")),
                ),
                (store.update_region, (profile.id, DialogRegion(0.2, 0.2, 0.5, 0.5))),
                (
                    store.update_story_region,
                    (profile.id, DialogRegion(0.1, 0.1, 0.9, 0.9)),
                ),
            ):
                with self.subTest(operation=method.__name__):
                    disk_error = OSError("disk full")
                    with (
                        patch(
                            "vntts.versioned_json.atomic_write_bytes",
                            side_effect=disk_error,
                        ),
                        self.assertRaises(OSError) as raised,
                    ):
                        method(*arguments)
                    self.assertIs(raised.exception, disk_error)
                    self.assertEqual(store.profiles, [profile])
                    self.assertEqual(store.path.read_bytes(), saved)

            store.rename(profile.id, "Renamed")
            self.assertEqual(
                GameProfileStore.load(store.path).get(profile.id).name, "Renamed"
            )

    def test_profile_replacement_while_saving_preserves_external_data_until_reload(
        self,
    ):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            store = GameProfileStore(path)
            profile = store.create(
                "Original", AppSettings(), region=DialogRegion(0.1, 0.6, 0.8, 0.3)
            )
            revision = store._revision
            external = GameProfile.from_settings(
                "External",
                AppSettings(game_window_title="Foreign"),
                region=profile.dialog_region,
            )
            foreign = (
                json.dumps(
                    {
                        "schema_version": profiles_schema_version,
                        "profiles": [profile.to_mapping(), external.to_mapping()],
                    },
                    indent=2,
                ).encode()
                + b"\n"
            )
            replacement = path.with_name("external.json")
            replacement.write_bytes(foreign)

            def replace_after_write(destination, payload):
                result = atomic_write_bytes(destination, payload)
                if Path(destination) == path:
                    replacement.replace(path)
                return result

            with (
                patch(
                    "vntts.versioned_json.atomic_write_bytes",
                    side_effect=replace_after_write,
                ) as write,
                self.assertRaisesRegex(OSError, "changed while saving"),
            ):
                store.rename(profile.id, "Mine")
            write.assert_called_once()
            self.assertEqual(store.profiles, [profile])
            self.assertEqual(store._revision, revision)
            self.assertEqual(path.read_bytes(), foreign)
            with self.assertRaisesRegex(OSError, "changed on disk"):
                store.rename(profile.id, "Retry")
            self.assertEqual(path.read_bytes(), foreign)

            reloaded = GameProfileStore.load(path)
            reloaded.rename(profile.id, "Recovered")
            saved = GameProfileStore.load(path)
            self.assertEqual(saved.get(profile.id).name, "Recovered")
            self.assertEqual(saved.get(external.id), external)

    def test_stale_store_cannot_overwrite_another_store(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            original = GameProfileStore(path)
            profile = original.create("Game", AppSettings())
            first = GameProfileStore.load(path)
            stale = GameProfileStore.load(path)
            first.rename(profile.id, "Renamed")

            with self.assertRaisesRegex(OSError, "changed on disk"):
                stale.remove(profile.id)
            with self.assertRaisesRegex(OSError, "changed on disk"):
                stale.save()

            self.assertEqual(stale.get(profile.id).name, "Game")
            self.assertEqual(
                GameProfileStore.load(path).get(profile.id).name, "Renamed"
            )

    def test_loaded_profiles_use_the_revision_of_the_decoded_snapshot(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            initial = GameProfileStore(path)
            initial.create("A", AppSettings())
            snapshot_a = path.read_bytes()
            external = GameProfileStore.load(path)
            external.create("B", AppSettings())
            snapshot_b = path.read_bytes()
            path.write_bytes(snapshot_a)

            from vntts.profiles import load_versioned_json as original_loader

            def load_b_then_restore_a(*args, **kwargs):
                path.write_bytes(snapshot_b)
                document = original_loader(*args, **kwargs)
                path.write_bytes(snapshot_a)
                return document

            with patch(
                "vntts.profiles.load_versioned_json",
                side_effect=load_b_then_restore_a,
            ):
                loaded = GameProfileStore.load(path)

            self.assertEqual([profile.name for profile in loaded.profiles], ["A", "B"])
            with self.assertRaisesRegex(OSError, "changed on disk"):
                loaded.create("C", AppSettings())

            self.assertEqual(
                [profile.name for profile in GameProfileStore.load(path).profiles],
                ["A"],
            )

    def test_restore_publishes_only_after_save_and_preserves_profile(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            store = GameProfileStore(path)
            remaining = store.create("Remaining", AppSettings())
            removed = store.create(
                "Removed",
                AppSettings(game_window_title="Game"),
                region=DialogRegion(0.2, 0.4, 0.7, 0.4),
            )
            store.remove(removed.id)
            before = path.read_bytes()
            disk_error = OSError("disk full")
            with (
                patch(
                    "vntts.versioned_json.atomic_write_bytes",
                    side_effect=disk_error,
                ) as write,
                self.assertRaisesRegex(OSError, "disk full") as raised,
            ):
                store.restore(removed)
            self.assertIs(raised.exception, disk_error)
            write.assert_called_once()
            self.assertEqual(store.profiles, [remaining])
            self.assertEqual(path.read_bytes(), before)

            store.restore(removed)
            self.assertEqual(store.profiles, [remaining, removed])
            self.assertEqual(GameProfileStore.load(path).profiles, store.profiles)
            with self.assertRaisesRegex(ValueError, "profile IDs must be unique"):
                store.restore(removed)

    def test_malformed_profile_ids_are_rejected_without_rewriting_the_file(self):
        profile = GameProfile.from_settings("Game", AppSettings())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            for invalid in (None, 0, False, [], {}, "", "   "):
                with self.subTest(profile_id=invalid):
                    values = {**profile.to_mapping(), "id": invalid}
                    with self.assertRaisesRegex(ValueError, "nonempty strings"):
                        GameProfile.from_mapping(values)
                    path.write_text(
                        json.dumps(
                            {
                                "schema_version": profiles_schema_version,
                                "profiles": [values],
                            }
                        ),
                        encoding="utf-8",
                    )
                    before = path.read_bytes()
                    warnings = []
                    loaded = GameProfileStore.load(path, warn=warnings.append)
                    self.assertEqual(loaded.profiles, [])
                    self.assertIn("nonempty strings", warnings[0])
                    self.assertEqual(path.read_bytes(), before)

    def test_profile_persists_and_preflights_game_pack_on_activation(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory).resolve()
            path = root / "profiles.json"
            pack, *_ = write_synthetic_game_pack(root / "pack")
            store = GameProfileStore(path)
            profile = store.create(
                "Packaged game",
                AppSettings(game_pack=str(pack)),
            )
            loaded = GameProfileStore.load(path).get(profile.id)
            applied = loaded.apply(AppSettings())

        self.assertEqual(applied.active_profile_id, profile.id)
        self.assertEqual(loaded.game_pack, str(pack))
        self.assertEqual(applied.game_pack, str(pack.resolve()))
        self.assertEqual(applied.story_index, str(pack.parent / "story-index.jsonl"))
        self.assertEqual(
            applied.voice_manifest, str(pack.parent / "voice-manifest.json")
        )
        self.assertEqual(
            applied.generated_audio_manifest, str(pack.parent / "generated-audio.json")
        )

    def test_legacy_profile_without_audio_policy_uses_prepared_audio(self):
        profile = GameProfile.from_mapping(
            {
                "id": "legacy",
                "name": "Legacy game",
                "capture_mode": "screen",
                "dialog_region": {
                    "left": 0.1,
                    "top": 0.6,
                    "width": 0.8,
                    "height": 0.3,
                },
            }
        )

        self.assertEqual(profile.audio_source_policy, "prefer-generated")

    def test_only_legacy_profiles_migrate_the_saved_live_only_default(self):
        values = GameProfile.from_settings(
            "Game", AppSettings(audio_source_policy="live-tts-only")
        ).to_mapping()
        migrated = GameProfile.from_mapping(values, source_schema=12)
        self.assertEqual(migrated.audio_source_policy, "prefer-generated")
        self.assertEqual(
            migrated.apply(AppSettings()).audio_source_policy, "prefer-generated"
        )
        current = GameProfile.from_mapping(
            values, source_schema=profiles_schema_version
        )
        self.assertEqual(current.audio_source_policy, "live-tts-only")
        values["audio_source_policy"] = "prefer-game-audio"
        self.assertEqual(
            GameProfile.from_mapping(values, source_schema=12).audio_source_policy,
            "prefer-generated",
        )
        current = GameProfile.from_mapping(
            values, source_schema=profiles_schema_version
        )
        self.assertEqual(current.audio_source_policy, "prefer-generated")
        self.assertEqual(
            current.to_mapping()["audio_source_policy"], "prefer-generated"
        )
        self.assertEqual(
            current.apply(AppSettings()).audio_source_policy, "prefer-generated"
        )

    def test_only_legacy_planless_auto_profiles_migrate_to_ocr_reading(self):
        values = GameProfile.from_settings(
            "Game", AppSettings(live_sequence_mode="audio-auto")
        ).to_mapping()
        self.assertEqual(
            GameProfile.from_mapping(values, source_schema=12).live_sequence_mode, "off"
        )
        self.assertEqual(
            GameProfile.from_mapping(values).live_sequence_mode, "audio-auto"
        )
        values["live_sequence_plan"] = "plan.json"
        self.assertEqual(
            GameProfile.from_mapping(values, source_schema=12).live_sequence_mode,
            "audio-auto",
        )

    def test_invalid_optional_profile_fields_keep_saved_profile_usable(self):
        base = {
            "id": "saved",
            "name": "Saved game",
            "capture_mode": "screen",
            "dialog_region": {"left": 0.1, "top": 0.6, "width": 0.8, "height": 0.3},
        }
        cases = (
            ("capture_mode", [], "capture_mode", "screen"),
            ("live_sequence_mode", [], "live_sequence_mode", "off"),
            ("ocr_language", "  ", "ocr_language", "eng"),
            ("ocr_language", 42, "ocr_language", "eng"),
        )
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "profiles.json"
            for field, value, attribute, expected in cases:
                with self.subTest(field=field, value=value):
                    path.write_text(
                        json.dumps(
                            {
                                "schema_version": profiles_schema_version,
                                "profiles": [{**base, field: value}],
                            }
                        ),
                        encoding="utf-8",
                    )
                    warnings = []
                    loaded = GameProfileStore.load(path, warn=warnings.append)
                    profile = loaded.get("saved")

                    self.assertIsNotNone(profile)
                    self.assertEqual(
                        getattr(profile.apply(AppSettings()), attribute), expected
                    )
                    self.assertEqual(warnings, [])

    def test_legacy_profile_narrator_assignment_migrates_to_force_live_routing(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "profiles.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 4,
                        "profiles": [
                            {
                                "id": "legacy",
                                "name": "Legacy game",
                                "capture_mode": "screen",
                                "dialog_region": {
                                    "left": 0.1,
                                    "top": 0.6,
                                    "width": 0.8,
                                    "height": 0.3,
                                },
                                "voice_assignments": {"Narrator": "preset:alba"},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            store = GameProfileStore.load(path)
            profile = store.get("legacy")
            store.save()
            saved_schema = json.loads(path.read_text(encoding="utf-8"))[
                "schema_version"
            ]

        self.assertTrue(profile.force_live_narrator)
        self.assertEqual(saved_schema, profiles_schema_version)

    def test_current_profile_ignores_obsolete_narrator_assignment(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "profiles.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": profiles_schema_version,
                        "profiles": [
                            {
                                "id": "current",
                                "name": "Current game",
                                "capture_mode": "screen",
                                "dialog_region": {
                                    "left": 0.1,
                                    "top": 0.6,
                                    "width": 0.8,
                                    "height": 0.3,
                                },
                                "voice_assignments": {"Narrator": "preset:alba"},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            profile = GameProfileStore.load(path).get("current")

        self.assertFalse(profile.force_live_narrator)

    def test_duplicate_profile_names_are_rejected_case_insensitively(self):
        with TemporaryDirectory() as temporary_directory:
            store = GameProfileStore(Path(temporary_directory) / "profiles.json")
            store.create("Game", AppSettings())

            with self.assertRaisesRegex(ValueError, "already exists"):
                store.create("game", AppSettings())

    def test_save_rejects_duplicate_profiles_before_publication(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "profiles.json"
            profiles = (
                GameProfile.from_settings("First", AppSettings(), profile_id="same"),
                GameProfile.from_settings("Second", AppSettings(), profile_id="same"),
            )

            with self.assertRaisesRegex(ValueError, "profile IDs must be unique"):
                GameProfileStore(path, profiles).save()

            self.assertFalse(path.exists())

    def test_duplicate_profile_ids_fall_back_to_empty_store(self):
        warnings = []
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "profiles.json"
            profiles = (
                GameProfile.from_settings("First", AppSettings(), profile_id="same"),
                GameProfile.from_settings("Second", AppSettings(), profile_id="same"),
            )
            path.write_text(
                json.dumps(
                    {
                        "schema_version": profiles_schema_version,
                        "profiles": [profile.to_mapping() for profile in profiles],
                    }
                ),
                encoding="utf-8",
            )
            original = path.read_bytes()
            store = GameProfileStore.load(path, warn=warnings.append)
            with self.assertRaisesRegex(OSError, "changed on disk"):
                store.save()
            self.assertEqual(path.read_bytes(), original)

        self.assertEqual(store.profiles, [])
        self.assertIn("profile IDs must be unique", warnings[0])

    def test_future_profile_schema_falls_back_to_empty_store(self):
        warnings = []
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "profiles.json"
            path.write_text(
                json.dumps(
                    {"schema_version": profiles_schema_version + 1, "profiles": []}
                ),
                encoding="utf-8",
            )
            original = path.read_bytes()
            store = GameProfileStore.load(path, warn=warnings.append)
            with self.assertRaisesRegex(OSError, "changed on disk"):
                store.save()
            self.assertEqual(path.read_bytes(), original)

        self.assertEqual(store.profiles, [])
        self.assertIn("unsupported game profiles schema version", warnings[0])

    def test_incomplete_profile_region_is_reported_as_invalid(self):
        values = {
            "id": "damaged",
            "name": "Damaged game",
            "capture_mode": "screen",
            "dialog_region": {"left": 0.1},
        }
        with self.assertRaisesRegex(ValueError, "dialog_region top must be a number"):
            GameProfile.from_mapping(values)

        warnings = []
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "profiles.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": profiles_schema_version,
                        "profiles": [values],
                    }
                ),
                encoding="utf-8",
            )
            store = GameProfileStore.load(path, warn=warnings.append)

        self.assertEqual(store.profiles, [])
        self.assertIn("dialog_region top must be a number", warnings[0])


class GameProfilesDialogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def create_dialog(self, settings, store, corrections=None):
        dialog = GameProfilesDialog(settings, store, corrections)
        self.addCleanup(
            self.application.sendPostedEvents, dialog, QEvent.Type.DeferredDelete
        )
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        return dialog

    def test_duplicate_failure_cleanup_destroys_dialog_on_gui_thread(self):
        for interrupt in (False, True):
            with self.subTest(interrupt=interrupt):
                observed = []

                class Probe(GameProfilesDialogTest):
                    def create_dialog(self, *args):
                        dialog = super().create_dialog(*args)
                        observed.append((dialog, destruction_threads(dialog)))
                        if interrupt:
                            self.fail("interrupted after dialog creation")
                        return dialog

                case = Probe("test_failed_correction_copy_removes_incomplete_duplicate")
                result = case.run()
                self.assertEqual(result.errors, [])
                self.assertEqual(len(result.failures), int(interrupt))
                if interrupt:
                    self.assertIn(
                        "interrupted after dialog creation", result.failures[0][1]
                    )
                self.assertEqual([threads for _, threads in observed], [[get_ident()]])

    def test_search_selects_profile_without_applying_until_use(self):
        with TemporaryDirectory() as directory:
            store = GameProfileStore(Path(directory) / "profiles.json")
            active = store.create(
                "Active game",
                AppSettings(capture_mode="window", game_window_title="Active window"),
            )
            other = store.create(
                "Other game",
                AppSettings(capture_mode="window", game_window_title="Other window"),
            )
            third = store.create(
                "Third game",
                AppSettings(capture_mode="window", game_window_title="Third window"),
            )
            dialog = self.create_dialog(AppSettings(active_profile_id=active.id), store)
            dialog.show()
            dialog.profiles.setFocus()
            self.application.processEvents()
            picker = dialog.profiles

            QTest.keyClicks(picker.lineEdit(), "oThEr")
            self.assertTrue(picker.view().isVisible())
            self.assertTrue(picker.view().isRowHidden(picker.findData(active.id)))
            self.assertFalse(picker.view().isRowHidden(picker.findData(other.id)))
            self.assertTrue(picker.view().isRowHidden(picker.findData(third.id)))
            self.assertEqual(picker.currentData(), active.id)
            self.assertEqual(dialog.settings().active_profile_id, active.id)
            self.assertIn("Active window", plain_label_text(dialog.summary))
            QTest.keyClick(picker.view(), Qt.Key.Key_Escape)
            self.assertTrue(dialog.isVisible())
            self.assertEqual(picker.currentData(), active.id)

            QTest.keyClicks(picker.lineEdit(), "missing")
            QTest.keyClick(picker.view(), Qt.Key.Key_Return)
            self.assertTrue(dialog.isVisible())
            self.assertEqual(picker.currentData(), active.id)
            self.assertEqual(dialog.settings().active_profile_id, active.id)

            picker.hidePopup()
            QTest.keyClicks(picker.lineEdit(), "oThEr")
            QTest.keyClick(picker.view(), Qt.Key.Key_Return)
            self.assertEqual(picker.currentData(), other.id)
            self.assertIn("Other window", plain_label_text(dialog.summary))
            self.assertEqual(dialog.settings().active_profile_id, active.id)
            self.assertTrue(dialog.isVisible())

            QTest.keyClicks(picker.lineEdit(), "hIrD")
            index = picker.model().index(picker.findData(third.id), 0)
            position = picker.view().visualRect(index).center()
            QTest.mouseClick(
                picker.view().viewport(), Qt.MouseButton.LeftButton, pos=position
            )
            self.assertEqual(picker.currentData(), third.id)
            self.assertIn("Third window", plain_label_text(dialog.summary))
            self.assertEqual(dialog.settings().active_profile_id, active.id)
            self.assertTrue(dialog.isVisible())
            dialog.use_button.click()
            self.assertEqual(dialog.settings().active_profile_id, third.id)
            self.assertFalse(dialog.isVisible())

    def test_save_setup_preserves_capture_recalibration_requirement(self):
        with TemporaryDirectory() as directory:
            values = GameProfile.from_settings("Active", AppSettings()).to_mapping()
            values["coordinate_space"] = "unrecognized-space"
            values["story_region"] = DialogRegion(0, 0, 1, 1).to_json()
            active = GameProfile.from_mapping(values)
            store = GameProfileStore(Path(directory) / "profiles.json", [active])
            dialog = self.create_dialog(active.apply(AppSettings()), store)
            with patch.object(dialog, "_ask_name", return_value="Saved setup"):
                dialog.create_button.click()

            copied = GameProfileStore.load(store.path).get(
                dialog.profiles.currentData()
            )
            self.assertIsNotNone(copied)
            self.assertNotEqual(copied.id, active.id)
            self.assertEqual(copied.dialog_region, active.dialog_region)
            self.assertEqual(copied.coordinate_space, active.coordinate_space)
            self.assertTrue(copied.needs_recalibration)
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(CaptureRegionNeedsCalibration):
                    get_dialog_region(
                        copied.dialog_region, coordinate_space=copied.coordinate_space
                    )
            self.assertIsNone(copied.story_region)

    def test_save_setup_reports_unusable_default_capture_coordinates(self):
        with TemporaryDirectory() as directory:
            store = GameProfileStore(Path(directory) / "profiles.json")
            dialog = self.create_dialog(AppSettings(), store)
            with (
                patch.object(dialog, "_ask_name", return_value="Saved setup"),
                patch(
                    "vntts.profiles_ui.resolve_capture_calibration",
                    side_effect=CaptureRegionNeedsCalibration("Recalibrate the area"),
                ),
                patch("vntts.profiles_ui.QMessageBox.warning") as warning,
            ):
                dialog.create_button.click()

            warning.assert_called_once_with(
                dialog, "Unable to create profile", "Recalibrate the area"
            )
            self.assertFalse(store.profiles)

    def test_create_profile_copies_active_capture_layout(self):
        with TemporaryDirectory() as temporary_directory:
            store = GameProfileStore(Path(temporary_directory) / "profiles.json")
            regions = OCRRegions(
                speaker=DialogRegion(0.1, 0.05, 0.3, 0.1),
                dialogue=DialogRegion(0.1, 0.2, 0.8, 0.7),
            )
            active = store.create(
                "Active game",
                AppSettings(),
                region=DialogRegion(0.0, 0.6, 1.0, 0.4),
                ocr_regions=regions,
            )
            story = DialogRegion(0, 0, 1, 1)
            active = store.update_story_region(active.id, story)
            dialog = self.create_dialog(
                AppSettings(active_profile_id=active.id),
                store,
            )
            with patch.object(dialog, "_ask_name", return_value="Copied setup"):
                dialog.create_button.click()

            selected_id = dialog.profiles.currentData()
            self.assertNotEqual(selected_id, active.id)
            reloaded = GameProfileStore.load(store.path)
            self.assertEqual(reloaded.get(active.id), active)
            copied = reloaded.get(selected_id)
            saved = json.loads(store.path.read_text(encoding="utf-8"))
            saved_copy = next(
                profile for profile in saved["profiles"] if profile["id"] == selected_id
            )
            self.assertEqual(
                saved_copy["ocr_regions"],
                {
                    "speaker": regions.speaker.to_json(),
                    "dialogue": regions.dialogue.to_json(),
                },
            )

        self.assertEqual(copied.name, "Copied setup")
        self.assertEqual(copied.dialog_region, active.dialog_region)
        self.assertEqual(copied.ocr_regions, regions)
        self.assertEqual(
            resolve_story_region(copied.apply(AppSettings()), reloaded), story
        )

    def test_save_setup_copies_default_story_only_for_matching_capture_target(self):
        with TemporaryDirectory() as directory:
            region_file = Path(directory) / "region.json"
            region = DialogRegion(0, 0.6, 1, 0.4)
            story = DialogRegion(0, 0, 1, 1)
            save_dialog_region(region, region_file)
            save_story_region(
                story, region_file, capture_mode="screen", game_window_title=None
            )
            with patch(
                "vntts.ocr.regions.get_dialog_region_file", return_value=region_file
            ):
                for settings, expected in (
                    (AppSettings(), story),
                    (
                        AppSettings(capture_mode="window", game_window_title="Other"),
                        None,
                    ),
                ):
                    with self.subTest(settings=settings):
                        store = GameProfileStore(
                            Path(directory) / f"{settings.capture_mode}.json"
                        )
                        dialog = self.create_dialog(settings, store)
                        with patch.object(
                            dialog, "_ask_name", return_value="Saved setup"
                        ):
                            dialog.create_button.click()
                        reloaded = GameProfileStore.load(store.path)
                        copied = reloaded.get(dialog.profiles.currentData())
                        self.assertEqual(copied.story_region, expected)
                        self.assertEqual(
                            resolve_story_region(copied.apply(settings), reloaded),
                            expected,
                        )

    def test_save_setup_does_not_copy_story_from_different_capture_target(self):
        with TemporaryDirectory() as directory:
            store = GameProfileStore(Path(directory) / "profiles.json")
            active = store.create("Active", AppSettings())
            store.update_story_region(active.id, DialogRegion(0, 0, 1, 1))
            settings = AppSettings(
                active_profile_id=active.id,
                capture_mode="window",
                game_window_title="Other",
            )
            dialog = self.create_dialog(settings, store)
            with patch.object(dialog, "_ask_name", return_value="Saved setup"):
                dialog.create_button.click()
            copied = GameProfileStore.load(store.path).get(
                dialog.profiles.currentData()
            )
            self.assertIsNone(copied.story_region)

    def test_active_and_selected_profiles_have_distinct_actions(self):
        with TemporaryDirectory() as temporary_directory:
            store = GameProfileStore(Path(temporary_directory) / "profiles.json")
            first = store.create("Active game", AppSettings())
            second = store.create("Other game", AppSettings(ocr_language="pol"))
            dialog = self.create_dialog(
                AppSettings(active_profile_id=first.id),
                store,
            )

            self.assertEqual(dialog.active_status.text(), "Active game")
            self.assertTrue(dialog.close_button.isDefault())
            self.assertFalse(dialog.use_button.isEnabled())
            self.assertEqual(dialog.use_button.text(), "Already active")
            self.assertFalse(dialog.remove_button.isEnabled())
            self.assertIn("Activate another", dialog.remove_button.toolTip())
            with patch.object(QMessageBox, "exec") as prompt:
                dialog.remove_profile()
            prompt.assert_not_called()

            dialog.profiles.setCurrentIndex(dialog.profiles.findData(second.id))

            self.assertEqual(dialog.active_status.text(), "Active game")
            summary = plain_label_text(dialog.summary)
            self.assertIn("Capture:", summary)
            self.assertIn("Game content:", summary)
            self.assertIn("Audio source:", summary)
            self.assertIn("Character voices:", summary)
            self.assertTrue(dialog.use_button.isDefault())
            self.assertTrue(dialog.use_button.isEnabled())
            self.assertEqual(dialog.use_button.text(), "Use profile")
            self.assertTrue(dialog.remove_button.isEnabled())
            self.assertEqual(
                dialog.use_button.accessibleName(),
                "Activate selected game profile",
            )
            self.assertEqual(dialog.settings().active_profile_id, first.id)
            dialog.use_button.click()
            self.assertEqual(dialog.settings().active_profile_id, second.id)
            self.assertEqual(dialog.settings().ocr_language, "pol")

    def test_empty_profile_manager_explains_its_only_available_action(self):
        with TemporaryDirectory() as temporary_directory:
            store = GameProfileStore(Path(temporary_directory) / "profiles.json")
            dialog = self.create_dialog(AppSettings(), store)

            self.assertEqual(
                dialog.active_status.text(),
                "No stored profile is active",
            )
            self.assertIn("No profiles yet", dialog.summary.text())
            self.assertIn(
                "capture target and areas, OCR language, content and audio routing",
                dialog.summary.text(),
            )
            self.assertTrue(dialog.create_button.isEnabled())
            self.assertEqual(
                dialog.create_button.text(),
                "Save setup...",
            )
            self.assertTrue(
                any(
                    button.text() == "Close"
                    for button in dialog.findChildren(QPushButton)
                )
            )
            self.assertFalse(dialog.duplicate_button.isEnabled())
            self.assertFalse(dialog.rename_button.isEnabled())
            self.assertFalse(dialog.remove_button.isEnabled())
            self.assertFalse(dialog.use_button.isEnabled())
            self.assertTrue(dialog.profile_selection.isHidden())
            self.assertTrue(dialog.profile_actions.isHidden())
            self.assertTrue(dialog.summary_heading.isHidden())
            self.assertTrue(dialog.create_button.isDefault())

    def test_summary_preserves_capture_audio_and_standalone_content_meaning(self):
        with TemporaryDirectory() as temporary_directory:
            store = GameProfileStore(Path(temporary_directory) / "profiles.json")
            profile = store.create(
                "Game <special>",
                AppSettings(
                    capture_mode="window",
                    game_window_title=None,
                    audio_source_policy="live-tts-only",
                    force_live_narrator=False,
                    story_index="/games/<special>/story.json",
                    voice_manifest="/voices/same-name.json",
                ),
            )
            dialog = self.create_dialog(AppSettings(), store)
            summary = plain_label_text(dialog.summary)
            self.assertIn("Window not selected", summary)
            self.assertNotIn("Full screen", summary)
            self.assertIn("saved dialogue box", summary)
            self.assertIn("Narrator: Follows audio source", summary)
            self.assertNotIn("prepared audio first", summary)
            self.assertIn("Game content: story.json", summary)
            dialog.copy_settings.click()
            copied = self.application.clipboard().text()
            self.assertIn("/games/<special>/story.json", copied)
            self.assertIn("/voices/same-name.json", copied)
            self.assertIsNone(dialog.settings().active_profile_id)
            self.assertEqual(dialog.current_profile().id, profile.id)

    def test_summary_names_screen_region_capture(self):
        with TemporaryDirectory() as temporary_directory:
            store = GameProfileStore(Path(temporary_directory) / "profiles.json")
            store.create("Game", AppSettings(capture_mode="screen"))
            dialog = self.create_dialog(AppSettings(), store)
            self.assertIn("Capture: Screen region", plain_label_text(dialog.summary))

    def test_pack_summary_does_not_promise_stale_loose_manifest_paths(self):
        with TemporaryDirectory() as temporary_directory:
            store = GameProfileStore(Path(temporary_directory) / "profiles.json")
            store.create(
                "Pack profile",
                AppSettings(
                    game_pack="/games/<special>/pack.json",
                    voice_manifest="/old/voices.json",
                    generated_audio_manifest="/old/audio.json",
                    force_live_narrator=True,
                ),
            )
            with patch("vntts.game_pack.import_game_pack") as load_pack:
                dialog = self.create_dialog(AppSettings(), store)
                summary = plain_label_text(dialog.summary)
                self.assertIn("Character voices: From game pack", summary)
                self.assertIn("Prepared audio: From game pack", summary)
                self.assertIn("Narrator: Always live TTS", summary)
                self.assertNotIn("/old/", dialog.summary.toolTip())
                load_pack.assert_not_called()

    def test_long_summary_remains_scrollable_with_visible_completion_actions(self):
        with TemporaryDirectory() as temporary_directory:
            store = GameProfileStore(Path(temporary_directory) / "profiles.json")
            store.create(
                "A long game profile name " * 5,
                AppSettings(
                    capture_mode="window", game_window_title="Game <title> " * 50
                ),
            )
            dialog = self.create_dialog(AppSettings(), store)
            font = dialog.font()
            font.setPointSize(font.pointSize() + 4)
            dialog.setFont(font)
            dialog.resize(520, 410)
            dialog.show()
            self.application.processEvents()
            self.assertIn("Game <title>", plain_label_text(dialog.summary))
            scrollbar = dialog.summary_scroll.verticalScrollBar()
            self.assertGreater(scrollbar.maximum(), 0)
            scrollbar.setValue(scrollbar.maximum())
            self.assertEqual(scrollbar.value(), scrollbar.maximum())
            self.assertTrue(dialog.use_button.isVisibleTo(dialog))
            self.assertLessEqual(
                dialog.use_button.mapTo(
                    dialog, dialog.use_button.rect().bottomRight()
                ).y(),
                dialog.contentsRect().bottom(),
            )
            self.assertGreater(dialog.profiles.width(), 250)

    def test_failed_correction_copy_removes_incomplete_duplicate(self):
        with TemporaryDirectory() as temporary_directory:
            store = GameProfileStore(Path(temporary_directory) / "profiles.json")
            original = store.create("Original", AppSettings())
            corrections = Mock(profile_entries={original.id: {"name": "Name"}})
            corrections.copy_profile.side_effect = OSError("disk full")
            dialog = self.create_dialog(AppSettings(), store, corrections)
            with (
                patch.object(dialog, "_ask_name", return_value="Copy"),
                patch.object(QMessageBox, "warning") as warning,
            ):
                with self.assertLogs("vntts.profiles_ui", level="ERROR") as logged:
                    dialog.duplicate_profile()

            self.assertEqual([profile.id for profile in store.profiles], [original.id])
            self.assertIn("disk full", warning.call_args.args[-1])
            self.assertIn("Unable to duplicate game profile", logged.output[0])

    def test_remove_profile_escape_keeps_profile_and_corrections(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            store = GameProfileStore(root / "profiles.json")
            active = store.create("Active game", AppSettings())
            removable = store.create("Other game", AppSettings())
            correction_store = OCRCorrectionStore(
                root / "corrections.json",
                profile_entries={removable.id: {"Vertln": "Vertin"}},
            )
            dialog = self.create_dialog(
                AppSettings(active_profile_id=active.id),
                store,
                correction_store,
            )
            dialog.profiles.setCurrentIndex(dialog.profiles.findData(removable.id))
            prompt_evidence = {}

            def cancel_prompt():
                prompt = self.application.activeModalWidget()
                self.assertIsInstance(prompt, QMessageBox)
                prompt_evidence["text"] = prompt.text()
                prompt_evidence["details"] = prompt.informativeText()
                prompt_evidence["default"] = prompt.defaultButton().text()
                prompt_evidence["escape"] = prompt.escapeButton().text()
                QTest.keyClick(prompt, Qt.Key.Key_Escape)

            QTimer.singleShot(0, cancel_prompt)
            dialog.remove_profile()

            self.assertIn("Other game", prompt_evidence["text"])
            self.assertIn("1 profile-scoped OCR correction", prompt_evidence["details"])
            self.assertEqual(prompt_evidence["default"], "Cancel")
            self.assertEqual(prompt_evidence["escape"], "Cancel")
            self.assertIsNotNone(store.get(removable.id))
            self.assertEqual(
                correction_store.profile_entries[removable.id],
                {"Vertln": "Vertin"},
            )

    def test_remove_profile_restores_on_cleanup_failure_and_retries_only_selected_profile(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = GameProfileStore(root / "profiles.json")
            active = store.create("Active", AppSettings())
            removable = store.create("Other", AppSettings(ocr_language="pol"))
            rules = {
                active.id: {"A": "Active"},
                removable.id: {"Vertln": "Vertin", "mareus": "Marcus"},
            }
            corrections = OCRCorrectionStore(
                root / "corrections.json",
                global_entries={"W": "World"},
                profile_entries=rules,
            )
            corrections.save()
            dialog = self.create_dialog(
                AppSettings(active_profile_id=active.id), store, corrections
            )
            dialog.profiles.setCurrentIndex(dialog.profiles.findData(removable.id))
            prompts = []

            def confirm_removal():
                prompt = self.application.activeModalWidget()
                prompts.append((prompt.text(), prompt.informativeText()))
                for button in prompt.buttons():
                    if button.text() == "Remove profile":
                        button.click()
                        return
                prompt.reject()

            QTimer.singleShot(0, confirm_removal)
            with (
                patch(
                    "vntts.ocr.corrections.write_versioned_json_if_unchanged",
                    side_effect=OSError("disk full"),
                ),
                patch.object(QMessageBox, "warning") as warning,
                self.assertLogs("vntts.profiles_ui", level="ERROR"),
            ):
                dialog.remove_button.click()

            self.assertIn("retry removal", warning.call_args.args[-1])
            self.assertEqual(
                GameProfileStore.load(store.path).get(removable.id), removable
            )
            self.assertEqual(
                OCRCorrectionStore.load(corrections.path).profile_entries, rules
            )
            self.assertEqual(dialog.profiles.currentData(), removable.id)
            QTimer.singleShot(0, confirm_removal)
            dialog.remove_button.click()

            self.assertEqual(len(prompts), 2)
            for target, details in prompts:
                self.assertIn("Other", target)
                self.assertIn("2 profile-scoped OCR corrections", details)
            self.assertEqual(GameProfileStore.load(store.path).profiles, [active])
            saved = OCRCorrectionStore.load(corrections.path)
            self.assertEqual(saved.profile_entries, {active.id: {"A": "Active"}})
            self.assertEqual(saved.global_entries, {"W": "World"})


if __name__ == "__main__":
    unittest.main()
