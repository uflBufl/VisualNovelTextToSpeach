import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tests.qt_task_fixtures import ManualThreadPool  # noqa: E402
from vntts.calibration import DialogRegionOverlay  # noqa: E402
from vntts.durable_settings import (  # noqa: E402
    DurableSettingsMixin,
    remembered_capture_areas,
)
from vntts.games import reading_layout  # noqa: E402
from vntts.ocr.regions import (
    DialogRegion,
    OCRRegions,
    get_story_region,
    load_dialog_region,
    load_ocr_regions,
    save_dialog_region,
    save_story_region,
)
from vntts.ocr.result import OCRResult
from vntts.onboarding import DiagnosticResult  # noqa: E402
from vntts.onboarding_ui import OnboardingWizard  # noqa: E402
from vntts.profiles import (  # noqa: E402
    GameProfile,
    GameProfileStore,
    profiles_schema_version,
    resolve_story_region,
)
from vntts.readiness_ui import ReadinessDialog  # noqa: E402
from vntts.reading.areas import ReadingAreas  # noqa: E402
from vntts.settings import (  # noqa: E402
    AppSettings,
    load_app_settings,
    pending_setup_path,
)
from vntts.setup_commit import (  # noqa: E402
    SetupCommit,
    area_history_path,
    game_content_history_path,
)
from vntts.versioned_json import (  # noqa: E402
    StaleDocumentError,
    file_revision,
    write_json_if_unchanged,
    write_versioned_json_if_unchanged,
)
from vntts.voice_library import VoiceBindingDraft, VoiceLibrary  # noqa: E402


class SetupSettings(DurableSettingsMixin):
    pass


class StoryAreaSetupTest(unittest.TestCase):
    dialogue = DialogRegion(0.1, 0.7, 0.8, 0.2)
    story = DialogRegion(0.05, 0.1, 0.9, 0.8)

    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.region_file = self.root / "region.json"
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "VNTTS_DIALOG_REGION_FILE": str(self.region_file),
                    "VNTTS_DIALOG_REGION": "",
                },
            )
        )
        self.settings = AppSettings(
            capture_mode="window", game_window_title="Game", discover_text_layouts=True
        )
        self.host = SetupSettings()
        self.host.settings = self.settings
        self.host._last_saved_settings = None
        self.host._settings_commit_lock = Lock()
        self.host._settings_path = self.root / "settings.json"
        self.host._settings_revision = None
        self.host.profile_store = GameProfileStore(self.root / "profiles.json")

    def wizard(self, settings=None, **kwargs):
        wizard = OnboardingWizard(
            settings or self.settings,
            reading_setup=True,
            needs_live_speech=False,
            auto_discover_windows=False,
            diagnostics=Mock(),
            capture_region=self.dialogue,
            **kwargs,
        )
        self.addCleanup(wizard.deleteLater)
        self.addCleanup(wizard.reject)
        wizard.show_page(wizard.pages.index(wizard.calibration_page))
        return wizard

    def _show_editor(self, _geometry, **options):
        self.ocr_pool = ManualThreadPool()
        overlay = DialogRegionOverlay(
            **options,
            thread_pool=self.ocr_pool,
            recognizer=lambda _: OCRResult("Ada", "Hello.", 95, "gray", 1),
        )
        overlay.show()
        return overlay

    def test_only_a_bound_enabled_reverse_window_repairs_a_clipped_scene(self):
        settings = self.settings.updated(game_window_title="Reverse: 1999")
        store = self.host.profile_store
        save_dialog_region(self.dialogue, self.region_file)
        self.assertIsNone(resolve_story_region(settings, store))
        clipped = DialogRegion(0.06, 0.20, 0.84, 0.6)
        save_story_region(
            clipped,
            self.region_file,
            capture_mode="window",
            game_window_title="Reverse: 1999",
        )
        original = self.region_file.read_bytes()
        repaired = resolve_story_region(settings, store)
        self.assertTrue(repaired.contains(self.dialogue))
        self.assertTrue(repaired.contains(DialogRegion(0.35, 0.15, 0.575, 0.70)))
        self.assertEqual(
            resolve_story_region(settings.updated(detect_anecdotes=False), store),
            clipped.enclosing(self.dialogue),
        )
        self.assertIsNone(
            resolve_story_region(settings.updated(discover_text_layouts=False), store)
        )
        self.assertIsNone(resolve_story_region(self.settings, store))
        self.assertIsNone(
            resolve_story_region(settings.updated(capture_mode="screen"), store)
        )
        self.assertEqual(self.region_file.read_bytes(), original)
        save_story_region(
            self.story,
            self.region_file,
            capture_mode="window",
            game_window_title="Reverse: 1999",
        )
        self.assertEqual(resolve_story_region(settings, store), self.story)

    def test_reverse_setup_suggests_anecdote_area_and_previews_the_newest_entry(self):
        wizard = self.wizard(
            self.settings.updated(game_window_title="Reverse: 1999"),
            story_recognizer_factory=lambda _settings, _target: Mock(
                return_value=OCRResult("Ada", "See you.", 94, "anecdote-ppocr", 1),
            ),
        )
        page = wizard.calibration_page
        page._capture_binding = wizard.capture_binding()
        with patch(
            "vntts.onboarding_ui.show_calibration_overlay",
            side_effect=self._show_editor,
        ):
            page._capture_finished((None, Image.new("RGB", (640, 480))), None)
        overlay = page.overlay
        self.assertTrue(overlay.scene_toggle.isChecked())
        self.assertIn("anecdotes", overlay.scene_toggle.text())
        self.assertTrue(overlay.canvas.areas.scene.contains(self.dialogue))
        self.ocr_pool.run_next()
        self.application.processEvents()
        overlay.check_scene_button.click()
        self.ocr_pool.run_next()
        self.application.processEvents()
        self.assertIn("Anecdote (Ada)", overlay.result_text.toPlainText())
        self.assertIn("See you.", overlay.result_text.toPlainText())
        overlay.scene_toggle.click()
        overlay.save_button.click()
        self.assertFalse(wizard.draft_settings.discover_text_layouts)

    def test_enabling_anecdotes_suggests_full_column_only_for_a_new_scene(self):
        for saved in (None, self.story):
            with self.subTest(saved=saved):
                overlay = self._show_editor(
                    None,
                    background=Image.new("RGB", (640, 480)),
                    capture_region=self.dialogue,
                    story_region=saved,
                    discover_text_layouts=False,
                    game_layout=reading_layout(
                        self.settings.updated(game_window_title="Reverse: 1999")
                    ),
                )
                self.addCleanup(overlay.reject)
                self.assertFalse(overlay.scene_toggle.isChecked())
                self.assertEqual(overlay.canvas.areas.scene, saved)
                overlay.scene_toggle.click()
                self.assertEqual(
                    overlay.canvas.areas.scene,
                    saved or DialogRegion(0.04, 0.10, 0.92, 0.85),
                )

    def test_dialogue_only_tries_the_line_without_changing_permissions(self):
        wizard = self.wizard()
        page = wizard.calibration_page
        page.finish_calibration(ReadingAreas(self.dialogue, None, False))
        self.assertFalse(wizard.draft_settings.discover_text_layouts)
        self.assertTrue(wizard.next_button.isDefault())
        self.assertEqual(wizard.next_button.text(), "Read this line")
        with patch.object(wizard.test_page, "run_test") as run:
            wizard.next_button.click()
            run.assert_called_once_with()
        self.assertIs(wizard.pages[wizard.current_page_index], wizard.test_page)
        self.assertFalse(wizard.draft_settings.discover_text_layouts)
        self.assertTrue(self.settings.discover_text_layouts)
        self.assertEqual(wizard.capture_regions(), (self.dialogue, None))
        wizard.previous_page()
        self.assertTrue(wizard.next_button.isDefault())
        page.finish_calibration(ReadingAreas(self.dialogue, self.story, True))
        self.assertTrue(wizard.draft_settings.discover_text_layouts)
        self.assertTrue(wizard.next_button.isDefault())
        self.assertEqual(wizard.capture_regions(), (self.dialogue, self.story))

    def test_frozen_frame_editor_applies_both_areas_together_to_draft_only(self):
        preview = Mock()
        wizard = self.wizard(story_recognizer_factory=Mock(return_value=preview))
        page = wizard.calibration_page
        page._capture_binding = wizard.capture_binding()
        image = Image.new("RGB", (640, 480))
        with patch(
            "vntts.onboarding_ui.show_calibration_overlay",
            side_effect=self._show_editor,
        ) as shown:
            page._capture_finished((None, image), None)
        options = shown.call_args.kwargs
        self.assertIs(options["background"], image)
        self.assertIs(options["story_recognizer"], preview)
        self.assertEqual(options["language"], wizard.draft_settings.ocr_language)
        self.assertEqual(
            options["minimum_confidence"], wizard.draft_settings.ocr_minimum_confidence
        )
        overlay = page.overlay
        self.assertIsNotNone(overlay, page.status.text())
        self.assertEqual(overlay.canvas.areas, ReadingAreas(self.dialogue, None, False))
        self.assertFalse(page.isComplete())
        self.ocr_pool.run_next()
        self.application.processEvents()
        self.assertEqual(overlay.save_button.text(), "Use areas")
        overlay.scene_toggle.click()
        areas = overlay.canvas.areas
        self.assertTrue(areas.enabled)
        self.assertTrue(areas.scene.contains(self.dialogue))
        self.assertEqual(wizard.capture_regions(), (None, None))
        overlay.save_button.click()
        self.assertIsNone(page.overlay)
        self.assertEqual(wizard.capture_regions(), (self.dialogue, areas.scene))
        self.assertTrue(page.isComplete())
        self.assertFalse(self.region_file.exists())

    def test_cancel_reediting_keeps_disabled_scene_and_previous_test(self):
        wizard = self.wizard()
        page = wizard.calibration_page
        areas = ReadingAreas(self.dialogue, self.story, False)
        page.finish_calibration(areas)
        wizard.test_page.set_result(True, "Read the dialogue")
        page._capture_binding = wizard.capture_binding()
        with patch(
            "vntts.onboarding_ui.show_calibration_overlay",
            side_effect=self._show_editor,
        ):
            page._capture_finished((None, Image.new("RGB", (640, 480))), None)
        overlay = page.overlay
        self.assertIsNotNone(overlay, page.status.text())
        self.assertEqual(overlay.canvas.areas, areas)
        overlay.scene_toggle.click()
        overlay.cancel_button.click()
        self.assertIsNone(page.overlay)
        self.assertTrue(page.isComplete())
        self.assertTrue(wizard.test_page.successful)
        self.assertFalse(wizard.draft_settings.discover_text_layouts)
        self.assertEqual(wizard.capture_regions(), (self.dialogue, self.story))

    def test_remembered_dialogue_without_scene_is_ready_for_the_test(self):
        wizard = self.wizard(remembered_capture_areas=lambda *_: (self.dialogue, None))
        wizard._restore_capture_areas()
        self.assertTrue(wizard.calibration_page.isComplete())
        self.assertFalse(wizard.draft_settings.discover_text_layouts)
        self.assertTrue(wizard.next_button.isDefault())
        self.assertEqual(wizard.capture_regions(), (self.dialogue, None))

    def test_disabling_scene_preserves_bounds_across_back_navigation(self):
        wizard = self.wizard()
        page = wizard.calibration_page
        page.finish_calibration(ReadingAreas(self.dialogue, self.story, True))
        wizard.test_page.set_result(True, "Read the dialogue")
        page.finish_calibration(ReadingAreas(self.dialogue, self.story, False))
        self.assertFalse(wizard.draft_settings.discover_text_layouts)
        self.assertFalse(wizard.configuration_page.settings().discover_text_layouts)
        self.assertFalse(wizard.test_page.successful)
        self.assertTrue(page.isComplete())
        self.assertEqual(wizard.capture_regions(), (self.dialogue, self.story))
        wizard.show_page(0)
        wizard.next_page()
        self.assertFalse(wizard.draft_settings.discover_text_layouts)
        self.assertEqual(wizard.capture_regions(), (self.dialogue, self.story))
        page.finish_calibration(ReadingAreas(self.dialogue, self.story, True))
        self.assertTrue(wizard.draft_settings.discover_text_layouts)
        self.assertTrue(page.isComplete())
        self.assertEqual(wizard.capture_regions(), (self.dialogue, self.story))

    def test_scene_reading_choice_survives_capture_target_changes(self):
        areas = {"Game": (self.dialogue, self.story)}
        wizard = self.wizard(
            remembered_capture_areas=lambda _mode, title: areas.get(title, (None, None))
        )
        page = wizard.calibration_page
        page.finish_calibration(ReadingAreas(self.dialogue, self.story, False))
        wizard.show_page(0)
        wizard.configuration_page.game_window.setCurrentText("Other game")
        with patch.object(page, "calibrate"):
            wizard.next_page()
        self.assertFalse(wizard.draft_settings.discover_text_layouts)
        self.assertEqual(wizard.capture_regions(), (None, None))
        self.assertFalse(page.isComplete())
        page.finish_calibration(ReadingAreas(self.dialogue, None, False))
        wizard.show_page(0)
        wizard.configuration_page.game_window.setCurrentText("Game")
        wizard.next_page()
        self.assertFalse(wizard.draft_settings.discover_text_layouts)
        self.assertEqual(wizard.capture_regions(), (self.dialogue, self.story))
        self.assertTrue(page.isComplete())

    def test_editor_return_merges_scene_reading_choice(self):
        wizard = self.wizard()
        page = wizard.calibration_page
        page.finish_calibration(ReadingAreas(self.dialogue, self.story, False))
        with (
            patch.object(wizard, "show"),
            patch.object(wizard, "raise_"),
            patch.object(wizard, "activateWindow"),
        ):
            wizard.resume_after_editor(self.settings)
            self.assertFalse(wizard.draft_settings.discover_text_layouts)
            page.finish_calibration(ReadingAreas(self.dialogue, self.story, True))
            wizard.resume_after_editor(
                self.settings.updated(discover_text_layouts=False)
            )
        self.assertFalse(wizard.draft_settings.discover_text_layouts)
        self.assertEqual(wizard.capture_regions(), (self.dialogue, self.story))

    def test_both_wizards_finish_with_dialogue_when_story_reading_is_disabled(self):
        for reading_setup in (False, True):
            with self.subTest(reading_setup=reading_setup):
                wizard = OnboardingWizard(
                    self.settings.updated(discover_text_layouts=False),
                    reading_setup=reading_setup,
                    auto_discover_windows=False,
                    diagnostics=Mock(),
                )
                self.addCleanup(wizard.deleteLater)
                wizard.calibration_page.finish_calibration(
                    ReadingAreas(self.dialogue, None, False)
                )
                wizard.test_page.set_result(True, "Read the dialogue")
                wizard.accept()
                self.assertTrue(wizard.settings().onboarding_completed)
                self.assertFalse(wizard.settings().discover_text_layouts)
                self.assertIsNone(wizard.calibration_page.story_region)

    def test_remembered_scene_must_contain_dialogue_even_when_disabled(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                wizard = self.wizard(
                    self.settings.updated(discover_text_layouts=enabled),
                    remembered_capture_areas=lambda *_: (
                        self.dialogue,
                        DialogRegion(0.1, 0.1, 0.2, 0.2),
                    ),
                )
                wizard._restore_capture_areas()
                page = wizard.calibration_page
                self.assertFalse(page.isComplete())
                self.assertIn("include the dialogue box", page.status.text())
                wizard.test_page.set_result(True, "Read the dialogue")
                wizard.accept()
                self.assertIsNone(wizard.completed_settings)

    def test_cancel_does_not_publish_the_story_area(self):
        wizard = self.wizard()
        wizard.calibration_page.finish_calibration(
            ReadingAreas(self.dialogue, self.story, True)
        )
        wizard.reject()
        self.assertIsNone(
            get_story_region(capture_mode="window", game_window_title="Game")
        )
        self.assertFalse(self.host._settings_path.exists())

    def test_new_target_invalidates_story_permission_and_profile_selection(self):
        wizard = self.wizard(self.settings.updated(active_profile_id="old-profile"))
        wizard.calibration_page.finish_calibration(
            ReadingAreas(self.dialogue, self.story, True)
        )
        wizard.show_page(0)
        wizard.configuration_page.game_window.setCurrentText("Other game")
        wizard.next_page()
        self.assertIsNone(wizard.calibration_page.story_region)
        self.assertFalse(wizard.calibration_page.calibrated)
        self.assertIsNone(wizard.draft_settings.active_profile_id)

    def test_saved_areas_are_restored_after_draft_target_changes(self):
        other_dialogue = DialogRegion(0.2, 0.6, 0.6, 0.2)
        other_story = DialogRegion(0.1, 0.1, 0.8, 0.8)
        areas = {
            "Game": (self.dialogue, self.story),
            "Other game": (other_dialogue, other_story),
        }
        lookup = Mock(side_effect=lambda mode, title: areas.get(title, (None, None)))
        wizard = self.wizard(story_region=self.story, remembered_capture_areas=lookup)
        wizard.show_page(0)
        wizard.configuration_page.game_window.setCurrentText("Other game")
        wizard.next_page()
        self.assertEqual(wizard.capture_regions(), (other_dialogue, other_story))
        self.assertTrue(wizard.calibration_page.isComplete())
        wizard.resume_after_editor(self.settings.updated(game_window_title="Unknown"))
        self.assertEqual(wizard.capture_regions(), (None, None))
        wizard.configuration_page.game_window.setCurrentText("Game")
        wizard.next_page()
        self.assertEqual(wizard.capture_regions(), (self.dialogue, self.story))
        wizard.show_page(0)
        wizard.configuration_page.game_window.setCurrentText("Unknown")
        wizard.next_page()
        self.assertEqual(wizard.capture_regions(), (None, None))
        self.assertFalse(wizard.calibration_page.calibrated)
        self.assertFalse(self.region_file.exists())

    def test_rejects_stale_capture_target_before_opening_editor(self):
        wizard = self.wizard()
        page = wizard.calibration_page
        page._capture_binding = ("window", "Other game")
        with patch("vntts.onboarding_ui.show_calibration_overlay") as show:
            page._capture_finished((None, Image.new("RGB", (640, 480))), None)
        show.assert_not_called()
        self.assertIn("changed", page.status.text())

    def test_save_after_target_change_preserves_only_newly_confirmed_permission(self):
        save_dialog_region(self.dialogue, self.region_file)
        save_story_region(
            self.story,
            self.region_file,
            capture_mode="window",
            game_window_title="Game",
        )
        selected = self.settings.updated(
            game_window_title="Other game", onboarding_completed=True
        )
        self.host._save_settings_candidate(
            selected, dialog_region=self.dialogue, story_region=self.story
        )
        self.assertTrue(
            load_app_settings(self.host._settings_path).onboarding_completed
        )
        self.assertEqual(
            get_story_region(capture_mode="window", game_window_title="Other game"),
            self.story,
        )
        self.assertIsNone(
            get_story_region(capture_mode="window", game_window_title="Game")
        )

    def test_failed_target_switch_keeps_the_active_areas_and_saved_source(self):
        current = self.settings.updated(onboarding_completed=True)
        self.host._save_settings_candidate(
            current, dialog_region=self.dialogue, story_region=self.story
        )
        self.host.settings = current
        before = json.loads(self.region_file.read_text())
        with patch(
            "vntts.durable_settings.write_versioned_json_if_unchanged",
            side_effect=OSError("settings disk full"),
        ):
            with self.assertRaisesRegex(OSError, "settings disk full"):
                self.host._save_settings_candidate(
                    current.updated(capture_mode="screen", onboarding_completed=False)
                )
        self.assertEqual(json.loads(self.region_file.read_text()), before)
        self.assertEqual(load_app_settings(self.host._settings_path), current)
        self.assertEqual(self.host._last_saved_settings, current)

    def test_region_write_failure_does_not_mark_setup_complete(self):
        with patch(
            "vntts.durable_settings.write_json_if_unchanged",
            side_effect=OSError("disk full"),
        ):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.host._save_settings_candidate(
                    self.settings.updated(onboarding_completed=True),
                    dialog_region=self.dialogue,
                    story_region=self.story,
                )
        self.assertFalse(self.host._settings_path.exists())
        self.assertIsNone(self.host._last_saved_settings)

    def test_profile_areas_save_without_authorizing_global_or_other_profile(self):
        profile = GameProfile.from_settings(
            "Fixture", self.settings, region=self.dialogue, profile_id="fixture"
        )
        self.host.profile_store.profiles = [profile]
        selected = self.settings.updated(active_profile_id="fixture")
        self.host._save_settings_candidate(
            selected, dialog_region=self.dialogue, story_region=self.story
        )
        saved = GameProfileStore.load(self.host.profile_store.path).get("fixture")
        self.assertEqual(saved.story_region, self.story)
        self.assertIsNone(
            get_story_region(capture_mode="window", game_window_title="Game")
        )

    def test_settings_save_keeps_area_edits_for_each_source_and_clears_outgrown_story(
        self,
    ):
        screen_dialogue = DialogRegion(0.1, 0.6, 0.8, 0.3)
        full = DialogRegion(0, 0, 1, 1)
        self.host._save_settings_candidate(
            self.settings,
            area_edits={
                ("screen", None): ReadingAreas(screen_dialogue, full, True),
                ("window", "game"): ReadingAreas(self.dialogue, self.story, True),
            },
        )
        self.assertEqual(
            get_story_region(capture_mode="window", game_window_title="Game"),
            self.story,
        )
        self.host._save_settings_candidate(
            self.settings,
            area_edits={("window", "game"): ReadingAreas(full, None, False)},
        )
        self.assertFalse(self.host._last_saved_settings.discover_text_layouts)
        self.assertIsNone(
            get_story_region(capture_mode="window", game_window_title="Game")
        )
        self.host._save_settings_candidate(
            self.settings.updated(capture_mode="screen", game_window_title=None)
        )
        self.assertEqual(
            get_story_region(capture_mode="screen", game_window_title=None), full
        )
        self.assertEqual(
            DialogRegion.from_mapping(json.loads(self.region_file.read_text())),
            screen_dialogue,
        )

    def test_scene_edits_preserve_each_targets_manual_ocr_split(self):
        first_split = OCRRegions(
            DialogRegion(0, 0, 0.3, 0.2), DialogRegion(0, 0.3, 0.8, 0.7)
        )
        second_split = OCRRegions(
            DialogRegion(0, 0, 0.4, 0.3), DialogRegion(0, 0.5, 0.9, 0.5)
        )
        save_dialog_region(self.dialogue, self.region_file, ocr_regions=first_split)
        area_history_path().write_text(
            json.dumps(
                {
                    "window:other": {
                        **self.dialogue.to_json(),
                        "ocr_regions": second_split.to_json(),
                    }
                }
            )
        )
        edited = ReadingAreas(self.dialogue, self.story, True)
        other = self.settings.updated(game_window_title="Other")

        self.host._save_settings_candidate(
            self.settings, area_edits={("window", "other"): edited}
        )
        self.assertEqual(load_ocr_regions(self.region_file), first_split)
        self.host._save_settings_candidate(
            other, area_edits={("window", "game"): edited, ("window", "other"): edited}
        )
        self.host.settings = other
        self.assertEqual(load_ocr_regions(self.region_file), second_split)
        self.assertEqual(
            resolve_story_region(other, self.host.profile_store), self.story
        )
        self.host._save_settings_candidate(self.settings)
        self.host.settings = self.settings
        self.assertEqual(load_ocr_regions(self.region_file), first_split)

        moved = DialogRegion(0.1, 0.65, 0.8, 0.2)
        self.host._save_settings_candidate(
            self.settings,
            area_edits={("window", "other"): ReadingAreas(moved, self.story, True)},
        )
        self.host._save_settings_candidate(other)
        self.assertEqual(load_dialog_region(self.region_file), moved)
        self.assertIsNone(load_ocr_regions(self.region_file))

    def test_obsolete_history_is_not_offered_or_restored(self):
        split = OCRRegions(DialogRegion(0, 0, 0.3, 0.2), DialogRegion(0, 0.3, 0.8, 0.7))
        area_history_path().write_text(
            json.dumps(
                {
                    "window:other": {
                        **self.dialogue.to_json(),
                        "coordinate_space": "obsolete",
                        "story_region": self.story.to_json(),
                        "ocr_regions": split.to_json(),
                        "completed": True,
                    }
                }
            )
        )
        lookup = remembered_capture_areas(self.settings, None, None)
        self.assertEqual(lookup("window", "Other"), (None, None))

        other = self.settings.updated(game_window_title="Other")
        self.host._save_settings_candidate(other)
        self.host.settings = other
        self.assertFalse(
            load_app_settings(self.host._settings_path).onboarding_completed
        )
        self.host._save_settings_candidate(
            self.settings,
            area_edits={
                ("window", "other"): ReadingAreas(self.dialogue, self.story, True)
            },
        )
        self.host.settings = self.settings
        self.host._save_settings_candidate(other)
        self.assertEqual(load_dialog_region(self.region_file), self.dialogue)
        self.assertIsNone(load_ocr_regions(self.region_file))

    def test_stale_settings_are_rejected_before_any_story_grant(self):
        self.host._save_settings_candidate(self.settings)
        self.settings.updated(output_volume_percent=42).save(self.host._settings_path)
        with self.assertRaises(StaleDocumentError):
            self.host._save_settings_candidate(
                self.settings.updated(onboarding_completed=True),
                dialog_region=self.dialogue,
                story_region=self.story,
            )
        self.assertFalse(self.region_file.exists())
        saved = load_app_settings(self.host._settings_path)
        self.assertEqual(saved.output_volume_percent, 42)
        self.assertFalse(saved.onboarding_completed)

    def test_settings_write_failure_rolls_back_a_new_story_grant(self):
        self.host._save_settings_candidate(self.settings)
        with patch(
            "vntts.durable_settings.write_versioned_json_if_unchanged",
            side_effect=OSError("settings disk full"),
        ):
            with self.assertRaisesRegex(OSError, "settings disk full"):
                self.host._save_settings_candidate(
                    self.settings.updated(onboarding_completed=True),
                    dialog_region=self.dialogue,
                    story_region=self.story,
                )
        self.assertIsNone(
            get_story_region(capture_mode="window", game_window_title="Game")
        )
        self.assertFalse(
            load_app_settings(self.host._settings_path).onboarding_completed
        )
        self.assertFalse(self.host._last_saved_settings.onboarding_completed)

    def test_story_writer_that_publishes_then_fails_is_rolled_back(self):
        def publish_then_fail(*args, **kwargs):
            write_json_if_unchanged(*args, **kwargs)
            raise OSError("region durability failure")

        with patch(
            "vntts.durable_settings.write_json_if_unchanged",
            side_effect=publish_then_fail,
        ):
            with self.assertRaisesRegex(OSError, "region durability failure"):
                self.host._save_settings_candidate(
                    self.settings.updated(onboarding_completed=True),
                    dialog_region=self.dialogue,
                    story_region=self.story,
                )
        self.assertIsNone(
            get_story_region(capture_mode="window", game_window_title="Game")
        )
        self.assertFalse(self.host._settings_path.exists())
        self.assertIsNone(self.host._last_saved_settings)

    def test_settings_writer_that_publishes_then_fails_restores_completion_and_grant(
        self,
    ):
        self.host._save_settings_candidate(self.settings)
        import vntts.durable_settings as durable

        write_settings = durable.write_versioned_json_if_unchanged

        def publish_then_fail(*args, **kwargs):
            write_settings(*args, **kwargs)
            raise OSError("settings durability failure")

        with patch(
            "vntts.durable_settings.write_versioned_json_if_unchanged",
            side_effect=publish_then_fail,
        ):
            with self.assertRaisesRegex(OSError, "settings durability failure"):
                self.host._save_settings_candidate(
                    self.settings.updated(onboarding_completed=True),
                    dialog_region=self.dialogue,
                    story_region=self.story,
                )
        self.assertFalse(
            load_app_settings(self.host._settings_path).onboarding_completed
        )
        self.assertIsNone(
            get_story_region(capture_mode="window", game_window_title="Game")
        )
        self.assertFalse(self.host._last_saved_settings.onboarding_completed)
        self.host._save_settings_candidate(
            self.settings.updated(output_volume_percent=42)
        )

    def test_late_settings_cas_failure_preserves_concurrent_settings_and_region_edits(
        self,
    ):
        self.host._save_settings_candidate(self.settings)
        import vntts.durable_settings as durable

        write_settings = durable.write_versioned_json_if_unchanged

        def concurrent_edit(*args, **kwargs):
            self.settings.updated(output_volume_percent=42).save(
                self.host._settings_path
            )
            region = json.loads(self.region_file.read_text(encoding="utf-8"))
            region["peer_note"] = "keep this unrelated value"
            self.region_file.write_text(json.dumps(region), encoding="utf-8")
            return write_settings(*args, **kwargs)

        with patch(
            "vntts.durable_settings.write_versioned_json_if_unchanged",
            side_effect=concurrent_edit,
        ):
            with self.assertRaises(StaleDocumentError):
                self.host._save_settings_candidate(
                    self.settings.updated(onboarding_completed=True),
                    dialog_region=self.dialogue,
                    story_region=self.story,
                )
        self.assertEqual(
            json.loads(self.region_file.read_text(encoding="utf-8"))["peer_note"],
            "keep this unrelated value",
        )
        self.assertIsNone(
            get_story_region(capture_mode="window", game_window_title="Game")
        )
        saved = load_app_settings(self.host._settings_path)
        self.assertEqual(saved.output_volume_percent, 42)
        self.assertFalse(saved.onboarding_completed)

    def test_losing_settings_cas_does_not_rollback_a_peers_identical_values(self):
        candidate = self.settings.updated(onboarding_completed=True)
        peer_bytes = None

        def concurrent_edit(*args, **kwargs):
            nonlocal peer_bytes
            candidate.save(self.host._settings_path)
            peer_bytes = self.host._settings_path.read_bytes()
            return write_versioned_json_if_unchanged(*args, **kwargs)

        with patch(
            "vntts.durable_settings.write_versioned_json_if_unchanged",
            side_effect=concurrent_edit,
        ):
            with self.assertRaises(StaleDocumentError) as caught:
                self.host._save_settings_candidate(
                    candidate, dialog_region=self.dialogue, story_region=self.story
                )
        self.assertFalse(caught.exception.publication_started)
        self.assertEqual(self.host._settings_path.read_bytes(), peer_bytes)
        self.assertTrue(
            load_app_settings(self.host._settings_path).onboarding_completed
        )
        self.assertIsNone(
            get_story_region(capture_mode="window", game_window_title="Game")
        )

    def test_postpublication_cas_failure_still_rolls_back_owned_settings(self):
        def publish_then_fail(*args, **kwargs):
            write_versioned_json_if_unchanged(*args, **kwargs)
            raise StaleDocumentError(
                "Postpublication failure", publication_started=True
            )

        with patch(
            "vntts.durable_settings.write_versioned_json_if_unchanged",
            side_effect=publish_then_fail,
        ):
            with self.assertRaisesRegex(StaleDocumentError, "Postpublication failure"):
                self.host._save_settings_candidate(
                    self.settings.updated(onboarding_completed=True),
                    dialog_region=self.dialogue,
                    story_region=self.story,
                )
        self.assertFalse(self.host._settings_path.exists())
        self.assertIsNone(
            get_story_region(capture_mode="window", game_window_title="Game")
        )

    def test_failed_postpublication_verification_marks_started_publication(self):
        for observed_revision in (None, b"concurrent document"):
            with self.subTest(observed_revision=observed_revision):
                with patch(
                    "vntts.versioned_json.file_revision",
                    side_effect=(None, observed_revision),
                ):
                    with self.assertRaises(StaleDocumentError) as caught:
                        write_versioned_json_if_unchanged(
                            self.root / "postpublication.json",
                            1,
                            {"saved": True},
                            revision=None,
                            document_name="Fixture",
                        )
                self.assertTrue(caught.exception.publication_started)

    def saved_profile(self):
        profile = GameProfile.from_settings(
            "Fixture", self.settings, region=self.dialogue, profile_id="fixture"
        )
        self.host.profile_store.profiles = [profile]
        self.host.profile_store.save()
        return self.settings.updated(active_profile_id="fixture")

    def test_interrupted_switch_recovers_both_histories_and_areas_before_loading_settings(
        self,
    ):
        original = self.settings.updated(
            voice_manifest="game.json", onboarding_completed=True
        )
        self.host._save_settings_candidate(
            original, dialog_region=self.dialogue, story_region=self.story
        )
        path = self.host._settings_path
        before = json.loads(self.region_file.read_text())
        selected = original.updated(game_window_title="Other", voice_manifest=None)
        with patch(
            "vntts.durable_settings.write_versioned_json_if_unchanged",
            side_effect=SystemExit,
        ):
            with self.assertRaises(SystemExit):
                self.host._save_settings_candidate(selected)
        self.assertTrue(area_history_path().exists())
        self.assertTrue(game_content_history_path(path).exists())
        self.assertNotEqual(json.loads(self.region_file.read_text()), before)
        self.assertEqual(load_app_settings(path, environment={}), original)
        self.assertEqual(json.loads(self.region_file.read_text()), before)
        self.assertFalse(area_history_path().exists())
        self.assertFalse(game_content_history_path(path).exists())
        self.assertFalse(pending_setup_path(path).exists())

    def test_interrupted_profile_and_voice_recover_even_after_settings_publication(
        self,
    ):
        selected = self.saved_profile()
        self.host._save_settings_candidate(selected)
        path = self.host._settings_path
        store = self.host.profile_store
        original = store.get("fixture")
        library = VoiceLibrary(self.root / "library")
        library.select("Narrator", route="voice", source_id="preset:alba")
        draft = VoiceBindingDraft()
        library.select(
            "Narrator", route="voice", source_id="preset:marius", rollback=draft
        )
        self.assertEqual(library.binding("Narrator").source_id, "preset:alba")
        candidate = selected.updated(
            voice_manifest="new.json", onboarding_completed=True
        )
        with patch.object(library, "_write", side_effect=SystemExit):
            with self.assertRaises(SystemExit):
                self.host._save_settings_candidate(
                    candidate,
                    dialog_region=self.dialogue,
                    story_region=self.story,
                    voice=(library, draft),
                )
        self.assertTrue(json.loads(path.read_text())["onboarding_completed"])
        self.assertEqual(
            VoiceLibrary(library.root).binding("Narrator").source_id, "preset:alba"
        )
        self.assertEqual(
            GameProfileStore.load(store.path).get("fixture").voice_manifest, "new.json"
        )
        GameProfileStore.load(store.path).rename("fixture", "Other title")
        VoiceLibrary(library.root).select("Other", route="narrator")
        with (
            patch("vntts.profiles.get_config_directory", return_value=self.root),
            patch(
                "vntts.voices.application_voice_library",
                return_value=VoiceLibrary(library.root),
            ),
        ):
            self.assertEqual(load_app_settings(path, environment={}), selected)
        restarted = GameProfileStore.load(store.path).get("fixture")
        self.assertEqual(restarted.name, "Other title")
        self.assertEqual(restarted.story_region, original.story_region)
        self.assertEqual(restarted.voice_manifest, original.voice_manifest)
        self.assertEqual(library.binding("Narrator").source_id, "preset:alba")
        self.assertEqual(library.binding("Other").route, "narrator")
        self.assertFalse(pending_setup_path(path).exists())

    def test_interrupted_recovery_retries_without_touching_a_different_capture_file(
        self,
    ):
        path = self.host._settings_path
        self.host._save_settings_candidate(self.settings, dialog_region=self.dialogue)
        with patch.object(SetupCommit, "finish", side_effect=SystemExit):
            with self.assertRaises(SystemExit):
                self.host._save_settings_candidate(
                    self.settings.updated(onboarding_completed=True),
                    dialog_region=self.dialogue,
                    story_region=self.story,
                )
        other = self.root / "other.json"
        other.write_bytes(self.region_file.read_bytes())
        with patch.dict(os.environ, {"VNTTS_DIALOG_REGION_FILE": str(other)}):
            with self.assertRaisesRegex(ValueError, "pending setup target"):
                load_app_settings(path, environment={})
        self.assertEqual(other.read_bytes(), self.region_file.read_bytes())
        with patch.object(SetupCommit, "finish", side_effect=SystemExit):
            with self.assertRaises(SystemExit):
                load_app_settings(path, environment={})
        self.assertTrue(pending_setup_path(path).exists())
        self.assertEqual(load_app_settings(path, environment={}), self.settings)
        self.assertNotIn("story_region", json.loads(self.region_file.read_text()))
        self.assertIn("story_region", json.loads(other.read_text()))
        self.assertFalse(pending_setup_path(path).exists())

    def test_published_voice_finishes_commit_after_interruption(self):
        library = VoiceLibrary(self.root / "library")
        library.select("Narrator", route="voice", source_id="preset:alba")
        draft = VoiceBindingDraft()
        library.clear("Narrator", rollback=draft)
        self.assertIsNotNone(library.binding("Narrator"))
        candidate = self.settings.updated(tts_speaker="marius")
        with patch.object(SetupCommit, "finish", side_effect=SystemExit):
            with self.assertRaises(SystemExit):
                self.host._save_settings_candidate(candidate, voice=(library, draft))
        VoiceLibrary(library.root).select("Other", route="narrator")
        with patch(
            "vntts.voices.application_voice_library",
            return_value=VoiceLibrary(library.root),
        ):
            saved = load_app_settings(self.host._settings_path, environment={})
        self.assertEqual(saved, candidate)
        self.assertIsNone(library.binding("Narrator"))
        self.assertIsNotNone(library.binding("Other"))
        self.assertFalse(pending_setup_path(self.host._settings_path).exists())

    def test_interrupted_migration_restores_original_documents_and_meaning(self):
        selected = self.saved_profile()
        path = self.host._settings_path
        profile_path = self.host.profile_store.path
        legacy = json.loads(profile_path.read_text())
        legacy["schema_version"] = 12
        legacy["profiles"][0]["live_sequence_mode"] = "audio-auto"
        profile_path.write_text(json.dumps(legacy))
        self.host.profile_store = GameProfileStore.load(profile_path)
        self.assertEqual(
            self.host.profile_store.get("fixture").live_sequence_mode, "off"
        )
        settings_doc = {
            "schema_version": 1,
            "retired_option": "keep",
            "active_profile_id": "fixture",
        }
        path.write_text(json.dumps(settings_doc))
        self.host._settings_revision = file_revision(path)
        with patch.object(SetupCommit, "finish", side_effect=SystemExit):
            with self.assertRaises(SystemExit):
                self.host._save_settings_candidate(selected.updated(ocr_language="fra"))
        self.assertEqual(
            json.loads(profile_path.read_text())["schema_version"],
            profiles_schema_version,
        )
        with patch("vntts.profiles.get_config_directory", return_value=self.root):
            load_app_settings(path, environment={})
        self.assertEqual(json.loads(path.read_text()), settings_doc)
        self.assertEqual(json.loads(profile_path.read_text()), legacy)
        self.assertEqual(
            GameProfileStore.load(profile_path).get("fixture").live_sequence_mode, "off"
        )

    def test_failed_recalibration_preserves_obsolete_scene_and_unknown_fields(self):
        legacy = {
            **self.dialogue.to_json(),
            "coordinate_space": "obsolete",
            "extra": "keep",
            "story_region": self.story.to_json(),
            "story_binding": {"capture_mode": "screen"},
        }
        self.region_file.write_text(json.dumps(legacy))
        with patch(
            "vntts.durable_settings.write_versioned_json_if_unchanged",
            side_effect=SystemExit,
        ):
            with self.assertRaises(SystemExit):
                self.host._save_settings_candidate(
                    self.settings, dialog_region=self.dialogue
                )
        self.assertNotIn("story_region", json.loads(self.region_file.read_text()))
        load_app_settings(self.host._settings_path, environment={})
        self.assertEqual(json.loads(self.region_file.read_text()), legacy)

    def test_peer_capture_edit_before_publication_survives(self):
        def replace_then_save(*args, **kwargs):
            save_dialog_region(self.story, self.region_file)
            return write_json_if_unchanged(*args, **kwargs)

        with patch(
            "vntts.durable_settings.write_json_if_unchanged",
            side_effect=replace_then_save,
        ):
            with self.assertRaises(StaleDocumentError):
                self.host._save_settings_candidate(
                    self.settings, dialog_region=self.dialogue, story_region=self.story
                )
        document = json.loads(self.region_file.read_text())
        self.assertEqual(DialogRegion.from_mapping(document), self.story)
        self.assertNotIn("story_region", document)
        self.assertFalse(self.host._settings_path.exists())

    def test_delayed_voice_draft_cannot_overwrite_a_newer_selection(self):
        library = VoiceLibrary(self.root / "library")
        draft = VoiceBindingDraft()
        library.select(
            "Narrator", route="voice", source_id="preset:marius", rollback=draft
        )
        library.select("Narrator", route="voice", source_id="preset:alba")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.host._save_settings_candidate(self.settings, voice=(library, draft))
        self.assertEqual(library.binding("Narrator").source_id, "preset:alba")
        self.assertFalse(self.host._settings_path.exists())

    def test_automatic_draft_from_empty_role_rejects_a_concurrent_assignment(self):
        library = VoiceLibrary(self.root / "library")
        draft = VoiceBindingDraft()
        library.clear("Narrator", rollback=draft)
        library.select("Narrator", route="voice", source_id="preset:alba")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.host._save_settings_candidate(self.settings, voice=(library, draft))
        self.assertEqual(library.binding("Narrator").source_id, "preset:alba")
        self.assertFalse(self.host._settings_path.exists())

    def test_voice_publication_error_after_replace_keeps_the_complete_choice(self):
        library = VoiceLibrary(self.root / "library")
        draft = VoiceBindingDraft()
        library.select(
            "Narrator", route="voice", source_id="preset:marius", rollback=draft
        )
        publish = library._write

        def publish_then_fail(document):
            publish(document)
            raise OSError("failure after publication")

        candidate = self.settings.updated(tts_speaker="marius")
        with patch.object(library, "_write", side_effect=publish_then_fail):
            self.host._save_settings_candidate(candidate, voice=(library, draft))
        self.assertEqual(
            load_app_settings(self.host._settings_path, environment={}), candidate
        )
        self.assertEqual(
            VoiceLibrary(library.root).binding("Narrator").source_id, "preset:marius"
        )
        self.assertFalse(pending_setup_path(self.host._settings_path).exists())

    def test_failed_switch_restores_outgoing_scene_choice_and_bounds(self):
        selected = self.saved_profile()
        store = self.host.profile_store
        original = store.update_story_region("fixture", self.story)
        self.host.settings = selected
        self.host._save_settings_candidate(selected)
        edited = ReadingAreas(
            DialogRegion(0.15, 0.7, 0.7, 0.2), DialogRegion(0, 0, 1, 1), False
        )

        def fail_settings(*_args, **_kwargs):
            peer = GameProfileStore.load(store.path)
            saved = peer.get(original.id)
            self.assertEqual(saved.dialog_region, edited.dialogue)
            self.assertEqual(saved.story_region, edited.scene)
            self.assertFalse(saved.discover_text_layouts)
            peer.rename(original.id, "Peer title")
            raise OSError("settings disk full")

        with (
            patch(
                "vntts.durable_settings.write_versioned_json_if_unchanged",
                side_effect=fail_settings,
            ),
            self.assertRaisesRegex(OSError, "settings disk full"),
        ):
            self.host._save_settings_candidate(
                selected.updated(active_profile_id=None, game_window_title="Other"),
                area_edits={("window", "game"): edited},
            )

        restored = GameProfileStore.load(store.path).get(original.id)
        self.assertEqual(restored.name, "Peer title")
        self.assertEqual(restored.dialog_region, original.dialog_region)
        self.assertEqual(restored.story_region, original.story_region)
        self.assertTrue(restored.discover_text_layouts)
        self.assertEqual(store.get(original.id), restored)
        self.assertEqual(
            load_app_settings(self.host._settings_path, environment={}), selected
        )
        store.rename(original.id, "Next edit")

    def test_failed_profile_write_restores_capture_fields_and_refreshes_store(self):
        selected = self.saved_profile()
        previous = self.host.profile_store.get("fixture")
        changed_dialogue = DialogRegion(0.15, 0.7, 0.7, 0.2)
        with patch.object(
            self.host.profile_store,
            "update_story_region",
            side_effect=OSError("profile disk full"),
        ):
            with self.assertRaisesRegex(OSError, "profile disk full"):
                self.host._save_settings_candidate(
                    selected.updated(onboarding_completed=True),
                    dialog_region=changed_dialogue,
                    story_region=self.story,
                )
        self.assertFalse(self.host._settings_path.exists())
        self.assertEqual(
            GameProfileStore.load(self.host.profile_store.path).get("fixture"), previous
        )
        self.assertEqual(self.host.profile_store.get("fixture"), previous)
        self.host.profile_store.rename("fixture", "Ready for next edit")

    def test_losing_profile_cas_does_not_rollback_a_peers_identical_capture_fields(
        self,
    ):
        for method in ("update_region", "update_story_region"):
            with self.subTest(method=method):
                self.host.profile_store = GameProfileStore.load(
                    self.host.profile_store.path
                )
                selected = self.saved_profile()
                changed_dialogue = DialogRegion(0.15, 0.7, 0.7, 0.2)
                write_capture = getattr(self.host.profile_store, method)

                def concurrent_edit(*args, **kwargs):
                    peer = GameProfileStore.load(self.host.profile_store.path)
                    getattr(peer, method)(*args, **kwargs)
                    return write_capture(*args, **kwargs)

                with patch.object(
                    self.host.profile_store, method, side_effect=concurrent_edit
                ):
                    with self.assertRaises(StaleDocumentError) as caught:
                        self.host._save_settings_candidate(
                            selected.updated(
                                onboarding_completed=True, discover_text_layouts=False
                            ),
                            dialog_region=changed_dialogue,
                            story_region=self.story,
                        )
                self.assertFalse(caught.exception.publication_started)
                saved = GameProfileStore.load(self.host.profile_store.path).get(
                    "fixture"
                )
                if method == "update_region":
                    self.assertEqual(saved.dialog_region, changed_dialogue)
                else:
                    self.assertEqual(saved.story_region, self.story)
                    self.assertFalse(saved.discover_text_layouts)
                self.assertFalse(self.host._settings_path.exists())

    def test_settings_failure_restores_only_owned_profile_fields(self):
        selected = self.saved_profile()

        def fail_settings(*_args, **_kwargs):
            peer = GameProfileStore.load(self.host.profile_store.path)
            peer.rename("fixture", "Peer title")
            raise OSError("settings failure")

        with patch(
            "vntts.durable_settings.write_versioned_json_if_unchanged",
            side_effect=fail_settings,
        ):
            with self.assertRaisesRegex(OSError, "settings failure"):
                self.host._save_settings_candidate(
                    selected.updated(onboarding_completed=True),
                    dialog_region=self.dialogue,
                    story_region=self.story,
                )
        saved = GameProfileStore.load(self.host.profile_store.path).get("fixture")
        self.assertEqual(saved.name, "Peer title")
        self.assertIsNone(saved.story_region)
        self.host.profile_store.rename("fixture", "Next edit")

    def test_future_profile_schema_between_capture_writes_is_preserved(self):
        selected = self.saved_profile()
        changed_dialogue = DialogRegion(0.15, 0.7, 0.7, 0.2)
        write_region = self.host.profile_store.update_region
        peer_bytes = None

        def update_then_upgrade(*args):
            nonlocal peer_bytes
            result = write_region(*args)
            document = json.loads(
                self.host.profile_store.path.read_text(encoding="utf-8")
            )
            document["schema_version"] = profiles_schema_version + 1
            document["future_field"] = {"preserve": True}
            peer_bytes = json.dumps(document).encode("utf-8")
            self.host.profile_store.path.write_bytes(peer_bytes)
            return result

        with patch.object(
            self.host.profile_store, "update_region", side_effect=update_then_upgrade
        ):
            with self.assertRaisesRegex(OSError, "unsupported Game profiles schema"):
                self.host._save_settings_candidate(
                    selected.updated(onboarding_completed=True),
                    dialog_region=changed_dialogue,
                    story_region=self.story,
                )
        self.assertEqual(self.host.profile_store.path.read_bytes(), peer_bytes)
        self.assertFalse(self.host._settings_path.exists())
        with self.assertRaises(StaleDocumentError):
            self.host.profile_store.create("Another profile", self.settings)
        self.assertEqual(self.host.profile_store.path.read_bytes(), peer_bytes)

    def test_profile_writer_that_publishes_then_fails_restores_story_permission(self):
        selected = self.saved_profile()
        write_story = self.host.profile_store.update_story_region

        def publish_then_fail(*args, **kwargs):
            write_story(*args, **kwargs)
            raise OSError("profile durability failure")

        with patch.object(
            self.host.profile_store,
            "update_story_region",
            side_effect=publish_then_fail,
        ):
            with self.assertRaisesRegex(OSError, "profile durability failure"):
                self.host._save_settings_candidate(
                    selected.updated(
                        onboarding_completed=True, discover_text_layouts=False
                    ),
                    dialog_region=self.dialogue,
                    story_region=self.story,
                )
        saved = GameProfileStore.load(self.host.profile_store.path).get("fixture")
        self.assertIsNone(saved.story_region)
        self.assertTrue(saved.discover_text_layouts)
        self.assertIsNone(self.host.profile_store.get("fixture").story_region)
        self.assertFalse(self.host._settings_path.exists())

    def test_rollback_does_not_replace_a_peers_new_story_authority(self):
        peer_story = DialogRegion(0, 0, 1, 1)

        def fail_settings(*_args, **_kwargs):
            save_story_region(
                peer_story,
                self.region_file,
                capture_mode="window",
                game_window_title="Other game",
            )
            raise OSError("settings failure")

        with patch(
            "vntts.durable_settings.write_versioned_json_if_unchanged",
            side_effect=fail_settings,
        ):
            with self.assertRaisesRegex(OSError, "settings failure"):
                self.host._save_settings_candidate(
                    self.settings.updated(onboarding_completed=True),
                    dialog_region=self.dialogue,
                    story_region=self.story,
                )
        self.assertEqual(
            get_story_region(capture_mode="window", game_window_title="Other game"),
            peer_story,
        )
        self.assertIsNone(
            get_story_region(capture_mode="window", game_window_title="Game")
        )

    def test_missing_area_remediation_opens_selection_instead_of_installation_help(
        self,
    ):
        wizard = OnboardingWizard(self.settings)
        self.addCleanup(wizard.deleteLater)
        page = wizard.diagnostics_page
        page._checks_finished(
            (
                DiagnosticResult(
                    "Scene area", "warning", "Select scene area", "story-area"
                ),
            ),
            None,
        )
        self.assertEqual(page.remediation_button.text(), "Edit reading areas…")
        page._run_remediation()
        self.assertIs(wizard.pages[wizard.current_page_index], wizard.calibration_page)
        dialog = ReadinessDialog(self.settings, Mock(), suspended=True)
        self.addCleanup(dialog.deleteLater)
        requested = Mock()
        dialog.calibration_requested.connect(requested)
        dialog._suspended = False
        dialog._cancellation.clear()
        dialog._checks_finished(
            (
                DiagnosticResult(
                    "Scene area", "warning", "Select scene area", "story-area"
                ),
            ),
            None,
        )
        self.assertEqual(dialog.remediation_button.text(), "Edit reading areas…")
        dialog._run_selected_remediation()
        requested.assert_called_once_with()
