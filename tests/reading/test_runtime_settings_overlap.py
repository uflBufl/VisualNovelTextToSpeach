"""Keep one settings apply in control of the runtime until it exits."""

import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from tests.reading.test_shutdown import create_reader
from vntts.controller import AppController
from vntts.ocr.corrections import OCRCorrectionStore
from vntts.ocr.regions import DialogRegion
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.profiles import GameProfile, GameProfileStore
from vntts.settings import AppSettings


class RuntimeSettingsOverlapTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.settings = AppSettings(
            active_profile_id="game",
            discover_text_layouts=False,
        )
        profile = GameProfile.from_settings(
            "Game",
            self.settings,
            region=DialogRegion(0, 0.7, 1, 0.3),
            profile_id="game",
        )
        self.profiles = GameProfileStore(root / "profiles.json", [profile])
        self.corrections = OCRCorrectionStore(root / "corrections.json")

    def controller_with_one_shot(self):
        controller = AppController(
            self.settings,
            profile_store=self.profiles,
            correction_store=self.corrections,
            model_asset_manager_factory=Mock(),
        )
        controller.live_reader = create_reader()
        controller.voice_router = Mock()
        controller.capture_executor = Mock()
        factory = Mock(wraps=controller.dialog_read_scheduler_factory)
        controller.dialog_read_scheduler_factory = factory
        self.assertIs(controller.apply_settings(self.settings), True)
        return controller, factory.call_args.args[1]

    def assert_overlap_rejected(self, controller, prepare, settings, cancellation):
        current = controller.settings
        with self.assertRaises(OCRPreviewCancelled):
            prepare(Event())
        with self.assertRaisesRegex(
            RuntimeError, "^Runtime settings are already being applied$"
        ):
            controller.apply_settings(settings, cancellation=cancellation)
        self.assertIs(controller.settings, current)
        with self.assertRaises(OCRPreviewCancelled):
            prepare(Event())

    def test_overlap_during_reader_stop_keeps_outer_apply_in_control(self):
        outer_settings = self.settings.updated(ocr_minimum_confidence=70)
        inner_settings = self.settings.updated(ocr_minimum_confidence=80)
        for outer_cancellable, inner_cancellable in product((False, True), repeat=2):
            with self.subTest(outer=outer_cancellable, inner=inner_cancellable):
                controller, prepare = self.controller_with_one_shot()
                outer = Event() if outer_cancellable else None
                inner = Event() if inner_cancellable else None

                def stop_and_reenter():
                    stop.side_effect = None
                    self.assertIs(controller.settings, self.settings)
                    self.assert_overlap_rejected(
                        controller, prepare, inner_settings, inner
                    )

                with patch.object(
                    controller.live_reader, "stop", side_effect=stop_and_reenter
                ) as stop:
                    self.assertIs(
                        controller.apply_settings(outer_settings, cancellation=outer),
                        True,
                    )
                stop.assert_called_once_with()
                self.assertIs(controller.settings, outer_settings)
                self.assertEqual(prepare(Event()).minimum_confidence, 70)

                self.assertIs(
                    controller.apply_settings(inner_settings, cancellation=inner), True
                )
                self.assertEqual(prepare(Event()).minimum_confidence, 80)

    def test_refresh_failure_releases_apply_and_one_shot_admission(self):
        outer_settings = self.settings.updated(ocr_minimum_confidence=70)
        inner_settings = self.settings.updated(ocr_minimum_confidence=80)
        for cancellable in (False, True):
            with self.subTest(cancellable=cancellable):
                controller, prepare = self.controller_with_one_shot()
                outer = Event() if cancellable else None

                def fail_refresh():
                    refresh.side_effect = None
                    self.assertIs(controller.settings, outer_settings)
                    self.assert_overlap_rejected(
                        controller, prepare, inner_settings, Event()
                    )
                    raise OSError("correction refresh failed")

                with patch.object(
                    controller, "refresh_corrections", side_effect=fail_refresh
                ) as refresh:
                    with self.assertRaisesRegex(OSError, "correction refresh failed"):
                        controller.apply_settings(outer_settings, cancellation=outer)
                refresh.assert_called_once_with()
                self.assertEqual(
                    prepare(Event()).minimum_confidence,
                    controller.settings.ocr_minimum_confidence,
                )

                self.assertIs(
                    controller.apply_settings(inner_settings, cancellation=Event()),
                    True,
                )
                self.assertEqual(prepare(Event()).minimum_confidence, 80)
