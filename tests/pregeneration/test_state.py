import unittest
from unittest.mock import Mock

from vntts.pregeneration.state import (
    PreparationStage,
    PreparationState,
    StopAction,
    StopDestination,
)


class PreparationStateTest(unittest.TestCase):
    def test_review_can_overlap_input_checks_but_is_not_a_worker(self):
        state = PreparationState()
        state.begin_matching()
        saved = Mock(return_value=True)
        self.assertTrue(state.begin_inputs(saved))
        state.show_confirmation()
        self.assertTrue(state.busy)
        state.finish()
        self.assertTrue(state.awaiting_confirmation)
        self.assertFalse(state.busy)
        self.assertFalse(state.can_generate(saved))
        saved.assert_not_called()

    def test_saved_confirmation_is_rechecked_against_the_prepared_input(self):
        for unchanged in (False, True):
            with self.subTest(unchanged=unchanged):
                state = PreparationState()
                state.begin_matching(reuse_confirmation=True)
                self.assertFalse(state.begin_inputs(lambda: True))
                state.finish()
                self.assertEqual(state.can_generate(lambda: unchanged), unchanged)

    def test_explicit_confirmation_does_not_authorize_a_changed_story(self):
        state = PreparationState()
        state.begin_matching()
        state.show_confirmation()
        state.confirm_voices()
        saved = Mock(return_value=True)
        self.assertFalse(state.begin_inputs(saved))
        state.finish()
        self.assertTrue(state.can_generate(saved))
        self.assertTrue(state.request_refresh())
        self.assertTrue(state.begin_inputs(saved))
        self.assertFalse(state.can_generate(saved))
        saved.assert_not_called()

    def test_audio_failures_allow_one_recovery_before_manual_retry(self):
        state = PreparationState(PreparationStage.GENERATING)
        self.assertIs(
            state.audio_finished(1, recovered=False), PreparationStage.RECOVERING
        )
        self.assertTrue(state.audio_active)
        self.assertIs(state.audio_finished(1, recovered=True), PreparationStage.IDLE)
        self.assertFalse(state.inputs_fixed)

    def test_complete_audio_goes_to_publication_with_frozen_inputs(self):
        for stage in (PreparationStage.GENERATING, PreparationStage.RECOVERING):
            with self.subTest(stage=stage):
                state = PreparationState(stage)
                state.audio_finished(0, recovered=stage is PreparationStage.RECOVERING)
                self.assertIs(state.stage, PreparationStage.PUBLISHING_PACK)
                self.assertFalse(state.audio_active)
                self.assertTrue(state.inputs_fixed)
                state.finish()
                self.assertFalse(state.busy)

    def test_one_refresh_per_user_request_even_when_matching_succeeded(self):
        state = PreparationState()
        state.begin_matching(rematch=True)
        self.assertTrue(state.request_refresh())
        self.assertTrue(state.matching_voices)
        self.assertTrue(state.rematch)
        state.finish()
        state.begin_inputs(lambda: False)
        state.finish()
        self.assertFalse(state.request_refresh())
        self.assertFalse(state.busy)
        state.begin_matching()
        self.assertFalse(state.rematch)
        self.assertTrue(state.request_refresh())

    def test_sequence_cannot_steal_cancellation_from_foreground_work(self):
        for stage, action in (
            (PreparationStage.IMPORTING, StopAction.CANCEL_IMPORT),
            (PreparationStage.GENERATING, StopAction.CANCEL_WORK),
            (PreparationStage.RECOVERING, StopAction.CANCEL_WORK),
            (PreparationStage.PLANNING_VOICES, StopAction.CANCEL_WORK),
            (PreparationStage.PUBLISHING_PACK, StopAction.CANCEL_WORK),
        ):
            with self.subTest(stage=stage):
                state = PreparationState(stage)
                self.assertIs(state.request_stop(sequence_active=True), action)
                self.assertFalse(state.ready_to_finish_stop)
                state.finish()
                self.assertTrue(state.ready_to_finish_stop)
                self.assertFalse(state.request_refresh())
                self.assertIs(state.consume_stop(), StopDestination.CLOSE)
                self.assertFalse(state.ready_to_finish_stop)
                self.assertIsNone(state.consume_stop())

    def test_saved_load_can_be_invalidated_without_waiting(self):
        state = PreparationState(PreparationStage.LOADING_RESULTS)
        self.assertIs(state.request_stop(sequence_active=False), StopAction.CANCEL_LOAD)
        self.assertFalse(state.busy)
        self.assertIs(state.consume_stop(), StopDestination.CLOSE)

    def test_acceptance_finishes_before_returning_to_stories_or_closing(self):
        state = PreparationState(PreparationStage.ACCEPTING_RECORDING)
        self.assertIs(
            state.request_stop(sequence_active=False, from_button=True, embedded=True),
            StopAction.WAIT_FOR_RECORDING,
        )
        self.assertIs(state.stop_destination, StopDestination.STORIES)
        self.assertTrue(state.busy)
        self.assertIs(
            state.request_stop(sequence_active=False), StopAction.WAIT_FOR_RECORDING
        )
        self.assertFalse(state.ready_to_finish_stop)
        state.finish()
        self.assertTrue(state.ready_to_finish_stop)
        self.assertIs(state.consume_stop(), StopDestination.CLOSE)

    def test_button_stops_retakes_in_place_but_window_close_waits(self):
        state = PreparationState(PreparationStage.RETAKING)
        self.assertIs(
            state.request_stop(sequence_active=False, from_button=True),
            StopAction.CANCEL_RETAKES,
        )
        self.assertIsNone(state.stop_destination)
        self.assertTrue(state.busy)
        self.assertIs(state.request_stop(sequence_active=False), StopAction.CANCEL_WORK)
        state.finish()
        self.assertTrue(state.ready_to_finish_stop)

    def test_optional_sequence_only_delays_a_close_that_requests_it(self):
        state = PreparationState()
        self.assertFalse(state.busy)
        self.assertIs(state.request_stop(sequence_active=False), StopAction.FINISH)
        self.assertIs(state.consume_stop(), StopDestination.CLOSE)
        self.assertIs(
            state.request_stop(sequence_active=True), StopAction.CANCEL_SEQUENCE
        )
        self.assertIs(state.stop_destination, StopDestination.CLOSE)
        self.assertFalse(state.busy)

    def test_return_to_library_waits_for_foreground_work_but_not_optional_sequence(
        self,
    ):
        for stage, action in (
            (PreparationStage.GENERATING, StopAction.CANCEL_WORK),
            (PreparationStage.IMPORTING, StopAction.CANCEL_IMPORT),
            (PreparationStage.LOADING_RESULTS, StopAction.CANCEL_LOAD),
            (PreparationStage.IDLE, StopAction.FINISH),
        ):
            with self.subTest(stage=stage):
                state = PreparationState(stage)
                self.assertIs(
                    state.request_stop(
                        sequence_active=True, from_button=True, embedded=True
                    ),
                    action,
                )
                if action in (StopAction.CANCEL_WORK, StopAction.CANCEL_IMPORT):
                    self.assertFalse(state.ready_to_finish_stop)
                    state.finish()
                self.assertTrue(state.ready_to_finish_stop)
                self.assertIs(state.consume_stop(), StopDestination.STORIES)
                self.assertIsNone(state.consume_stop())

    def test_shutdown_overrides_a_pending_return_to_the_library(self):
        state = PreparationState(PreparationStage.GENERATING)
        state.request_stop(sequence_active=False, from_button=True, embedded=True)
        self.assertIs(state.stop_destination, StopDestination.STORIES)
        state.request_stop(sequence_active=False, embedded=True)
        state.finish()
        self.assertIs(state.consume_stop(), StopDestination.CLOSE)
