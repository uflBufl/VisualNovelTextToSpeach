"""Stories workflow decisions, independent of Qt, workers and storage."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto


class PreparationStage(Enum):
    """The foreground operation. Optional sequence preparation runs alongside it."""

    IDLE = "idle"
    IMPORTING = "game import"
    LOADING_RESULTS = "saved recordings"
    PLANNING_VOICES = "voice matching"
    REFRESHING_STORY = "story refresh"
    PREPARING_INPUTS = "offline preparation"
    GENERATING = "generation"
    RECOVERING = "automatic recovery"
    PUBLISHING_PACK = "final save"
    RETAKING = "new takes"
    ACCEPTING_RECORDING = "saving recording"


class StopDestination(Enum):
    CLOSE = auto()
    STORIES = auto()


class StopAction(Enum):
    FINISH = auto()
    CANCEL_LOAD = auto()
    CANCEL_IMPORT = auto()
    CANCEL_WORK = auto()
    CANCEL_SEQUENCE = auto()
    CANCEL_RETAKES = auto()
    WAIT_FOR_RECORDING = auto()


class _Confirmation(Enum):
    REQUIRED = auto()
    REUSE_IF_UNCHANGED = auto()
    CONFIRMED = auto()


@dataclass(slots=True)
class PreparationState:
    stage: PreparationStage = PreparationStage.IDLE
    # The review screen can already be visible while audio inputs are checked.
    awaiting_confirmation: bool = False
    stop_destination: StopDestination | None = None
    rematch: bool = False
    _refreshed: bool = False
    _confirmation: _Confirmation = _Confirmation.REQUIRED

    @property
    def busy(self) -> bool:
        return self.stage is not PreparationStage.IDLE

    @property
    def matching_voices(self) -> bool:
        return self.stage in (
            PreparationStage.PLANNING_VOICES,
            PreparationStage.REFRESHING_STORY,
        )

    @property
    def audio_active(self) -> bool:
        return self.stage in (PreparationStage.GENERATING, PreparationStage.RECOVERING)

    @property
    def inputs_fixed(self) -> bool:
        return self.audio_active or self.stage is PreparationStage.PUBLISHING_PACK

    @property
    def reuse_confirmation(self) -> bool:
        return self._confirmation is _Confirmation.REUSE_IF_UNCHANGED

    def begin_matching(
        self, *, reuse_confirmation: bool = False, rematch: bool = False
    ) -> None:
        """A new user request owns a single refresh across matching and input checks."""
        self.stage = PreparationStage.PLANNING_VOICES
        self.awaiting_confirmation = False
        self.rematch = rematch
        self._refreshed = False
        self._confirmation = (
            _Confirmation.REUSE_IF_UNCHANGED
            if reuse_confirmation
            else _Confirmation.REQUIRED
        )

    def request_refresh(self) -> bool:
        if self.stop_destination or self._refreshed:
            return False
        self._refreshed = True
        self.awaiting_confirmation = False
        # A click confirming the old voice plan cannot authorize changed input.
        if self._confirmation is _Confirmation.CONFIRMED:
            self._confirmation = _Confirmation.REQUIRED
        self.stage = PreparationStage.REFRESHING_STORY
        return True

    def show_confirmation(self) -> None:
        self.awaiting_confirmation = True
        self._confirmation = _Confirmation.REQUIRED

    def confirm_voices(self) -> None:
        self.awaiting_confirmation = False
        self._confirmation = _Confirmation.CONFIRMED

    def begin_inputs(self, has_saved_confirmation: Callable[[], bool]) -> bool:
        """Return whether review should open while input preparation is running."""
        self.stage = PreparationStage.PREPARING_INPUTS
        if self._confirmation is _Confirmation.CONFIRMED:
            return False
        return not (self.reuse_confirmation and has_saved_confirmation())

    def can_generate(self, was_confirmed: Callable[[], bool]) -> bool:
        """A saved choice must still match the newly prepared inputs."""
        return self._confirmation is _Confirmation.CONFIRMED or (
            self.reuse_confirmation and was_confirmed()
        )

    def finish(self) -> None:
        self.stage = PreparationStage.IDLE
        self.rematch = False

    def audio_finished(self, failed: int, *, recovered: bool) -> PreparationStage:
        """Recover failures once, then either publish or wait for a user retry."""
        if not failed:
            self.stage = PreparationStage.PUBLISHING_PACK
        elif recovered:
            self.stage = PreparationStage.IDLE
        else:
            self.stage = PreparationStage.RECOVERING
        return self.stage

    def request_stop(
        self,
        *,
        sequence_active: bool,
        from_button: bool = False,
        embedded: bool = False,
    ) -> StopAction:
        """Only cancellation from the embedded UI returns to the library.

        A subsequent shutdown takes priority while the worker is stopping.
        """
        if from_button and self.stage is PreparationStage.RETAKING:
            return StopAction.CANCEL_RETAKES
        if self.stop_destination is not StopDestination.CLOSE:
            self.stop_destination = (
                StopDestination.STORIES
                if from_button and embedded
                else StopDestination.CLOSE
            )
        if self.stage is PreparationStage.LOADING_RESULTS:
            self.finish()
            return StopAction.CANCEL_LOAD
        if self.stage is PreparationStage.ACCEPTING_RECORDING:
            return StopAction.WAIT_FOR_RECORDING
        if not self.busy:
            if sequence_active and self.stop_destination is StopDestination.CLOSE:
                return StopAction.CANCEL_SEQUENCE
            return StopAction.FINISH
        if self.stage is PreparationStage.IMPORTING:
            return StopAction.CANCEL_IMPORT
        return StopAction.CANCEL_WORK

    @property
    def ready_to_finish_stop(self) -> bool:
        return self.stop_destination is not None and not self.busy

    def consume_stop(self) -> StopDestination | None:
        """Consume once before opening a modal prompt or accepting a late callback."""
        destination = self.stop_destination
        self.stop_destination = None
        return destination
