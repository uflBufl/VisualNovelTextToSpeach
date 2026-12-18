"""Verify a pack once per Save and apply only its content to the latest draft."""

from json import JSONDecodeError
from time import perf_counter

from PySide6.QtCore import QObject, Signal

from vntts.async_ui import LatestTaskRunner
from vntts.game_pack import apply_game_pack
from vntts.settings import AppSettings, resolve_content_path
from vntts.support import record_background_operation


def _check_pack(settings: AppSettings, original_pack: str | None) -> AppSettings:
    started = perf_counter()
    outcome = "failed"
    try:
        # Only a different pack should discard an external sequence override.
        path = settings.game_pack
        if path == original_pack or (
            original_pack
            and resolve_content_path(path) == resolve_content_path(original_pack)
        ):
            path = None
        checked = apply_game_pack(settings, path)
        outcome = "complete"
        return checked
    finally:
        record_background_operation(
            "settings-game-pack-validation", (perf_counter() - started) * 1000, outcome
        )


class GamePackCheck(QObject):
    finished = Signal()

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self.runner = LatestTaskRunner(self)
        self.runner.finished.connect(self._completed)
        self.checked: AppSettings | None = None
        self.error: str | None = None

    def reset(self) -> None:
        self.runner.cancel()
        self.checked = None
        self.error = None

    def start(self, draft: AppSettings, original_pack: str | None) -> None:
        self.runner.start(_check_pack, draft, original_pack)

    def _completed(self, checked: AppSettings | None, error: Exception | None) -> None:
        self.checked = checked
        if error is not None:
            cause = error.__cause__
            self.error = (
                f"Game pack: invalid JSON at line {cause.lineno}, "
                f"column {cause.colno}. Choose a valid game pack."
                if isinstance(cause, JSONDecodeError)
                else f"Game pack: {error}."
            )
        self.finished.emit()

    def resolve(self, draft: AppSettings) -> AppSettings | None:
        if not draft.game_pack:
            return draft
        checked = self.checked
        if checked is None:
            return None
        return draft.updated(
            game_pack=checked.game_pack,
            story_index=checked.story_index,
            voice_manifest=checked.voice_manifest,
            generated_audio_manifest=checked.generated_audio_manifest,
            live_sequence_plan=checked.live_sequence_plan,
            live_sequence_mode=checked.live_sequence_mode,
        )

    def settings(self, draft: AppSettings, original_pack: str | None) -> AppSettings:
        # Programmatic callers can read settings without pressing Save.
        return self.resolve(draft) or _check_pack(draft, original_pack)
