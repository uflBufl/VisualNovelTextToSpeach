"""Serialize mutations of the shared player controller across UI workers."""

from __future__ import annotations

from collections.abc import Callable
from threading import Event, Lock, local
from typing import TYPE_CHECKING, TypeVar

from vntts.cleanup import attempt_cleanup, cleanup_on_exit
from vntts.settings import AppSettings, restart_required_setting_changes

if TYPE_CHECKING:
    from vntts.controller import AppController

_Result = TypeVar("_Result")


class PlayerSessionOwner:
    def __init__(self, controller: AppController) -> None:
        self.controller = controller
        self._operation_lock = Lock()
        self._operation = local()
        self._state_lock = Lock()
        self._configuration_lock = Lock()
        self._generation = 0
        self._closed = False
        self._active = False
        self._configuration: Event | None = None
        self._cancellation = Event()

    @property
    def generation(self) -> int:
        with self._state_lock:
            return self._generation

    @property
    def reporting_generation(self) -> int:
        """A replaced worker still reports errors for its original request."""
        return getattr(self._operation, "generation", self.generation)

    def begin(
        self, cancellation: Event | None = None, *, preserve_runtime: bool = False
    ) -> int:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Player session is closed")
            self._cancellation.set()
            self._generation += 1
            self._cancellation = cancellation or Event()
            active = self._active
            generation = self._generation
        # A ready reader may still be warming its fallback voice. In-place
        # updates must not shut it down just because the worker was queued.
        if active or not preserve_runtime:
            self._request_shutdown(active)
        return generation

    def is_current(self, generation: int | None) -> bool:
        with self._state_lock:
            return (
                isinstance(generation, int)
                and generation == self._generation
                and not self._closed
            )

    def cancel(self) -> None:
        with self._state_lock:
            self._cancellation.set()
            active = self._active
        self._request_shutdown(active)

    def cancel_configuration(self, cancellation: Event, *, restart: bool) -> bool:
        with self._configuration_lock:
            with self._state_lock:
                if self._cancellation is not cancellation or cancellation.is_set():
                    return False
                if self._configuration is not cancellation:
                    # The worker is queued. Leave the current runtime untouched.
                    cancellation.set()
                    return True
                if restart:
                    cancellation.set()
            if restart:
                self._request_shutdown(True)
                return True
        # A live apply owns its commit point and can resume the existing reader.
        return self.controller.cancel_settings_apply(cancellation, allow_pending=True)

    def _finish_configuration(self, generation: int) -> None:
        # A replacement's shutdown request must finish before rollback starts.
        with self._configuration_lock, self._state_lock:
            if (
                self._configuration is self._cancellation
                and generation == self._generation
            ):
                self._cancellation = Event()
            self._configuration = None

    def close(self) -> int:
        with self._state_lock:
            self._closed = True
            self._cancellation.set()
            self._generation += 1
            active = self._active
            generation = self._generation
        self._request_shutdown(active, closing=True)
        if not active:
            with self._operation_lock:
                self.controller.shutdown()
        return generation

    def _request_shutdown(self, active: bool, *, closing: bool = False) -> None:
        backend = getattr(self.controller, "tts", None)
        startup_pending = getattr(backend, "startup_pending", False) is True
        if not (active or startup_pending or closing):
            return
        with cleanup_on_exit(
            self.controller.request_shutdown,
            description="Player session shutdown request",
        ):
            if active or startup_pending:
                cancel_startup = getattr(backend, "cancel_startup", None)
                if callable(cancel_startup):
                    # A new start may clear the controller's shared stop event.
                    cancel_startup()

    def run(
        self,
        generation: int,
        operation: Callable[[Event], _Result],
        stale_result: _Result,
    ) -> _Result:
        with self._operation_lock:
            with self._state_lock:
                if (
                    self._closed
                    or generation != self._generation
                    or self._cancellation.is_set()
                ):
                    return stale_result
                cancellation = self._cancellation
                self._active = True
            error: BaseException | None = None
            try:
                self._operation.generation = generation
                return operation(cancellation)
            except BaseException as operation_error:
                error = operation_error
                raise
            finally:
                try:
                    with self._state_lock:
                        self._active = False
                        stale = self._closed or generation != self._generation
                    if stale:
                        self._shutdown_after_operation(error)
                finally:
                    del self._operation.generation

    def _shutdown_after_operation(self, error: BaseException | None = None) -> None:
        attempt_cleanup(
            self.controller.shutdown,
            description="Player session shutdown",
            primary_error=error,
        )

    def can_reuse_runtime(self, requested: AppSettings) -> bool:
        loaded = self.controller.settings
        return (
            isinstance(loaded, AppSettings)
            and self.controller.is_ready is True
            and loaded.live_sequence_mode == requested.live_sequence_mode
            and not restart_required_setting_changes(loaded, requested)
        )

    def start(
        self,
        generation: int,
        *,
        settings: AppSettings | None = None,
        reuse_runtime: bool = False,
    ) -> bool:
        def operation(cancellation: Event) -> bool:
            if reuse_runtime and settings is not None:
                if not self._apply_reading_settings(generation, settings, cancellation):
                    return False
                if self.controller.is_ready:
                    return True
            ready = False
            try:
                ready = self._start_runtime(generation, cancellation, settings)
                return ready
            finally:
                if not ready:
                    cancellation.set()

        return self.run(generation, operation, False)

    def _apply_reading_settings(
        self, generation: int, settings: AppSettings, cancellation: Event
    ) -> bool:
        # Only the UI can resume live playback after checking for Stop or Quit.
        applied = self.controller.apply_settings(
            settings, cancellation=cancellation, for_reading_start=True
        )
        return (
            applied is not False
            and self.is_current(generation)
            and not cancellation.is_set()
        )

    def _start_runtime(
        self, generation: int, cancellation: Event, settings: AppSettings | None = None
    ) -> bool:
        loaded = self.controller.settings
        if settings is not None and restart_required_setting_changes(loaded, settings):
            current, applied = self._replace_runtime(
                generation, settings, cancellation, prepare_recognition=True
            )
            return current and applied
        if not self._prepare_reading_runtime(
            generation, cancellation, settings if settings is not None else loaded
        ):
            return False
        if settings is not None and loaded != settings:
            if not self._apply_reading_settings(generation, settings, cancellation):
                return False
        if cancellation.is_set() or not self.is_current(generation):
            self.controller.request_shutdown()
            return False
        try:
            ready = bool(self.controller.start())
        except BaseException as error:
            self._shutdown_after_operation(error)
            raise
        if not self.is_current(generation):
            return False
        if cancellation.is_set():
            self.controller.shutdown()
            return False
        return ready

    def _prepare_reading_runtime(
        self, generation: int, cancellation: Event, settings: AppSettings
    ) -> bool:
        self.controller.prepare_startup()
        if cancellation.is_set() or not self.is_current(generation):
            self.controller.request_shutdown()
            return False
        self.controller.prepare_reading_recognition(settings, cancellation=cancellation)
        return True

    def configure(
        self,
        generation: int,
        settings: AppSettings,
        cancellation: Event,
        *,
        restart: bool = False,
    ) -> tuple[bool, bool]:
        def operation(_owned: Event) -> tuple[bool, bool]:
            with self._state_lock:
                if cancellation.is_set():
                    return False, False
                self._configuration = cancellation
            try:
                return self._configure_runtime(
                    generation, settings, cancellation, restart=restart
                )
            finally:
                self._finish_configuration(generation)

        current, applied = self.run(generation, operation, (False, False))
        if not current and cancellation.is_set():
            # A queued cancellation skips the operation and its cleanup.
            with self._state_lock:
                if (
                    self._cancellation is cancellation
                    and generation == self._generation
                ):
                    self._cancellation = Event()
            return self.is_current(generation), False
        return current, applied

    def _configure_runtime(
        self,
        generation: int,
        settings: AppSettings,
        cancellation: Event,
        *,
        restart: bool,
    ) -> tuple[bool, bool]:
        if restart:
            self._request_shutdown(False)
            return self._replace_runtime(generation, settings, cancellation)
        applied = self.controller.apply_settings(settings, cancellation=cancellation)
        return self.is_current(generation), applied is not False

    def apply_preview_settings(
        self, generation: int, settings: AppSettings, cancellation: Event
    ) -> bool | None:
        """Apply a draft inside run(), leaving live speech startup to the preview."""
        controller = self.controller
        # A previous test may still be releasing its backend. Applying settings
        # to a loaded backend would silently retain its restart-only fields.
        if controller.shutdown_requested.is_set() is True or (
            (controller.tts is not None or controller.speech_backend is not None)
            and restart_required_setting_changes(controller.settings, settings)
        ):
            self._stop_for_replacement(generation)
        if cancellation.is_set() or not self.is_current(generation):
            return False
        return controller.apply_settings(settings, cancellation=cancellation)

    def _stop_for_replacement(self, generation: int) -> None:
        self.controller.shutdown()
        # OCR and content preparation can defer the final backend release.
        # Only the serialized worker waits. An obsolete worker must not restart.
        if self.is_current(generation) and not self.controller.shutdown_complete.wait(
            timeout=5.0
        ):
            raise TimeoutError(
                "The previous speech runtime did not finish shutting down"
            )

    def _replace_runtime(
        self,
        generation: int,
        settings: AppSettings,
        cancellation: Event,
        *,
        prepare_recognition: bool = False,
    ) -> tuple[bool, bool]:
        previous_settings = self.controller.settings
        was_ready = bool(self.controller.is_ready)
        self._stop_for_replacement(generation)
        if cancellation.is_set() or not self.is_current(generation):
            self._restore_previous_runtime(generation, previous_settings, was_ready)
            return False, False
        if prepare_recognition and not self._prepare_reading_runtime(
            generation, cancellation, settings
        ):
            self._restore_previous_runtime(generation, previous_settings, was_ready)
            return False, False
        try:
            applied = self.controller.apply_settings(
                settings, cancellation=cancellation
            )
        except Exception as error:
            self._restore_previous_runtime(
                generation, previous_settings, was_ready, error=error
            )
            raise
        if applied is False:
            self._restore_previous_runtime(generation, previous_settings, was_ready)
            return self.is_current(generation), False
        if cancellation.is_set():
            self._restore_previous_runtime(generation, previous_settings, was_ready)
            return False, False
        if not self.is_current(generation):
            return False, False
        return self._start_replacement_runtime(
            generation, cancellation, previous_settings, was_ready
        )

    def _start_replacement_runtime(
        self,
        generation: int,
        cancellation: Event,
        previous_settings: AppSettings,
        was_ready: bool,
    ) -> tuple[bool, bool]:
        try:
            self.controller.prepare_startup()
            if cancellation.is_set() or not self.is_current(generation):
                self.controller.request_shutdown()
                self._restore_previous_runtime(generation, previous_settings, was_ready)
                return False, False
            started = self.controller.start()
        except Exception as error:
            self._restore_previous_runtime(
                generation, previous_settings, was_ready, error=error
            )
            raise
        self._finish_configuration(generation)
        if cancellation.is_set() or not self.is_current(generation):
            self.controller.shutdown()
            self._restore_previous_runtime(generation, previous_settings, was_ready)
            return False, False
        if started is False:
            self._restore_previous_runtime(generation, previous_settings, was_ready)
        return self.is_current(generation), started is not False

    def _restore_previous_runtime(
        self,
        generation: int,
        previous_settings: AppSettings,
        was_ready: bool,
        *,
        error: Exception | None = None,
    ) -> None:
        self._finish_configuration(generation)
        if not self.is_current(generation):
            return
        try:
            self._stop_for_replacement(generation)
            if not self.is_current(generation):
                return
            if self.controller.apply_settings(previous_settings) is False:
                if self.is_current(generation):
                    raise RuntimeError("Unable to restore previous speech settings")
                return
            if not self.is_current(generation):
                return
            if was_ready:
                self._restart_previous_runtime(generation)
        except Exception as rollback_error:
            if error is None:
                raise
            raise RuntimeError(
                f"{error}; previous speech runtime could not be restored: "
                f"{rollback_error}"
            ) from rollback_error

    def _restart_previous_runtime(self, generation: int) -> None:
        self.controller.prepare_startup()
        if not self.is_current(generation):
            self.controller.request_shutdown()
            return
        if self.controller.start() is False and self.is_current(generation):
            raise RuntimeError("Unable to restore previous speech runtime")

    def restart(self, generation: int, settings: AppSettings) -> bool:
        def operation(cancellation: Event) -> bool:
            self._stop_for_replacement(generation)
            if cancellation.is_set() or not self.is_current(generation):
                return False
            if (
                self.controller.apply_settings(settings, cancellation=cancellation)
                is False
            ):
                return False
            if cancellation.is_set() or not self.is_current(generation):
                return False
            return self._start_runtime(generation, cancellation)

        return self.run(generation, operation, False)
