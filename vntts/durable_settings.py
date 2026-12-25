"""Failure-atomic settings mutations shared by the desktop application shell."""

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from vntts.ocr.regions import (
    CAPTURE_COORDINATE_SPACE,
    DialogRegion,
    default_dialog_region,
    dialogue_document,
    get_dialog_region_file,
    set_story_area,
)
from vntts.profiles import GameProfileStore
from vntts.reading.areas import CaptureAreaEdits, ReadingAreas
from vntts.reading.auto_advance_policy import auto_advance_control_state
from vntts.settings import (
    AppSettings,
    capture_target_identity,
    load_app_settings,
    preference_values,
    settings_schema_version,
    user_preferences,
)
from vntts.setup_commit import (
    SetupCommit,
    area_history_path,
    capture_snapshot,
    game_content_history_path,
)
from vntts.versioned_json import (
    StaleDocumentError,
    write_json_if_unchanged,
    write_versioned_json_if_unchanged,
)
from vntts.voice_library import VoiceBindingDraft, VoiceLibrary

if TYPE_CHECKING:
    from vntts.application_lifecycle import ApplicationLifecycle
    from vntts.configuration_apply import _Controller
    from vntts.support import RuntimeSupportLog


def _target_key(mode: str, title: str | None) -> str:
    _, name = capture_target_identity(mode, title)
    if mode == "screen":
        return "screen"
    return f"window:{name}" if name else ""


_empty_game_content = AppSettings().game_content()


def _compatible_capture_coordinates(document: dict[str, object]) -> bool:
    return document.get("coordinate_space") in (None, CAPTURE_COORDINATE_SPACE)


def _same_dialogue(document: dict[str, object], dialogue: DialogRegion) -> bool:
    return _compatible_capture_coordinates(document) and all(
        document.get(key) == value for key, value in dialogue.to_json().items()
    )


def _history_entry(value: object) -> dict[str, object]:
    if isinstance(value, dict) and _compatible_capture_coordinates(value):
        return value
    return {}


def _edited_history_entry(
    prior: dict[str, object], areas: ReadingAreas, *, completed: bool
) -> dict[str, object]:
    entry = dialogue_document({}, areas.dialogue)
    entry["completed"] = completed
    if _same_dialogue(prior, areas.dialogue) and "ocr_regions" in prior:
        entry["ocr_regions"] = prior["ocr_regions"]
    if areas.scene is not None:
        entry["story_region"] = areas.scene.to_json()
    return entry


def remembered_game_content(
    settings_path: Path, current: AppSettings
) -> Callable[[str, str | None], dict[str, str | None]]:
    try:
        history, _ = capture_snapshot(game_content_history_path(settings_path))
    except OSError, ValueError:
        history = {}
    current_key = _target_key(current.capture_mode, current.game_window_title)

    def lookup(mode: str, title: str | None) -> dict[str, str | None]:
        key = _target_key(mode, title)
        if key == current_key:
            return user_preferences(current).game_content()
        entry = history.get(key)
        content = _empty_game_content.copy()
        if isinstance(entry, dict):
            for name in content:
                value = entry.get(name)
                if isinstance(value, str):
                    content[name] = value
        return content

    return lookup


def remembered_capture_areas(
    current: AppSettings,
    dialogue: DialogRegion | None,
    story: DialogRegion | None,
) -> Callable[[str, str], tuple[DialogRegion | None, DialogRegion | None]]:
    try:
        history, _ = capture_snapshot(area_history_path())
    except OSError, ValueError:
        history = {}
    current_key = _target_key(current.capture_mode, current.game_window_title)

    def lookup(
        mode: str, title: str
    ) -> tuple[DialogRegion | None, DialogRegion | None]:
        key = _target_key(mode, title)
        if key == current_key:
            return dialogue, story
        entry = _history_entry(history.get(key))
        if not entry:
            return None, None
        try:
            area = DialogRegion.from_mapping(entry)
            wide = entry.get("story_region")
            return area, DialogRegion.from_mapping(wide) if wide else None
        except ValueError:
            return None, None

    return lookup


def _replace_capture_document(
    path: Path,
    snapshot: tuple[dict[str, object], bytes | None],
    updated: dict[str, object],
    commit: SetupCommit,
) -> None:
    before, revision = snapshot
    if before == updated:
        return
    commit.write(
        path,
        None,
        updated,
        lambda: write_json_if_unchanged(
            path, updated, revision=revision, document_name="Capture target settings"
        ),
        snapshot=snapshot,
    )


class DurableSettingsMixin:
    """Persist settings candidates before publishing them to runtime state."""

    if TYPE_CHECKING:
        settings: AppSettings
        controller: _Controller
        lifecycle: ApplicationLifecycle
        profile_store: GameProfileStore
        _settings_path: Path
        _settings_revision: bytes | None
        _settings_commit_lock: Lock
        _last_saved_settings: AppSettings | None
        support_log: RuntimeSupportLog

        def _update_auto_advance_action(self) -> None: ...

        def _set_auto_advance_save_error(self, message: str) -> None: ...

        def show_error(self, message: str) -> None: ...

    def _save_settings_candidate(
        self,
        candidate: AppSettings,
        *,
        dialog_region: DialogRegion | None = None,
        story_region: DialogRegion | None = None,
        area_edits: CaptureAreaEdits | None = None,
        voice: tuple[VoiceLibrary, VoiceBindingDraft] | None = None,
    ) -> Path:
        commit = SetupCommit(self._settings_path, self.profile_store, voice=voice)
        with self._settings_commit_lock, commit.lock:
            commit.recover(voice[0] if voice else None)
            values = asdict(candidate)
            if persisted := self._last_saved_settings:
                current = asdict(self.settings)
                switching = capture_target_identity(
                    self.settings.capture_mode, self.settings.game_window_title
                ) != capture_target_identity(
                    candidate.capture_mode, candidate.game_window_title
                )
                # Unchanged runtime overrides must not replace saved values.
                for name, saved_value in asdict(persisted).items():
                    if switching and name in _empty_game_content:
                        continue
                    if current[name] != saved_value and values[name] == current[name]:
                        values[name] = saved_value
            target = capture_target_identity(
                values["capture_mode"], values["game_window_title"]
            )
            edits = dict(area_edits or {})
            edited_active = edits.pop(target, None)
            if edited_active is not None:
                values["discover_text_layouts"] = edited_active.enabled
            values = preference_values(values)
            saved_settings = AppSettings.from_mapping(values)
            active_areas = edited_active
            if active_areas is None and dialog_region is not None:
                active_areas = ReadingAreas(
                    dialog_region, story_region, saved_settings.discover_text_layouts
                )
            previous = self._last_saved_settings or self.settings
            try:
                settings_before, settings_revision = capture_snapshot(
                    self._settings_path
                )
            except ValueError as error:
                raise StaleDocumentError(
                    "Settings changed on disk or are unsupported; reopen before saving"
                ) from error
            if settings_revision != self._settings_revision:
                raise StaleDocumentError(
                    "Settings changed on disk; reopen before saving"
                )
            try:
                old_target = capture_target_identity(
                    previous.capture_mode, previous.game_window_title
                )
                if old_target != target:
                    key = _target_key(*old_target)
                    if key:
                        path = game_content_history_path(self._settings_path)
                        snapshot = capture_snapshot(path)
                        history = dict(snapshot[0])
                        outgoing = user_preferences(previous).game_content()
                        if outgoing != _empty_game_content:
                            history[key] = outgoing
                        else:
                            history.pop(key, None)
                        _replace_capture_document(path, snapshot, history, commit)
                    if previous.active_profile_id and old_target in edits:
                        self._save_setup_capture_regions(
                            previous,
                            edits.pop(old_target),
                            commit=commit,
                            replace_story=True,
                        )
                    completed = self._switch_capture_areas(
                        previous,
                        saved_settings,
                        commit,
                        previous_areas=edits.pop(old_target, None),
                        selected_areas=active_areas,
                    )
                    if completed:
                        saved_settings = saved_settings.updated(
                            onboarding_completed=True
                        )
                        values["onboarding_completed"] = True
                if edits:
                    history_path = area_history_path()
                    snapshot = capture_snapshot(history_path)
                    history = dict(snapshot[0])
                    for (mode, title), areas in edits.items():
                        key = _target_key(mode, title)
                        prior = _history_entry(history.get(key))
                        history[key] = _edited_history_entry(
                            prior,
                            areas,
                            completed=mode == "screen"
                            or prior.get("completed") is True,
                        )
                    _replace_capture_document(history_path, snapshot, history, commit)
                if active_areas is not None:
                    self._save_setup_capture_regions(
                        candidate,
                        active_areas,
                        commit=commit,
                        replace_story=edited_active is not None,
                    )
                if profile_id := saved_settings.active_profile_id:
                    profile = self.profile_store.get(profile_id)
                    if profile is not None:
                        updated = profile.updated_from_settings(saved_settings)
                        if updated != profile:
                            commit.write(
                                self.profile_store.path,
                                profile_id,
                                updated.to_mapping(),
                                lambda: self.profile_store.update_from_settings(
                                    profile_id, saved_settings
                                ),
                            )
                revision = commit.write(
                    self._settings_path,
                    None,
                    values,
                    lambda: write_versioned_json_if_unchanged(
                        self._settings_path,
                        settings_schema_version,
                        values,
                        revision=self._settings_revision,
                        document_name="Settings",
                    ),
                    snapshot=(settings_before, settings_revision),
                )
                commit.commit()
            except Exception:
                self._rollback_setup_writes(commit, settings_before)
                raise
            self._settings_revision = revision
            self._last_saved_settings = saved_settings
            if saved_settings.auto_advance_enabled != previous.auto_advance_enabled:
                state = "enabled" if saved_settings.auto_advance_enabled else "disabled"
                self.support_log.add("settings", f"Auto advance {state}")
            return self._settings_path

    def _switch_capture_areas(
        self,
        previous: AppSettings,
        selected: AppSettings,
        commit: SetupCommit,
        *,
        previous_areas: ReadingAreas | None,
        selected_areas: ReadingAreas | None,
    ) -> bool:
        # OCR reads only the active area file. Load saved targets when switching sources.
        path = get_dialog_region_file()
        active_snapshot = capture_snapshot(path)
        active, _ = active_snapshot
        history_path = area_history_path()
        history_snapshot = capture_snapshot(history_path)
        history, _ = history_snapshot
        key = _target_key(previous.capture_mode, previous.game_window_title)
        incoming = (
            _history_entry(
                history.get(
                    _target_key(selected.capture_mode, selected.game_window_title)
                )
            )
            if selected.active_profile_id is None
            else {}
        )
        fields = (
            *default_dialog_region.to_json(),
            "coordinate_space",
            "ocr_regions",
            "story_region",
        )
        outgoing: dict[str, object] = {}
        if previous.active_profile_id is None:
            outgoing = {name: active[name] for name in fields if name in active}
            if active.get("story_binding") != {
                "capture_mode": previous.capture_mode,
                "game_window_title": previous.game_window_title,
            }:
                outgoing.pop("story_region", None)
        else:
            profile = self.profile_store.get(previous.active_profile_id)
            if profile is not None and key == _target_key(
                profile.capture_mode, profile.game_window_title
            ):
                outgoing = {
                    **profile.dialog_region.to_json(),
                    "coordinate_space": profile.coordinate_space,
                }
                if profile.story_region is not None:
                    outgoing["story_region"] = profile.story_region.to_json()
                if profile.ocr_regions is not None:
                    outgoing["ocr_regions"] = profile.ocr_regions.to_json()
        if previous_areas is not None:
            outgoing = _edited_history_entry(
                outgoing,
                previous_areas,
                completed=previous.capture_mode == "screen"
                or previous.onboarding_completed,
            )
        if (
            key
            and "left" in outgoing
            and (
                previous.onboarding_completed
                or outgoing != default_dialog_region.to_json()
            )
            and _compatible_capture_coordinates(outgoing)
        ):
            outgoing.setdefault("completed", previous.onboarding_completed)
            _replace_capture_document(
                history_path, history_snapshot, {**history, key: outgoing}, commit
            )

        restored: dict[str, object] = dict(default_dialog_region.to_json())
        restore = selected_areas is None and bool(incoming)
        if restore:
            restored.update({k: incoming[k] for k in fields if k in incoming})
            if "story_region" in restored:
                restored["story_binding"] = {
                    "capture_mode": selected.capture_mode,
                    "game_window_title": selected.game_window_title,
                }
        elif (
            selected_areas is not None
            and _same_dialogue(incoming, selected_areas.dialogue)
            and "ocr_regions" in incoming
        ):
            restored = dialogue_document({}, selected_areas.dialogue)
            restored["ocr_regions"] = incoming["ocr_regions"]
        if active or restore or "ocr_regions" in restored:
            updated = {
                k: v for k, v in active.items() if k not in (*fields, "story_binding")
            }
            updated.update(restored)
            _replace_capture_document(path, active_snapshot, updated, commit)
        return restore and incoming.get("completed") is True

    def _rollback_setup_writes(
        self, commit: SetupCommit, settings_before: dict[str, object]
    ) -> None:
        commit.restore()
        current, revision = capture_snapshot(self._settings_path)
        if current == settings_before:
            self._settings_revision = revision

    def _save_setup_capture_regions(
        self,
        settings: AppSettings,
        areas: ReadingAreas,
        *,
        commit: SetupCommit,
        replace_story: bool = False,
    ) -> None:
        dialog_region, story_region = areas.dialogue, areas.scene
        if story_region is not None and not story_region.contains(dialog_region):
            raise ValueError("The scene area must include the entire dialogue box")
        profile_id = settings.active_profile_id
        if profile_id is not None:
            profile = self.profile_store.get(profile_id)
            if profile is None or (profile.capture_mode, profile.game_window_title) != (
                settings.capture_mode,
                settings.game_window_title,
            ):
                raise ValueError(
                    "The game profile changed. Select the reading areas again"
                )
            # A scene-only edit must not erase the saved speaker/body split.
            if profile.needs_recalibration or profile.dialog_region != dialog_region:
                commit.write(
                    self.profile_store.path,
                    profile_id,
                    {
                        "dialog_region": dialog_region.to_json(),
                        "ocr_regions": None,
                        "coordinate_space": CAPTURE_COORDINATE_SPACE,
                        "story_region": None
                        if profile.needs_recalibration
                        else (
                            profile.story_region.to_json()
                            if profile.story_region is not None
                            else None
                        ),
                    },
                    lambda: self.profile_store.update_region(profile_id, dialog_region),
                )
            if story_region is not None or replace_story:
                commit.write(
                    self.profile_store.path,
                    profile_id,
                    {
                        "story_region": story_region.to_json()
                        if story_region
                        else None,
                        "discover_text_layouts": areas.enabled,
                    },
                    lambda: self.profile_store.update_story_region(
                        profile_id, story_region, enabled=areas.enabled
                    ),
                )
        else:
            path = get_dialog_region_file()
            snapshot = capture_snapshot(path)
            current, _ = snapshot
            updated = (
                current.copy()
                if _same_dialogue(current, dialog_region)
                else dialogue_document(current, dialog_region)
            )
            if story_region is not None or replace_story:
                set_story_area(
                    updated,
                    story_region,
                    capture_mode=settings.capture_mode,
                    game_window_title=settings.game_window_title,
                )
            _replace_capture_document(path, snapshot, updated, commit)

    def toggle_auto_advance(self, enabled: bool) -> None:
        if self.lifecycle.busy:
            self._update_auto_advance_action()
            return
        allowed, effective, _reason = auto_advance_control_state(
            self.settings.capture_mode,
            self.settings.live_sequence_mode,
            enabled,
            read_screen_pages=self.settings.read_screen_pages,
        )
        if not allowed:
            self._update_auto_advance_action()
            return
        candidate = self.settings.updated(auto_advance_enabled=effective)
        try:
            self._save_settings_candidate(candidate)
        except OSError as error:
            self._set_auto_advance_save_error(f"Unable to save Auto advance. {error}")
            return
        self.settings = candidate
        self._set_auto_advance_save_error("")
        self.controller.set_auto_advance_enabled(effective)

    def _save_compact_preference(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if self.settings.compact_controls == enabled:
            return
        candidate = self.settings.updated(compact_controls=enabled)
        try:
            self._save_settings_candidate(candidate)
        except OSError as error:
            self.show_error(f"Unable to save compact-controls preference: {error}")
            return
        self.settings = candidate

    def _recover_active_profile(self) -> bool:
        profile_id = self.settings.active_profile_id
        profile = self.profile_store.get(profile_id) if profile_id else None
        if profile is None:
            return True
        path = self._settings_path
        if not path.is_file():
            return True
        # The saved settings, not transient environment overrides, own the active snapshot.
        warnings: list[str] = []
        persisted = load_app_settings(
            path,
            environment={},
            warn=warnings.append,
            on_game_pack_error=lambda error: warnings.append(str(error)),
        )
        if warnings or persisted.active_profile_id != profile_id:
            return True
        if profile.updated_from_settings(persisted) == profile:
            return True
        try:
            self.profile_store.update_from_settings(profile.id, persisted)
        except OSError as error:
            self.show_error(f"The active profile could not be updated: {error}")
            return False
        return True
