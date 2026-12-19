from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Self, TypeAlias
from uuid import uuid4

from vntts.ocr.regions import (
    CAPTURE_COORDINATE_SPACE,
    DialogRegion,
    OCRRegions,
    anecdote_scene_region,
    get_dialog_region,
    get_global_capture_regions,
    get_ocr_regions,
    validate_capture_coordinate_space,
)
from vntts.reading.areas import CaptureCalibration
from vntts.settings import (
    AppSettings,
    audio_source_policies,
    capture_target_identity,
    default_audio_source_policy,
    get_config_directory,
    is_reverse1999_window,
    legacy_narrator_assignment_forces_live_tts,
    live_sequence_modes,
    normalize_audio_source_policy,
    preference_values,
    user_preferences,
)
from vntts.versioned_json import (
    file_revision,
    load_versioned_json,
    write_versioned_json_if_unchanged,
)

profiles_schema_version = 13

PathInput: TypeAlias = str | Path
WarningHandler: TypeAlias = Callable[[str], None]


def get_profiles_path() -> Path:
    return get_config_directory() / "profiles.json"


@dataclass(frozen=True)
class GameProfile:
    id: str
    name: str
    capture_mode: str
    game_window_title: str | None
    dialog_region: DialogRegion
    ocr_language: str
    game_pack: str | None
    voice_manifest: str | None
    story_index: str | None
    live_sequence_plan: str | None
    live_sequence_mode: str
    generated_audio_manifest: str | None
    audio_source_policy: str
    force_live_narrator: bool
    ocr_regions: OCRRegions | None = None
    coordinate_space: str = CAPTURE_COORDINATE_SPACE
    discover_text_layouts: bool = False
    story_region: DialogRegion | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "audio_source_policy",
            normalize_audio_source_policy(self.audio_source_policy),
        )

    @property
    def needs_recalibration(self) -> bool:
        return self.coordinate_space != CAPTURE_COORDINATE_SPACE

    @classmethod
    def from_settings(
        cls,
        name: object,
        settings: AppSettings,
        *,
        region: DialogRegion | None = None,
        profile_id: str | None = None,
        ocr_regions: OCRRegions | None = None,
        coordinate_space: str = CAPTURE_COORDINATE_SPACE,
        story_region: DialogRegion | None = None,
    ) -> Self:
        settings = user_preferences(settings)
        return cls(
            id=profile_id or uuid4().hex,
            name=_validated_name(name),
            capture_mode=settings.capture_mode,
            game_window_title=settings.game_window_title,
            dialog_region=region if region is not None else get_dialog_region(),
            ocr_language=settings.ocr_language,
            game_pack=settings.game_pack,
            voice_manifest=settings.voice_manifest,
            story_index=settings.story_index,
            live_sequence_plan=settings.live_sequence_plan,
            live_sequence_mode=settings.live_sequence_mode,
            generated_audio_manifest=settings.generated_audio_manifest,
            audio_source_policy=settings.audio_source_policy,
            force_live_narrator=settings.force_live_narrator,
            ocr_regions=ocr_regions,
            coordinate_space=coordinate_space,
            story_region=story_region,
            discover_text_layouts=settings.discover_text_layouts,
        )

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, object],
        *,
        source_schema: int = profiles_schema_version,
    ) -> Self:
        values = preference_values(values)
        region = DialogRegion.from_mapping(values.get("dialog_region"))
        raw_story_region = values.get("story_region")
        story_region = (
            None
            if raw_story_region is None
            else DialogRegion.from_mapping(raw_story_region)
        )
        raw_ocr_regions = values.get("ocr_regions")
        ocr_regions = (
            None
            if raw_ocr_regions is None
            else OCRRegions.from_mapping(raw_ocr_regions)
        )
        profile_id = values["id"]
        if not isinstance(profile_id, str) or not profile_id.strip():
            raise ValueError("profile IDs must be nonempty strings")
        force_live_narrator = values.get("force_live_narrator", False)
        if not isinstance(force_live_narrator, bool):
            raise ValueError("force_live_narrator must be a boolean")
        discover_text_layouts = values.get("discover_text_layouts", False)
        if not isinstance(discover_text_layouts, bool):
            raise ValueError("discover_text_layouts must be a boolean")
        force_live_narrator = force_live_narrator or (
            source_schema < 5 and legacy_narrator_assignment_forces_live_tts(values)
        )
        capture_mode = values.get("capture_mode")
        if not isinstance(capture_mode, str) or capture_mode not in {
            "screen",
            "window",
        }:
            capture_mode = "screen"
        live_sequence_mode = values.get("live_sequence_mode")
        if (
            not isinstance(live_sequence_mode, str)
            or live_sequence_mode not in live_sequence_modes
        ):
            live_sequence_mode = "off"
        if (
            source_schema < 13
            and _optional_text(values.get("live_sequence_plan")) is None
            and live_sequence_mode == "audio-auto"
        ):
            live_sequence_mode = "off"
        ocr_language = values.get("ocr_language")
        if not isinstance(ocr_language, str) or not ocr_language.strip():
            ocr_language = "eng"
        return cls(
            id=profile_id,
            name=_validated_name(values["name"]),
            capture_mode=capture_mode,
            game_window_title=_optional_text(values.get("game_window_title")),
            dialog_region=region,
            story_region=story_region,
            ocr_language=ocr_language.strip(),
            game_pack=_optional_text(values.get("game_pack")),
            voice_manifest=_optional_text(values.get("voice_manifest")),
            story_index=_optional_text(values.get("story_index")),
            live_sequence_plan=_optional_text(values.get("live_sequence_plan")),
            live_sequence_mode=live_sequence_mode,
            generated_audio_manifest=_optional_text(
                values.get("generated_audio_manifest")
            ),
            audio_source_policy=_audio_source_policy(
                values.get("audio_source_policy"), legacy=source_schema < 13
            ),
            force_live_narrator=force_live_narrator,
            discover_text_layouts=discover_text_layouts,
            ocr_regions=ocr_regions,
            coordinate_space=str(
                values.get("coordinate_space", CAPTURE_COORDINATE_SPACE)
            ),
        )

    def to_mapping(self) -> dict[str, object]:
        values = asdict(self)
        values["ocr_regions"] = (
            self.ocr_regions.to_json() if self.ocr_regions is not None else None
        )
        return preference_values(values)

    def apply(self, settings: AppSettings) -> AppSettings:
        settings = settings.updated(
            active_profile_id=self.id,
            capture_mode=self.capture_mode,
            game_window_title=self.game_window_title,
            ocr_language=self.ocr_language,
            discover_text_layouts=self.discover_text_layouts,
            game_pack=self.game_pack,
            voice_manifest=self.voice_manifest,
            story_index=self.story_index,
            live_sequence_plan=self.live_sequence_plan,
            live_sequence_mode=self.live_sequence_mode,
            generated_audio_manifest=self.generated_audio_manifest,
            audio_source_policy=self.audio_source_policy,
            force_live_narrator=self.force_live_narrator,
        )
        if self.game_pack:
            from vntts.game_pack import apply_game_pack

            settings = apply_game_pack(settings)
        return settings

    def updated_from_settings(
        self,
        settings: AppSettings,
        *,
        region: DialogRegion | None = None,
        ocr_regions: OCRRegions | None = None,
    ) -> Self:
        selected_region = self.dialog_region if region is None else region
        selected_layout = self.ocr_regions if ocr_regions is None else ocr_regions
        if region is not None and region != self.dialog_region and ocr_regions is None:
            selected_layout = None
        updated = self.from_settings(
            self.name,
            settings,
            region=selected_region,
            profile_id=self.id,
            ocr_regions=selected_layout,
        )
        if (updated.capture_mode, updated.game_window_title) == (
            self.capture_mode,
            self.game_window_title,
        ) and not (region is not None and self.needs_recalibration):
            updated = replace(updated, story_region=self.story_region)
        return (
            updated
            if region is not None
            else replace(updated, coordinate_space=self.coordinate_space)
        )


class GameProfileStore:
    def __init__(
        self,
        path: PathInput | None = None,
        profiles: Iterable[GameProfile] = (),
    ) -> None:
        self.path = get_profiles_path() if path is None else Path(path).expanduser()
        self.profiles = list(profiles)
        try:
            self._revision = file_revision(self.path)
        except OSError:
            self._revision = None

    @classmethod
    def load(
        cls,
        path: PathInput | None = None,
        *,
        warn: WarningHandler | None = None,
    ) -> Self:
        report: WarningHandler = (lambda _message: None) if warn is None else warn
        store = cls(path)

        def decode(payload: dict[str, object]) -> None:
            profile_documents = payload["profiles"]
            if not isinstance(profile_documents, list):
                raise ValueError("profiles must be a list")
            source_schema = payload["schema_version"]
            if isinstance(source_schema, bool) or not isinstance(source_schema, int):
                raise ValueError("profile schema version must be an integer")
            store.profiles = [
                GameProfile.from_mapping(
                    profile,
                    source_schema=source_schema,
                )
                for profile in profile_documents
                if isinstance(profile, dict)
            ]
            if len(store.profiles) != len(profile_documents):
                raise ValueError("profiles must contain objects")
            store._ensure_unique_profiles(store.profiles)

        def fallback() -> None:
            store.profiles = []
            store._revision = None

        def remember_revision(revision: bytes) -> None:
            store._revision = revision

        load_versioned_json(
            store.path,
            schema_version=profiles_schema_version,
            document_name="game profiles",
            decode=decode,
            fallback=fallback,
            warn=report,
            allow_older=True,
            on_revision=remember_revision,
        )
        return store

    def save(self) -> Path:
        return self._save_profiles(list(self.profiles))

    def _save_profiles(self, profiles: Sequence[GameProfile]) -> Path:
        self._ensure_unique_profiles(profiles)
        self._revision = write_versioned_json_if_unchanged(
            self.path,
            profiles_schema_version,
            {"profiles": [profile.to_mapping() for profile in profiles]},
            revision=self._revision,
            document_name="Game profiles",
        )
        return self.path

    def _commit_profiles(self, profiles: Iterable[GameProfile]) -> None:
        profiles = list(profiles)
        self._save_profiles(profiles)
        self.profiles = profiles

    def get(self, profile_id: str | None) -> GameProfile | None:
        return next(
            (profile for profile in self.profiles if profile.id == profile_id),
            None,
        )

    def create(
        self,
        name: object,
        settings: AppSettings,
        *,
        region: DialogRegion | None = None,
        ocr_regions: OCRRegions | None = None,
        coordinate_space: str = CAPTURE_COORDINATE_SPACE,
        story_region: DialogRegion | None = None,
    ) -> GameProfile:
        self._ensure_name_available(name)
        profile = GameProfile.from_settings(
            name,
            settings,
            region=region,
            ocr_regions=ocr_regions,
            coordinate_space=coordinate_space,
            story_region=story_region,
        )
        self._commit_profiles((*self.profiles, profile))
        return profile

    def duplicate(self, profile_id: str, name: object) -> GameProfile:
        source = self._required(profile_id)
        self._ensure_name_available(name)
        duplicate = replace(source, id=uuid4().hex, name=_validated_name(name))
        self._commit_profiles((*self.profiles, duplicate))
        return duplicate

    def rename(self, profile_id: str, name: object) -> GameProfile:
        profile = self._required(profile_id)
        self._ensure_name_available(name, excluding=profile_id)
        updated = replace(profile, name=_validated_name(name))
        self._commit_profiles(self._replaced(updated))
        return updated

    def remove(self, profile_id: str) -> GameProfile:
        profile = self._required(profile_id)
        self._commit_profiles(item for item in self.profiles if item.id != profile.id)
        return profile

    def restore(self, profile: GameProfile) -> None:
        """Restore a removed profile after a dependent cleanup fails."""
        self._commit_profiles((*self.profiles, profile))

    def update_from_settings(
        self,
        profile_id: str,
        settings: AppSettings,
        *,
        region: DialogRegion | None = None,
        ocr_regions: OCRRegions | None = None,
    ) -> GameProfile:
        profile = self._required(profile_id).updated_from_settings(
            settings,
            region=region,
            ocr_regions=ocr_regions,
        )
        self._commit_profiles(self._replaced(profile))
        return profile

    def update_region(self, profile_id: str, region: DialogRegion) -> GameProfile:
        previous = self._required(profile_id)
        profile = replace(
            previous,
            dialog_region=region,
            ocr_regions=None,
            coordinate_space=CAPTURE_COORDINATE_SPACE,
            story_region=None
            if previous.needs_recalibration
            else previous.story_region,
        )
        self._commit_profiles(self._replaced(profile))
        return profile

    def update_capture_regions(
        self,
        profile_id: str,
        region: DialogRegion,
        ocr_regions: OCRRegions,
    ) -> GameProfile:
        previous = self._required(profile_id)
        profile = replace(
            previous,
            dialog_region=region,
            ocr_regions=ocr_regions,
            coordinate_space=CAPTURE_COORDINATE_SPACE,
            story_region=None
            if previous.needs_recalibration
            else previous.story_region,
        )
        self._commit_profiles(self._replaced(profile))
        return profile

    def update_story_region(
        self,
        profile_id: str,
        region: DialogRegion | None,
        *,
        enabled: bool | None = None,
    ) -> GameProfile:
        previous = self._required(profile_id)
        profile = replace(
            previous,
            story_region=region,
            discover_text_layouts=previous.discover_text_layouts
            if enabled is None
            else enabled,
        )
        self._commit_profiles(self._replaced(profile))
        return profile

    def _replaced(self, updated: GameProfile) -> list[GameProfile]:
        return [
            updated if profile.id == updated.id else profile
            for profile in self.profiles
        ]

    def _required(self, profile_id: str) -> GameProfile:
        profile = self.get(profile_id)
        if profile is None:
            raise KeyError(f"Unknown game profile: {profile_id}")
        return profile

    @staticmethod
    def _ensure_unique_profiles(profiles: Sequence[GameProfile]) -> None:
        ids = [profile.id for profile in profiles]
        if any(not profile_id.strip() for profile_id in ids):
            raise ValueError("profile IDs must not be empty")
        if len(ids) != len(set(ids)):
            raise ValueError("profile IDs must be unique")
        names = [profile.name.casefold() for profile in profiles]
        if len(names) != len(set(names)):
            raise ValueError("profile names must be unique")

    def _ensure_name_available(
        self, name: object, *, excluding: str | None = None
    ) -> None:
        normalized = _validated_name(name).casefold()
        if any(
            profile.name.casefold() == normalized and profile.id != excluding
            for profile in self.profiles
        ):
            raise ValueError(f"A profile named {name!r} already exists")


def resolve_story_region(
    settings: AppSettings, profile_store: GameProfileStore
) -> DialogRegion | None:
    return resolve_capture_calibration(
        settings, profile_store, include_scene=True
    ).scene


def resolve_capture_calibration(
    settings: AppSettings,
    profile_store: GameProfileStore,
    *,
    include_scene: bool | None = None,
    target_binding: tuple[str, str | None] | None = None,
) -> CaptureCalibration:
    """Use one profile record or one global document for a capture."""
    if include_scene is None:
        include_scene = settings.discover_text_layouts
    binding = target_binding or (settings.capture_mode, settings.game_window_title)
    target = capture_target_identity(*binding)
    saved_dialogue: DialogRegion | None
    profile = profile_store.get(settings.active_profile_id)
    if profile is not None and binding == (
        profile.capture_mode,
        profile.game_window_title,
    ):
        dialogue = get_dialog_region(
            profile.dialog_region, coordinate_space=profile.coordinate_space
        )
        saved_dialogue = profile.dialog_region
        split = get_ocr_regions(dialogue, saved_dialogue, profile.ocr_regions)
        story = profile.story_region if include_scene else None
        if story is not None:
            validate_capture_coordinate_space(profile.coordinate_space)
    else:
        dialogue, split, story, saved_dialogue = get_global_capture_regions(
            story_binding=binding
            if include_scene and settings.active_profile_id is None
            else None
        )
        if settings.active_profile_id is not None:
            saved_dialogue = split = None
    return CaptureCalibration(
        target,
        dialogue,
        split,
        _fit_story_region(settings, story, dialogue, binding=binding)
        if story is not None
        else None,
        saved_dialogue,
    )


def _fit_story_region(
    settings: AppSettings,
    story_region: DialogRegion,
    dialog_region: DialogRegion,
    *,
    binding: tuple[str, str | None],
) -> DialogRegion | None:
    if story_region.contains(dialog_region):
        return story_region
    # Older calibrations could move the dialogue box out of its saved scene.
    # Only repair an enabled, bound game scene. Never invent a missing binding.
    if settings.discover_text_layouts and is_reverse1999_window(*binding):
        repaired = story_region.enclosing(dialog_region)
        return (
            repaired.enclosing(anecdote_scene_region)
            if settings.detect_anecdotes
            else repaired
        )
    return None


def _validated_name(name: object) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Profile name must not be empty")
    return name.strip()


def _optional_text(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _audio_source_policy(value: object, *, legacy: bool = False) -> str:
    if legacy and value == "live-tts-only":
        return default_audio_source_policy
    if isinstance(value, str):
        value = normalize_audio_source_policy(value)
    return (
        value
        if isinstance(value, str) and value in audio_source_policies
        else default_audio_source_policy
    )
