"""Reading area selections shared by calibration, settings and profiles."""

from dataclasses import dataclass, replace

from vntts.ocr.regions import DialogRegion, OCRRegions

PAGE_AREA_REQUIRED = "Select the scene area in Reading areas to read scrolling pages."
PAGE_AREA_HINT = (
    "Reads visible page text in the scene area. Scroll and turn pages yourself."
)


def scene_area_issue(
    dialogue: DialogRegion | None,
    scene: DialogRegion | None,
    *,
    enabled: bool,
    read_screen_pages: bool,
) -> str:
    """Explain what the selected reading mode still needs from the editor."""
    if read_screen_pages and (not enabled or scene is None or dialogue is None):
        return PAGE_AREA_REQUIRED
    if dialogue is not None and (
        (scene is None and enabled)
        or (scene is not None and not scene.contains(dialogue))
    ):
        return "Adjust the scene area to include the dialogue box."
    return ""


@dataclass(frozen=True)
class CaptureCalibration:
    """Effective geometry for one capture target and settings revision."""

    target: tuple[str, str | None]
    dialogue: DialogRegion
    ocr_regions: OCRRegions | None
    scene: DialogRegion | None
    saved_dialogue: DialogRegion | None = None


@dataclass(frozen=True)
class ReadingAreas:
    dialogue: DialogRegion
    scene: DialogRegion | None
    enabled: bool

    def with_scene_enabled(
        self, enabled: bool, suggested_scene: DialogRegion | None = None
    ) -> "ReadingAreas":
        if not enabled:
            return replace(self, enabled=False)
        # Suggest a scene below common menu bars, including top-aligned dialogue.
        scene = self.scene or suggested_scene or DialogRegion(0.04, 0.15, 0.92, 0.80)
        return ReadingAreas(self.dialogue, scene, True).fit_scene_to_dialogue()

    def fit_scene_to_dialogue(self) -> "ReadingAreas":
        """Expand a saved scene only when needed after a dialogue-only edit."""
        scene, inner = self.scene, self.dialogue
        if not scene or scene.contains(inner):
            return self
        return replace(self, scene=scene.enclosing(inner))


type CaptureAreaEdits = dict[tuple[str, str | None], ReadingAreas]
