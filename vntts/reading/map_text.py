"""Adapt map observations to the document and preview formats used by Reading."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from vntts.games.reverse1999.map_chapters import map_index
from vntts.ocr.result import OCRResult
from vntts.reading.documents import ReadingDocument
from vntts.story_text_matching import prepare_text

if TYPE_CHECKING:
    from vntts.dialog_capture import CapturedDialogFrame
    from vntts.dialogue_search import DialogueStore
    from vntts.games.reverse1999.map_text import MapTextIndex
    from vntts.ocr.screen_text import ScreenTextDetection


@dataclass(frozen=True, slots=True)
class MapReader:
    index: MapTextIndex

    @classmethod
    def from_store(cls, store: DialogueStore) -> MapReader | None:
        index = map_index(store)
        return cls(index) if index else None

    def select(
        self,
        frame: CapturedDialogFrame,
        detection: ScreenTextDetection,
        minimum: float,
        current: ReadingDocument | None,
        *,
        note_heading: str | None = None,
    ) -> CapturedDialogFrame | None:
        if detection.dialogue_text_present:
            return None
        match = self.index.resolve(
            detection.lines, minimum, current_id=current.id if current else None
        )
        if match is None:
            return None
        if isinstance(match, str):
            anchor = current.id if match == "typing" and current else None
            return frame.as_pending("map", pending_document_id=anchor)
        if note_heading is not None and (
            match.kind != "note"
            or prepare_text(match.lines[0].text).key != note_heading
        ):
            # The detail pass only confirms text beside or below the same heading.
            return None
        first = match.rows[0]
        if match.kind == "note":
            title = first.text if first.sequence == 0 else "Map note"
        else:
            title = first.speaker
        document = ReadingDocument(
            match.id,
            title,
            "\n".join(row.text for row in match.rows),
            match.kind,
            match.rows,
        )
        return replace(
            frame.as_pending("map", document=document),
            continue_point=match.continue_point,
            recognized_result=OCRResult(
                first.speaker,
                document.text,
                min(line.confidence for line in match.lines),
                f"map-{match.kind}",
                1,
                source_text_confirmed=True,
            ),
        )
