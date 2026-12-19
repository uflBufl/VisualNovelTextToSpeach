"""Select game data providers without loading them for ordinary screen reading."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from vntts.prepared_audio import PregenerationSetupError

if TYPE_CHECKING:
    from vntts.games.reverse1999.importer import Reverse1999GameImporter


class GameContentImportError(PregenerationSetupError):
    """A supported game importer could not produce usable story content."""


class GameContentImportCancelled(GameContentImportError):
    """The user cancelled the exact importer process."""


def reading_importer(
    game_id: str | None, *, output_root: Path | None = None
) -> Reverse1999GameImporter | None:
    from vntts.games import reverse1999

    if game_id != reverse1999.GAME_ID or not reverse1999.extractor_available():
        return None
    from vntts.games.reverse1999.importer import Reverse1999GameImporter

    return Reverse1999GameImporter(output_root=output_root)
