"""Read access to the local catalog of prepared story audio."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Collection
from pathlib import Path
from string import hexdigits

from vntts.application_directories import (
    get_local_data_directory,
    resolve_data_reference,
)
from vntts.prepared_audio import PregenerationSetupError
from vntts.prepared_audio.catalog import PreparationCatalog, PreparationCatalogError


class PreparedAudioStore:
    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self.root = Path(
            root or get_local_data_directory() / "pregeneration" / "jobs"
        ).expanduser()
        self.catalog = PreparationCatalog(self.root, owned_root=True)

    def _catalog_call[**P, T](
        self, operation: Callable[P, T], *args: P.args, **kwargs: P.kwargs
    ) -> T:
        try:
            return operation(*args, **kwargs)
        except PreparationCatalogError as error:
            logging.getLogger(__name__).exception(
                "Preparation catalog operation %s failed at %s",
                getattr(operation, "__name__", "unknown"),
                self.catalog.path,
            )
            raise PregenerationSetupError(str(error)) from error

    def generation_input_directories(
        self,
        content_hash: str | None = None,
        *,
        line_ids: Collection[str] | None = None,
    ) -> tuple[Path, ...]:
        """Query immutable input metadata from the preparation catalog."""
        directories = tuple(
            path if path.exists() else resolve_data_reference(path)
            for path in self._catalog_call(
                self.catalog.input_directories, content_hash, line_ids=line_ids
            )
        )
        root = self.root.resolve()
        if any(
            path.parent.parent.resolve() != root
            or path.is_symlink()
            or path.is_junction()
            or path.parent.is_symlink()
            or path.parent.is_junction()
            for path in directories
        ):
            raise PregenerationSetupError(
                "Saved generation input leaves its preparation directory"
            )
        return tuple(path.resolve() for path in directories)

    def directory_for(self, job_id: str) -> Path:
        if (
            not isinstance(job_id, str)
            or len(job_id) != 24
            or not all(character in hexdigits for character in job_id)
        ):
            raise PregenerationSetupError("Preparation identity is invalid")
        return self.root / job_id
