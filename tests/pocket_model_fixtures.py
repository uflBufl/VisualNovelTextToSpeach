"""Keep Pocket capability tests independent of locally downloaded models."""

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import Mock, patch


@contextmanager
def pocket_model_readiness(ready: bool) -> Iterator[Mock]:
    with patch(
        "vntts.speech.backends.pocket.model.pocket_model_ready", return_value=ready
    ) as capability:
        yield capability


@contextmanager
def public_pocket_model_readiness(ready: bool = True) -> Iterator[Mock]:
    """Give UI tests a deterministic installed public model without network access."""
    from vntts.speech.backends.pocket.model import PocketPublicAssetsStatus

    with patch(
        "vntts.speech.backends.pocket.model.pocket_public_assets_status",
        return_value=PocketPublicAssetsStatus(
            ready, "Ready" if ready else "Missing files"
        ),
    ) as status:
        yield status


@contextmanager
def installed_speech_models() -> Iterator[Mock]:
    """Exercise consumer controls with installed models, independent of local caches."""
    from vntts.release_backends import SPEECH_BACKEND_LABELS

    with (
        patch(
            "vntts.model_download_ui.ModelSetup.ready_models",
            return_value=SPEECH_BACKEND_LABELS,
        ) as models,
        patch("vntts.model_download_ui.ModelSetup.is_ready_for_use", return_value=True),
    ):
        yield models
