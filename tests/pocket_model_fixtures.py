"""Keep Pocket capability tests independent of locally downloaded models."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from unittest.mock import Mock, patch


@contextmanager
def pocket_model_readiness(ready: bool) -> Iterator[Mock]:
    capability = Mock(return_value=ready)
    with ExitStack() as stack:
        for module in (
            "controller",
            "controller_components",
            "dashboard_ui",
            "game_narrator",
            "game_narrator_ui",
            "model_download_ui",
            "speech.backends.pocket.model",
            "pocket_setup_ui",
            "pregeneration.playback.audition",
            "pregeneration.ui.character_voices",
            "pregeneration.ui.dialog",
            "pregeneration.jobs.voices",
            "speech.presentation",
        ):
            stack.enter_context(patch(f"vntts.{module}.pocket_model_ready", capability))
        yield capability


@contextmanager
def public_pocket_model_readiness(ready: bool = True) -> Iterator[Mock]:
    """Give UI tests a deterministic installed public model without network access."""
    from vntts.speech.backends.pocket.model import PocketPublicAssetsStatus

    status = Mock(
        return_value=PocketPublicAssetsStatus(
            ready, "Ready" if ready else "Missing files"
        )
    )
    with ExitStack() as stack:
        for module in ("speech.backends.pocket.model", "model_download_ui"):
            stack.enter_context(
                patch(f"vntts.{module}.pocket_public_assets_status", status)
            )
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
