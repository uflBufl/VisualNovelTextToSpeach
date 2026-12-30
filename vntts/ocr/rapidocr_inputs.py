"""Prepare RapidOCR settings and pixels without retaining input frames."""

from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from omegaconf import DictConfig


def model_config(config: DictConfig) -> DictConfig:
    from rapidocr.utils.parse_parameters import ParseParams

    cfg = ParseParams.create(config, flags={"allow_objects": True})
    # NumPy probes OmegaConf lists for array protocols. The missing-attribute
    # exceptions form cycles that keep the whole inference stack and its
    # images alive. Materialize the channel constants once, before any frame.
    for key in ("mean", "std"):
        values = cfg.Det.get(key)
        if values is not None:
            cfg.Det[key] = np.asarray(tuple(values))
    return cfg


def bgr_pixels(image: Image.Image) -> np.ndarray:
    """Pack RGB directly in the channel order used by detection and cropping."""
    return np.frombuffer(image.tobytes("raw", "BGR"), dtype=np.uint8).reshape(
        image.height, image.width, 3
    )
